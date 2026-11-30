"""Calculate cost metrics at batch size 1."""

import copy
import time

import prune
import quantize
import torch
from torch import nn
from torchprofile import profile_macs


def get_num_parameters(model: nn.Module, count_nonzero_only=False) -> int:
    return int(sum(p.count_nonzero() if count_nonzero_only else p.numel() for p in model.parameters()))


def get_model_macs(model: nn.Module, inputs: torch.Tensor) -> int:
    with torch.no_grad():
        return int(profile_macs(model.eval(), inputs))


def get_conv_macs(model: nn.Module, inputs: torch.Tensor) -> dict:
    """:return: {conv name: (dense MACs, fraction of nonzero weights)}"""
    out = {}
    names = {m: n for n, m in model.named_modules()}

    def hook(conv, args, output):
        macs = output[0].numel() * conv.in_channels // conv.groups * conv.kernel_size[0] * conv.kernel_size[1]
        out[names[conv]] = (macs, float(conv.weight.count_nonzero()) / conv.weight.numel())

    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, nn.Conv2d)]
    with torch.no_grad():
        model.eval()(inputs)
    for h in handles:
        h.remove()
    return out


@torch.no_grad()
def measure_latency(model: nn.Module, dummy_input: torch.Tensor, n_warmup=20, n_test=100) -> float:
    """Seconds per forward pass on the GPU, replayed as a CUDA graph so launch overhead isn't timed."""
    model.eval()
    stream = torch.cuda.Stream()  # CUDA graphs need the warm-up on a side stream
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            model(dummy_input)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        model(dummy_input)
    for _ in range(n_warmup):
        graph.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_test):
        graph.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_test


def cost_metrics(model, img, device, bits=32, float_blocks=(), timing=True):
    """
    Compute the cost columns of a results row.
    :param bits: bit width of weights and activations
    :param float_blocks: blocks kept in FP16 in a mixed model
    :param timing: measure A100 latency and throughput (dense float models only)
    """
    m = copy.deepcopy(model).float().eval()
    x = torch.rand(1, 3, img, img, device=device)
    macs, params = get_model_macs(m, x), get_num_parameters(m)
    convs = get_conv_macs(m, x)
    float_macs = sum(v for n, (v, _) in convs.items() if quantize.in_blocks(n, float_blocks))
    float_params = sum(p.numel() for n, p in m.named_parameters() if quantize.in_blocks(n, float_blocks))
    dense_conv_macs = sum(v for v, _ in convs.values())
    out = {
        "params": params,
        "nonzero_params": get_num_parameters(m, count_nonzero_only=True),
        "macs": macs,
        "effective_macs": int(macs - dense_conv_macs + sum(v * density for v, density in convs.values())),
        "size_mb": ((params - float_params) * bits + float_params * 16) / 8 / 1e6,
        "bitops": int((macs - float_macs) * bits * bits + float_macs * 16 * 16),
    }
    if timing and x.is_cuda:
        m = m.fuse() if hasattr(m, "fuse") else m  # fold BN, as MegaDetector does
        out["lat_fp32_ms"] = measure_latency(m, x) * 1e3
        m.half()
        out["lat_fp16_ms"] = measure_latency(m, x.half()) * 1e3
        out["throughput"] = 32 / measure_latency(m, torch.rand(32, 3, img, img, device=device).half(), 5, 20)
    return out


def scan_savings(model, size=64):
    """
    Share of the conv MACs that each step of the sensitivity scans removes, which is the same at every input size. Fine-grained
    rows count the MACs of the zeroed weights.
    :param size: input size; 64 is the largest stride, so every conv's MACs scale exactly with image area
    :return: rows (kind, unit, ratio, saved)
    """
    x = torch.rand(1, 3, size, size, device=next(model.parameters()).device)

    def conv_macs(m):
        return {n: macs for n, (macs, _) in get_conv_macs(m, x).items()}

    macs = conv_macs(model)
    total = sum(macs.values())
    rows = []
    for name, conv in prune.fine_layers(model).items():
        n = conv.weight.numel()
        rows += [{"kind": "fine", "unit": name, "ratio": r, "saved": macs[name] * round(n * r) / n / total} for r in prune.SCAN_RATIOS]
    for i, j in prune.backbone_bottlenecks(model):
        saved = sum(v for name, v in macs.items() if name.startswith(f"model.{i}.m.{j}."))
        rows.append({"kind": "depth", "unit": f"{i}.{j}", "ratio": 1.0, "saved": saved / total})
    for i in prune.scan_blocks(model):
        for r in prune.SCAN_RATIOS:
            pruned = prune.channel_prune(copy.deepcopy(model), x, "l2", block_ratios={i: r})  # the same prune as the channel scan
            rows.append({"kind": "channel", "unit": i, "ratio": r, "saved": 1 - sum(conv_macs(pruned).values()) / total})
            print(f"MACs scan: block {i} ratio {r} saves {rows[-1]['saved']:.4f}")
    return rows
