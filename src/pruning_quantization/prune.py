"""Channel, depth, and fine-grained pruning, importance criteria, and sensitivity scans.

Torch-Pruning removes channels across coupled layers. The criteria here score a channel by the convs that produce it
(Wanda: by the convs that consume it), summed over coupled layers.
"""

import contextlib
import copy

import numpy as np
import torch
import torch_pruning as tp
from torch import nn
from torch.nn.utils import prune as torch_prune
from torch_pruning.pruner import function

CRITERIA = ("l1", "l2", "taylor", "obd", "wanda", "bnscale")  # channel pruning
STATS_CRITERIA = ("taylor", "obd", "wanda")  # need collect_stats
FINE_CRITERIA = ("magnitude", "wanda")  # fine-grained pruning
SCAN_RATIOS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def conv_bn_pairs(model):
    """{conv: its BN} for every YOLOv5 Conv block."""
    return {m.conv: m.bn for m in model.modules() if type(m).__name__ == "Conv"}


def scan_blocks(model):
    """Indices of the blocks to scan: all with convs except the stem and Detect."""
    return [i for i, m in enumerate(model.model[1:-1], 1) if any(isinstance(c, nn.Conv2d) for c in m.modules())]


def backbone_bottlenecks(model):
    """(block, index) of every residual Bottleneck (only backbone C3s have shortcuts)."""
    return [(i, j) for i, m in enumerate(model.model) if type(m).__name__ == "C3" for j, b in enumerate(m.m) if getattr(b, "add", False)]


def fine_layers(model):
    """{name: conv} of the 1×1 convs outside Detect, which fine-grained pruning prunes."""
    detect = set(model.model[-1].modules())
    return {n: m for n, m in model.named_modules() if isinstance(m, nn.Conv2d) and m.kernel_size == (1, 1) and m not in detect}


# ---------------------------------------------------------------- importance


SLICE = 4  # images per Taylor backward pass; 16 at 1280 px don't fit in 80 GB


def targets_of(targets, start, stop):
    """The YOLOv5 targets of images start to stop - 1 of a batch, re-indexed from 0."""
    t = targets[(targets[:, 0] >= start) & (targets[:, 0] < stop)].clone()
    t[:, 0] -= start
    return t


def collect_stats(model, criterion, batches, device="cpu", loss_fn=None):
    """
    Collect what a criterion needs, per conv: Taylor scores per output channel, the Fisher diagonal of the weights (OBD), or
    input-channel activation norms (Wanda).
    :param batches: list of (uint8 images, YOLOv5 targets)
    :param loss_fn: the detection loss (Taylor and OBD)
    :return: {conv: tensor}
    """
    stats, convs = {}, [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    model.eval()
    if criterion == "wanda":
        squares = {}

        def accumulate(conv, inputs):  # Σ x² per input channel
            squares[conv] = squares.get(conv, 0) + inputs[0].float().pow(2).sum((0, 2, 3))

        hooks = [c.register_forward_pre_hook(accumulate) for c in convs]
        with torch.no_grad():
            for imgs, _ in batches:
                model(imgs.to(device).float() / 255)
        for h in hooks:
            h.remove()
        stats = {c: s.sqrt() for c, s in squares.items()}
    elif criterion in ("taylor", "obd"):
        model.model[-1].training = True  # raw outputs for the loss; BN stays in eval mode
        n_batches, n_images = len(batches), sum(len(imgs) for imgs, _ in batches)
        for imgs, targets in batches:
            imgs, targets = imgs.to(device).float() / 255, targets.to(device)
            if criterion == "taylor":  # |Σ g·w| per batch, averaged over batches
                model.zero_grad()
                for k in range(0, len(imgs), SLICE):
                    loss_fn(model(imgs[k : k + SLICE]), targets_of(targets, k, k + SLICE))[0].backward()
                for c in convs:
                    stats[c] = stats.get(c, 0) + (c.weight * c.weight.grad).flatten(1).sum(1).abs().detach() / n_batches
            else:  # E[g²] over per-image gradients
                for k in range(len(imgs)):
                    model.zero_grad()
                    loss_fn(model(imgs[k : k + 1]), targets_of(targets, k, k + 1))[0].backward()
                    for c in convs:
                        stats[c] = stats.get(c, 0) + c.weight.grad.detach().pow(2) / n_images
        model.zero_grad()
        model.model[-1].training = False
    return stats


class ProducerImportance(tp.importance.GroupMagnitudeImportance):
    """
    The pruning criteria, per channel c: l1 Σ|W'[c]| and l2 ‖W'[c]‖ on BN-folded weights W' = W·γ/σ; taylor |Σ g·w|;
    obd Σ ½·h·w²; bnscale |γ_c|; wanda ‖ |W_consumer[:, c]| · ‖X_c‖ ‖.
    """

    def __init__(self, criterion, conv_bn):
        super().__init__(group_reduction="sum", normalizer=None)
        assert criterion in CRITERIA, criterion
        self.criterion, self.conv_bn, self.stats, self.cache = criterion, conv_bn, {}, {}

    @torch.no_grad()
    def precompute(self, pruner):
        """Score every group before pruning, since Torch-Pruning prunes groups one at a time and later ones would see shrunk layers."""
        groups = pruner.DG.get_all_groups(ignored_layers=pruner.ignored_layers, root_module_types=pruner.root_module_types)
        self.cache = {g[0].dep.target.module: s for g in groups if (s := self._score(g)) is not None}

    def __call__(self, group):
        scores = self.cache.get(group[0].dep.target.module)  # None skips the group
        return None if scores is None else scores[torch.as_tensor(list(group[0].root_idxs))]

    def _score(self, group):
        scores, idxs = [], []
        for i, (dep, layer_idxs) in enumerate(group):
            s = self._layer_score(dep.layer, dep.pruning_fn, layer_idxs)
            if s is not None:
                scores.append(s)
                idxs.append(group[i].root_idxs)
        return self._reduce(scores, idxs) if scores else None

    def _layer_score(self, layer, prune_fn, idxs):
        if self.criterion == "wanda":
            if prune_fn != function.prune_conv_in_channels or layer not in self.stats:
                return None
            w = layer.weight[:, idxs].abs() * self.stats[layer][idxs].view(1, -1, 1, 1)
            return w.transpose(0, 1).flatten(1).norm(dim=1)
        if self.criterion == "bnscale":
            return layer.weight[idxs].abs() if prune_fn == function.prune_batchnorm_out_channels else None
        if prune_fn != function.prune_conv_out_channels:
            return None
        w = layer.weight[idxs].flatten(1)
        if self.criterion == "taylor":
            return self.stats[layer][idxs]
        if self.criterion == "obd":
            return (0.5 * self.stats[layer][idxs].flatten(1) * w.pow(2)).sum(1)
        bn = self.conv_bn.get(layer)
        if bn is not None:
            w = w * (bn.weight / torch.sqrt(bn.running_var + bn.eps))[idxs, None]
        return w.abs().sum(1) if self.criterion == "l1" else w.norm(dim=1)


# ---------------------------------------------------------------- channel and depth pruning


def make_pruner(model, example_inputs, criterion, p=0.0, block_ratios=None, steps=1):
    """
    Make a pruner that keeps channel counts at multiples of 8 and never prunes the stem conv or Detect.
    :param p: fraction of channels to remove from every group
    :param block_ratios: {block index: ratio} (overrides p)
    :param steps: iterative pruning steps
    """
    ratio_dict = {model.model[i]: r for i, r in (block_ratios or {}).items() if r > 0}
    return tp.pruner.MetaPruner(
        model,
        example_inputs,
        importance=ProducerImportance(criterion, conv_bn_pairs(model)),
        pruning_ratio=0.0 if block_ratios else p,
        pruning_ratio_dict=ratio_dict or None,
        ignored_layers=[model.model[0], model.model[-1]],
        round_to=8,
        iterative_steps=steps,
    )


def prune_step(pruner, stats=None):
    """Run one pruning step."""
    pruner.importance.stats = stats or {}
    pruner.importance.precompute(pruner)
    pruner.step()


def channel_prune(model, example_inputs, criterion, p=0.0, block_ratios=None, stats=None):
    """One-shot channel pruning, in place."""
    prune_step(make_pruner(model, example_inputs, criterion, p, block_ratios), stats)
    return model


def drop_bottlenecks(model, blocks):
    """Replace Bottlenecks with the identity, in place."""
    for i, j in blocks:
        model.model[i].m[j] = nn.Identity()
    return model


def select_depth(rows, p):
    """Pick the fraction p of Bottlenecks whose removal costs the least mAP in the depth scan."""
    drops = sorted(rows, key=lambda r: -r["mAP"])
    return [(r["block"], r["index"]) for r in drops[: round(p * len(drops))]]


# ---------------------------------------------------------------- fine-grained pruning


def fine_grained_prune(tensor: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Magnitude pruning of one tensor, in place. :return: mask (1 = kept)"""
    sparsity = min(max(0.0, sparsity), 1.0)
    if sparsity == 0.0:
        return torch.ones_like(tensor)
    if sparsity == 1.0:
        tensor.zero_()
        return torch.zeros_like(tensor)
    num_zeros = round(tensor.numel() * sparsity)
    importance = tensor.abs()
    threshold = importance.view(-1).kthvalue(num_zeros).values
    mask = torch.gt(importance, threshold)
    tensor.mul_(mask)
    return mask


def wanda_mask(weight: torch.Tensor, act_norm: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Prune the lowest |W|·‖X_in‖ within each output filter. :return: mask"""
    score = weight.abs().flatten(1) * act_norm.view(1, -1)
    k = round(score.shape[1] * sparsity)
    if k == 0:
        return torch.ones_like(weight)
    return (score > score.kthvalue(k, dim=1, keepdim=True).values).view_as(weight).to(weight.dtype)


def apply_fine_grained(model, sparsities, criterion="magnitude", stats=None):
    """
    Attach masks that hold through fine-tuning.
    :param sparsities: {1×1 layer name: sparsity}
    :param criterion: 'magnitude' or 'wanda' (needs `stats`)
    """
    layers = fine_layers(model)
    for name, s in sparsities.items():
        w = layers[name].weight.detach().clone()
        mask = wanda_mask(w, stats[layers[name]], s) if criterion == "wanda" else fine_grained_prune(w, s).to(w.dtype)
        torch_prune.custom_from_mask(layers[name], "weight", mask)
    detach_masked_weights(model)


def detach_masked_weights(model):
    """Detach masked weights so deepcopy works; the prune hook recomputes them every forward pass."""
    with torch.no_grad():
        for m in model.modules():
            if hasattr(m, "weight_mask"):
                m.weight = m.weight_orig * m.weight_mask


def make_permanent(model):
    """Fold masks into the weights."""
    for m in model.modules():
        if hasattr(m, "weight_mask"):
            torch_prune.remove(m, "weight")


# ---------------------------------------------------------------- sensitivity scans (E3a) and ratio allocation


def channel_scan(model, example_inputs, eval_fn, ratios=SCAN_RATIOS):
    """
    Prune each block alone at each ratio (L2) and measure mAP.
    :param eval_fn: model → mAP
    :return: rows (unit = block index, ratio, mAP, base_mAP, weight = output channels)
    """
    base, rows = eval_fn(model), []
    for i in scan_blocks(model):
        channels = sum(c.out_channels for c in model.model[i].modules() if isinstance(c, nn.Conv2d))
        for r in ratios:
            m = channel_prune(copy.deepcopy(model), example_inputs, "l2", block_ratios={i: r})
            rows.append({"unit": i, "ratio": r, "mAP": eval_fn(m), "base_mAP": base, "weight": channels})
            print(f"channel scan: block {i} ratio {r} mAP {rows[-1]['mAP']:.4f}")
    return rows


def depth_scan(model, eval_fn):
    """Drop each Bottleneck alone. :return: rows (block, index, mAP, base_mAP)"""
    base, rows = eval_fn(model), []
    for i, j in backbone_bottlenecks(model):
        rows.append({"block": i, "index": j, "mAP": eval_fn(drop_bottlenecks(copy.deepcopy(model), [(i, j)])), "base_mAP": base})
        print(f"depth scan: block {i}.{j} mAP {rows[-1]['mAP']:.4f}")
    return rows


def fine_scan(model, eval_fn, ratios=SCAN_RATIOS):
    """Magnitude-prune each 1×1 layer alone at each ratio. :return: rows (unit = layer name, ratio, mAP, base_mAP, weight)"""
    base, rows = eval_fn(model), []
    for name, conv in fine_layers(model).items():
        original = conv.weight.data.clone()
        for r in ratios:
            fine_grained_prune(conv.weight.data, r)
            rows.append({"unit": name, "ratio": r, "mAP": eval_fn(model), "base_mAP": base, "weight": conv.weight.numel()})
            conv.weight.data.copy_(original)
        print(f"fine scan: {name} done")
    return rows


def allocate(rows, p):
    """
    Sensitivity-based ratios: each unit gets the largest ratio whose mAP drop stays ≤ T, with T picked so the fraction
    removed is closest to p.
    :param rows: scan rows
    :return: ({unit: ratio}, fraction removed)
    """
    curves, weights = {}, {}
    for r in sorted(rows, key=lambda r: r["ratio"]):
        curves.setdefault(r["unit"], []).append((r["ratio"], r["base_mAP"] - r["mAP"]))
        weights[r["unit"]] = r["weight"]

    def ratios_at(threshold):
        out = {}
        for u, curve in curves.items():
            out[u] = 0.0
            for ratio, drop in curve:
                if drop > threshold:
                    break
                out[u] = ratio
        return out, sum(out[u] * weights[u] for u in out) / sum(weights.values())

    thresholds = sorted({drop for curve in curves.values() for _, drop in curve} | {-np.inf})
    return min((ratios_at(t) for t in thresholds), key=lambda result: abs(result[1] - p))
