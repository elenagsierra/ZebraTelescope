"""INT8 quantization with litert-torch's PT2E quantizer: PTQ, mixed INT8/FP16, QAT, and TFLite export.

The graph stops at the detection head's raw outputs; box decoding runs in float outside it, as on the Pixel. SiLU and residual
adds are int8 too.
"""

import copy
import dataclasses
import gc
import math

import torch
import torchao.utils
from litert_torch.quantize import pt2e_quantizer_utils
from litert_torch.quantize.pt2e_quantizer import PT2EQuantizer, get_symmetric_quantization_config
from torch import nn
from torch.ao.quantization.fx import utils as ao_fx_utils
from torch.fx.experimental import proxy_tensor
from torchao.quantization.pt2e import (
    allow_exported_model_train_eval,
    disable_observer,
    move_exported_model_to_eval,
    move_exported_model_to_train,
)
from torchao.quantization.pt2e.observer import MinMaxObserver
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e, prepare_qat_pt2e
from torchao.quantization.pt2e.quantizer import QuantizationAnnotation, SharedQuantizationSpec

CALIB_METHODS = ("minmax", "p99.9", "p99.99")


def _patch_litert_for_torch_2_14():
    """Wrap litert-torch 0.10's QAT conv-BN patterns in modules, which torch 2.14's export needs."""
    from litert_torch.quantize import pt2e_quantizer_utils
    from torchao.quantization.pt2e.utils import _get_aten_graph_module_for_pattern

    class Pattern(nn.Module):
        def __init__(self, fn):
            super().__init__()
            self.fn = fn

        def forward(self, *args, **kwargs):
            return self.fn(*args, **kwargs)

    def as_module(pattern, example_inputs, is_cuda=False, **kwargs):
        pattern = pattern if isinstance(pattern, nn.Module) else Pattern(pattern)
        return _get_aten_graph_module_for_pattern(pattern, example_inputs, is_cuda, **kwargs)

    pt2e_quantizer_utils._get_aten_graph_module_for_pattern = as_module


_patch_litert_for_torch_2_14()


# ---------------------------------------------------------------- export without decoding


class SiLU(nn.Module):
    """SiLU as x · sigmoid(x), so it quantizes to int8 (YOLOv5's export form)."""

    def forward(self, x):
        return x * torch.sigmoid(x)


class RawModel(nn.Module):
    """
    A copy of a model for export, with SiLU swapped and the head returning raw outputs:
        YOLOv5 (redwood, spruce): per-scale maps (bs, anchors, ny, nx, 5 + classes)
        YOLOv9 (cedar): per-scale maps of box-distance bins and class logits
        YOLO11 (larch, sorrel): (box-distance bins, class logits) over all scales
        YOLO26 (distilled students): the one-to-many head's (box distances, class logits), as YOLO11 with one bin
    Don't call .train() or .eval() on it: that turns decoding back on.
    :param train: BN in training mode (for QAT)
    """

    def __init__(self, model, train=False):
        super().__init__()
        self.model = copy.deepcopy(model).train(train)
        for module in list(self.model.modules()):
            for name, child in module.named_children():
                if isinstance(child, nn.SiLU):
                    setattr(module, name, SiLU())
        self.model.model[-1].training = True

    def forward(self, x):
        out = self.model(x)
        out = out.get("one2many", out) if isinstance(out, dict) else out  # YOLO26: the head that NMS expects
        return (out["boxes"], out["scores"]) if isinstance(out, dict) else tuple(out)


def detect_meta(model):
    """The head's decoding constants, as JSON-ready values."""
    det = model.model[-1]
    if hasattr(det, "dfl"):  # cedar, larch, sorrel
        return {"stride": det.stride.tolist(), "reg_max": det.reg_max, "nc": det.nc}
    return {"anchors_px": (det.anchors * det.stride.view(-1, 1, 1)).tolist(), "stride": det.stride.tolist()}


def decode(raw, meta, shape):
    """Decode RawModel's outputs in float. :param shape: the input's shape"""
    return decode_dfl(raw, meta, shape) if "reg_max" in meta else decode_yolov5(raw, meta)


def decode_dfl(raw, meta, shape):
    """
    Decode a DFL head (YOLOv9, YOLO11): each box side is the expected distance over reg_max bins from a cell center, times
    the stride. With one bin (YOLO26, no DFL), the raw outputs are the distances. :return: (bs, 4 + classes, N), xywh in pixels
    """
    bins = meta["reg_max"]
    if raw[0].dim() == 4:  # YOLOv9's per-scale maps
        raw = torch.cat([x.flatten(2) for x in raw], 2).split((4 * bins, meta["nc"]), 1)
    box, cls = (x.float() for x in raw)
    points = []
    for s in meta["stride"]:
        ny, nx = shape[2] // int(s), shape[3] // int(s)
        yv, xv = torch.meshgrid(torch.arange(ny, device=box.device), torch.arange(nx, device=box.device), indexing="ij")
        points.append(torch.stack((xv.flatten() + 0.5, yv.flatten() + 0.5, torch.full((ny * nx,), s, device=box.device))))
    cx, cy, stride = torch.cat(points, 1)
    bs, _, n = box.shape
    if bins == 1:
        left, top, right, bottom = box.unbind(1)
    else:
        dist = box.view(bs, 4, bins, n).softmax(2) * torch.arange(bins, device=box.device).view(-1, 1)
        left, top, right, bottom = dist.sum(2).unbind(1)
    xywh = torch.stack((cx + (right - left) / 2, cy + (bottom - top) / 2, left + right, top + bottom), 1) * stride
    return torch.cat((xywh, cls.sigmoid()), 1)


def decode_yolov5(raw, meta):
    """Decode YOLOv5's Detect: xy = (2σ + grid − 0.5)·stride, wh = (2σ)²·anchor. :return: (bs, N, 5 + classes)"""
    out = []
    for x, anchors, stride in zip(raw, meta["anchors_px"], meta["stride"]):
        bs, na, ny, nx, no = x.shape
        yv, xv = torch.meshgrid(torch.arange(ny, device=x.device), torch.arange(nx, device=x.device), indexing="ij")
        grid = torch.stack((xv, yv), 2).view(1, 1, ny, nx, 2) - 0.5
        y = x.float().sigmoid()
        xy = (y[..., :2] * 2 + grid) * stride
        wh = (y[..., 2:4] * 2) ** 2 * torch.tensor(anchors, device=x.device).view(1, na, 1, 1, 2)
        out.append(torch.cat((xy, wh, y[..., 4:]), -1).view(bs, -1, no))
    return torch.cat(out, 1)


class QuantDetector(nn.Module):
    """A quantized graph plus float decoding, in the form MegaDetector's PTDetector expects."""

    def __init__(self, graph, meta):
        super().__init__()
        allow_exported_model_train_eval(graph)  # PTDetector calls .eval()
        self.graph, self.meta = graph, meta
        self.stride = torch.tensor(meta["stride"])

    def forward(self, x, augment=False):
        return decode(self.graph(x), self.meta, x.shape), None


def export(module, example, stride):
    """
    torch.export a module with free batch and image size (multiples of the stride). Traces a batch of 2, since export would
    fix a batch of 1.
    """
    h, w = torch.export.Dim("h", min=1, max=64), torch.export.Dim("w", min=1, max=64)
    shapes = {"x": {0: torch.export.Dim("batch", min=1, max=64), 2: stride * h, 3: stride * w}}
    return torch.export.export(module, (example.repeat(2, 1, 1, 1),), dynamic_shapes=shapes)


# ---------------------------------------------------------------- quantizer


class PercentileObserver(MinMaxObserver):
    """Clips the range to a percentile of |x|, averaged over calibration batches."""

    def __init__(self, percentile=99.99, **kwargs):
        super().__init__(**kwargs)
        self.percentile = percentile
        self.register_buffer("clip_sum", torch.tensor(0.0))
        self.register_buffer("n_batches", torch.tensor(0))

    def forward(self, x_orig):
        x = x_orig.detach().float()
        k = min(max(1, math.ceil(self.percentile / 100 * x.numel())), x.numel())
        top = x.abs().flatten().topk(x.numel() - k + 1, sorted=False).values  # the k-th smallest; topk is faster than kthvalue on a GPU
        self.clip_sum += top.min().to(self.clip_sum.device)
        self.n_batches += 1
        lo, hi = torch.aminmax(x)
        self.min_val.copy_(torch.minimum(self.min_val, lo.to(self.min_val.device)))
        self.max_val.copy_(torch.maximum(self.max_val, hi.to(self.max_val.device)))
        return x_orig

    @torch.jit.export
    def calculate_qparams(self):
        clip = self.clip_sum / self.n_batches.clamp(min=1)
        lo, hi = torch.maximum(self.min_val, -clip), torch.minimum(self.max_val, clip)
        return self._calculate_qparams(torch.minimum(lo, hi), hi)  # a constant input can round to lo > hi


def quantization_config(per_channel, calib="minmax", qat=False):
    """litert-torch's TFLite INT8 config, with a min-max or percentile activation observer for PTQ."""
    config = get_symmetric_quantization_config(is_per_channel=per_channel, is_qat=qat, is_dynamic=False)
    if qat:
        return config
    observer = MinMaxObserver if calib == "minmax" else PercentileObserver.with_args(percentile=float(calib[1:]))
    activation = dataclasses.replace(config.input_activation, observer_or_fake_quant_ctr=observer)
    return dataclasses.replace(config, input_activation=activation, output_activation=activation)


def module_name(node):
    """Name of the model module a graph node came from."""
    stack = node.meta.get("nn_module_stack")
    return list(stack.values())[-1][0].removeprefix("model.") if stack else ""


def in_blocks(name, blocks):
    """Whether a module is one of `blocks` or inside one."""
    return any(name == b or name.startswith(b + ".") for b in blocks)


def _is_sigmoid(node):
    return isinstance(node, torch.fx.Node) and node.target == torch.ops.aten.sigmoid.default


def _is_observed(node):
    ann = node.meta.get("quantization_annotation")
    return ann is not None and ann.output_qspec is not None


class YoloQuantizer(PT2EQuantizer):
    """
    litert-torch's quantizer, plus SiLU's mul and residual adds (which it misses on torch 2.14), and YOLOv9's avg_pool2d and
    SiLU-after-add and YOLOv9 / YOLO11 chunk and split (which it doesn't annotate to TFLite's int8 spec), minus `float_blocks`.
    """

    def __init__(self, config, float_blocks=()):
        super().__init__()
        self.set_global(config)
        self.float_blocks = tuple(float_blocks)

    def transform_for_annotation(self, model):
        """Drop YOLOv9's `x + 0` adds, which litert would turn into int64 tensors."""
        for n in list(model.graph.nodes):
            if n.target == torch.ops.aten.add.Tensor and not isinstance(n.args[1], torch.fx.Node) and n.args[1] == 0:
                n.replace_all_uses_with(n.args[0])
                model.graph.erase_node(n)
        model.recompile()
        device = next(model.parameters()).device
        return super().transform_for_annotation(model).to(device)  # litert makes its scalar constants on the CPU

    def annotate(self, model):
        model = super().annotate(model)
        act = self.global_config.output_activation
        todo = [n for n in model.graph.nodes if n.op == "call_function" and "quantization_annotation" not in n.meta]
        for n in model.graph.nodes:
            if in_blocks(module_name(n), self.float_blocks):
                n.meta.pop("quantization_annotation", None)
        todo = [n for n in todo if not in_blocks(module_name(n), self.float_blocks)]
        for n in todo:  # chunk / split (YOLO11's C3k2, YOLOv9's ELAN): the halves keep their input's scale, as TFLite's SLICE
            # does; otherwise the converter drops their requantization but keeps the consumers' int32 biases for it
            if n.target in (torch.ops.aten.chunk.default, torch.ops.aten.split_with_sizes.default, torch.ops.aten.split.Tensor):
                x = n.args[0]
                inputs = {x: SharedQuantizationSpec(x) if _is_observed(x) else act}
                n.meta["quantization_annotation"] = QuantizationAnnotation(input_qspec_map=inputs, _annotated=True)
                for item in n.users:
                    item.meta["quantization_annotation"] = QuantizationAnnotation(
                        output_qspec=SharedQuantizationSpec((x, n)), _annotated=True
                    )
        for n in todo:  # residual adds; an input from a float block gets its own observer
            if n.target == torch.ops.aten.add.Tensor and all(isinstance(a, torch.fx.Node) for a in n.args[:2]):
                inputs = {a: act for a in n.args[:2] if not _is_observed(a)}
                n.meta["quantization_annotation"] = QuantizationAnnotation(input_qspec_map=inputs, output_qspec=act, _annotated=True)
        for n in todo:  # SiLU after an add (YOLOv9's RepConvN): litert gives sigmoid TFLite's fixed LOGISTIC scale only if its
            # input was annotated before it, and it misses the add, so do it here
            if _is_sigmoid(n) and _is_observed(n.args[0]):
                fixed = pt2e_quantizer_utils.get_fixed_qparams_qspec(self.global_config)
                n.meta["quantization_annotation"] = QuantizationAnnotation(output_qspec=fixed, _annotated=True)
        for n in todo:  # SiLU's mul: only its output needs a spec
            if n.target == torch.ops.aten.mul.Tensor:
                sig, x = (n.args[1], n.args[0]) if _is_sigmoid(n.args[1]) else n.args[:2]
                if _is_sigmoid(sig) and sig.args[0] is x and "quantization_annotation" in sig.meta:
                    n.meta["quantization_annotation"] = QuantizationAnnotation(output_qspec=act, _annotated=True)
        for n in todo:  # avg_pool2d (YOLOv9's ADown): TFLite's int8 AVERAGE_POOL_2D needs its input's scale on its output
            if n.target == torch.ops.aten.avg_pool2d.default:
                x = n.args[0]
                inputs = {x: SharedQuantizationSpec(x) if _is_observed(x) else act}
                output = SharedQuantizationSpec((x, n))
                n.meta["quantization_annotation"] = QuantizationAnnotation(input_qspec_map=inputs, output_qspec=output, _annotated=True)
        return model


def conv_blocks(model):
    """Mixed-precision candidates: the names of all YOLOv5 Conv blocks (Detect's output convs aren't one)."""
    return [name for name, m in model.named_modules() if type(m).__name__ == "Conv"]


def precision_switches(converted, float_blocks):
    """Count the edges between float blocks and int8 ops."""
    switches = 0
    for n in converted.graph.nodes:
        if in_blocks(module_name(n), float_blocks):
            switches += sum("dequantize" in str(a.target) for a in n.all_input_nodes)
            switches += sum("quantize" in str(u.target) and "dequantize" not in str(u.target) for u in n.users)
    return switches


# ---------------------------------------------------------------- PTQ, QAT, TFLite


@torch.no_grad()
def ptq(model, calib_images, per_channel=True, calib="minmax", float_blocks=(), graph=None):
    """
    Static INT8 PTQ: export, prepare, calibrate, convert.
    :param calib_images: (1, 3, H, W) tensors in [0, 1]
    :param graph: an exported RawModel to reuse (copied, not changed)
    :return: (QuantDetector, converted graph)
    """
    graph = copy.deepcopy(graph) if graph is not None else export(RawModel(model), calib_images[0], int(model.stride.max())).module()
    prepared = prepare_pt2e(graph, YoloQuantizer(quantization_config(per_channel, calib), float_blocks))
    for x in calib_images:
        prepared(x)
    converted = convert_pt2e(prepared, fold_quantize=False)
    return QuantDetector(converted, detect_meta(model)), converted


def quant_scan(model, calib_images, eval_fn, per_channel=True, calib="minmax", blocks=None):
    """
    Per-block sensitivity: quantize everything except one Conv block and measure mAP.
    :return: rows (block, mAP with it in float, base_mAP of the all-INT8 model)
    """
    graph = export(RawModel(model), calib_images[0], int(model.stride.max())).module()
    base, rows = eval_fn(ptq(model, calib_images, per_channel, calib, graph=graph)[0]), []
    print(f"quant scan: all INT8 mAP {base:.4f}")
    for block in blocks or conv_blocks(model):
        mAP = eval_fn(ptq(model, calib_images, per_channel, calib, [block], graph)[0])
        rows.append({"block": block, "mAP": mAP, "base_mAP": base})
        free_graphs()
        print(f"quant scan: {block} mAP {rows[-1]['mAP']:.4f}")
    return rows


def free_graphs():
    """Clear torch.export and PT2E caches that keep every past graph alive (a scan would run out of GPU memory)."""
    proxy_tensor._FAKE_TENSOR_ID_TO_PROXY_MAP_FOR_EXPORT.clear()
    ao_fx_utils.assert_and_get_unique_device.cache_clear()
    torchao.utils._assert_and_get_unique_device.cache_clear()
    gc.collect()


def prepare_qat(model, example, per_channel=True, float_blocks=()):
    """Export with training-mode BN and prepare for QAT. :return: prepared graph, in train mode"""
    raw = RawModel(model, train=True)
    with torch.no_grad():  # γ = 0 gives NaN in the simulated BN folding
        for bn in raw.modules():
            if isinstance(bn, nn.BatchNorm2d):
                bn.weight[bn.weight == 0] = 1e-6
    graph = export(raw, example, int(model.stride.max())).module()
    prepared = prepare_qat_pt2e(graph, YoloQuantizer(quantization_config(per_channel, qat=True), float_blocks))
    allow_exported_model_train_eval(prepared)  # ModelEMA calls .eval()
    move_exported_model_to_train(prepared)
    with torch.no_grad():  # give per-channel observers their real shapes
        prepared(example)
    return prepared


def freeze_bn_stats(prepared):
    """Stop updating BN statistics in a QAT graph."""
    for n in prepared.graph.nodes:
        if "batch_norm" in str(n.target) and len(n.args) > 5:
            n.args = (*n.args[:5], False, *n.args[6:])  # the `training` argument
    prepared.recompile()


def freeze_observers(prepared):
    prepared.apply(disable_observer)


def convert_qat(prepared, model):
    """:return: (QuantDetector, converted graph)"""
    move_exported_model_to_eval(prepared)
    converted = convert_pt2e(prepared, fold_quantize=False)
    return QuantDetector(converted, detect_meta(model)), converted


def to_tflite(converted, example, per_channel, path):
    """Convert a quantized graph to .tflite, at the input shape of `example`."""
    import litert_torch
    from litert_torch.quantize.quant_config import QuantConfig

    quantizer = YoloQuantizer(quantization_config(per_channel))
    litert_torch.convert(converted, (example,), quant_config=QuantConfig(pt2e_quantizer=quantizer)).export(str(path))
    return path
