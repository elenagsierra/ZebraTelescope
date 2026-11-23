"""Export the final compressed models to .tflite at a fixed 16:9 input, and check that each file will run on the Pixel 6.

Each architecture gets <arch>_fp32.tflite (also run in FP16 on the phone) and <arch>_int8.tflite in models/, each with a
<name>.json: input shape, output shapes, decoding constants, MACs, a host-CPU estimate of decode + NMS time, and the
deploy-check results.

With --distilled, the architectures are the teammate's 16 distilled students instead (emd_distillation/, copied into
<pq>/models/distilled/ by import_distilled.py), written to models_distilled/.

From src/device_benchmark:
    python export.py --list                                # the 19 architectures
    python export.py --only spruce_640,redwood_640_p80     # export and check
    python export.py --check models/spruce_640_int8.tflite  # check an existing file
    python export.py --distilled --only yolo26n__sup_640   # a distilled student
"""

import argparse
import contextlib
import copy
import json
import math
import sys
from collections import Counter, namedtuple
from pathlib import Path
from unittest import mock

import numpy as np
import torch

PQ = Path(__file__).resolve().parents[1] / "pruning_quantization"
sys.path.insert(0, str(PQ))  # reuse the pruning/quantization modules

import checkpoints
import cost
import dataset
import evaluate
import quantize

FRAME = (1080, 1920)  # DWARF 3 wide-angle video (H, W)
PTQ = {"per_channel": True, "calib": "p99.99", "n_calib": 128}  # e6_ptq_<name>'s settings (the best E4a setup)
N_CHECK = 2  # calibration images for the numeric check against PyTorch
FP32_TOL = 1e-3  # max |tflite − torch|, relative to max |torch|
INT8_MEAN_STEPS = 4.0  # max mean |tflite − fake-quant| in output quantization steps; single values can differ by tens of
# steps, since TFLite's requantization rounding differs by a step and coarse scales before sigmoid amplify it layer by layer
# (spruce: 1.8 steps on average, with mAP within 0.002 of fake-quant); a wrong scale or layout gives far more
FLATBUFFER_LIMIT = 2**31  # bytes
GPU_OK = "looks compatible with GPU delegate"
POSTPROCESS_CONF = evaluate.PR_CONF  # detection threshold for the decode + NMS timing (NMS cost depends on the boxes kept)
POSTPROCESS_RUNS = 20
# INT8 files whose Edge TPU graph is split (split_for_tpu, at these fractions of the conv MACs): as one partition they miss the
# driver's 60 s compile deadline. redwood_1280_p40's compile time grows much faster than its partitions: its stem and 192x336
# stage together miss the deadline, but compile in ~2 s each once cut apart (all five parts compile in 13 s; tested on the phone)
TPU_SPLIT = {"redwood_1280": (1 / 2,), "redwood_1280_p40": (0.07, 0.15, 1 / 3, 2 / 3)}

Arch = namedtuple("Arch", "name img fp32 int8")  # fp32: an MDv1000 name or a .pt; int8: a QAT .pt2 or "ptq"
# the teammate's distilled students (emd_distillation/): 4 ultralytics students × 4 distillation techniques, trained at 640
DISTILLED = tuple(f"{s}__{t}" for s in ("yolo11s", "yolov5s", "yolo26s", "yolo26n") for t in ("sup", "fi", "ld", "fi_ld"))


def architectures():
    """The 19 final architectures; files are relative to pruning_quantization/models/."""
    archs = []
    for img in (1280, 960, 640):
        archs.append(Arch(f"redwood_{img}", img, "redwood", f"e4c_qat_{img}.pt2"))  # 3-epoch QAT
        for pct in (20, 40, 60, 80):
            archs.append(Arch(f"redwood_{img}_p{pct}", img, f"e3e_{img}_p{pct}.pt", f"e5_qat_{img}_p{pct}.pt2"))  # 15-epoch fine-tune / QAT
    archs.append(Arch("spruce_640", 640, "spruce", "e6_qat_spruce.pt2"))  # 15-epoch QAT
    for name in checkpoints.MD_ONLY:  # cedar, larch, sorrel: PTQ is their final step (no QAT for YOLOv9 / YOLO11)
        archs.append(Arch(f"{name}_{checkpoints.NATIVE_SIZE[name]}", checkpoints.NATIVE_SIZE[name], name, "ptq"))
    return archs


def distilled_architectures():
    """
    The 16 distilled students; files are relative to pruning_quantization/models/. Like cedar, larch, and sorrel, they end at
    PTQ with the same settings (their distillation losses would be needed for QAT).
    """
    return [Arch(f"{run}_640", 640, f"distilled/{run}.pt", "ptq") for run in DISTILLED]


def deploy_shape(img, stride, frame=FRAME):
    """
    MegaDetector's default letterbox shape for a frame: resized so the long side is img, then each side padded to
    ⌈side / stride + 0.5⌉ × stride.
    :return: (H, W)
    """
    scale = img / max(frame)
    return tuple(math.ceil(side * scale / stride + 0.5) * stride for side in frame)


# ---------------------------------------------------------------- loading and preprocessing


def load_float(arch, models_dir, device="cpu"):
    """:return: (float model in eval mode with grouped convs made dense, MegaDetector's detector of it)"""
    if arch.fp32 in checkpoints.MD_ONLY or arch.fp32.startswith("distilled/"):  # not YOLOv5: loaded by MegaDetector
        path = checkpoints.mdv1000_path(arch.fp32) if arch.fp32 in checkpoints.MD_ONLY else models_dir / arch.fp32
        detector = evaluate.load_md_detector(path, device)
        ungroup_convs(detector.model)
        return detector.model, detector
    model = checkpoints.load_model(arch.fp32 if arch.fp32 in checkpoints.NATIVE_SIZE else str(models_dir / arch.fp32))[0]
    model = model.requires_grad_(False).to(device)
    ungroup_convs(model)
    return model, evaluate.md_detector(model, arch.img, device)


def ungroup_convs(model):
    """
    Replace grouped convs (1 < groups < in_channels; YOLOv9's detection head has them) with the same conv at groups=1 and
    block-diagonal weights: the same function, with the extra weights exact zeros (in int8 too, so per-channel scales don't
    change). One grouped conv makes the converter mark every CONV_2D as version 6, which the phone's NNAPI delegate rejects,
    so cedar ran all its convs on the CPU. :return: the number replaced
    """
    count = 0
    for module in list(model.modules()):
        for name, conv in list(module.named_children()):
            if isinstance(conv, torch.nn.Conv2d) and 1 < conv.groups < conv.in_channels:
                dense = torch.nn.Conv2d(
                    conv.in_channels,
                    conv.out_channels,
                    conv.kernel_size,
                    conv.stride,
                    conv.padding,
                    conv.dilation,
                    bias=conv.bias is not None,
                ).to(conv.weight)
                group_in, group_out = conv.in_channels // conv.groups, conv.out_channels // conv.groups
                with torch.no_grad():
                    dense.weight.zero_()
                    for g in range(conv.groups):
                        out, inp = slice(g * group_out, (g + 1) * group_out), slice(g * group_in, (g + 1) * group_in)
                        dense.weight[out, inp] = conv.weight[out]
                    if conv.bias is not None:
                        dense.bias.copy_(conv.bias)
                setattr(module, name, dense.requires_grad_(False))
                count += 1
    return count


def load_qat(path, device="cpu"):
    """
    checkpoints.load_exported, on `device`. The .pt2 files were saved on a GPU and torch.export.load has no map_location, so
    without CUDA its two device lookups are pointed at the CPU while loading.
    :return: (GraphModule, metadata)
    """
    from torch.export import passes
    from torch.export.pt2_archive import _package

    extra = {"metadata.json": ""}
    with contextlib.ExitStack() as stack:
        if not torch.cuda.is_available():
            real_load = torch.load
            stack.enter_context(mock.patch.object(_package, "deserialize_device", lambda device: torch.device("cpu")))
            stack.enter_context(
                mock.patch.object(torch, "load", lambda *args, **kwargs: real_load(*args, **kwargs | {"map_location": "cpu"}))
            )
        program = torch.export.load(str(path), extra_files=extra)
    return passes.move_to_device_pass(program, str(device)).module(), json.loads(extra["metadata.json"])


def preprocess_fixed(detector, image_path, img, shape):
    """
    MegaDetector's preprocessing at a fixed input shape. The image is resized (by MegaDetector) to fit inside the frame's
    resized area (e.g. 1280×720 for img 1280), then padded to `shape` (YOLOv5's letterbox, gray, centered), so a DWARF 3
    frame gets exactly MegaDetector's default letterbox.
    :return: MegaDetector's preprocessing dict, for generate_detections_one_batch
    """
    from megadetector.detection import pytorch_detector
    from megadetector.visualization.visualization_utils import load_image

    image = load_image(image_path)
    frame_h, frame_w = (round(side * img / max(FRAME)) for side in FRAME)
    w, h = image.size
    long_side = round(max(w, h) * min(frame_w / w, frame_h / h))
    out = detector.preprocess_image(image, image_id=image_path, image_size=long_side) | {"img_original_pil": None}
    letterbox = pytorch_detector.letterbox  # YOLOv5's, as imported by MegaDetector
    padded, ratio, pad = letterbox(out["img_original"], new_shape=shape, auto=False, scaleFill=False, scaleup=False)
    return out | {"img_processed": padded, "target_shape": np.array(shape), "letterbox_ratio": ratio, "letterbox_pad": pad}


def calibration_paths(data):
    """The calibration list, re-rooted on `data` (the list holds absolute paths from the machine that wrote it)."""
    return [str(Path(data, *Path(p).parts[-3:])) for p in dataset.image_list(data, "calib")]


def to_tensor(preprocessed):
    """A preprocess_fixed dict as a (1, 3, H, W) tensor in [0, 1], as MegaDetector feeds the model."""
    return torch.from_numpy(np.ascontiguousarray(preprocessed["img_processed"].transpose(2, 0, 1)))[None].float().div(255)


# ---------------------------------------------------------------- running a .tflite


def interpreter(path, num_threads=8, delegates=False):
    """
    LiteRT interpreter, the host build of the phone's runtime.
    :param delegates: apply the default XNNPACK delegate (faster), or list the model's own ops (for checks)
    """
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    resolver = OpResolverType.AUTO if delegates else OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    interp = Interpreter(model_path=str(path), num_threads=num_threads, experimental_op_resolver_type=resolver)
    interp.allocate_tensors()
    return interp


def restore(y, out_layout):
    """A .tflite output back in the PyTorch model's layout (what quantize.decode expects), undoing deploy_module's changes."""
    if out_layout["nhwc"]:
        y = y.transpose(0, 3, 1, 2)
    if out_layout["anchors"]:  # YOLOv5: (bs, anchors · (5 + classes), ny, nx) → (bs, anchors, ny, nx, 5 + classes)
        bs, channels, ny, nx = y.shape
        y = y.reshape(bs, out_layout["anchors"], channels // out_layout["anchors"], ny, nx).transpose(0, 1, 3, 4, 2)
    return np.ascontiguousarray(y)


def run_tflite(interp, x, output_shapes, layout=None):
    """
    Run a .tflite on one input (int8 input quantized, int8 outputs dequantized), as tests/test_methods.py::run_tflite does.
    :param x: (1, 3, H, W) array
    :param output_shapes: the .tflite's output shapes, to return outputs in the model's order (.tflite order can differ)
    :param layout: deploy_module's layout, to feed an NHWC input and restore the outputs to the PyTorch model's layout
    :return: list of float arrays
    """
    inp = interp.get_input_details()[0]
    x = np.asarray(x, np.float32)
    if layout and layout["input_nhwc"]:
        x = x.transpose(0, 2, 3, 1)
    if inp["dtype"] == np.int8:
        scale, zero_point = inp["quantization"]
        x = np.clip(np.round(x / scale) + zero_point, -128, 127)
    interp.set_tensor(inp["index"], x.astype(inp["dtype"]))
    interp.invoke()
    outs = {}
    for o in interp.get_output_details():
        y = interp.get_tensor(o["index"]).astype(np.float32)
        if o["dtype"] == np.int8:
            scale, zero_point = o["quantization"]
            y = (y - zero_point) * scale
        outs[tuple(o["shape"])] = y
    ys = [outs[tuple(s)] for s in output_shapes]
    return [restore(y, out_layout) for y, out_layout in zip(ys, layout["outputs"])] if layout else ys


class Replay(torch.nn.Module):
    """Stands in for the model: returns fixed raw outputs, decoded in float, so only post-processing is timed."""

    def __init__(self, raw, meta, stride):
        super().__init__()
        self.raw, self.meta, self.stride = [torch.from_numpy(y) for y in raw], meta, stride

    def forward(self, x, augment=False):
        return quantize.decode(self.raw, self.meta, x.shape), None


def postprocess_ms(detector, preprocessed, raw, meta, img):
    """
    Host-CPU estimate of the phone's per-frame post-processing: box decoding (quantize.decode), NMS, and box rescaling, through
    MegaDetector's own generate_detections_one_batch, on one image's raw outputs. Not timed on the phone (benchmark_model runs
    only the .tflite). :return: median ms over POSTPROCESS_RUNS
    """
    import time

    det = copy.copy(detector)
    det.model, det.device = Replay(raw, meta, detector.model.stride), "cpu"
    times = []
    for _ in range(POSTPROCESS_RUNS + 2):  # 2 warm-up runs
        t0 = time.perf_counter()
        det.generate_detections_one_batch([preprocessed], detection_threshold=POSTPROCESS_CONF, image_size=img)
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times[2:]))


# ---------------------------------------------------------------- deploy checks


def conv_bias_mismatches(ops, tensors):
    """
    INT8 convs whose int32 bias scale isn't input scale × weight scale (TFLite int8 spec), i.e. the bias was quantized for an
    input the converter didn't wire to the conv. :return: op indices
    """
    bad = []
    for op in ops:
        if op["op_name"] in ("CONV_2D", "DEPTHWISE_CONV_2D") and len(op["inputs"]) > 2 and op["inputs"][2] >= 0:
            x, w, b = (tensors[i]["quantization_parameters"]["scales"] for i in op["inputs"][:3])
            if len(x) and len(w) and len(b) and not np.allclose(b, x[0] * w, rtol=1e-3):
                bad.append(op["index"])
    return bad


def op_versions(path):
    """:return: {op name: highest version} from a .tflite's operator codes"""
    from ai_edge_litert import schema_py_generated as schema

    names = {v: k for k, v in vars(schema.BuiltinOperator).items() if not k.startswith("_")}
    model = schema.Model.GetRootAs(Path(path).read_bytes())
    out = {}
    for i in range(model.OperatorCodesLength()):
        code = model.OperatorCodes(i)
        name = names[max(code.BuiltinCode(), code.DeprecatedBuiltinCode())]
        out[name] = max(out.get(name, 0), code.Version())
    return out


def stored_shapes(path):
    """:return: each tensor's shape as stored in the .tflite (which NNAPI compiles), by tensor index"""
    from ai_edge_litert import schema_py_generated as schema

    sub = schema.Model.GetRootAs(Path(path).read_bytes()).Subgraphs(0)
    return [sub.Tensors(i).ShapeAsNumpy().tolist() if sub.Tensors(i).ShapeLength() else [] for i in range(sub.TensorsLength())]


def deploy_checks(path, output_shapes, inputs=(), references=(), layout=None):
    """
    Check that a .tflite will run on the Pixel 6 as planned, with the host build of the phone's LiteRT runtime:
        - it loads (LiteRT checks op constraints such as int8 LOGISTIC's fixed 1/256 output scale)
        - builtin ops only (benchmark_model has no Flex or custom ops), static batch-1 shapes, no 64-bit tensors
        - CONV_2D below version 6 (grouped convs raise it, and the phone's NNAPI delegate then rejects every conv)
        - LiteRT's analyzer finds it GPU-delegate compatible; under the 2 GB flatbuffer limit
        - outputs have the shapes box decoding expects
        - INT8: int8 from input to outputs with no DEQUANTIZE, no saturated int32 bias, equal concat scales, and each conv's
          bias scale = input scale × weight scale (TFLite int8 spec)
        - outputs on `inputs` match `references` (the PyTorch model): FP32 within FP32_TOL; INT8 within INT8_MEAN_STEPS output
          steps on average (mAP on real images, in eval_tflite.py, is the accuracy test)
    :param output_shapes: the .tflite's output shapes
    :param inputs: (1, 3, H, W) arrays; :param references: the PyTorch outputs for each input, in output_shapes order
    :param layout: deploy_module's layout, to compare outputs in the PyTorch model's layout
    :return: {check: value}, with 'problems' listing what failed
    """
    from ai_edge_litert import _pywrap_analyzer_wrapper

    try:
        interp, problems = interpreter(path), []
    except (RuntimeError, ValueError) as e:  # e.g. an op's quantization breaks the TFLite int8 spec
        return {"bytes": Path(path).stat().st_size, "problems": [f"LiteRT can't load it: {str(e)[:300]}"]}
    tensors = {t["index"]: t for t in interp.get_tensor_details()}
    ops = interp._get_ops_details()
    inp, outs = interp.get_input_details()[0], interp.get_output_details()
    int8 = inp["dtype"] == np.int8
    out = {"bytes": Path(path).stat().st_size, "ops": dict(Counter(op["op_name"] for op in ops)), "input_dtype": inp["dtype"].__name__}
    out["input_quantization"] = [float(q) for q in inp["quantization"]] if int8 else None

    if out["bytes"] >= FLATBUFFER_LIMIT:
        problems.append(f"{out['bytes'] / 1e9:.2f} GB is over the 2 GB flatbuffer limit")
    custom = sorted({name for name in out["ops"] if not name.isupper() or name.startswith("FLEX") or name in ("CUSTOM", "DELEGATE")})
    if custom:
        problems.append(f"non-builtin ops: {custom}")
    out["op_versions"] = op_versions(path)
    if out["op_versions"].get("CONV_2D", 0) >= 6:  # grouped convolution
        problems.append(
            f"CONV_2D version {out['op_versions']['CONV_2D']}: the phone's NNAPI delegate rejects every CONV_2D (Edge TPU unused)"
        )
    stored = stored_shapes(path)
    wrong = [t["name"] for i, t in tensors.items() if i < len(stored) and stored[i] != list(t["shape"])]  # later: LiteRT's scratch
    if wrong:  # LiteRT recomputes shapes at allocation; the NNAPI delegate passes the stored ones to the Edge TPU compiler
        problems.append(f"stored shapes differ from LiteRT's for {len(wrong)} tensors, e.g. {wrong[:3]}")
    for t in [inp, *outs]:
        if list(t["shape_signature"]) != list(t["shape"]) or t["shape"][0] != 1:
            problems.append(f"{t['name']}: shape {list(t['shape_signature'])} is not static batch 1")
    if sorted(tuple(o["shape"]) for o in outs) != sorted(tuple(s) for s in output_shapes):
        problems.append(f"output shapes {[list(o['shape']) for o in outs]} != expected {[list(s) for s in output_shapes]}")
    wide = sorted({t["dtype"].__name__ for t in tensors.values() if t["dtype"] in (np.int64, np.float64)})
    if wide:
        problems.append(f"64-bit tensors ({wide}): GPU and NNAPI don't support them")
    analysis = _pywrap_analyzer_wrapper.ModelAnalyzer(str(path), True, True)
    out["gpu_compatible"] = GPU_OK in analysis
    if not out["gpu_compatible"]:
        problems.append("GPU delegate incompatible: " + "; ".join(line.strip() for line in analysis.splitlines() if "GPU" in line)[:500])

    if int8:
        float_ops = sorted({op["op_name"] for op in ops for i in op["outputs"] if tensors[i]["dtype"] != np.int8})
        if float_ops:
            problems.append(f"INT8 graph has non-int8 outputs from {float_ops}")
        if any(o["dtype"] != np.int8 for o in outs):
            problems.append("INT8 outputs are not int8")
        for t in tensors.values():
            if t["dtype"] == np.int32 and len(t["shape"]) == 1:
                v = interp.get_tensor(t["index"])
                if np.any((v == -(2**31)) | (v == 2**31 - 1)):
                    problems.append(f"saturated int32 bias {t['name']}")
        for op in ops:
            if op["op_name"] == "CONCATENATION":
                scales = {round(float(tensors[i]["quantization"][0]), 8) for i in [*op["inputs"], *op["outputs"]] if i >= 0}
                if len(scales) != 1:
                    problems.append(f"concat with different scales {sorted(scales)}")
        mismatched = conv_bias_mismatches(ops, tensors)
        if mismatched:
            problems.append(f"{len(mismatched)} convs' int32 bias assumes a different input scale (e.g. op {mismatched[0]})")

    if inputs:
        steps = {tuple(o["shape"]): o["quantization"][0] for o in outs}
        errors = []
        for x, refs in zip(inputs, references):
            for shape, y, ref in zip(output_shapes, run_tflite(interp, x, output_shapes, layout), refs):
                if not np.all(np.isfinite(y)):
                    problems.append(f"non-finite outputs for shape {list(shape)}")
                errors.append(np.abs(y - ref).ravel() / (steps[tuple(shape)] if int8 else np.abs(ref).max()))
        errors = np.concatenate(errors)
        if int8:
            out["int8_mean_steps"], out["int8_max_steps"] = float(errors.mean()), float(errors.max())
            out["int8_frac_over_2_steps"] = float(np.mean(errors > 2.01))
            if out["int8_mean_steps"] > INT8_MEAN_STEPS:
                problems.append(f"INT8 outputs differ from fake-quant by {out['int8_mean_steps']:.2f} steps on average")
        else:
            out["fp32_max_rel_err"] = float(errors.max())
            if out["fp32_max_rel_err"] > FP32_TOL:
                problems.append(f"FP32 outputs differ from PyTorch by {out['fp32_max_rel_err']:.2e} (relative)")
    return out | {"problems": problems}


# ---------------------------------------------------------------- the graph as it goes to the phone

HEAD_RESHAPES = (  # the first three change the shape
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten._unsafe_view.default,
    torch.ops.aten.permute.default,
    torch.ops.aten.clone.default,
    torch.ops.aten.contiguous.default,
)


def deploy_module(module, example):
    """
    The model as it goes to the phone: an NHWC input, and each 4-D head output in NHWC with YOLOv5's (anchors, ny, nx,
    5 + classes) reshape left to the host (`restore` undoes it before decoding). This removes the TRANSPOSE / RESHAPE ops at
    the input and head, which the Edge TPU and GPU can't run.
    :param module: a RawModel, or an exported graph of one (PT2E-converted INT8 or a loaded .pt2); not changed
    :return: (module to convert, NHWC example, layout for run_tflite / restore)
    """
    import litert_torch
    from torch.fx.passes.shape_prop import ShapeProp

    if isinstance(module, torch.fx.GraphModule):
        graph = copy.deepcopy(module)
    else:
        graph = torch.export.export(module, (example,)).module()
    ShapeProp(graph).propagate(example)
    output = next(n for n in graph.graph.nodes if n.op == "output")
    outs, layout = list(output.args[0]), []
    for i, node in enumerate(outs):
        # walk back over the head's view / permute / contiguous (with the quantize / dequantize pairs around them in INT8
        # graphs) to YOLOv5's view(bs, anchors, 5 + classes, ny, nx); its input is the head conv's 4-D map
        base, anchors = node, None
        while isinstance(base, torch.fx.Node) and (base.target in HEAD_RESHAPES or "quantize_per_tensor" in str(base.target)):
            shape = base.meta["tensor_meta"].shape
            if base.target in HEAD_RESHAPES[:3] and len(shape) == 5:
                anchors, base = int(shape[1]), base.args[0]
                break
            base = base.args[0]
        if anchors is None:  # no YOLOv5 head reshape: keep the output as it is
            base = node
        if len(base.meta["tensor_meta"].shape) == 4:
            outs[i] = base
            layout.append({"nhwc": True, "anchors": anchors})
        else:  # e.g. YOLO11's outputs concatenated over scales: left as they are
            layout.append({"nhwc": False, "anchors": None})
    output.args = (tuple(outs),)
    graph.graph.eliminate_dead_code()
    graph.recompile()
    wrapped = litert_torch.to_channel_last_io(graph, args=[0], outputs=[i for i, out in enumerate(layout) if out["nhwc"]])
    return wrapped, example.permute(0, 2, 3, 1).contiguous(), {"input_nhwc": True, "outputs": layout}


def requantize_to_depthwise(path):
    """
    Replace each int8 → int8 QUANTIZE in a .tflite (requantizations, which the converter adds so concat inputs share a scale)
    with a 1×1 DEPTHWISE_CONV_2D of weight 1 (int8 127 at scale 1/127) and zero bias: the same requantization, but an op the
    Edge TPU runs, so its graph isn't split around each one (NNAPI has no int8 → int8 QUANTIZE). :return: the number replaced
    """
    from ai_edge_litert import schema_py_generated as schema
    from ai_edge_litert.tools import flatbuffer_utils

    model = flatbuffer_utils.read_model(str(path))
    sub = model.subgraphs[0]
    builtin = [max(c.builtinCode, c.deprecatedBuiltinCode) for c in model.operatorCodes]

    def tensor(shape, dtype, values, scale, name):
        buffer = schema.BufferT()
        buffer.data = np.frombuffer(values.tobytes(), np.uint8)
        model.buffers.append(buffer)
        t, q = schema.TensorT(), schema.QuantizationParametersT()
        q.scale, q.zeroPoint, q.quantizedDimension = np.array([scale], np.float32), np.array([0], np.int64), 0
        t.shape, t.type, t.buffer, t.name, t.quantization = np.array(shape, np.int32), dtype, len(model.buffers) - 1, name.encode(), q
        sub.tensors.append(t)
        return len(sub.tensors) - 1

    depthwise, count = None, 0
    for op in sub.operators:
        x, y = sub.tensors[op.inputs[0]], sub.tensors[op.outputs[0]]
        if builtin[op.opcodeIndex] != schema.BuiltinOperator.QUANTIZE or len(x.shape) != 4:
            continue
        if x.type != schema.TensorType.INT8 or y.type != schema.TensorType.INT8:
            continue
        if depthwise is None:
            code = schema.OperatorCodeT()
            code.builtinCode = code.deprecatedBuiltinCode = schema.BuiltinOperator.DEPTHWISE_CONV_2D
            code.version = 3
            model.operatorCodes.append(code)
            depthwise = len(model.operatorCodes) - 1
        channels, name = int(x.shape[3]), y.name.decode()
        weight = tensor([1, 1, 1, channels], schema.TensorType.INT8, np.full(channels, 127, np.int8), 1 / 127, f"{name}/requantize_weight")
        bias = tensor(
            [channels],
            schema.TensorType.INT32,
            np.zeros(channels, np.int32),
            float(x.quantization.scale[0]) / 127,
            f"{name}/requantize_bias",
        )
        options = schema.DepthwiseConv2DOptionsT()
        options.padding, options.strideW, options.strideH, options.depthMultiplier = schema.Padding.VALID, 1, 1, 1
        options.dilationWFactor, options.dilationHFactor = 1, 1
        options.fusedActivationFunction = schema.ActivationFunctionType.NONE
        op.opcodeIndex, op.inputs = depthwise, np.array([op.inputs[0], weight, bias], np.int32)
        op.builtinOptionsType, op.builtinOptions = schema.BuiltinOptions.DepthwiseConv2DOptions, options
        count += 1
    if count:
        flatbuffer_utils.write_model(model, str(path))
    return count


def split_for_tpu(path, fraction=0.5):
    """
    Insert an identity int8 → int8 QUANTIZE (same scale and zero point, so the outputs don't change) after the op where
    `fraction` of the conv MACs is done. NNAPI can't run it, so the Edge TPU graph is cut there into partitions compiled
    separately, each within the driver's 60 s compile deadline (which the largest redwoods miss as one partition). The cost is
    one CPU copy of that feature map per frame. :return: the split tensor's name
    """
    from ai_edge_litert import schema_py_generated as schema
    from ai_edge_litert.tools import flatbuffer_utils

    model = flatbuffer_utils.read_model(str(path))
    sub = model.subgraphs[0]
    ops = schema.BuiltinOperator
    builtin = [max(c.builtinCode, c.deprecatedBuiltinCode) for c in model.operatorCodes]
    macs = []
    for op in sub.operators:
        kind = builtin[op.opcodeIndex]
        if kind in (ops.CONV_2D, ops.DEPTHWISE_CONV_2D):
            out, w = sub.tensors[op.outputs[0]].shape, sub.tensors[op.inputs[1]].shape
            macs.append(int(np.prod(out[1:])) * int(w[1] * w[2]) * (int(w[3]) if kind == ops.CONV_2D else 1))
        else:
            macs.append(0)
    done = np.cumsum(macs) / sum(macs)
    k = next(i for i, op in enumerate(sub.operators) if done[i] >= fraction and builtin[op.opcodeIndex] == ops.MUL)  # a SiLU output
    source = op_out = sub.operators[k].outputs[0]
    src = sub.tensors[source]

    buffer = schema.BufferT()
    model.buffers.append(buffer)
    copy_t, q = schema.TensorT(), schema.QuantizationParametersT()
    # explicit dtypes: the flatbuffer writer packs numpy arrays' raw bytes, so an int64 shape is misread as int32
    q.scale, q.zeroPoint = np.array(src.quantization.scale, np.float32), np.array(src.quantization.zeroPoint, np.int64)
    q.quantizedDimension = 0
    copy_t.shape, copy_t.type, copy_t.buffer, copy_t.quantization = np.array(src.shape, np.int32), src.type, len(model.buffers) - 1, q
    copy_t.name = src.name + b"/tpu_split"
    sub.tensors.append(copy_t)
    split = len(sub.tensors) - 1
    for op in sub.operators[k + 1 :]:  # later ops read the copy
        op.inputs = np.array([split if i == op_out else i for i in op.inputs], np.int32)

    code = next((i for i, c in enumerate(builtin) if c == ops.QUANTIZE), None)
    if code is None:
        new_code = schema.OperatorCodeT()
        new_code.builtinCode = new_code.deprecatedBuiltinCode = ops.QUANTIZE
        new_code.version = 1
        model.operatorCodes.append(new_code)
        code = len(model.operatorCodes) - 1
    quantize = schema.OperatorT()
    quantize.opcodeIndex, quantize.inputs, quantize.outputs = code, np.array([source], np.int32), np.array([split], np.int32)
    sub.operators.insert(k + 1, quantize)
    flatbuffer_utils.write_model(model, str(path))
    return src.name.decode()


# ---------------------------------------------------------------- export


def export_architecture(arch, models_dir, data, out_dir):
    """Export one architecture's FP32 and INT8 .tflite, check both, and write their JSON. :return: {file name: problems}"""
    import litert_torch

    model, detector = load_float(arch, models_dir)
    stride = int(torch.as_tensor(model.stride).max())
    shape = deploy_shape(arch.img, stride)
    n = PTQ["n_calib"] if arch.int8 == "ptq" else N_CHECK
    preprocessed = [preprocess_fixed(detector, p, arch.img, shape) for p in calibration_paths(data)[:n]]
    calib = [to_tensor(d) for d in preprocessed]
    checks = calib[:N_CHECK]
    raw = quantize.RawModel(model)
    with torch.no_grad():
        refs_fp32 = [[y.numpy() for y in raw(x)] for x in checks]
    phone_fp32, x_nhwc, layout = deploy_module(raw, checks[0])
    with torch.no_grad():
        output_shapes = [list(y.shape) for y in phone_fp32(x_nhwc)]  # the .tflite's outputs
    info = {
        "arch": arch.name,
        "image_size": arch.img,
        "input_shape": [1, 3, *shape],  # the .tflite takes it as NHWC (layout.input_nhwc)
        "output_shapes": output_shapes,
        "raw_shapes": [list(y.shape) for y in refs_fp32[0]],  # after restore(), what quantize.decode expects
        "layout": layout,
        "stride": stride,
        "macs": cost.get_model_macs(model, checks[0]),
        "decode": quantize.detect_meta(model),
    }
    info["postprocess_ms_host"] = postprocess_ms(detector, preprocessed[0], refs_fp32[0], info["decode"], arch.img)
    out_dir.mkdir(parents=True, exist_ok=True)
    problems = {}

    fp32 = out_dir / f"{arch.name}_fp32.tflite"
    print(f"{fp32.name}: converting at {shape[1]}×{shape[0]}", flush=True)
    litert_torch.convert(phone_fp32, (x_nhwc,)).export(str(partial(fp32)))
    partial(fp32).replace(fp32)
    problems[fp32.name] = write_info(fp32, info | {"precision": "fp32", "source": arch.fp32}, output_shapes, checks, refs_fp32)

    int8 = out_dir / f"{arch.name}_int8.tflite"
    if arch.int8 == "ptq":
        print(f"{int8.name}: PTQ on {len(calib)} images", flush=True)
        _, graph = quantize.ptq(model, calib, PTQ["per_channel"], PTQ["calib"])
        metadata = {"image_size": arch.img, "base_model": arch.fp32, "settings": PTQ} | quantize.detect_meta(model)
        checkpoints.save_exported(quantize.export(graph, calib[0], stride), out_dir / f"{arch.name}_int8.pt2", metadata)
        per_channel, source = PTQ["per_channel"], f"ptq: {arch.name}_int8.pt2"
    else:
        graph, metadata = load_qat(models_dir / arch.int8)
        per_channel, source = metadata["settings"]["w_gran"] == "channel", arch.int8
    print(f"{int8.name}: converting", flush=True)
    with torch.no_grad():
        refs_int8 = [[y.numpy() for y in graph(x)] for x in checks]
    phone_int8, x_nhwc, _ = deploy_module(graph, checks[0])
    quantize.to_tflite(phone_int8, x_nhwc, per_channel, partial(int8))
    rewritten = requantize_to_depthwise(partial(int8))
    split = [split_for_tpu(partial(int8), f) for f in TPU_SPLIT[arch.name]] if arch.name in TPU_SPLIT else None
    partial(int8).replace(int8)
    info_int8 = info | {"precision": "int8", "source": source, "requantize_to_depthwise": rewritten, "tpu_split": split}
    problems[int8.name] = write_info(int8, info_int8, output_shapes, checks, refs_int8)
    return problems


def partial(path):
    """
    Where a .tflite is written before being renamed into place: a re-export then can't change a file that a running
    eval_tflite.py has memory-mapped (it keeps the old file).
    """
    return path.with_name(f"{path.stem}.partial.tflite")


def write_info(path, info, output_shapes, inputs, references):
    """Run the deploy checks and write <name>.json. :return: the problems found"""
    checks = deploy_checks(path, output_shapes, [x.numpy() for x in inputs], references, info["layout"])
    path.with_suffix(".json").write_text(json.dumps(info | {"checks": checks}, indent=1))
    print(f"{path.name}: {'OK' if not checks['problems'] else 'PROBLEMS: ' + '; '.join(checks['problems'])}", flush=True)
    return checks["problems"]


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="print the architecture names and exit")
    p.add_argument("--only", help="comma-separated architecture names (default: all)")
    p.add_argument("--check", nargs="+", metavar="TFLITE", help="check existing files (shapes from their .json) and exit")
    p.add_argument("--pq", default=str(PQ), help="pruning_quantization folder with the models/ and data/ to read")
    p.add_argument("--data", help="data folder (default: <pq>/data)")
    p.add_argument("--out", help="folder for .tflite, .json, and PTQ .pt2 (default: models/, or models_distilled/ with --distilled)")
    p.add_argument("--distilled", action="store_true", help="the distilled students instead of the compressed MDv1000 models")
    args = p.parse_args(argv)
    args.out = args.out or str(Path(__file__).resolve().parent / ("models_distilled" if args.distilled else "models"))
    return args


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    archs = {a.name: a for a in (distilled_architectures() if args.distilled else architectures())}
    if args.list:
        print("\n".join(archs))
        return 0
    if args.check:
        failed = 0
        for path in args.check:
            info = json.loads(Path(path).with_suffix(".json").read_text())
            checks = deploy_checks(path, info["output_shapes"])
            print(f"{Path(path).name}: {'OK' if not checks['problems'] else 'PROBLEMS: ' + '; '.join(checks['problems'])}")
            failed += bool(checks["problems"])
        return int(failed > 0)
    checkpoints.MODELS_DIR = Path(args.pq) / "models"  # MDv1000 weights are read from there
    names = args.only.split(",") if args.only else list(archs)
    problems = {}
    for name in names:
        problems |= export_architecture(archs[name], checkpoints.MODELS_DIR, args.data or Path(args.pq) / "data", Path(args.out))
    bad = {k: v for k, v in problems.items() if v}
    print(
        f"{len(problems) - len(bad)} of {len(problems)} files passed the deploy checks" + "".join(f"\n  {k}: {v}" for k, v in bad.items())
    )
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
