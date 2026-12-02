"""Efficiency metrics for running on a phone: size, compute, latency, exported models, on-device measurements.

Per model:
    params_M, GFLOPs           at the model's input size (FLOPs = 2 x MACs, the convention of the MD table)
    pt_MB                      checkpoint size (fp16 weights)
    torch_cpu_ms               PyTorch, batch 1, CPU threads = --threads (proxy for a phone CPU)
    torch_gpu_ms               PyTorch fp16 on the Colab GPU, batch 1
    litert_*_MB, litert_*_cpu_ms   exported LiteRT (.tflite) file sizes (what ships in the Android app) and their
                               latency with the XNNPACK CPU delegate, --threads threads, batch 1, for FP32,
                               dynamic INT8 (w8a32) and full INT8

On-device numbers (Pixel 6: latency per delegate, peak memory, power and energy per image) come from
tools/pixel6_benchmark.sh; parse_pixel_logs() reads its output folder.

    python -m mdkd.benchmark --models redwood sorrel runs/E_fi_ld/weights/best.pt --threads 4
"""

from __future__ import annotations

import argparse
import copy
import re
import time
from pathlib import Path

from .common import MD_MODELS


def md_name(model: str) -> str | None:
    """MegaDetector model name of a name/path (redwood, larch, ...) or None for any other checkpoint."""
    stem = Path(model).stem if Path(model).suffix else model
    name = stem.split("-")[-1].lower()
    return name if name in MD_MODELS else None


def load_net(model: str, device="cpu"):
    """(torch module in eval mode, native input size) for an MD name/path or an ultralytics checkpoint."""
    from .teachers import load_md

    name = md_name(model)
    if name:
        return load_md(model, device=device).model, MD_MODELS[name][1]
    from ultralytics.nn.tasks import load_checkpoint

    net, ckpt = load_checkpoint(model, device=device, fuse=True)
    imgsz = (ckpt.get("train_args") or {}).get("imgsz", 640)
    return net.float().eval(), imgsz if isinstance(imgsz, int) else max(imgsz)


def gflops(net, imgsz: int) -> float:
    import torch

    try:
        import thop
    except ImportError:
        return float("nan")
    p = next(net.parameters())
    x = torch.zeros(1, 3, imgsz, imgsz, device=p.device, dtype=p.dtype)
    macs, _ = thop.profile(copy.deepcopy(net), inputs=(x,), verbose=False)
    return 2 * macs / 1e9


def latency_torch(net, imgsz: int, device="cpu", threads: int = 4, n: int = 30, warmup: int = 5,
                  half: bool = False) -> float:
    """Median latency (ms) of one forward pass at batch 1 (model only, no pre/post-processing)."""
    import torch

    old = torch.get_num_threads()
    if device == "cpu":
        torch.set_num_threads(threads)
    net = copy.deepcopy(net).to(device)
    if half:
        net.half()
    x = torch.rand(1, 3, imgsz, imgsz, device=device, dtype=torch.float16 if half else torch.float32)
    times = []
    for i in range(warmup + n):
        if device != "cpu":
            torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            net(x)
        if device != "cpu":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t) * 1000)
    torch.set_num_threads(old)
    return float(sorted(times)[len(times) // 2])


# On-device variants. Ultralytics >= 8.4.83 exports TFLite files through Google LiteRT (format="litert"), which
# offers FP32, dynamic INT8 (int8 weights, fp32 activations, no calibration) and full INT8 (calibrated); no FP16.
LITERT_VARIANTS = {"litert_fp32": None, "litert_w8a32": "w8a32", "litert_int8": 8}


def export_litert(weights: str, imgsz: int = 640, quantize=None, data: str | None = None) -> Path:
    """Export a student to a LiteRT .tflite file. quantize: None (FP32), 'w8a32' (dynamic INT8) or 8 (full INT8,
    calibrated on the val images of `data`). Returns the .tflite path.

    Note: full INT8 export drops the end-to-end (NMS-free) branch of YOLO26 models, which then use NMS.
    """
    from ultralytics import YOLO

    kw = {"quantize": quantize} if quantize is not None else {}
    if quantize in (8, "w8a16"):
        kw["data"] = data
    return Path(YOLO(weights).export(format="litert", imgsz=imgsz, **kw))


def latency_tflite(path: str | Path, threads: int = 4, n: int = 50, warmup: int = 5) -> float:
    """Median TFLite latency (ms) with the default XNNPACK CPU delegate, batch 1, random input."""
    import numpy as np

    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter
    it = Interpreter(model_path=str(path), num_threads=threads)
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    if np.issubdtype(inp["dtype"], np.integer):
        x = np.random.randint(0, 255, size=inp["shape"]).astype(inp["dtype"])
    else:
        x = np.random.rand(*inp["shape"]).astype(inp["dtype"])
    times = []
    for i in range(warmup + n):
        it.set_tensor(inp["index"], x)
        t = time.perf_counter()
        it.invoke()
        if i >= warmup:
            times.append((time.perf_counter() - t) * 1000)
    return float(sorted(times)[len(times) // 2])


def profile(model: str, threads: int = 4, gpu: bool = True, imgsz: int | None = None) -> dict:
    """Size, compute and PyTorch latency of one model."""
    import torch

    net, native = load_net(model, "cpu")
    sz = imgsz or native
    row = {"imgsz": sz, "params_M": round(sum(p.numel() for p in net.parameters()) / 1e6, 2),
           "GFLOPs": round(gflops(net, sz), 1), "torch_cpu_ms": round(latency_torch(net, sz, "cpu", threads), 1)}
    if Path(model).suffix == ".pt" and Path(model).exists():
        row["pt_MB"] = round(Path(model).stat().st_size / 2**20, 1)
    if gpu and torch.cuda.is_available():
        row["torch_gpu_ms"] = round(latency_torch(net, sz, "cuda", half=True), 2)
    return row


_PATTERNS = {
    "avg_ms": (r"Inference \(avg\):\s*([\d.e+]+)", 1e-3),  # benchmark_model prints microseconds
    "init_ms": (r"Init:\s*([\d.e+]+)", 1e-3),
    "peak_mem_MB": (r"Peak memory footprint \(MB\):.*?overall=([\d.]+)", 1.0),
}


def parse_benchmark_log(text: str) -> dict:
    """Parse the output of TFLite's benchmark_model (avg latency, init time, peak memory)."""
    out = {}
    for key, (pat, scale) in _PATTERNS.items():
        m = re.findall(pat, text)
        if m:
            out[key] = float(m[-1]) * scale
    return out


def parse_pixel_logs(folder: str | Path):
    """Read tools/pixel6_benchmark.sh output: <model>__<delegate>.log (+ .power.csv) -> DataFrame.

    Power: mean of current_now x voltage_now while the benchmark runs, minus the idle baseline (idle.power.csv).
    Energy per image (mJ) = active power (W) x latency (ms).
    """
    import pandas as pd

    folder = Path(folder)

    def watts(csv: Path) -> float:
        if not csv.exists():
            return float("nan")
        df = pd.read_csv(csv, names=["t", "uA", "uV"])
        return float((df["uA"].abs() * df["uV"]).mean() * 1e-12)

    idle = watts(folder / "idle.power.csv")
    rows = []
    for log in sorted(folder.glob("*__*.log")):
        model, delegate = log.stem.split("__", 1)
        r = {"model": model, "delegate": delegate, **parse_benchmark_log(log.read_text(errors="ignore"))}
        p = watts(log.with_suffix(".power.csv"))
        r["power_W"] = p - idle if p == p and idle == idle else float("nan")
        if "avg_ms" in r:
            r["fps"] = 1000.0 / r["avg_ms"]
            r["energy_mJ_per_img"] = r["power_W"] * r["avg_ms"]
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--export", default=None, help="checkpoint to export to LiteRT (.tflite)")
    ap.add_argument("--quantize", default=None, help="none (FP32), w8a32 (dynamic INT8) or 8 (full INT8)")
    ap.add_argument("--data", default=None, help="dataset yaml for int8 calibration")
    ap.add_argument("--pixel-logs", default=None, help="folder written by tools/pixel6_benchmark.sh")
    a = ap.parse_args()
    import pandas as pd

    if a.models:
        print(pd.DataFrame([{"model": m, **profile(m, a.threads)} for m in a.models]).to_string(index=False))
    if a.export:
        q = None if a.quantize in (None, "none") else (8 if a.quantize == "8" else a.quantize)
        p = export_litert(a.export, quantize=q, data=a.data)
        print(p, f"{latency_tflite(p, a.threads):.1f} ms")
    if a.pixel_logs:
        print(parse_pixel_logs(a.pixel_logs).to_string(index=False))


if __name__ == "__main__":
    main()
