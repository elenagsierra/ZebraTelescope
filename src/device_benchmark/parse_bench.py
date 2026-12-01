"""Parse bench.sh's benchmark_model logs into results/pixel_latency.csv and results/pixel_sustained.csv.

From src/device_benchmark, after copying results/raw/ back from the laptop:
    python parse_bench.py
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
LOG_NAME = re.compile(r"(?P<file>.+)__(?P<path>cpu|gpu|tpu)_(?P<precision>fp32|fp16|int8)\.txt$")
NUMBER = r"(\d+(?:\.\d+)?(?:e[+-]?\d+)?)"  # slow runs print e.g. avg=7.6787e+06
TIMING = re.compile(rf"count=(\d+)\b.*?min={NUMBER} max={NUMBER} avg={NUMBER} std={NUMBER}(?:.*?median={NUMBER})?")
# the process's memory growth over the run; benchmark_model's monitored peak needs a polling thread that can affect timings
MEMORY = re.compile(rf"Memory footprint delta from the start of the tool \(MB\): init={NUMBER} overall={NUMBER}")
DELEGATED = re.compile(r"Replacing (\d+) out of (\d+) node\(s\) with delegate \((\w+)\)")
DELEGATE_NAMES = {"cpu": "XNNPack", "gpu": "Gpu", "tpu": "Nnapi"}  # in the delegate's name, e.g. TfLiteGpuDelegateV2
WINDOW = re.compile(r"^=== window (\d+) start (\d+)$", re.MULTILINE)
STATE = re.compile(r"^(thermal|skin|battery|tpu|tpu_cooling|cpu\d_khz|gpu_khz): (.*)$", re.MULTILINE)


def parse_timing(text, path):
    """
    One benchmark_model log.
    :return: {n_runs, mean_ms, median_ms, std_ms, min_ms, max_ms, fps, memory_mb, delegated_nodes, total_nodes, error}
    """
    runs = TIMING.findall(text)
    if not runs:  # e.g. the delegate couldn't be created
        lines = [line for line in text.splitlines() if line.strip()]
        return {"error": lines[-1][:200] if lines else "empty log"}
    count, low, high, avg, std, median = runs[-1]  # the last block is the timed run; the one before is warm-up
    out = {"n_runs": int(count), "mean_ms": float(avg) / 1e3, "median_ms": float(median) / 1e3 if median else None}
    out |= {"std_ms": float(std) / 1e3, "min_ms": float(low) / 1e3, "max_ms": float(high) / 1e3, "fps": 1e6 / float(avg), "error": ""}
    memory = MEMORY.search(text)
    out["memory_mb"] = float(memory[2]) if memory else None
    delegated = [(int(n), int(total)) for n, total, name in DELEGATED.findall(text) if DELEGATE_NAMES[path] in name]
    out["delegated_nodes"], out["total_nodes"] = delegated[0] if delegated else (0, None)
    return out


def model_info(models_dir, file):
    """Columns from the exported model's .json (architecture, input, MACs, size, host-CPU decode + NMS estimate)."""
    path = Path(models_dir) / f"{file}.json"
    if not path.exists():
        return {}
    info = json.loads(path.read_text())
    shape = info["input_shape"]
    out = {"arch": info["arch"], "input_shape": f"{shape[3]}x{shape[2]}", "macs": info["macs"], "bytes": info["checks"]["bytes"]}
    return out | {"postprocess_ms_host": info.get("postprocess_ms_host")}


def parse_state(block):
    """Thermal status, temperatures (°C), and frequencies from a bench.sh state() dump. :return: {key: value or None}"""
    out = {}
    for key, value in STATE.findall(block):
        if key == "thermal":
            status = re.search(r"Thermal Status: (\d+)", value)
            out["thermal_status"] = int(status[1]) if status else None
        elif key in ("skin", "battery", "tpu"):  # e.g. Temperature{mValue=33.5, mType=3, mName=VIRTUAL-SKIN, mStatus=0}
            celsius = re.search(rf"mValue={NUMBER}", value)
            out[f"{key}_c"] = float(celsius[1]) if celsius else None
        elif key == "tpu_cooling":  # CoolingDevice{mValue=0, mType=5, mName=tpu_cooling}: 0 = uncapped
            level = re.search(r"mValue=(\d+)", value)
            out[key] = int(level[1]) if level else None
        else:
            out[key] = int(value) if value.strip().isdigit() else None
    return out


def parse_sustained(text, path):
    """:return: one row per 30 s window: t_s (from the first window's start), latency, and state at its start and end"""
    rows, starts = [], list(WINDOW.finditer(text))
    for k, m in enumerate(starts):
        block = text[m.end() : starts[k + 1].start() if k + 1 < len(starts) else len(text)]
        before, _, after = block.partition("STARTING!")  # benchmark_model's first line
        after_state = after[after.rfind("\nthermal:") :] if "\nthermal:" in after else ""
        row = {"window": int(m[1]), "t_s": int(m[2]) - int(starts[0][2])}
        row |= {f"{key}_start": v for key, v in parse_state(before).items()}
        row |= {f"{key}_end": v for key, v in parse_state(after_state).items()}
        rows.append(row | parse_timing(block, path))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", default=str(HERE / "results" / "raw"))
    p.add_argument("--models", default=str(HERE / "models"), help="folder with the exported .json files")
    p.add_argument("--out", default=str(HERE / "results"))
    args = p.parse_args(argv)
    raw = Path(args.raw)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    device = (raw / "device.txt").read_text().strip() if (raw / "device.txt").exists() else ""
    for folder, csv in (("", "pixel_latency.csv"), ("sustained", "pixel_sustained.csv")):
        rows = []
        for log in sorted((raw / folder).glob("*.txt")):
            name = LOG_NAME.match(log.name)
            if not name:
                continue
            text = log.read_text(errors="replace")
            setting = name.groupdict() | model_info(args.models, name["file"]) | {"device": device}
            parsed = parse_sustained(text, name["path"]) if folder else [parse_timing(text, name["path"])]
            rows += [setting | r for r in parsed]
        if rows:
            pd.DataFrame(rows).to_csv(Path(args.out) / csv, index=False)
            print(f"{csv}: {len(rows)} rows, {sum(bool(r['error']) for r in rows)} with errors")


if __name__ == "__main__":
    main()
