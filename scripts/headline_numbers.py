"""Recompute the report's headline numbers from the committed result CSVs.

Prints the Pixel 6 latency / OhioHasZebras? mAP of the compression paths in Figures 3 and 4, the fastest models on the
Tensor TPU, and recall by box size (Figure 5), and writes the same tables to <out>/headline_numbers.md.

    python scripts/headline_numbers.py [--out outputs]
"""

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "src/device_benchmark/results"
# OhioHasZebras?: wide lens (every frame of 6 clips) and long lens (every 3rd frame of 17 clips); as in the report, a model's
# score is the mean over both, weighted by frame count
TELESCOPE = ["test_telescope", "test_telescope_long"]
TEACHER = ("redwood_1280_fp32", "cpu", "fp32")  # unpruned MDv1000-redwood, FP32 on the Pixel's CPU
PRUNED = ("redwood_960_p40_int8", "tpu", "int8")  # Figure 3's path end: 960 px, 40% pruned, INT8 QAT on the TPU
TARGET_MS = 100  # 10 FPS


def runs(results: Path) -> pd.DataFrame:
    """One row per successful Pixel 6 run (file, path, precision) with its frame-weighted telescope mAP and recall."""
    lat = pd.read_csv(results / "pixel_latency.csv", dtype={"error": str})
    lat = lat[lat["error"].isna()]
    ev = pd.read_csv(results / "tflite_eval.csv")
    ev = ev[ev["eval_set"].isin(TELESCOPE)]
    cols = ["mAP", "recall_all"]
    w = ev[cols].mul(ev["n_images"], axis=0).assign(n=ev["n_images"], file=ev["file"]).groupby("file").sum()
    scores = w[cols].div(w["n"], axis=0)
    out = lat.join(scores, on=lat["file"] + ".tflite")
    return out.set_index(["file", "path", "precision"])[["mean_ms", "fps", *cols]]


def table(df: pd.DataFrame) -> str:
    return df.to_markdown(floatfmt=".3f")  # needs tabulate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    a = ap.parse_args()

    compressed, distilled = runs(DB), runs(DB / "distilled")
    teacher, pruned = compressed.loc[TEACHER], compressed.loc[PRUNED]
    tpu = distilled.xs(("tpu", "int8"), level=("path", "precision"))
    student_file = tpu[tpu["mean_ms"] < 50]["mAP"].idxmax()  # Figure 4's path end: best student on the TPU under 50 ms
    student = tpu.loc[student_file]

    lines = ["# Headline numbers (recomputed from the committed CSVs)", ""]
    lines += [f"mAP@[.5:.95] and recall (IoU 0.5, conf 0.3) on OhioHasZebras? ({' + '.join(TELESCOPE)}, frame-weighted); "
              "latency = mean model inference per frame on the Pixel 6.", ""]
    for name, row, ref in [
        ("Teacher: MDv1000-redwood 1280 px, FP32, Pixel CPU", teacher, None),
        ("Pruned + quantized: redwood 960 px, 40% pruned, INT8 QAT, TPU (Fig. 3)", pruned, teacher),
        (f"Distilled: {student_file.removesuffix('.tflite')}, INT8 PTQ, TPU (Fig. 4)", student, teacher),
    ]:
        s = f"- **{name}:** {row['mean_ms']:.1f} ms/frame ({1000 / row['mean_ms']:.1f} FPS), mAP {row['mAP']:.3f}"
        if ref is not None:
            s += f" → {ref['mean_ms'] / row['mean_ms']:.0f}× faster, {row['mAP'] - ref['mAP']:+.3f} mAP vs the teacher"
        lines.append(s)

    fast = compressed.xs(("tpu", "int8"), level=("path", "precision"))
    fast = fast[fast["mean_ms"] <= TARGET_MS].sort_values("mean_ms")
    lines += ["", f"## Compressed MDv1000 models under {TARGET_MS} ms on the TPU (INT8)", "", table(fast), ""]
    lines += ["## Distilled students on the TPU (INT8 PTQ)", "", table(tpu.sort_values("mean_ms")), ""]

    box = ROOT / "src/figures/performance_vs_distance/box_size_recall.csv"
    if box.exists():
        lines += ["## Recall by box size (Fig. 5)", "", table(pd.read_csv(box, index_col="arch")), ""]
    lines += ["Pruning ablations (Table 2) and quantization results: `src/pruning_quantization/results/pareto_frontier.md`.",
              ""]

    text = "\n".join(lines)
    print(text)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "headline_numbers.md").write_text(text)


if __name__ == "__main__":
    main()
