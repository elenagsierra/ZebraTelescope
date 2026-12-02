"""Assemble the final report (markdown + CSV + plots) from the accuracy and efficiency tables.

Inputs (written by the notebook):
    accuracy.csv    one row per (model, precision, eval set): mdkd.evaluate metrics plus columns student, technique,
                    precision ("fp32" = PyTorch on the full test set; "pt_subset", "litert_fp32", "litert_w8a32", "litert_int8" =
                    PyTorch and the exported models on the same subset of test images)
    efficiency.csv  one row per model: output of mdkd.benchmark.profile plus TFLite sizes/latencies
    pixel.csv       optional, from mdkd.benchmark.parse_pixel_logs (Pixel 6 measurements)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

EVAL_SETS = {
    "gzcd_test_teacher": "GZCD test, reference = redwood (distillation fidelity)",
    "serengeti_test_teacher": "Serengeti test sites, reference = redwood (LILA, distillation fidelity)",
    "gzcd_test_human": "GZCD test, reference = GZCD human census boxes (accuracy)",
    "serengeti_test_human": "Serengeti test sites, reference = human boxes (accuracy)",
}
TECHNIQUES = ["sup", "fi", "ld", "fi_ld"]
TECH_NAMES = {"sup": "teacher boxes", "fi": "+ feature imitation", "ld": "+ localization distillation",
              "fi_ld": "+ FI + LD"}
ACC_COLS = ["AP50-95", "AP50", "AP50_small", "F1", "mIoU_TP", "img_AUC"]


def _md(df: pd.DataFrame, floatfmt: int = 3) -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floatfmt}f}")
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in df.astype(str).values]
    return "\n".join([head, sep, *rows])


def technique_table(acc: pd.DataFrame, eval_set: str, metric: str = "AP50-95") -> pd.DataFrame:
    """Student x technique for one eval set, with the gain of each technique over teacher boxes alone."""
    a = acc[(acc.eval_set == eval_set) & (acc.precision == "fp32") & acc.technique.isin(TECHNIQUES)]
    if a.empty:
        return a
    t = a.pivot_table(index="student", columns="technique", values=metric, aggfunc="first")
    t = t[[c for c in TECHNIQUES if c in t]]
    if "sup" in t:
        for c in t.columns.drop("sup"):
            t[f"Δ{c}"] = t[c] - t["sup"]
    return t.reset_index()


def build(out_dir: str | Path, accuracy: pd.DataFrame, efficiency: pd.DataFrame, pixel: pd.DataFrame | None = None,
          teacher: str = "redwood", notes: str = "") -> Path:

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    accuracy.to_csv(out / "accuracy.csv", index=False)
    efficiency.to_csv(out / "efficiency.csv", index=False)
    lines = ["# EfficientMegaDetector: distillation results", ""]
    if notes:
        lines += [notes, ""]

    # 1. distillation quality and accuracy per eval set
    fp32 = accuracy[accuracy.precision == "fp32"]
    for es, title in EVAL_SETS.items():
        a = fp32[fp32.eval_set == es]
        if a.empty:
            continue
        t = a[["model", *[c for c in ACC_COLS if c in a]]].sort_values("AP50-95", ascending=False)
        if es.endswith("_human") and teacher in set(a.model):
            ref = float(a[a.model == teacher]["AP50-95"].iloc[0])
            t["AP retained vs teacher"] = t["AP50-95"] / ref
        lines += [f"## {title}", "", _md(t), ""]

    # 2. techniques
    lines += ["## Distillation techniques (AP50-95; Δ = gain over training on teacher boxes alone)", ""]
    for es, title in EVAL_SETS.items():
        t = technique_table(accuracy, es)
        if not t.empty:
            lines += [f"**{title}**", "", _md(t), ""]

    # 3. efficiency
    eff = efficiency.copy()
    if teacher in set(eff.model):
        tr = eff[eff.model == teacher].iloc[0]
        for col, name in [("params_M", "params ×smaller"), ("GFLOPs", "GFLOPs ×fewer"),
                          ("torch_cpu_ms", "CPU ×faster")]:
            if col in eff:
                eff[name] = tr[col] / eff[col]
    lines += ["## Efficiency (batch 1; CPU threads as a phone-CPU proxy)", "", _md(eff, 2), ""]

    # 4. quantization: exported models vs. the same PyTorch model on the same image subset ("pt_subset")
    q = accuracy[~accuracy.precision.isin(["fp32"])]
    if not q.empty:
        q = q.pivot_table(index=["model", "eval_set"], columns="precision", values="AP50-95",
                          aggfunc="first").reset_index()
        base = "pt_subset" if "pt_subset" in q else None
        for c in [c for c in q.columns if str(c).startswith("litert_")]:
            if base:
                q[f"Δ{c}"] = q[c] - q[base]
        lines += ["## Exported models: AP50-95 of the LiteRT (.tflite) files the phone runs vs. the PyTorch model "
                  "(same test images)", "", _md(q), ""]

    # 5. Pixel 6
    if pixel is not None and not pixel.empty:
        pixel.to_csv(out / "pixel.csv", index=False)
        lines += ["## Pixel 6 (TFLite benchmark_model; power = battery draw above idle)", "", _md(pixel, 2), ""]

    # figures (mdkd.plots): accuracy vs latency per eval set, technique gains, INT8 quantization, model cost
    from . import plots

    figs = plots.make_all(accuracy, efficiency, out)
    if figs:
        lines += ["## Figures", ""] + [f"![{p.stem}]({p.name})\n" for p in figs]

    path = out / "report.md"
    path.write_text("\n".join(lines))
    return path


def best_technique(accuracy: pd.DataFrame, eval_set: str = "serengeti_test_teacher") -> dict[str, str]:
    """Best technique per student on one eval set (by AP50-95), e.g. to choose which runs to export."""
    a = accuracy[(accuracy.eval_set == eval_set) & (accuracy.precision == "fp32") & accuracy.technique.notna()]
    return {s: g.sort_values("AP50-95").iloc[-1]["model"] for s, g in a.groupby("student")} if len(a) else {}

