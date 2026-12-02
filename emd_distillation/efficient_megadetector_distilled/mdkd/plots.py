"""Figures for the report, from accuracy.csv and efficiency.csv.

    python -m mdkd.plots --results <results_full>          # writes <results_full>/report/fig_*.png

Encoding used in every figure: colour = student architecture (MegaDetector models in grey),
marker shape = distillation technique. The four student colours pass an all-pairs colour-blind check.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

STUDENT_COLORS = {"yolo26n": "#257de0", "yolo26s": "#f2a600", "yolo11s": "#008a17", "yolov5s": "#ee7fac"}
STUDENT_NAMES = {"yolo26n": "YOLO26n", "yolo26s": "YOLO26s", "yolo11s": "YOLO11s", "yolov5s": "YOLOv5s"}
MD_COLOR, TEXT, MUTED, GRID = "#4d4d4d", "#191919", "#666666", "#e6e6e6"
TECH_MARKERS = {"sup": "o", "fi": "^", "ld": "v", "fi_ld": "D"}
TECH_NAMES = {"sup": "teacher boxes only", "fi": "+ feature imitation", "ld": "+ localization distillation",
              "fi_ld": "+ FI + LD"}
MD_NAMES = {"redwood": "MDv1000-redwood (teacher)", "larch": "larch", "sorrel": "sorrel", "spruce": "spruce"}
EVAL_TITLES = {
    "gzcd_test_human": "GZCD test set, scored against human boxes (accuracy)",
    "gzcd_test_teacher": "GZCD test set, scored against redwood's boxes (fidelity)",
    "serengeti_test_teacher": "Serengeti test sites, scored against redwood's boxes (fidelity)",
}


def _style(ax, grid_axis="both"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bfbfbf")
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=8, length=3, width=0.6)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def _title(fig, title, subtitle=None):
    fig.text(0.01, 0.985, title, ha="left", va="top", fontsize=11, color=TEXT, weight="bold")
    if subtitle:
        fig.text(0.01, 0.935, subtitle, ha="left", va="top", fontsize=8.5, color=MUTED)


def _spread(ys, min_gap):
    """Shift sorted label positions apart so neighbours are at least min_gap apart (keeps the mean)."""
    order = np.argsort(ys)
    y = np.asarray(ys, float)[order].copy()
    for _ in range(50):
        moved = False
        for i in range(1, len(y)):
            if y[i] - y[i - 1] < min_gap:
                d = (min_gap - (y[i] - y[i - 1])) / 2
                y[i - 1] -= d
                y[i] += d
                moved = True
        if not moved:
            break
    out = np.empty_like(y)
    out[order] = y
    return out


def _unused_legends(ax, students, loc_students="lower right", loc_tech="upper left"):
    from matplotlib.lines import Line2D

    h_tech = [Line2D([], [], ls="", marker=m, ms=7, mfc="white", mec=TEXT, mew=1.1, label=TECH_NAMES[t])
              for t, m in TECH_MARKERS.items()]
    h_md = [Line2D([], [], ls="--", lw=1, color=MD_COLOR, marker="s", ms=6, label="MegaDetector models")]
    l1 = ax.legend(handles=h_md + h_tech, loc=loc_tech, fontsize=7.5, frameon=False, title="marker = technique",
                   title_fontsize=7.5, alignment="left")
    ax.add_artist(l1)
    h_st = [Line2D([], [], ls="", marker="o", ms=7, color=STUDENT_COLORS[s], label=STUDENT_NAMES[s])
            for s in students]
    ax.legend(handles=h_st, loc=loc_students, fontsize=7.5, frameon=False, title="colour = student",
              title_fontsize=7.5, alignment="left")


def pareto(acc: pd.DataFrame, eff: pd.DataFrame, eval_set: str, out: Path) -> Path | None:
    """Left: accuracy vs CPU latency for all models (MegaDetector family as a grey trade-off curve).
    Right: close-up of the students (AP per technique) against the MegaDetector models' AP (grey lines)."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    a = acc[(acc.eval_set == eval_set) & (acc.precision == "fp32")].merge(eff[["model", "torch_cpu_ms"]], on="model")
    a = a[a["AP50-95"].notna() & (a.torch_cpu_ms > 0)]
    if a.empty:
        return None
    md = a[a.student.isna()].sort_values("torch_cpu_ms")
    st = a[a.student.notna()]
    students = [s for s in STUDENT_COLORS if s in set(st.student)]
    fig = Figure(figsize=(12, 5.4))
    ax = fig.add_axes([0.055, 0.2, 0.47, 0.64])
    bx = fig.add_axes([0.63, 0.2, 0.35, 0.64])

    # ---- left: overview
    _style(ax)
    ax.set_xscale("log")
    ax.plot(md.torch_cpu_ms, md["AP50-95"], ls="--", lw=1, color=MD_COLOR, zorder=2)
    ax.scatter(md.torch_cpu_ms, md["AP50-95"], marker="s", s=46, color=MD_COLOR, edgecolor="white", lw=1.5, zorder=3)
    for _, r in md.iterrows():
        ax.annotate(MD_NAMES.get(r.model, r.model), (r.torch_cpu_ms, r["AP50-95"]), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    for _, r in st.iterrows():
        ax.scatter(r.torch_cpu_ms, r["AP50-95"], marker=TECH_MARKERS[r.technique], s=52,
                   color=STUDENT_COLORS[r.student], edgecolor="white", lw=1.1, zorder=4)
    ticks = [t for t in (20, 50, 100, 200, 500, 1000, 2000, 5000)
             if a.torch_cpu_ms.min() / 1.5 < t < a.torch_cpu_ms.max() * 1.5]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(a.torch_cpu_ms.min() / 1.3, a.torch_cpu_ms.max() * 1.6)
    ax.set_xlabel("CPU latency per image, ms (log scale; batch 1, 4 threads)", fontsize=9)
    ax.set_ylabel("AP50-95", fontsize=9)
    ax.set_title("All models", fontsize=9, color=TEXT, loc="left")

    # ---- right: students close-up (rows = student, x = AP; grey lines = MegaDetector models)
    _style(bx, grid_axis="x")
    lat = st.groupby("student").torch_cpu_ms.median()
    for yi, s in enumerate(students):
        bx.axhline(yi, color=GRID, lw=0.6, zorder=0)
        for t, dy in zip(TECH_MARKERS, (-0.24, -0.08, 0.08, 0.24)):
            r = st[(st.student == s) & (st.technique == t)]
            if len(r):
                bx.scatter(r["AP50-95"].iloc[0], yi + dy, marker=TECH_MARKERS[t], s=52, color=STUDENT_COLORS[s],
                           edgecolor="white", lw=1.1, zorder=3)
    lo, hi = st["AP50-95"].min(), st["AP50-95"].max()
    # against the teacher's own boxes the teacher is the reference itself: leave it out of the close-up
    show = md if eval_set.endswith("_human") else md[md.model != "redwood"]
    lo, hi = min(lo, show["AP50-95"].min()), max(hi, show["AP50-95"].max())
    pad = (hi - lo) * 0.06
    bx.set_xlim(lo - pad, hi + pad)
    bx.set_ylim(len(students) - 0.4, -1.55)
    last_x, level = None, 0
    for _, r in show.sort_values("AP50-95").iterrows():  # stagger labels of nearby lines on two levels
        x = r["AP50-95"]
        level = 1 - level if last_x is not None and x - last_x < (hi - lo + 2 * pad) * 0.13 else 0
        last_x = x
        bx.axvline(x, color=MD_COLOR, lw=0.9, ls="--", zorder=1)
        bx.text(x, -0.5 - 0.6 * level, f"{r.model}\n{r.torch_cpu_ms:.0f} ms", ha="center", va="bottom",
                fontsize=7.5, color=TEXT, bbox=dict(fc="white", ec="none", pad=1.5))
    bx.set_yticks(range(len(students)))
    bx.set_yticklabels([f"{STUDENT_NAMES[s]}\n{lat[s]:.0f} ms" for s in students], fontsize=8.5)
    bx.set_xlabel("AP50-95", fontsize=9)
    bx.set_title("Students close-up (grey lines = MegaDetector models)", fontsize=9, color=TEXT, loc="left")

    # ---- legends below both panels
    h_st = [Line2D([], [], ls="", marker="o", ms=7, color=STUDENT_COLORS[s], label=STUDENT_NAMES[s]) for s in students]
    h_md = [Line2D([], [], ls="--", lw=1, color=MD_COLOR, marker="s", ms=6, label="MegaDetector")]
    h_t = [Line2D([], [], ls="", marker=m, ms=7, mfc="white", mec=TEXT, mew=1.1, label=TECH_NAMES[t])
           for t, m in TECH_MARKERS.items()]
    fig.legend(handles=h_md + h_st, loc="lower left", bbox_to_anchor=(0.05, 0.0), ncol=5, fontsize=8, frameon=False,
               title="colour = model", title_fontsize=8, alignment="left")
    fig.legend(handles=h_t, loc="lower left", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=8, frameon=False,
               title="marker = training", title_fontsize=8, alignment="left")
    _title(fig, EVAL_TITLES.get(eval_set, eval_set),
           "Up and to the left is better. Grey dashed line = the existing MegaDetector size/accuracy trade-off.")
    path = out / f"fig_pareto_{eval_set}.png"
    fig.savefig(path, dpi=170)
    return path


def technique_gains(acc: pd.DataFrame, out: Path) -> Path | None:
    """Gain in AP50-95 of each technique over training on teacher boxes only, per student and eval set."""
    from matplotlib.figure import Figure

    a = acc[(acc.precision == "fp32") & acc.student.notna()]
    sets = [e for e in EVAL_TITLES if e in set(a.eval_set)]
    if not sets:
        return None
    students = [s for s in STUDENT_COLORS if s in set(a.student)]
    fig = Figure(figsize=(9, 3.9))
    axes = [fig.add_axes([0.1 + i * 0.3, 0.22, 0.26, 0.56]) for i in range(len(sets))]
    lim = 0
    for ax, es in zip(axes, sets):
        p = a[a.eval_set == es].pivot_table(index="student", columns="technique", values="AP50-95")
        _style(ax, grid_axis="x")
        ax.axvline(0, color=MUTED, lw=0.9)
        for yi, s in enumerate(students):
            ax.axhline(yi, color=GRID, lw=0.6, zorder=0)
            for t, dy in zip(("fi", "ld", "fi_ld"), (-0.22, 0, 0.22)):
                if t in p and s in p.index:
                    d = p.loc[s, t] - p.loc[s, "sup"]
                    lim = max(lim, abs(d))
                    ax.scatter(d, yi + dy, marker=TECH_MARKERS[t], s=46, color=STUDENT_COLORS[s],
                               edgecolor="white", lw=1, zorder=3)
        ax.set_yticks(range(len(students)))
        ax.set_yticklabels([STUDENT_NAMES[s] for s in students] if ax is axes[0] else [])
        ax.set_title(EVAL_TITLES[es].replace(", scored", "\nscored"), fontsize=8, color=TEXT)
        ax.set_xlabel("Δ AP50-95 vs teacher boxes only", fontsize=8)
        ax.invert_yaxis()
    for ax in axes:
        ax.set_xlim(-lim * 1.15, lim * 1.15)
    from matplotlib.lines import Line2D

    fig.legend(handles=[Line2D([], [], ls="", marker=TECH_MARKERS[t], ms=7, mfc="white", mec=TEXT, label=TECH_NAMES[t])
                        for t in ("fi", "ld", "fi_ld")], loc="lower center", ncol=3, fontsize=8, frameon=False)
    _title(fig, "What each distillation technique adds",
           "Right of 0 = better than training on redwood's boxes alone. One training run per point.")
    path = out / "fig_technique_gains.png"
    fig.savefig(path, dpi=170)
    return path


def quantization(acc: pd.DataFrame, eff: pd.DataFrame, out: Path, eval_set: str = "gzcd_test_human") -> Path | None:
    """FP32 -> INT8 .tflite: change in file size, CPU latency and accuracy for each exported student."""
    from matplotlib.figure import Figure

    q = acc[(acc.eval_set == eval_set) & acc.precision.isin(["litert_fp32", "litert_int8"])]
    if q.empty:
        return None
    q = q.pivot_table(index=["model", "student"], columns="precision", values="AP50-95").reset_index()
    q = q.merge(eff, on="model")
    need = ["litert_fp32", "litert_int8"] + [f"litert_{p}_{c}" for p in ("fp32", "int8") for c in ("MB", "cpu_ms")]
    if any(c not in q for c in need) or q[need].isna().all(axis=None):
        return None
    fig = Figure(figsize=(9, 4.2))
    axes = [fig.add_axes([0.08, 0.14, 0.4, 0.66]), fig.add_axes([0.57, 0.14, 0.4, 0.66])]
    for ax, (col, xlabel) in zip(axes, [("MB", "LiteRT file size, MB (log scale)"),
                                        ("cpu_ms", "LiteRT CPU latency, ms (XNNPACK, 4 threads)")]):
        _style(ax)
        for _, r in q.iterrows():
            x0, x1 = r[f"litert_fp32_{col}"], r[f"litert_int8_{col}"]
            y0, y1 = r.litert_fp32, r.litert_int8
            c = STUDENT_COLORS[r.student]
            ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4, shrinkA=5, shrinkB=5))
            ax.scatter(x0, y0, s=54, facecolor="white", edgecolor=c, lw=1.6, zorder=3)
            ax.scatter(x1, y1, s=54, color=c, edgecolor="white", lw=1.2, zorder=4)
            if col == "MB":  # INT8 points sit close together: label them on the left
                ax.annotate(STUDENT_NAMES[r.student], (x1, y1), xytext=(-9, 0), textcoords="offset points",
                            ha="right", va="center", fontsize=8, color=TEXT)
            else:
                ax.annotate(STUDENT_NAMES[r.student], (x1, y1), xytext=(0, -13), textcoords="offset points",
                            ha="center", fontsize=8, color=TEXT)
        if col == "MB":
            ax.set_xscale("log")
            ticks = [2, 5, 10, 20, 40]
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(t) for t in ticks])
            ax.minorticks_off()
        ax.set_xlabel(xlabel, fontsize=8.5)
        ax.set_ylabel("AP50-95" if ax is axes[0] else "", fontsize=9)
        ax.margins(x=0.12, y=0.18)
        if col == "MB":
            x0, x1 = ax.get_xlim()
            ax.set_xlim(x0 / 1.6, x1)
    from matplotlib.lines import Line2D

    fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec=TEXT, label="FP32 .tflite"),
                        Line2D([], [], ls="", marker="o", ms=7, color=TEXT, label="full INT8 .tflite")],
               loc="upper right", bbox_to_anchor=(0.99, 0.9), ncol=2, fontsize=8, frameon=False)
    _title(fig, "Quantizing the phone models to INT8",
           f"Arrow = FP32 → INT8 for each student's best run. AP on {EVAL_TITLES.get(eval_set, eval_set).split(',')[0]}"
           f" ({eval_set.split('_')[-1]} reference), same image subset.")
    path = out / "fig_quantization.png"
    fig.savefig(path, dpi=170)
    return path


def efficiency(eff: pd.DataFrame, out: Path, acc: pd.DataFrame | None = None) -> Path | None:
    """Params, GFLOPs and CPU latency for the MegaDetector models and one run per student (log scale)."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    md = [m for m in ("redwood", "larch", "sorrel", "spruce") if m in set(eff.model)]
    st = []
    for s in STUDENT_COLORS:
        runs = eff[eff.model.str.startswith(f"{s}__")]
        if len(runs):
            st.append((s, runs.iloc[0]))
    if not md and not st:
        return None
    rows = [(MD_NAMES.get(m, m).replace(" (teacher)", ""), eff[eff.model == m].iloc[0], MD_COLOR) for m in md]
    rows += [(STUDENT_NAMES[s], r, STUDENT_COLORS[s]) for s, r in st]
    fig = Figure(figsize=(9, 3.8))
    cols = [("params_M", "Parameters, millions"), ("GFLOPs", "GFLOPs per image"), ("torch_cpu_ms", "CPU latency, ms")]
    for i, (col, label) in enumerate(cols):
        ax = fig.add_axes([0.13 + i * 0.29, 0.12, 0.25, 0.68])
        _style(ax, grid_axis="x")
        y = np.arange(len(rows))
        vals = [float(r[col]) for _, r, _ in rows]
        ax.barh(y, vals, height=0.62, color=[c for *_, c in rows], edgecolor="white", lw=2)
        for yi, v in zip(y, vals):
            ax.text(v * 1.08, yi, f"{v:,.1f}" if v < 100 else f"{v:,.0f}", va="center", fontsize=7, color=TEXT)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xlim(min(vals) / 2, max(vals) * 4)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_yticks(y)
        ax.set_yticklabels([n for n, *_ in rows] if i == 0 else [], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(label, fontsize=8.5, color=TEXT)
    _title(fig, "Model cost: MegaDetector vs distilled students (log scale)",
           "Students are all at 640 px; redwood runs at 1280, sorrel at 960. CPU = batch 1, 4 threads.")
    path = out / "fig_efficiency.png"
    fig.savefig(path, dpi=170)
    return path


def make_all(acc: pd.DataFrame, eff: pd.DataFrame, out: Path) -> list[Path]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(pareto, (acc, eff, es, out)) for es in EVAL_TITLES]
    jobs += [(technique_gains, (acc, out)), (quantization, (acc, eff, out)), (efficiency, (eff, out))]
    paths = []
    for fn, args in jobs:
        try:  # a figure that cannot be drawn must not stop the report
            paths.append(fn(*args))
        except Exception as e:  # noqa: BLE001
            print(f"figure {fn.__name__} skipped: {e}")
    return [p for p in paths if p]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="folder with accuracy.csv and efficiency.csv (results_full)")
    ap.add_argument("--out", help="output folder (default: <results>/report)")
    a = ap.parse_args()
    res = Path(a.results)
    acc = pd.read_csv(res / "accuracy.csv")
    eff = pd.read_csv(res / "efficiency.csv")
    for p in make_all(acc, eff, Path(a.out) if a.out else res / "report"):
        print(p)


if __name__ == "__main__":
    main()
