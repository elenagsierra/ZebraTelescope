"""Poster figure and main LaTeX table, from accuracy.csv and efficiency.csv.

    python -m mdkd.poster_plot --results <results_full>        # writes <results_full>/report/poster_main.{pdf,png}, main_table.tex

Figure: accuracy against human boxes (GZCD test) vs CPU latency. Grey line = MegaDetector family; for each student,
hollow circle = trained on teacher boxes only, filled marker = best distillation technique, arrow = gain from
distillation.
Table: cost and accuracy of the MegaDetector models and the best distilled run of each student.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .plots import MD_COLOR, MUTED, STUDENT_COLORS, STUDENT_NAMES, TECH_MARKERS, TEXT, _style

TECH_SHORT = {"sup": "teacher boxes", "fi": "FI", "ld": "LD", "fi_ld": "FI+LD"}
MD_ROWS = [("redwood", "MDv1000-redwood (teacher)", 1280), ("larch", "MDv1000-larch", 640),
           ("sorrel", "MDv1000-sorrel", 960), ("spruce", "MDv1000-spruce", 640)]


def best_runs(acc: pd.DataFrame, eval_set: str = "gzcd_test_human") -> dict[str, str]:
    """Best distilled run (fi / ld / fi_ld) of each student on one eval set."""
    a = acc[(acc.precision == "fp32") & (acc.eval_set == eval_set) & acc.technique.isin(["fi", "ld", "fi_ld"])]
    return {s: g.sort_values("AP50-95").iloc[-1]["model"] for s, g in a.groupby("student")}


def figure(acc: pd.DataFrame, eff: pd.DataFrame, out: Path, eval_set: str = "gzcd_test_human") -> list[Path]:
    from matplotlib.figure import Figure

    a = acc[(acc.precision == "fp32") & (acc.eval_set == eval_set)].merge(eff[["model", "torch_cpu_ms"]], on="model")
    ap = a.set_index("model")["AP50-95"]
    ms = a.set_index("model")["torch_cpu_ms"]
    md = a[a.model.isin([m for m, *_ in MD_ROWS])].sort_values("torch_cpu_ms")
    best = best_runs(acc, eval_set)

    fig = Figure(figsize=(10, 6.6))
    ax = fig.add_axes([0.1, 0.12, 0.86, 0.8])
    _style(ax)
    ax.tick_params(labelsize=13)
    ax.set_xscale("log")
    ax.plot(md.torch_cpu_ms, md["AP50-95"], ls="--", lw=1.6, color=MD_COLOR, zorder=2)
    ax.scatter(md.torch_cpu_ms, md["AP50-95"], marker="s", s=110, color=MD_COLOR, edgecolor="white", lw=2, zorder=3)
    names = {m: n.replace("MDv1000-", "") for m, n, _ in MD_ROWS}
    for _, r in md.iterrows():  # MD labels below-right of their marker, away from the students
        up = r.model in ("redwood", "larch")
        ax.annotate(names[r.model], (r.torch_cpu_ms, r["AP50-95"]),
                    xytext=(0, 14) if up else (12, 0) if r.model == "spruce" else (12, -16),
                    textcoords="offset points", ha="center" if up else "left", va="center", fontsize=14,
                    color=TEXT)

    ax.set_xlim(32, 3800)
    labels = []
    for s, run in best.items():
        c, sup = STUDENT_COLORS[s], f"{s}__sup"
        x0, y0, x1, y1 = ms[sup], ap[sup], ms[run], ap[run]
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2, shrinkA=7, shrinkB=8,
                                                             mutation_scale=16))
        ax.scatter(x0, y0, s=120, facecolor="white", edgecolor=c, lw=2.2, zorder=4)
        ax.scatter(x1, y1, s=170, marker=TECH_MARKERS[run.split("__")[1]], color=c, edgecolor="white", lw=1.5,
                   zorder=5)
        labels.append((s, run, x1, y1))

    # labels: the fastest student below its points; the others in a column to the left of their cluster
    from .plots import _spread

    first = min(labels, key=lambda t: t[2])
    rest = [t for t in labels if t is not first]
    s, run, x1, y1 = first
    lo = min(y1, ap[f"{s}__sup"])
    ax.annotate(f"{STUDENT_NAMES[s]}\n+ {TECH_SHORT[run.split('__')[1]]}", (x1, lo), xytext=(0, -34),
                textcoords="offset points", ha="center", va="center", fontsize=13, color=TEXT, weight="bold")
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    ys = _spread([t[3] for t in rest], span * 0.075)
    xcol = min(t[2] for t in rest) / 1.1
    for (s, run, x1, y1), y in zip(rest, ys):
        ax.annotate(f"{STUDENT_NAMES[s]}\n+ {TECH_SHORT[run.split('__')[1]]}", (x1, y1), xytext=(xcol, y),
                    textcoords="data", ha="right", va="center", fontsize=13, color=TEXT, weight="bold",
                    arrowprops=dict(arrowstyle="-", color="#bfbfbf", lw=0.8, shrinkA=2, shrinkB=7))

    ticks = [50, 100, 200, 500, 1000, 2000]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(32, 3800)
    ax.set_xlabel("CPU latency per image (ms, log scale)", fontsize=15)
    ax.set_ylabel("AP50-95 vs. human boxes (GZCD test)", fontsize=15)
    ax.text(0.98, 0.04, "hollow = trained on teacher boxes only\nfilled = + distillation (arrow = gain)\n"
            "grey squares = MegaDetector v1000", transform=ax.transAxes, ha="right", va="bottom", fontsize=12,
            color=MUTED, linespacing=1.5)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / "poster_main.pdf", out / "poster_main.png"]
    fig.savefig(paths[0])
    fig.savefig(paths[1], dpi=300)
    return paths


def table(acc: pd.DataFrame, eff: pd.DataFrame, out: Path) -> Path:
    fp = acc[acc.precision == "fp32"].pivot_table(index="model", columns="eval_set", values=["AP50-95", "AP50_small"])
    e = eff.set_index("model")
    best = best_runs(acc)
    teacher_ap = fp.loc["redwood", ("AP50-95", "gzcd_test_human")]
    teacher_ms = e.loc["redwood", "torch_cpu_ms"]

    def int8(m):  # INT8 size depends only on the architecture: take it from whichever run of that student was exported
        s = m.split("__")[0]
        runs = e[e.index.str.startswith(f"{s}__")]
        v = runs["litert_int8_MB"].dropna() if "litert_int8_MB" in runs else pd.Series(dtype=float)
        return f"{v.iloc[0]:.1f}" if len(v) else "--"

    rows = []
    for m, name, size in MD_ROWS:
        rows.append((m, name, size, "--"))
    for s in STUDENT_COLORS:
        if s in best:
            m = best[s]
            rows.append((m, f"{STUDENT_NAMES[s]} + {TECH_SHORT[m.split('__')[1]]}", 640, int8(m)))

    def g(m, metric, es):
        try:
            return fp.loc[m, (metric, es)]
        except KeyError:
            return float("nan")

    stud = [r[0] for r in rows[len(MD_ROWS):]]
    best_ap = max(g(m, "AP50-95", "gzcd_test_human") for m in stud)
    best_small = max(g(m, "AP50_small", "gzcd_test_human") for m in stud)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{MegaDetector v1000 models vs.\ students distilled from MDv1000-redwood. Cost: batch 1, 4 CPU "
        r"threads. AP50-95 on the GZCD test split against human census boxes (accuracy) and against redwood's own "
        r"boxes (fidelity, GZCD and Snapshot Serengeti test sites). Students: best distillation technique on GZCD; "
        r"FI = feature imitation, LD = localization distillation. Single training run, 25 epochs.}",
        r"\label{tab:main}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{l r r r r r r r r r r}",
        r"\toprule",
        r" & & & & & & \multicolumn{3}{c}{GZCD, human boxes} & \multicolumn{2}{c}{Fidelity to redwood} \\",
        r"\cmidrule(lr){7-9} \cmidrule(lr){10-11}",
        r"Model & Input & Params (M) & GFLOPs & CPU (ms) & INT8 (MB) & AP & \% of teacher & AP$_{50}$ small "
        r"& GZCD AP & Serengeti AP \\",
        r"\midrule",
    ]
    for i, (m, name, size, i8) in enumerate(rows):
        if i == len(MD_ROWS):
            lines.append(r"\midrule")
        ap_h = g(m, "AP50-95", "gzcd_test_human")
        small = g(m, "AP50_small", "gzcd_test_human")
        fid_g = "--" if m == "redwood" else f"{g(m, 'AP50-95', 'gzcd_test_teacher'):.3f}"
        fid_s = "--" if m == "redwood" else f"{g(m, 'AP50-95', 'serengeti_test_teacher'):.3f}"
        ap_s = f"{ap_h:.3f}"
        small_s = f"{small:.3f}"
        if m in stud and abs(ap_h - best_ap) < 1e-9:
            ap_s = rf"\textbf{{{ap_s}}}"
        if m in stud and abs(small - best_small) < 1e-9:
            small_s = rf"\textbf{{{small_s}}}"
        ms = e.loc[m, "torch_cpu_ms"]
        speed = "" if m == "redwood" else rf" ({teacher_ms / ms:.0f}$\times$)"
        lines.append(
            f"{name} & {size} & {e.loc[m, 'params_M']:.1f} & {e.loc[m, 'GFLOPs']:.1f} & {ms:.0f}{speed} & {i8} & "
            f"{ap_s} & {100 * ap_h / teacher_ap:.0f}\\% & {small_s} & {fid_g} & {fid_s} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "main_table.tex"
    path.write_text("\n".join(lines))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="folder with accuracy.csv and efficiency.csv (results_full)")
    ap.add_argument("--out", help="output folder (default: <results>/report)")
    a = ap.parse_args()
    res = Path(a.results)
    acc, eff = pd.read_csv(res / "accuracy.csv"), pd.read_csv(res / "efficiency.csv")
    out = Path(a.out) if a.out else res / "report"
    for p in [*figure(acc, eff, out), table(acc, eff, out)]:
        print(p)


if __name__ == "__main__":
    main()
