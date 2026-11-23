"""Plot Aaron's committed Ohio accuracy and Pixel latency tables."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "device_benchmark/results"
DATA = HERE.parents[2] / "data"
SETS = {"test_telescope": ("labelled_ohio_data/annotations/WIDE/coco.json", 1),
        "test_telescope_long": ("ohio-has-zebras?/long/metadata.json", 3)}
AREA_EDGES = (0, 32**2, 96**2, 256**2, 1e10)
BUCKETS = ("tiny", "small", "medium", "large")
COLORS = {"Pruned": "#bd6000", "Distilled": "#007d91", "Base model": "#272727"}


def ground_truth_counts():
    counts = {}
    for split, (path, stride) in SETS.items():
        coco = json.loads((DATA / path).read_text())
        scales = {
            im["id"]: min(1., 1280 / max(im["width"], im["height"]))
            for im in coco["images"] if im["frame_index"] % stride == 0
        }
        totals = dict.fromkeys(("all", *BUCKETS), 0)
        for box in coco["annotations"]:
            scale = scales.get(box["image_id"])
            if scale is None or box.get("iscrowd") or box["category_id"] != 1:
                continue
            area = (box["bbox"][2] * scale) * (box["bbox"][3] * scale)
            totals["all"] += 1
            for size, lower, upper in zip(BUCKETS, AREA_EDGES, AREA_EDGES[1:]):
                totals[size] += lower <= area <= upper
        counts[split] = (len(scales), totals)
    return counts


def pool(scores, family, counts):
    rows = []
    for arch, model in scores.groupby("arch"):
        if set(model.eval_set) != set(SETS):
            continue
        if model.eval_set.duplicated().any():
            raise ValueError(f"Duplicate result for {arch}")
        row = {"arch": arch, "family": family, "precision": model.precision.iloc[0],
               "n_images": model.n_images.sum()}
        for size in ("all", *BUCKETS):
            matches = total = 0
            for result in model.itertuples():
                frames, boxes = counts[result.eval_set]
                if result.n_images != frames:
                    raise ValueError(f"Frame count mismatch for {arch} on {result.eval_set}")
                denominator = boxes[size]
                recall = getattr(result, f"recall_{size}")
                if not denominator and pd.isna(recall):
                    continue
                matched = recall * denominator
                if not denominator or pd.isna(matched) or abs(round(matched) - matched) > 1e-6:
                    raise ValueError(f"Could not recover match count for {arch}, {result.eval_set}, {size}")
                matches += round(matched)
                total += denominator
            row[f"recall_{size}"] = matches / total if total else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def shortlist(family, directory, counts):
    latency = pd.read_csv(directory / "pixel_latency.csv").query("precision == 'int8'")
    eligible = latency.groupby("arch").fps.max()
    scores = pd.read_csv(directory / "tflite_eval.csv")
    runtime = "pytorch" if family == "Pruned" else "litert"
    names = scores.arch.str.contains("_p" if family == "Pruned" else "__fi|__ld")
    scores = scores.loc[names & scores.eval_set.isin(SETS) &
                        scores.arch.isin(eligible[eligible > 10].index)].query(
                            "precision == 'int8' and runtime == @runtime")
    return pool(scores, family, counts).nlargest(4, "recall_all")


def pooled_scores():
    """Recompute the pooled recalls from the Ohio annotations, or load the stored ones when the annotations are absent."""
    stored = HERE / "box_size_recall.csv"
    if not all((DATA / path).exists() for path, _ in SETS.values()):
        print(f"OhioHasZebras? annotations not found under {DATA}: plotting the stored {stored.name}")
        return pd.read_csv(stored)
    counts = ground_truth_counts()
    baseline = pd.read_csv(RESULTS / "tflite_eval.csv").query(
        "arch == 'redwood_960' and precision == 'fp32' and runtime == 'pytorch'")
    baseline = baseline[baseline.eval_set.isin(SETS)]
    scores = pd.concat([
        shortlist("Pruned", RESULTS, counts),
        shortlist("Distilled", RESULTS / "distilled", counts),
        pool(baseline, "Base model", counts),
    ])
    scores.to_csv(stored, index=False)
    return scores


def main():
    scores = pooled_scores()
    fig, axes = plt.subplots(1, 4, figsize=(9.9, 879 / 180), sharex=True, sharey=True)
    fig.subplots_adjust(left=.35, right=.998, top=.897, bottom=.115, wspace=.19)
    first = axes[0]
    headings = {"Base model": "Base model", "Pruned": "Pruning", "Distilled": "Distillation"}
    y = 0
    for family, heading in headings.items():
        first.text(-.06, y, heading, transform=first.get_yaxis_transform(),
                   ha="right", va="center", fontsize=17, weight="bold", color=COLORS[family])
        y += .86
        for model in scores[scores.family == family].itertuples():
            if family == "Pruned":
                _, pixels, pruning = model.arch.split("_")
                name = f"Redwood {pixels}px {pruning[1:]}% pruned"
            elif family == "Distilled":
                architecture, settings = model.arch.split("__")
                methods, pixels = settings.rsplit("_", 1)
                name = f"{architecture.replace('yolo', 'YOLO')} {pixels}px · {methods.upper().replace('_', '+')}"
            else:
                name = "MegaDetector-redwood"
            first.text(-.06, y, name, transform=first.get_yaxis_transform(),
                       ha="right", va="center", fontsize=16)
            for ax, bucket in zip(axes, BUCKETS):
                value = getattr(model, f"recall_{bucket}")
                ax.barh(y, value, height=.73, color=COLORS[family], zorder=2)
                inside = value > .55
                ax.annotate(f"{value:.1%}", (value, y), xytext=(-3 if inside else 3, 0),
                            textcoords="offset points", va="center", ha="right" if inside else "left",
                            color="white" if inside else COLORS[family], fontsize=12.5)
            y += 1
        y += .42

    for ax, bucket, span in zip(axes, BUCKETS, ("<32 px", "32–96 px", "96–256 px", "≥256 px")):
        ax.text(.5, 1.075, bucket.title(), transform=ax.transAxes, ha="center", fontsize=18, weight="bold")
        ax.text(.5, 1.018, span, transform=ax.transAxes, ha="center", fontsize=12.5, color="#555555")
        ax.set(xlim=(0, 1), ylim=(y - .88, -.6), xticks=[0, .5, 1], yticks=[])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.get_xticklabels()[0].set_ha("left")
        ax.get_xticklabels()[-1].set_ha("right")
        ax.tick_params(axis="x", labelsize=11, length=0, pad=4)
        ax.grid(axis="x", linewidth=.65, color="#dededc", zorder=0)
        ax.spines[:].set_visible(False)
    fig.text(.66, .014, "Recall (>.5 IoU, >.3 conf)", ha="center", fontsize=20)
    for ext in ("png", "pdf"):
        # Preserve the original cropped export height for each poster format.
        fig.set_figheight(879 / 180 if ext == "png" else 351.3504 / 72)
        fig.savefig(HERE / f"recall_by_box_size.{ext}", dpi=180)


if __name__ == "__main__":
    main()
