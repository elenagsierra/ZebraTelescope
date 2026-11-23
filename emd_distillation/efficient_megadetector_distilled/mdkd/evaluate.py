"""Score detections (MD-format JSON) against a reference (MD-format JSON), COCO style.

The reference is either the teacher's detections (LILA redwood results, thresholded at --ref-conf, i.e. fidelity
to the teacher) or human boxes (conf 1.0). Metrics, per category (default: animal) and class-agnostic:

    AP50, AP75, AP50-95   COCO 101-point interpolated AP (max 100 detections per image)
    AP50_small/medium/large   AP50 by box area relative to the image (< 0.5%, 0.5-5%, > 5%): distant animals
                              are the small ones
    P, R, F1, conf        precision/recall at the confidence that maximises F1 (IoU 0.5)
    mIoU_TP               mean IoU of the true positives at that confidence (how tight the boxes are)
    img_AUC, img_acc      image-level "contains an animal" ROC-AUC and accuracy at that confidence
                          (camera-trap triage: empty vs non-empty)

    python -m mdkd.evaluate --ref data/serengeti/reference.json \
        --pred results/redwood.json results/sorrel.json results/kd_fi.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .common import MD_CATEGORIES, REDWOOD_THRESHOLD, md_index, read_md_json

IOU_THRS = np.round(np.arange(0.5, 0.951, 0.05), 2)
REC_THRS = np.linspace(0.0, 1.0, 101)
SIZE_BUCKETS = {"small": (0.0, 0.005), "medium": (0.005, 0.05), "large": (0.05, 1.01)}


def _xyxy(dets: list[dict]) -> np.ndarray:
    if not dets:
        return np.zeros((0, 4))
    b = np.array([d["bbox"] for d in dets], dtype=float)
    b[:, 2:] += b[:, :2]
    return b


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).prod(-1)
    return inter / np.clip(area_a[:, None] + area_b[None] - inter, 1e-12, None)


def _area(b: np.ndarray) -> np.ndarray:
    return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) if len(b) else np.zeros(0)


def match_image(gt: np.ndarray, gt_ignore: np.ndarray, pr: np.ndarray, pr_ignore_if_unmatched: np.ndarray,
                scores: np.ndarray, iou_thrs: np.ndarray = IOU_THRS):
    """Greedy COCO matching for one image.

    Returns tp (T, P) and ignore (T, P) boolean arrays, the score order of the predictions, and the IoU of each
    true positive at the first threshold (P,).
    """
    order = np.argsort(-scores, kind="stable")
    pr, pr_ignore_if_unmatched = pr[order], pr_ignore_if_unmatched[order]
    T, P = len(iou_thrs), len(pr)
    tp = np.zeros((T, P), bool)
    ign = np.zeros((T, P), bool)
    tp_iou = np.zeros(P)  # IoU of each prediction with the box it matched at the first threshold
    if P == 0:
        return tp, ign, order, tp_iou
    iou = box_iou(pr, gt)  # (P, G)
    for t, thr in enumerate(iou_thrs):
        taken = np.zeros(len(gt), bool)
        for p in range(P):
            if len(gt):
                cand = (iou[p] >= thr) & ~taken
                real = cand & ~gt_ignore
                if real.any():
                    g = np.where(real)[0][np.argmax(iou[p, real])]
                    taken[g] = True
                    tp[t, p] = True
                    if t == 0:
                        tp_iou[p] = iou[p, g]
                    continue
                if (cand & gt_ignore).any():
                    g = np.where(cand & gt_ignore)[0][np.argmax(iou[p, cand & gt_ignore])]
                    taken[g] = True
                    ign[t, p] = True
                    continue
            ign[t, p] = pr_ignore_if_unmatched[p]
    return tp, ign, order, tp_iou


def average_precision(scores: np.ndarray, tp: np.ndarray, n_gt: int):
    """COCO 101-point AP plus the precision/recall curve (scores and tp already exclude ignored predictions)."""
    if n_gt == 0:
        return float("nan"), None
    order = np.argsort(-scores, kind="stable")
    tp = tp[order]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(~tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    env = np.maximum.accumulate(precision[::-1])[::-1] if len(precision) else precision
    idx = np.searchsorted(recall, REC_THRS, side="left")
    q = np.array([env[i] if i < len(env) else 0.0 for i in idx])
    return float(q.mean()), (scores[order], precision, recall)


def _collect(ref: dict, pred: dict, files: list[str], cats: set[str] | None, ref_conf: float, max_det: int,
             area_range=None, iou_thrs: np.ndarray = IOU_THRS):
    """Per-image matching for one category set (None = class-agnostic). Returns arrays across all images."""
    lo, hi = area_range or (0.0, 1.01)
    all_scores, all_tp, all_ign, all_iou, n_gt = [], [], [], [], 0
    img_label, img_score = [], []
    for f in files:
        g = [d for d in ref.get(f, []) if d["conf"] >= ref_conf and (cats is None or d["category"] in cats)]
        p = [d for d in pred.get(f, []) if cats is None or d["category"] in cats]
        p = sorted(p, key=lambda d: -d["conf"])[:max_det]
        gb, pb = _xyxy(g), _xyxy(p)
        ga, pa = _area(gb), _area(pb)
        g_ign = (ga < lo) | (ga >= hi)
        p_out = (pa < lo) | (pa >= hi)
        s = np.array([d["conf"] for d in p], dtype=float)
        tp, ign, order, tp_iou = match_image(gb, g_ign, pb, p_out, s, iou_thrs)
        all_scores.append(s[order])
        all_iou.append(tp_iou)
        all_tp.append(tp)
        all_ign.append(ign)
        n_gt += int((~g_ign).sum())
        img_label.append(len(g) > 0)
        img_score.append(s.max() if len(s) else 0.0)
    scores = np.concatenate(all_scores) if all_scores else np.zeros(0)
    tp = np.concatenate(all_tp, 1) if all_tp else np.zeros((len(iou_thrs), 0), bool)
    ign = np.concatenate(all_ign, 1) if all_ign else np.zeros((len(iou_thrs), 0), bool)
    tp_iou = np.concatenate(all_iou) if all_iou else np.zeros(0)
    return scores, tp, ign, n_gt, np.array(img_label), np.array(img_score), tp_iou


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = labels.sum(), (~labels).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = np.empty(len(scores))
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    r = np.arange(1, len(s) + 1, dtype=float)
    # average ranks for ties
    _, start, counts = np.unique(s, return_index=True, return_counts=True)
    for st, c in zip(start, counts):
        r[st:st + c] = r[st:st + c].mean()
    ranks[order] = r
    return float((ranks[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def evaluate(ref_json: str | Path | dict, pred_json: str | Path | dict, ref_conf: float = REDWOOD_THRESHOLD,
             categories: tuple[str, ...] = ("1",), max_det: int = 100) -> dict:
    ref_d = ref_json if isinstance(ref_json, dict) else read_md_json(ref_json)
    pred_d = pred_json if isinstance(pred_json, dict) else read_md_json(pred_json)
    ref, pred = md_index(ref_d), md_index(pred_d)
    files = sorted(set(ref) & set(pred))
    missing = len(set(ref) - set(pred))
    out = {"n_images": len(files), "n_missing_predictions": missing}
    groups = {MD_CATEGORIES[c]: {c} for c in categories}
    if len(categories) > 1:
        groups["agnostic"] = None
    for gname, cats in groups.items():
        scores, tp, ign, n_gt, img_label, img_score, tp_iou = _collect(ref, pred, files, cats, ref_conf, max_det)
        aps = []
        curve = None
        for t in range(len(IOU_THRS)):
            keep = ~ign[t]
            ap, c = average_precision(scores[keep], tp[t][keep], n_gt)
            aps.append(ap)
            if t == 0:
                curve = c
        r = {"n_gt": n_gt, "AP50": aps[0], "AP75": aps[5], "AP50-95": float(np.nanmean(aps)) if n_gt else float("nan")}
        best_conf = float("nan")
        if curve is not None and len(curve[0]):
            sc, prec, rec = curve
            f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
            i = int(np.argmax(f1))
            best_conf = float(sc[i])
            r.update({"P": float(prec[i]), "R": float(rec[i]), "F1": float(f1[i]), "conf": best_conf})
            hit = tp[0] & ~ign[0] & (scores >= best_conf)
            r["mIoU_TP"] = float(tp_iou[hit].mean()) if hit.any() else float("nan")  # box tightness vs reference
        for bname, rng in SIZE_BUCKETS.items():
            s2, tp2, ign2, n2, _, _, _ = _collect(ref, pred, files, cats, ref_conf, max_det, rng, IOU_THRS[:1])
            keep = ~ign2[0]
            r[f"AP50_{bname}"] = average_precision(s2[keep], tp2[0][keep], n2)[0]
            r[f"n_gt_{bname}"] = n2
        r["img_AUC"] = roc_auc(img_label, img_score)
        if not np.isnan(best_conf):
            r["img_acc"] = float(((img_score >= best_conf) == img_label).mean())
        out[gname] = r
    return out


def compare(ref_json, preds: dict[str, str | Path], **kw):
    """Evaluate several prediction files against one reference; returns a pandas DataFrame (one row per model)."""
    import pandas as pd

    rows = []
    for name, path in preds.items():
        res = evaluate(ref_json, path, **kw)
        info = read_md_json(path).get("info", {})
        for group in [k for k in res if isinstance(res[k], dict)]:
            rows.append({"model": name, "group": group, **res[group], "n_images": res["n_images"],
                         "sec_per_img": (info.get("seconds", float("nan")) / max(info.get("n_images", 1), 1))})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--pred", nargs="+", required=True)
    ap.add_argument("--ref-conf", type=float, default=REDWOOD_THRESHOLD,
                    help="reference boxes below this confidence are dropped (use 0 for human boxes)")
    ap.add_argument("--categories", default="1", help="MD categories, e.g. '1' (animal) or '1,2,3'")
    ap.add_argument("--out", default=None, help="optional .csv")
    a = ap.parse_args()
    df = compare(a.ref, {Path(p).stem: p for p in a.pred}, ref_conf=a.ref_conf,
                 categories=tuple(a.categories.split(",")))
    cols = ["model", "group", "AP50", "AP50-95", "AP50_small", "AP50_medium", "AP50_large", "P", "R", "F1", "conf",
            "img_AUC", "img_acc", "n_gt"]
    print(df[[c for c in cols if c in df]].round(4).to_string(index=False))
    if a.out:
        df.to_csv(a.out, index=False)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
