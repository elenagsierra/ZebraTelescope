"""Accuracy using MegaDetector's pipeline.

Every model runs through MegaDetector's PTDetector in "default" mode (NMS IoU 0.6). One COCOeval matching pass gives every
metric, and bootstrap resamples reuse its per-image matches.
"""

import contextlib
import io

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ANIMAL = 1
MD_MODE = "default"
MAP_CONF, PR_CONF = 0.001, 0.3
AREAS = {"all": [0, 1e10], "tiny": [0, 32**2], "small": [32**2, 96**2], "medium": [96**2, 256**2], "large": [256**2, 1e10]}  # box area, px²
BATCH, N_BOOT = 8, 1000


def md_detector(model, image_size, device="cpu", half=False):
    """
    MegaDetector's PTDetector around an in-memory model.
    :param model: module whose forward(x, augment=False)[0] gives YOLOv5-layout predictions, with a `stride` attribute
    """
    from megadetector.detection import pytorch_detector as pd

    pd._initialize_yolo_imports("yolov5")
    det = pd.PTDetector.__new__(pd.PTDetector)
    det.model, det.device, det.half_precision = model.eval(), str(device), half
    det.model_metadata, det.default_image_size, det.printed_image_size_warning = {"image_size": image_size}, image_size, True
    det.compatibility_mode, det.use_model_native_classes = MD_MODE, False
    det.letterbox_stride = int(torch.as_tensor(model.stride).max())
    return det


def load_md_detector(path, device="cpu"):
    """MegaDetector's own detector for a model file."""
    from megadetector.detection.run_detector import load_detector

    return load_detector(str(path), detector_options={"device": str(device), "compatibility_mode": MD_MODE})


def preprocess_md(image_paths, model, image_size):
    """
    Resize and letterbox images once, for predict to reuse.
    :param model: a model, or MegaDetector's detector of one (cedar, larch, sorrel)
    """
    from megadetector.visualization.visualization_utils import load_image

    det = model if hasattr(model, "preprocess_image") else md_detector(model, image_size)
    return [det.preprocess_image(load_image(p), image_id=p, image_size=image_size) | {"img_original_pil": None} for p in image_paths]


def preprocess(image_paths, model, image_size, device="cpu"):
    """Images as MegaDetector feeds them to the model: (1, 3, H, W) tensors in [0, 1]."""
    return [
        torch.from_numpy(np.ascontiguousarray(d["img_processed"].transpose(2, 0, 1)))[None].float().div(255).to(device)
        for d in preprocess_md(image_paths, model, image_size)
    ]


@torch.no_grad()
def predict(detector, images, image_size, conf=MAP_CONF):
    """
    :param images: image paths, or images from preprocess_md
    :return: MegaDetector results, in input order
    """
    from megadetector.visualization.visualization_utils import load_image

    results = []
    for i in range(0, len(images), BATCH):
        batch = images[i : i + BATCH]
        if isinstance(batch[0], str):
            out = detector.generate_detections_one_batch(
                [load_image(p) for p in batch], batch, detection_threshold=conf, image_size=image_size
            )
        else:
            out = detector.generate_detections_one_batch(batch, detection_threshold=conf, image_size=image_size)
        failed = [r for r in out if r.get("failure")]
        if failed:
            raise RuntimeError(f"MegaDetector failed on {failed[0]['file']}: {failed[0]['failure']}")
        results += out
    return results


def to_coco_results(md_results, images):
    """MegaDetector results → COCO results (pixel boxes)."""
    out = []
    for r, img in zip(md_results, images):
        w, h = img["width"], img["height"]
        for d in r["detections"]:
            x, y, bw, bh = d["bbox"]
            out.append(
                {"image_id": img["id"], "category_id": int(d["category"]), "bbox": [x * w, y * h, bw * w, bh * h], "score": d["conf"]}
            )
    return out


def _quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


def coco_eval_images(gt_dict, results, areas=AREAS):
    """
    One COCOeval matching pass for animals, over all boxes and each size bin. A detection that covers an ignore region
    (iscrowd = 1) by ≥ 50% doesn't count.
    :return: {area name: {image_id: evalImg or None}}
    """
    gt = COCO()
    gt.dataset = gt_dict
    _quiet(gt.createIndex)
    ids = sorted(gt.getImgIds())
    if results:
        dt = _quiet(gt.loadRes, results)
    else:  # loadRes rejects an empty list
        dt = COCO()
        dt.dataset = {"images": gt_dict["images"], "annotations": [], "categories": gt_dict["categories"]}
        _quiet(dt.createIndex)
    ev = COCOeval(gt, dt, "bbox")
    ev.params.catIds, ev.params.imgIds = [ANIMAL], ids
    ev.params.areaRng, ev.params.areaRngLbl = list(areas.values()), list(areas)
    _quiet(ev.evaluate)
    n = len(ids)  # evalImgs are ordered by area, then image
    return {name: dict(zip(ids, ev.evalImgs[k * n : (k + 1) * n])) for k, name in enumerate(areas)}


def detections(eval_imgs, image_ids):
    """
    All-area detections sorted as COCOeval.accumulate sorts them.
    :return: (image index of each detection, TP (iou thresholds, N), FP (iou thresholds, N), ground-truth boxes per image)
    """
    E = [eval_imgs[i] for i in image_ids]
    n_gt = np.array([0 if e is None else np.count_nonzero(e["gtIgnore"] == 0) for e in E], float)
    kept = [(k, e) for k, e in enumerate(E) if e is not None and len(e["dtScores"])]
    if not kept:
        return np.zeros(0, int), np.zeros((10, 0), bool), np.zeros((10, 0), bool), n_gt
    image = np.concatenate([np.full(len(e["dtScores"]), k) for k, e in kept])
    order = np.argsort(-np.concatenate([e["dtScores"] for _, e in kept]), kind="mergesort")
    matched = np.concatenate([e["dtMatches"] for _, e in kept], axis=1)[:, order] > 0
    ignored = np.concatenate([e["dtIgnore"] for _, e in kept], axis=1)[:, order].astype(bool)
    return image[order], matched & ~ignored, ~matched & ~ignored, n_gt


def average_precision(weights, image, tp, fp, n_gt):
    """
    COCOeval.accumulate for many resamples at once.
    :param weights: (resamples, images) count of each image in each resample
    :return: (mAP@[.5:.95], AP50) per resample; NaN without ground truth
    """
    total_gt = weights @ n_gt
    m_ap, ap50 = np.full(len(weights), np.nan), np.full(len(weights), np.nan)
    has_gt = total_gt > 0
    m_ap[has_gt], ap50[has_gt] = 0.0, 0.0
    if not len(image):
        return m_ap, ap50
    thresholds = np.linspace(0, 1, 101)
    chunk = max(1, int(2e7 // tp.size))  # bounds memory
    for start in range(0, len(weights), chunk):
        rows = np.arange(start, min(start + chunk, len(weights)))
        w = weights[rows][:, None, image]
        t, f = np.cumsum(w * tp, axis=2), np.cumsum(w * fp, axis=2)
        precision = np.flip(np.maximum.accumulate(np.flip(t / np.maximum(t + f, np.spacing(1)), 2), 2), 2)
        recall = t / np.maximum(total_gt[rows], 1)[:, None, None]
        idx = np.stack([[np.searchsorted(r, thresholds, side="left") for r in rr] for rr in recall])
        at = np.take_along_axis(precision, np.minimum(idx, precision.shape[2] - 1), axis=2)
        ap = np.where(idx < precision.shape[2], at, 0).mean(axis=2)  # (resamples, iou thresholds)
        keep = has_gt[rows]
        m_ap[rows[keep]], ap50[rows[keep]] = ap[keep].mean(axis=1), ap[keep, 0]
    return m_ap, ap50


def pr_counts(eval_imgs, image_ids):
    """
    Per-image counts for precision and recall at IoU 0.5 and confidence 0.3. Matching is greedy by score, so filtering
    by confidence afterwards gives the same matches.
    :return: (images, 3, areas): ground-truth boxes, matched detections, counted detections
    """
    counts = np.zeros((len(image_ids), 3, len(AREAS)))
    for k, i in enumerate(image_ids):
        for j, name in enumerate(AREAS):
            e = eval_imgs[name][i]
            if e is not None:
                counted = (np.asarray(e["dtScores"]) >= PR_CONF) & ~e["dtIgnore"][0].astype(bool)
                matched = np.count_nonzero(e["dtMatches"][0][counted])
                counts[k, :, j] = np.count_nonzero(e["gtIgnore"] == 0), matched, np.count_nonzero(counted)
    return counts


def bootstrap_weights(groups, image_ids, n_boot=N_BOOT, seed=0):
    """
    :param groups: {image_id: split group}
    :return: (n_boot, images) count of each image when resampling groups with replacement
    """
    names = sorted(set(groups.values()))
    group_index = {g: k for k, g in enumerate(names)}
    draws = np.random.default_rng(seed).integers(0, len(names), (n_boot, len(names)))
    drawn = np.zeros((n_boot, len(names)))
    np.add.at(drawn, (np.arange(n_boot)[:, None], draws), 1)
    return drawn[:, [group_index[groups[i]] for i in image_ids]]


def _metrics(weights, dets, counts):
    """:return: {metric: value per row of `weights`}"""
    m_ap, ap50 = average_precision(weights, *dets)
    n_gt, matched, n_det = np.moveaxis(np.tensordot(weights, counts, axes=1), 1, 0)
    out = {"mAP": m_ap, "AP50": ap50}
    with np.errstate(invalid="ignore", divide="ignore"):
        for j, name in enumerate(AREAS):
            out[f"precision_{name}"] = np.where(n_det[:, j] > 0, matched[:, j] / n_det[:, j], np.nan)
            out[f"recall_{name}"] = np.where(n_gt[:, j] > 0, matched[:, j] / n_gt[:, j], np.nan)
    return out


def score(gt_dict, results, groups, n_boot=N_BOOT):
    """
    Accuracy metrics, with 95% bootstrap intervals (`_lo`, `_hi`) when n_boot > 0.
    :param n_boot: resamples for the intervals; None gives every metric without intervals, 0 only mAP and AP50 (for
        sensitivity scans)
    """
    eval_imgs = coco_eval_images(gt_dict, results, AREAS if n_boot != 0 else {"all": AREAS["all"]})
    ids = sorted(eval_imgs["all"])
    dets = detections(eval_imgs["all"], ids)
    if n_boot == 0:
        m_ap, ap50 = average_precision(np.ones((1, len(ids))), *dets)
        return {"mAP": float(m_ap[0]), "AP50": float(ap50[0])}
    weights = np.ones((1, len(ids)))
    if n_boot:
        weights = np.vstack([weights, bootstrap_weights(groups, ids, n_boot)])
    metrics = _metrics(weights, dets, pr_counts(eval_imgs, ids))
    out = {k: float(v[0]) for k, v in metrics.items()}
    for k, v in metrics.items() if n_boot else ():
        boots = v[1:][~np.isnan(v[1:])]
        out[f"{k}_lo"], out[f"{k}_hi"] = np.percentile(boots, [2.5, 97.5]) if len(boots) else (float("nan"), float("nan"))
    return out


def evaluate(detector, eval_set, image_size, n_boot=N_BOOT, images=None):
    """
    Predict on a dataset.EvalSet and score it.
    :param images: the eval set already preprocessed by preprocess_md
    """
    md = predict(detector, images or [eval_set.path(i) for i in eval_set.coco["images"]], image_size)
    return score(eval_set.coco, to_coco_results(md, eval_set.coco["images"]), eval_set.groups, n_boot)
