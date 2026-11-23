"""
Example frames for each box-size bucket (tiny, small, medium, large; the evaluation's AREAS on the stored 1280 px frames)
from the telescope test sets, with a .tflite's detections drawn (confidence >= 0.3, the precision and recall threshold).
For each bucket: frames whose labelled zebras all fall in that bucket, the best match per clip (zebra size nearest the
bucket's typical size), from up to N_CANDIDATES clips; with --detected, the first frame per clip (of up to N tried, at
least --stride frames apart) where every zebra is found. Each is cropped around its zebras at 16:9, with more margin for
smaller buckets so tiny zebras stay small in the panel. Clips are searched in parallel, one process each. Writes
size_examples/<bucket>_<k>.png and a numbered contact sheet per bucket; reads the frames, so run it where they are.

From src/figures:
    python size_examples.py [--arch redwood_960_p40] [--precision int8]
    python size_examples.py --buckets tiny --detected 100     # tiny frames where every zebra is detected
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "device_benchmark"), str(HERE.parent / "pruning_quantization")]
import checkpoints
import dataset
import eval_tflite
import evaluate
import export

BOX_COLOR = "#22C55E"  # Label Studio's Zebra label green, as in frame_detections.py
EVAL_SETS = ("test_telescope", "test_telescope_long")
# bucket: (box side range in px on the stored frame, typical side, crop width as a multiple of the frame's median zebra side)
BUCKETS = {"tiny": ((0, 32), 16, 25), "small": ((32, 96), 60, 8), "medium": ((96, 256), 160, 4), "large": ((256, 1e9), 400, 2.2)}
N_CANDIDATES = 4
PANEL = (960, 540)
_worker = {}  # each process's model, loaded once by init_worker


def candidates():
    """
    {bucket: [[(frame path, image, its boxes), ...] per clip]}: per bucket, each clip's frames whose zebras are all in the
    bucket, nearest the bucket's typical size first, clips ordered by their best frame.
    """
    frames = defaultdict(lambda: defaultdict(list))  # bucket -> clip -> [(score, id, path, image, boxes)]
    for name in EVAL_SETS:
        es = dataset.load_eval_set(dataset.DATA_DIR, name)
        boxes = defaultdict(list)
        for a in es.coco["annotations"]:
            if not a["iscrowd"]:
                boxes[a["image_id"]].append(a["bbox"])
        for img in es.coco["images"]:
            sides = [np.sqrt(w * h) for *_, w, h in boxes[img["id"]]]
            for bucket, ((lo, hi), typical, _) in BUCKETS.items():
                if sides and all(lo <= s < hi for s in sides):
                    score = abs(np.log(np.median(sides) / typical))
                    frames[bucket][img["source_video"]].append((score, img["id"], es.path(img), img, boxes[img["id"]]))
    ranked = {}
    for bucket, clips in frames.items():
        per_clip = [[f[2:] for f in sorted(fs, key=lambda f: f[:2])] for fs in clips.values()]
        ranked[bucket] = sorted(
            per_clip, key=lambda fs: abs(np.log(np.median([np.sqrt(w * h) for *_, w, h in fs[0][2]]) / BUCKETS[bucket][1]))
        )
    return ranked


def iou(a, b):
    """IoU of two [x, y, w, h] boxes."""
    w = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    h = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h)


def all_found(gt, detections, size):
    """Whether every labelled box has a detection (confidence >= 0.3 already) overlapping it at IoU >= 0.5."""
    found = [[x * size[0], y * size[1], w * size[0], h * size[1]] for x, y, w, h in (d["bbox"] for d in detections)]
    return all(any(iou(g, d) >= 0.5 for d in found) for g in gt)


def init_worker(arch_name, precision, threads):
    """Load the .tflite (run in LiteRT as in eval_tflite.py) and MegaDetector's preprocessing once per process."""
    arch = {x.name: x for x in export.architectures()}[arch_name]
    path = eval_tflite.HERE / "models" / f"{arch.name}_{precision}.tflite"
    info = json.loads(path.with_suffix(".json").read_text())
    _, detector = export.load_float(arch, checkpoints.MODELS_DIR, "cpu")
    model = eval_tflite.with_model(detector, eval_tflite.TFLiteModel(path, info, num_threads=threads))
    model.device = "cpu"
    _worker.update(arch=arch, info=info, detector=detector, model=model)


def detect(path):
    w = _worker
    images = eval_tflite.Preprocessed(w["detector"], [path], w["arch"].img, w["info"]["input_shape"][2:])
    return evaluate.predict(w["model"], images, w["arch"].img, conf=evaluate.PR_CONF)[0]


def search(frames, tries, stride):
    """
    One clip's frame to show: its best frame (tries 0), or the first of up to `tries` frames, at least `stride` frames
    apart, where every zebra is detected (None if none is).
    :return: (frame path, image, its boxes, detections) or None
    """
    taken = []
    for path, img, gt in frames:
        if any(abs(img["frame_index"] - t) < stride for t in taken):
            continue
        taken.append(img["frame_index"])
        result = detect(path)
        if not tries or all_found(gt, result["detections"], (img["width"], img["height"])):
            return path, img, gt, result
        if len(taken) >= tries:
            return None
    return None


def crop_box(boxes, factor, size):
    """
    A 16:9 crop centred on the boxes, `factor` times their median side wide (so a zebra keeps the same share of the panel
    whatever the frame), widened to keep every box inside, and kept inside the frame.
    """
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    side = np.median([np.sqrt(b[2] * b[3]) for b in boxes])
    w = min(size[0], max(side * factor, (x1 - x0) * 1.2, (y1 - y0) * 1.2 * 16 / 9))
    h = w * 9 / 16
    if h > size[1]:
        h, w = size[1], size[1] * 16 / 9
    cx = min(max((x0 + x1) / 2, w / 2), size[0] - w / 2)
    cy = min(max((y0 + y1) / 2, h / 2), size[1] - h / 2)
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def panel(bucket, path, gt, result, font):
    """The frame cropped around its zebras, resized to PANEL, with the detections drawn."""
    frame = Image.open(path).convert("RGB")
    left, top, right, bottom = crop_box(gt, BUCKETS[bucket][2], frame.size)
    out = frame.crop((round(left), round(top), round(right), round(bottom))).resize(PANEL, Image.Resampling.LANCZOS)
    scale = PANEL[0] / (right - left)
    draw = ImageDraw.Draw(out)
    for d in result["detections"]:  # normalized [x, y, w, h] on the frame → panel pixels
        x, y, w, h = d["bbox"]
        box = [(x * frame.width - left) * scale, (y * frame.height - top) * scale]
        box += [box[0] + w * frame.width * scale, box[1] + h * frame.height * scale]
        draw.rectangle(box, outline=BOX_COLOR, width=3)
        draw.text((box[0], box[1] - 2), f"{d['conf']:.2f}", fill=BOX_COLOR, font=font, anchor="lb")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", default="redwood_960_p40", help="an architecture from export.py --list")
    p.add_argument("--precision", default="int8", choices=["fp32", "int8"])
    p.add_argument("--out", type=Path, default=HERE / "size_examples")
    p.add_argument("--buckets", default=",".join(BUCKETS), help="comma-separated buckets to render")
    p.add_argument(
        "--detected", type=int, default=0, metavar="N", help="per clip, try up to N frames for one where every zebra is detected"
    )
    p.add_argument("--stride", type=int, default=30, help="with --detected, frames tried in a clip are at least this many apart")
    a = p.parse_args()

    font = ImageFont.load_default(size=PANEL[1] // 22)
    a.out.mkdir(parents=True, exist_ok=True)
    ranked = candidates()
    cpus = len(os.sched_getaffinity(0))
    for bucket in a.buckets.split(","):
        clips = ranked[bucket]
        workers = min(len(clips), max(1, cpus // 4))  # 4 LiteRT threads each
        with ProcessPoolExecutor(workers, initializer=init_worker, initargs=(a.arch, a.precision, max(1, cpus // workers))) as pool:
            found = pool.map(search, clips, repeat(a.detected), repeat(a.stride))
            chosen = [f for f in found if f][:N_CANDIDATES]
        if not chosen:
            print(f"{bucket}: no frame found; try a larger --detected")
            continue
        panels = []
        for k, (path, img, gt, result) in enumerate(chosen, 1):
            panels.append(panel(bucket, path, gt, result, font))
            panels[-1].save(a.out / f"{bucket}_{k}.png")
            sides = [np.sqrt(w * h) for *_, w, h in gt]
            print(
                f"{bucket}_{k}: {img['file_name']} ({img['group']}), {len(gt)} zebras, median side {np.median(sides):.0f} px, {len(result['detections'])} detections"
            )
        sheet = Image.new("RGB", (PANEL[0] * len(panels), PANEL[1] + 60), "white")
        draw = ImageDraw.Draw(sheet)
        for k, image in enumerate(panels):
            sheet.paste(image, (k * PANEL[0], 0))
            draw.text((k * PANEL[0] + PANEL[0] // 2, PANEL[1] + 30), f"{bucket} {k + 1}", fill="black", font=font, anchor="mm")
        sheet.save(a.out / f"{bucket}_sheet.png")
    print(f"saved in {a.out}")


if __name__ == "__main__":
    main()
