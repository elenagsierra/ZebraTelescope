"""Convert the repository's per-frame Redwood detections to editable video tracks."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "experiments/0-preliminary-run-of-base-model-on-Ohio-videos"
VERSION = "MegaDetector v1000.0.0 Redwood (animal >= 0.30)"
FIELDS = ("x", "y", "width", "height")


def overlap(a, b):
    x, y = np.maximum(a[:2], b[:2])
    right, bottom = np.minimum(a[:2] + a[2:], b[:2] + b[2:])
    intersection = max(0, right - x) * max(0, bottom - y)
    return intersection / (a[2] * a[3] + b[2] * b[3] - intersection)


def match_tracks(images, animal):
    tracks = []
    active = []
    for frame, image in enumerate(images, 1):
        if image.get("failure") or image["frame_number"] != frame - 1:
            raise ValueError(f"Missing or failed inference at frame {frame}")
        boxes = [np.asarray(d["bbox"]) * 100 for d in image["detections"]
                 if d["category"] == animal and d["conf"] >= 0.30]
        active = [i for i in active if frame - tracks[i][-1][0] <= 8]
        assigned = {}
        if active and boxes:
            scores = np.array([[overlap(tracks[i][-1][1], b) for b in boxes] for i in active])
            scores[scores < 0.25] = 0
            rows, cols = linear_sum_assignment(scores, maximize=True)
            assigned = {col: active[row] for row, col in zip(rows, cols) if scores[row, col]}
        for index, box in enumerate(boxes):
            if index not in assigned:
                assigned[index] = len(tracks)
                active.append(len(tracks))
                tracks.append([])
            tracks[assigned[index]].append((frame, box))
    return tracks


def keyframes(run):
    # Keep interpolated geometry within 0.15 percentage points per coordinate.
    boxes = np.array([box for _, box in run])
    keep = {0, len(run) - 1}
    pending = [(0, len(run) - 1)]
    while pending:
        start, end = pending.pop()
        if end <= start + 1:
            continue
        fractions = np.arange(1, end - start)[:, None] / (end - start)
        approx = boxes[start] + fractions * (boxes[end] - boxes[start])
        errors = np.abs(boxes[start + 1:end] - approx).max(axis=1)
        worst = errors.argmax()
        if errors[worst] > 0.15:
            middle = start + 1 + int(worst)
            keep.add(middle)
            pending.extend([(start, middle), (middle, end)])
    return [run[i] for i in sorted(keep)]


def video_result(index, track, count):
    sequence = []
    start = 0
    for end, (frame, box) in enumerate(track):
        if end + 1 < len(track) and track[end + 1][0] == frame + 1:
            continue
        for f, geometry in keyframes(track[start:end + 1]):
            sequence.append(dict(zip(FIELDS, geometry.round(5)), frame=f, time=f / 30,
                                 rotation=0, enabled=True))
        # Label Studio's disabled key is the last visible frame of a segment.
        if frame < count:
            sequence[-1]["enabled"] = False
        start = end + 1
    return {"id": f"md{index:06d}", "type": "videorectangle", "from_name": "box",
            "to_name": "video", "value": {"labels": ["Zebra"], "framesCount": count,
            "duration": count / 30, "sequence": sequence}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for predictions keyed by source video")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for task in json.loads((HERE / "tasks/LONG.json").read_text()):
        data = task["data"]
        name = Path(data["source_video"])
        raw = json.loads((RUN / name.with_suffix(".detections.json")).read_text())
        count = data["frame_count"]
        if raw["info"]["detector"] != "md_v1000.0.0-redwood.pt" or len(raw["images"]) != count:
            raise ValueError(f"Unexpected model or frame count for {name}")
        animal, = [key for key, label in raw["detection_categories"].items() if label == "animal"]
        tracks = match_tracks(raw["images"], animal)
        results = [video_result(i, track, count) for i, track in enumerate(tracks)]
        target = args.output / name.with_suffix(".json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"model_version": VERSION, "result": results}, separators=(",", ":")))
        print(name.stem, count, sum(map(len, tracks)), len(tracks), flush=True)


if __name__ == "__main__":
    main()
