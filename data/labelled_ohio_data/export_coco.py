#!/usr/bin/env python3
"""Export Ohio Label Studio video boxes as an evaluation dataset."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from ohio_label_studio import SOURCE, describe, video_stream


# Match the category IDs consumed by pruning_quantization/evaluate.py.
CATEGORIES = [{"id": 1, "name": "animal"}, {"id": 2, "name": "person"},
              {"id": 3, "name": "vehicle"}]
BOX_FIELDS = ("x", "y", "width", "height")


def load_clips(exports):
    clips = {}
    for path in exports:
        for task in json.loads(path.read_text()):
            submitted = [
                entry for entry in task.get("annotations", [])
                if not entry.get("was_cancelled") and isinstance(entry.get("result"), list)
            ]
            if not submitted:
                continue
            name = task["data"]["source_video"]
            if name in clips or len(submitted) != 1:
                raise ValueError(f"{name}: expected exactly one submitted annotation")
            clips[name] = submitted[0]["result"]
    if not clips:
        raise ValueError("No submitted video annotations found")
    return clips


def track_boxes(sequence, frame_count, frame_base):
    keys = sorted((key for key in sequence if not key.get("auto")), key=lambda key: key["frame"])
    indices = [key["frame"] - frame_base for key in keys]
    if len(set(indices)) != len(indices) or any(not 0 <= i < frame_count for i in indices):
        raise ValueError("Duplicate or out-of-range video keyframe; check --label-studio-frame-base")
    for index, (frame, key) in enumerate(zip(indices, keys)):
        if key.get("rotation", 0):
            raise ValueError("Rotated rectangles are unsupported by this exporter")
        box = [key[field] for field in BOX_FIELDS]
        yield frame, box
        if not key.get("enabled", True):
            continue
        if index + 1 == len(keys):
            for between in range(frame + 1, frame_count):
                yield between, box
            continue
        next_frame, next_key = indices[index + 1], keys[index + 1]
        for between in range(frame + 1, next_frame):
            fraction = (between - frame) / (next_frame - frame)
            yield between, [
                value + fraction * (next_key[field] - value)
                for field, value in zip(BOX_FIELDS, box)
            ]


def pixel_box(box, width, height):
    x, y, w, h = box
    left = min(width, max(0, x * width / 100))
    top = min(height, max(0, y * height / 100))
    right = min(width, max(0, (x + w) * width / 100))
    bottom = min(height, max(0, (y + h) * height / 100))
    return [left, top, right - left, bottom - top]


def export_dataset(exports, output, frame_base, annotations_only=False):
    clips = load_clips(exports)
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    source_root = SOURCE.resolve()
    coco = {"info": {"description": "Ohio zebra bounding boxes"},
            "images": [], "annotations": [], "categories": CATEGORIES}
    with TemporaryDirectory(dir=output.parent) as scratch:
        dataset = Path(scratch) / "dataset"
        for name, results in sorted(clips.items()):
            relative = Path(name)
            source = (source_root / relative).resolve()
            if not source.is_relative_to(source_root) or not source.is_file():
                raise ValueError(f"Source video is missing or outside the Ohio data: {name}")
            stream = video_stream(source)
            width, height, frame_count = (int(stream[key]) for key in ("width", "height", "nb_frames"))
            metadata = describe(relative)
            boxes = defaultdict(list)
            for result in results:
                if result["type"].lower() != "videorectangle":
                    continue
                value = result["value"]
                if value.get("labels") != ["Zebra"]:
                    raise ValueError(f"{name}: expected a Zebra label on every rectangle track")
                for frame, box in track_boxes(value["sequence"], frame_count, frame_base):
                    bbox = pixel_box(box, width, height)
                    if bbox[2] <= 0 or bbox[3] <= 0:
                        raise ValueError(f"{name}: empty box on frame {frame}")
                    boxes[frame].append(bbox)

            folder = Path("images") / metadata["lens"] / relative.with_suffix("")
            if not annotations_only:
                destination = dataset / folder
                destination.mkdir(parents=True)
                print(f"Extracting {frame_count} frames from {name}", flush=True)
                subprocess.run(
                    ["ffmpeg", "-nostdin", "-loglevel", "error", "-xerror", "-threads", "4",
                     "-noautorotate", "-i", str(source), "-map", "0:v:0", "-fps_mode", "passthrough",
                     "-q:v", "2", "-start_number", "0", str(destination / "frame%06d.jpg")],
                    check=True,
                )
                if len(list(destination.glob("frame*.jpg"))) != frame_count:
                    raise ValueError(f"{name}: extracted frame count differs from the source")
            for frame in range(frame_count):
                image_id = len(coco["images"]) + 1
                coco["images"].append({
                    "id": image_id,
                    "file_name": (folder / f"frame{frame:06d}.jpg").as_posix(),
                    "width": width, "height": height, "frame_index": frame,
                    "source_video": name, "group": metadata["sighting"], "label_source": "human",
                    "lens": metadata["lens"], "distance_ranges_m": metadata["distance_ranges_m"],
                })
                for bbox in boxes[frame]:
                    coco["annotations"].append({
                        "id": len(coco["annotations"]) + 1, "image_id": image_id,
                        "category_id": 1, "species": "zebra", "bbox": bbox,
                        "area": bbox[2] * bbox[3], "iscrowd": 0,
                    })
        dataset.mkdir(exist_ok=True)
        (dataset / "coco.json").write_text(json.dumps(coco, allow_nan=False) + "\n")
        dataset.rename(output)
    print(f"{output}: {len(coco['images'])} frames and {len(coco['annotations'])} boxes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path, nargs="+", help="Full JSON exports from Label Studio")
    parser.add_argument("--output", type=Path, required=True, help="New dataset directory")
    parser.add_argument("--label-studio-frame-base", type=int, choices=(0, 1), default=1)
    parser.add_argument("--annotations-only", action="store_true", help="Write COCO JSON without extracting JPEGs")
    args = parser.parse_args()
    try:
        export_dataset(args.exports, args.output, args.label_studio_frame_base, args.annotations_only)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
