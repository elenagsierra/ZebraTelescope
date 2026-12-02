"""Shared helpers: MegaDetector weights, MD-format JSON files, image loading and letterboxing.

MD-format ("MegaDetector batch output") JSON, used for every detection file in this project:

    {
      "info": {...},
      "detection_categories": {"1": "animal", "2": "person", "3": "vehicle"},
      "images": [
        {"file": "relative/path.jpg",
         "detections": [{"category": "1", "conf": 0.93, "bbox": [x, y, w, h]}]}   # bbox normalized, top-left x/y
      ]
    }

The YOLO class index of every model in this project is MD category - 1 (0 animal, 1 person, 2 vehicle).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

# --------------------------------------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------------------------------------

MD_CATEGORIES = {"1": "animal", "2": "person", "3": "vehicle"}
YOLO_NAMES = {0: "animal", 1: "person", 2: "vehicle"}
NAME_TO_MD = {v: k for k, v in MD_CATEGORIES.items()}

MD_RELEASE_URL = "https://github.com/agentmorris/MegaDetector/releases/download/v1000.0/md_v1000.0.0-{}.pt"

# name -> (code base, native input size on the long side, letterbox stride)
#   yolov5      : loaded with the YOLOv5 code base (MDv1000-redwood is YOLOv5x6, spruce is YOLOv5s)
#   ultralytics : loaded with the ultralytics package (larch is YOLO11L, sorrel is YOLO11s)
#   cedar (YOLOv9c) needs the yolov9 code base and is not supported here; run it with the official
#   `megadetector` package and evaluate its JSON with mdkd.evaluate.
MD_MODELS = {
    "redwood": ("yolov5", 1280, 64),
    "spruce": ("yolov5", 640, 32),
    "larch": ("ultralytics", 640, 32),
    "sorrel": ("ultralytics", 960, 32),
}
# Typical detection threshold recommended for MDv1000-redwood (megadetector/detection/run_detector.py).
REDWOOD_THRESHOLD = 0.3

# YOLOv5 code base pinned to the commit this project was written against. It requires ultralytics>=8.4.224,
# which matches the ultralytics version pinned for training.
YOLOV5_REPO = "https://github.com/ultralytics/yolov5"
YOLOV5_COMMIT = "ab5c55a1580ab410261c36d9be4dd95e0d80f3d5"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# --------------------------------------------------------------------------------------------------------------------
# Weights and third-party code
# --------------------------------------------------------------------------------------------------------------------


def download(url: str, dest: str | Path, chunk: int = 1 << 20) -> Path:
    """Download a URL to dest (skipped when dest already exists)."""
    import requests

    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for block in r.iter_content(chunk):
                f.write(block)
    tmp.rename(dest)
    return dest


def md_weights(name: str, weights_dir: str | Path = "weights") -> Path:
    """Return the local path of an MDv1000 checkpoint, downloading it from the MegaDetector release if needed."""
    name = name.lower().replace("mdv1000-", "").replace("md1000-", "")
    if name not in MD_MODELS and name != "cedar":
        raise ValueError(f"unknown MegaDetector model '{name}'")
    return download(MD_RELEASE_URL.format(name), Path(weights_dir) / f"md_v1000.0.0-{name}.pt")


def ensure_yolov5(repo_dir: str | Path = "third_party/yolov5") -> Path:
    """Clone the pinned YOLOv5 code base (needed to unpickle MDv1000-redwood/spruce) and put it on sys.path."""
    repo_dir = Path(repo_dir).resolve()
    if not (repo_dir / "models" / "yolo.py").exists():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", YOLOV5_REPO, str(repo_dir)], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "checkout", "-q", YOLOV5_COMMIT], check=True)
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    return repo_dir


# --------------------------------------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------------------------------------


def load_rgb(path: str | Path) -> np.ndarray:
    """Load an image as an RGB uint8 array with its EXIF orientation applied (same as MegaDetector's loader)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return np.asarray(im.convert("RGB"))


def letterbox(im: np.ndarray, new_shape: int = 640, auto: bool = True, scaleup: bool = True, stride: int = 32,
              color=(114, 114, 114)):
    """YOLOv5 letterbox (as used by MegaDetector's 'classic' preprocessing). Returns (image, ratio, (dw, dh))."""
    shape = im.shape[:2]  # h, w
    new = (new_shape, new_shape) if isinstance(new_shape, int) else tuple(new_shape)
    r = min(new[0] / shape[0], new[1] / shape[1])
    if not scaleup:
        r = min(r, 1.0)
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))  # w, h
    dw, dh = new[1] - new_unpad[0], new[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    dw, dh = dw / 2, dh / 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, r, (dw, dh)


def list_images(root: str | Path) -> list[Path]:
    """All image files under root, sorted."""
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXTS)


# --------------------------------------------------------------------------------------------------------------------
# MD-format JSON
# --------------------------------------------------------------------------------------------------------------------


def read_md_json(path: str | Path) -> dict:
    with open(path) as f:
        d = json.load(f)
    d.setdefault("detection_categories", dict(MD_CATEGORIES))
    return d


def write_md_json(images: list[dict], path: str | Path, info: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = {"info": info or {}, "detection_categories": dict(MD_CATEGORIES), "images": images}
    with open(path, "w") as f:
        json.dump(d, f)
    return path


def md_index(d: dict) -> dict[str, list[dict]]:
    """Map file -> list of detections (images that failed to load are dropped)."""
    out = {}
    for im in d["images"]:
        if im.get("failure"):
            continue
        out[im["file"].replace("\\", "/")] = im.get("detections") or []
    return out


def subset_md(src: str | Path | dict, files, out: str | Path) -> Path:
    """Write the images of an MD-format JSON whose file is in `files` (e.g. one test split) to a new JSON."""
    d = src if isinstance(src, dict) else read_md_json(src)
    keep = set(files)
    images = [im for im in d["images"] if im["file"].replace("\\", "/") in keep]
    return write_md_json(images, out, {**d.get("info", {}), "subset_of": str(src) if not isinstance(src, dict) else ""})


# --------------------------------------------------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------------------------------------------------

SPLIT_FRACS = {"test": 0.2, "val": 0.1}  # the rest is train


def stable_hash(seed: int, key: str) -> int:
    return int(hashlib.md5(f"{seed}:{key}".encode()).hexdigest()[:15], 16)


def hash_split(group: str, fracs: dict[str, float] = SPLIT_FRACS, seed: int = 0) -> str:
    """Split by hashing the group (camera site, memory card...): every item of a group lands in the same split."""
    u = stable_hash(seed, group) / float(16**15)
    edge = 0.0
    for split, f in fracs.items():
        edge += f
        if u < edge:
            return split
    return "train"


def split_groups(group_of: dict[str, str], fracs: dict[str, float] = SPLIT_FRACS, seed: int = 0) -> dict[str, str]:
    """Assign whole groups to splits so each split gets ~its fraction of the *items* (greedy, hash order).

    Falls back to an item-level split when there are too few groups to fill every split.
    """
    from collections import defaultdict

    groups = defaultdict(list)
    for item, g in group_of.items():
        groups[str(g)].append(item)
    n = len(group_of)
    target = {s: f * n for s, f in fracs.items()}
    filled = dict.fromkeys(fracs, 0)
    out = {}
    for g in sorted(groups, key=lambda g: stable_hash(seed, g)):
        size, split = len(groups[g]), "train"
        for s in fracs:  # a group goes to the first split that still needs items and that it does not overshoot 2x
            if filled[s] < target[s] and filled[s] + size <= 2 * target[s]:
                split = s
                filled[s] += size
                break
        for item in groups[g]:
            out[item] = split
    if any(filled[s] == 0 for s in fracs if target[s] >= 1):
        out = {item: hash_split(item, fracs, seed) for item in group_of}
    return out


def read_splits(path: str | Path) -> dict[str, str]:
    return json.loads(Path(path).read_text())


def files_in_split(splits: dict[str, str], split: str) -> list[str]:
    return sorted(f for f, s in splits.items() if s == split)
