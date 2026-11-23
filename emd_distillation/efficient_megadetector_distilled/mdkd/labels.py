"""Build one ultralytics (YOLO) dataset from one or more image folders labelled by MD-format JSON files.

Each source is an image folder, the MD-format JSON that labels it (teacher detections or human boxes) and a
splits.json ({relative file: "train" | "val" | "test"}). Images are not copied: <out>/images/<source> is a symlink
to the source folder, labels go to <out>/labels/<source>/, and the image lists only contain images present in the
JSON (images the teacher failed on are left out instead of becoming empty backgrounds).

Written lists: train.txt and val.txt (all sources together) and test_<source>.txt (one per source), plus data.yaml
(train/val) and data_test_<source>.yaml (for ultralytics model.val on one test set).
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import yaml

from .common import MD_CATEGORIES, YOLO_NAMES, md_index, read_md_json, read_splits


def _link(link: Path, target: Path) -> None:
    if link.is_symlink() and (Path(os.readlink(link)) != target or not link.exists()):
        link.unlink()
    if not link.exists():
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target, target_is_directory=True)


def yolo_lines(dets: list[dict], conf: float, categories=tuple(MD_CATEGORIES), min_size: float = 0.0) -> list[str]:
    """MD detections -> YOLO label lines 'cls cx cy w h' (class = MD category - 1)."""
    lines = []
    for d in dets:
        if d["conf"] < conf or d["category"] not in categories:
            continue
        x, y, w, h = d["bbox"]
        x0, y0 = max(x, 0.0), max(y, 0.0)
        x1, y1 = min(x + w, 1.0), min(y + h, 1.0)
        w, h = x1 - x0, y1 - y0
        if w <= min_size or h <= min_size:
            continue
        lines.append(f"{int(d['category']) - 1} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {w:.6f} {h:.6f}")
    return lines


def build_dataset(sources: list[dict], out_root: str | Path, conf: float = 0.3,
                  categories: tuple[str, ...] = tuple(MD_CATEGORIES), min_size: float = 0.0) -> Path:
    """sources: [{"name": "gzcd", "images": dir, "labels": md.json, "splits": splits.json or dict}, ...].

    Returns the path of data.yaml (train = all sources' train splits, val = all sources' val splits).
    """
    out_root = Path(out_root).resolve()
    lists: dict[str, list[str]] = {}
    for src in sources:
        name, images = src["name"], Path(src["images"]).resolve()
        splits = src["splits"] if isinstance(src["splits"], dict) else read_splits(src["splits"])
        index = md_index(read_md_json(src["labels"]))
        _link(out_root / "images" / name, images)
        stats = Counter()
        for rel, split in sorted(splits.items()):
            if rel not in index:
                stats["not_in_json"] += 1
                continue
            if not (images / rel).exists():
                stats["missing_image"] += 1
                continue
            lines = yolo_lines(index[rel], conf, categories, min_size)
            label = (out_root / "labels" / name / rel).with_suffix(".txt")
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("\n".join(lines) + ("\n" if lines else ""))
            path = str(out_root / "images" / name / rel)
            lists.setdefault(split if split in {"train", "val"} else f"{split}_{name}", []).append(path)
            stats[f"{split}_images"] += 1
            stats[f"{split}_boxes"] += len(lines)
        print(f"{name}: " + ", ".join(f"{k}={v}" for k, v in sorted(stats.items())))

    out_root.mkdir(parents=True, exist_ok=True)
    for split, files in lists.items():
        (out_root / f"{split}.txt").write_text("\n".join(files) + "\n")
    base = {"path": str(out_root), "names": dict(YOLO_NAMES)}
    data = {**base, "train": "train.txt", "val": "val.txt" if "val" in lists else "train.txt"}
    (out_root / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    for split in lists:
        if split.startswith("test_"):
            (out_root / f"data_{split}.yaml").write_text(
                yaml.safe_dump({**base, "train": f"{split}.txt", "val": f"{split}.txt"}, sort_keys=False))
    print(f"dataset {out_root}: " + ", ".join(f"{k}={len(v)}" for k, v in sorted(lists.items())))
    return out_root / "data.yaml"
