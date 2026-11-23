"""Prepare the Grévy's Zebra Census Dataset (GZCD, https://huggingface.co/datasets/imageomics/GZCD).

* downloads final_metadata.json and the images (20.4 GB for all 5,802; use --max-images for a subset),
* applies the EXIF orientation and resizes to --max-side on the long side (the teacher runs at 1280, the
  students at 640, so 1280 keeps everything the teacher needs and cuts disk use by ~10x),
* splits train / val / test by memory card (card_id): burst photos from one card never cross splits,
* writes the GZCD census boxes as an MD-format JSON (gt.json), used as human reference on the test split.

Output:
    <out>/images/<uuid>.jpg
    <out>/splits.json     {"<uuid>.jpg": "train" | "val" | "test"}
    <out>/manifest.json   per image: card_id, original size, EXIF orientation
    <out>/gt.json         GZCD boxes in MD format (category 1 animal, 2 person, 3 vehicle), conf = 1.0

    python -m mdkd.gzcd --out data/gzcd --max-images 0      # 0 = all images
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageOps
from tqdm import tqdm

from .common import SPLIT_FRACS, split_groups, write_md_json

REPO = "imageomics/GZCD"
# Category list from the dataset card (ids 0-22), used when the metadata file does not carry its own list.
GZCD_CATEGORIES = [
    "grevy's zebra", "plains zebra", "giraffe_reticulated", "ignore", "bird", "antelope", "impala", "goat",
    "water_buffalo", "person", "gazelle", "lion", "donkey", "domesticated_cow", "rhino_white", "elephant_savanna",
    "horse", "ostrich", "warthog", "car", "rhino_black", "camel", "____",
]


def gzcd_to_md_category(name: str) -> str | None:
    """GZCD category name -> MD category ("1" animal, "2" person, "3" vehicle); None means drop the box."""
    n = name.strip().lower()
    if n in {"ignore", "____", ""}:
        return None
    if n == "person":
        return "2"
    if n in {"car", "truck", "vehicle"}:
        return "3"
    return "1"


def _find_records(obj, key: str, out: list | None = None) -> list[dict]:
    """Collect every dict (anywhere in a JSON tree) that carries `key`.

    The exact layout of final_metadata.json is not documented (flat "images"/"annotations" lists, or annotations
    nested inside images), so the records are found by their fields instead of by their position.
    """
    out = [] if out is None else out
    if isinstance(obj, dict):
        if key in obj:
            out.append(obj)
        for v in obj.values():
            if isinstance(v, (dict, list)):
                _find_records(v, key, out)
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, (dict, list)):
                _find_records(v, key, out)
    return out


_NAME_KEYS = ("name", "species", "label", "category", "supercategory")


def parse_metadata(meta: dict | list):
    """Return (images by uuid, annotations by image uuid, {category id: name}) from final_metadata.json.

    Handles a COCO-style layout ({"categories", "images", "annotations"}, boxes linked to images by "image_id")
    as well as boxes linked by "image_uuid" or nested inside their image. Images are keyed by "uuid" or, when there
    is none, by the stem of their file name (the repo stores images as images/<uuid>.jpg).
    """
    if isinstance(meta, dict) and isinstance(meta.get("images"), list):
        image_recs = [im for im in meta["images"] if isinstance(im, dict)]
    else:
        image_recs = [im for im in _find_records(meta, "uuid") if "image_uuid" not in im and "bbox" not in im]

    def key_of(im):
        if im.get("uuid"):
            return str(im["uuid"])
        for k in ("file_name", "file", "uri", "image_path", "path"):
            if im.get(k):
                return Path(str(im[k])).stem
        return str(im.get("id"))

    images = {key_of(im): im for im in image_recs}
    by_id = {im["id"]: key_of(im) for im in image_recs if "id" in im}

    if isinstance(meta, dict) and isinstance(meta.get("annotations"), list):
        ann_recs = meta["annotations"]
    else:
        ann_recs = _find_records(meta, "bbox")
    annots = defaultdict(list)
    for a in ann_recs:
        if not isinstance(a, dict) or "bbox" not in a:
            continue
        k = str(a["image_uuid"]) if a.get("image_uuid") else by_id.get(a.get("image_id"))
        if k is not None:
            annots[k].append(a)

    cats = dict(enumerate(GZCD_CATEGORIES))
    raw = meta.get("categories") if isinstance(meta, dict) else None
    if isinstance(raw, list) and raw:
        if isinstance(raw[0], dict):
            cats = {int(c.get("id", i)): next((str(c[k]) for k in _NAME_KEYS if c.get(k)), "")
                    for i, c in enumerate(raw)}
        else:
            cats = {i: str(c) for i, c in enumerate(raw)}
    elif isinstance(raw, dict):
        cats = {int(k): str(v) for k, v in raw.items()}
    return images, annots, cats


def save_upright(src: Path, dst: Path, max_side: int | None) -> dict:
    """Apply EXIF orientation, resize so the long side is <= max_side, save as JPEG without EXIF."""
    with Image.open(src) as im:
        orientation = int(im.getexif().get(0x0112, 1) or 1)
        raw_size = im.size
        im = ImageOps.exif_transpose(im).convert("RGB")
        upright_size = im.size
        if max_side and max(im.size) > max_side:
            s = max_side / max(im.size)
            im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.Resampling.LANCZOS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, quality=95)
        return {"orientation": orientation, "raw_size": list(raw_size), "upright_size": list(upright_size),
                "saved_size": list(im.size)}


def gt_to_md(uuid: str, im_meta: dict, annots: list[dict], cats: dict[int, str], info: dict) -> tuple[list, str]:
    """GZCD boxes (absolute [x, y, w, h] in the metadata width/height frame) -> normalized MD detections."""
    W, H = im_meta.get("width"), im_meta.get("height")
    up_w, up_h = info["upright_size"]
    if not W or not H:
        W, H = up_w, up_h
    status = "ok"
    if (W, H) != (up_w, up_h):
        if (W, H) == (up_h, up_w):
            return [], "rotated_frame"  # boxes are in the un-rotated frame: drop rather than guess
        status = "size_mismatch"  # same orientation, different resolution: normalized boxes still line up
    dets = []
    for a in annots:
        cid = int(a.get("category_id", -1))
        cat = gzcd_to_md_category(cats[cid]) if cid in cats else None
        if cat is None or "bbox" not in a:
            continue
        x, y, w, h = [float(v) for v in a["bbox"]]
        x, y = max(x, 0.0), max(y, 0.0)
        w, h = min(w, W - x), min(h, H - y)
        if w <= 1 or h <= 1:
            continue
        dets.append({"category": cat, "conf": 1.0, "bbox": [x / W, y / H, w / W, h / H]})
    return dets, status


def prepare(out: str | Path, max_images: int = 0, max_side: int = 1280, fracs: dict | None = None, seed: int = 0,
            workers: int = 8, token: str | None = None) -> Path:
    from huggingface_hub import HfApi, hf_hub_download

    out = Path(out)
    meta_path = Path(hf_hub_download(REPO, "final_metadata.json", repo_type="dataset", local_dir=out / "raw",
                                     token=token))
    images, annots, cats = parse_metadata(json.loads(meta_path.read_text()))

    files = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset", token=token) if f.startswith("images/")]
    by_uuid = {Path(f).stem: f for f in files}
    uuids = sorted(u for u in (images or by_uuid) if u in by_uuid)
    print(f"metadata: {len(images)} images, {sum(map(len, annots.values()))} boxes, categories {cats}; "
          f"repo: {len(files)} image files; usable: {len(uuids)}")
    if max_images:
        uuids = sorted(random.Random(seed).sample(uuids, min(max_images, len(uuids))))

    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    todo = [u for u in uuids if u not in manifest or not (out / "images" / manifest[u]["file"]).exists()]
    tmp_root = Path(tempfile.mkdtemp(prefix="gzcd_"))

    def work(u):
        tmp = tmp_root / u
        src = Path(hf_hub_download(REPO, by_uuid[u], repo_type="dataset", local_dir=tmp, token=token))
        info = save_upright(src, out / "images" / f"{u}.jpg", max_side)
        shutil.rmtree(tmp, ignore_errors=True)
        return u, {"file": f"{u}.jpg", "card_id": images.get(u, {}).get("card_id"), **info}

    failures = 0
    with ThreadPoolExecutor(workers) as pool:
        futs = [pool.submit(work, u) for u in todo]
        for i, f in enumerate(tqdm(as_completed(futs), total=len(futs), desc="GZCD download")):
            try:
                u, rec = f.result()
                manifest[u] = rec
            except Exception as e:  # keep going; report at the end
                failures += 1
                print(f"failed: {e}")
            if i % 200 == 0:
                manifest_path.write_text(json.dumps(manifest))
    manifest_path.write_text(json.dumps(manifest))
    shutil.rmtree(tmp_root, ignore_errors=True)

    done = [u for u in uuids if u in manifest]
    card = {manifest[u]["file"]: str(manifest[u].get("card_id") or "unknown") for u in done}
    splits = split_groups(card, fracs or SPLIT_FRACS, seed)
    (out / "splits.json").write_text(json.dumps(splits, indent=0))

    md_images, status = [], Counter()
    for u in done:
        dets, s = gt_to_md(u, images.get(u, {}), annots.get(u, []), cats, manifest[u])
        status[s] += 1
        md_images.append({"file": manifest[u]["file"], "detections": dets})
    n_boxes = sum(len(m["detections"]) for m in md_images)
    write_md_json(md_images, out / "gt.json", {"source": "GZCD final_metadata.json", "box_frame_check": status,
                                               "boxes": n_boxes})
    if n_boxes == 0:
        print("WARNING: no GZCD human boxes were matched to the images; check final_metadata.json's layout")
    print(f"GZCD ready: {dict(Counter(splits.values()))} images ({len(set(card.values()))} cards), "
          f"{failures} download failures, GT frame check {dict(status)}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/gzcd")
    ap.add_argument("--max-images", type=int, default=0, help="0 = all 5,802 images")
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    prepare(a.out, a.max_images, a.max_side, {"test": a.test_frac, "val": a.val_frac}, a.seed, a.workers)


if __name__ == "__main__":
    main()
