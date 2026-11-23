"""Build Snapshot Serengeti train / val / test sets from LILA's MegaDetector results.

LILA publishes MDv1000-redwood results for all ~7.1M Snapshot Serengeti images
(https://lila.science/megadetector-results-for-camera-trap-datasets/). This script streams that file (it is never
loaded into memory), splits the camera *sites* into train / val / test (all images of a site land in one split, so
the test cameras are never seen in training), samples a fixed, reproducible set of images with and without animals
per split, and downloads them from LILA's public cloud storage.

    <out>/images/<same relative paths as on LILA>   (EXIF rotation applied, long side <= --max-side)
    <out>/splits.json       {"S1/B04/B04_R1/S1_B04_R1_PICT0001.JPG": "train" | "val" | "test"}
    <out>/reference.json    redwood detections for every downloaded image (MD format): the teacher's boxes are the
                            training labels on train/val and the reference on test

Optionally (--cct-boxes) it samples test-site images that have human-drawn boxes from a COCO Camera Traps .json
(e.g. the Snapshot Serengeti bounding-box file listed on LILA's Snapshot Serengeti page) and writes
<out>/reference_human.json, so models (the teacher included) can also be scored against people.

Note from LILA: Snapshot Serengeti was part of MegaDetector's training data, so scores against these results
measure agreement with the teacher (distillation fidelity), not the field accuracy of MegaDetector itself.

    python -m mdkd.serengeti --out data/serengeti --train 3000 1000 --val 300 100 --test 1500 500
"""

from __future__ import annotations

import argparse
import heapq
import io
import json
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageOps
from tqdm import tqdm

from .common import REDWOOD_THRESHOLD, SPLIT_FRACS, download, hash_split, stable_hash, write_md_json

RESULTS = {
    "filtered": "https://lila.science/public/lila-md-results/"
                "snapshot-serengeti-2025-03-22-v1000.0.0-redwood_detections.filtered.json.zip",
    "threshold": "https://lila.science/public/lila-md-results/"
                 "snapshot-serengeti-2025-03-22-v1000.0.0-redwood_detections.threshold.json.zip",
}
# Snapshot Serengeti image folder on LILA's three mirrors (GCP, Azure, AWS).
BASE_URLS = [
    "https://storage.googleapis.com/public-datasets-lila/snapshotserengeti-unzipped/",
    "https://lilawildlife.blob.core.windows.net/lila-wildlife/snapshotserengeti-unzipped/",
    "https://us-west-2.opendata.source.coop.s3.amazonaws.com/agentmorris/lila-wildlife/snapshotserengeti-unzipped/",
]
DEFAULT_COUNTS = {"train": (3000, 1000), "val": (300, 100), "test": (1500, 500)}  # (with animal, without)


def site_of(rel: str) -> str:
    """Camera site of a Snapshot Serengeti path, e.g. 'S1/B04/B04_R1/S1_B04_R1_PICT0001.JPG' -> 'B04'."""
    parts = rel.split("/")
    return parts[1] if len(parts) >= 3 else parts[0]


class _Smallest:
    """Keep the k items with the smallest hash keys: a reproducible uniform sample from a stream."""

    def __init__(self, k: int):
        self.k, self.heap = k, []

    def push(self, key: int, item):
        if self.k <= 0:
            return
        if len(self.heap) < self.k:
            heapq.heappush(self.heap, (-key, item["file"], item))
        elif key < -self.heap[0][0]:
            heapq.heapreplace(self.heap, (-key, item["file"], item))

    def items(self):
        return [x[2] for x in sorted(self.heap, key=lambda x: x[1])]


def sample_results(zip_path: Path, counts: dict[str, tuple[int, int]], pos_thr: float, seed: int,
                   fracs: dict[str, float]) -> tuple[list[dict], dict[str, str]]:
    """Stream the MD results; per split, sample images with an animal >= pos_thr and images without one."""
    import ijson

    buckets = {(s, kind): _Smallest(n) for s, (n_pos, n_neg) in counts.items()
               for kind, n in (("pos", n_pos), ("neg", n_neg))}
    n = 0
    sites = Counter()
    with zipfile.ZipFile(zip_path) as z:
        member = next(m for m in z.namelist() if m.endswith(".json"))
        with z.open(member) as f:
            for im in tqdm(ijson.items(f, "images.item", use_float=True), desc="scanning LILA results", unit="img"):
                n += 1
                if im.get("failure"):
                    continue
                rel = im["file"].replace("\\", "/")
                split = hash_split(site_of(rel), fracs, seed)
                sites[split, site_of(rel)] += 1
                dets = [{"category": str(d["category"]), "conf": float(d["conf"]),
                         "bbox": [float(v) for v in d["bbox"]]} for d in (im.get("detections") or [])]
                kind = "pos" if any(d["category"] == "1" and d["conf"] >= pos_thr for d in dets) else "neg"
                if (split, kind) in buckets:
                    buckets[split, kind].push(stable_hash(seed, rel), {"file": rel, "detections": dets})
    sample, splits = [], {}
    for (split, kind), b in buckets.items():
        for item in b.items():
            sample.append(item)
            splits[item["file"]] = split
    n_sites = Counter(s for s, _ in sites)
    print(f"scanned {n} images; sites per split {dict(n_sites)}; sampled " +
          ", ".join(f"{s}/{k}={len(b.heap)}" for (s, k), b in buckets.items()))
    return sample, splits


def _fetch(session, base: str, rel: str, dst: Path, max_side: int | None) -> bool:
    if dst.exists() and dst.stat().st_size > 0:
        return True
    r = session.get(base + rel, timeout=60)
    if r.status_code != 200:
        return False
    data = r.content
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        orientation = int(im.getexif().get(0x0112, 1) or 1)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if orientation == 1 and (not max_side or max(im.size) <= max_side):
            dst.write_bytes(data)  # keep the original bytes
            return True
        im = ImageOps.exif_transpose(im).convert("RGB")  # bake the rotation in so every loader sees the same image
        if max_side and max(im.size) > max_side:
            s = max_side / max(im.size)
            im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.Resampling.LANCZOS)
        im.save(dst, quality=95)
    return True


def download_images(files: list[str], out_images: Path, base_url: str | None = None, workers: int = 16,
                    max_side: int | None = 1280) -> list[str]:
    import requests

    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers))
    base = None
    for b in [base_url] if base_url else BASE_URLS:  # use the first mirror that serves the first file
        try:
            if _fetch(session, b, files[0], out_images / files[0], max_side):
                base = b
                break
        except Exception as e:
            print(f"mirror {b} failed: {e}")
    if base is None:
        raise RuntimeError(f"could not download {files[0]} from any mirror")
    print(f"downloading {len(files)} images from {base}")
    ok = []
    with ThreadPoolExecutor(workers) as pool:
        futs = {pool.submit(_fetch, session, base, rel, out_images / rel, max_side): rel for rel in files}
        for f in tqdm(as_completed(futs), total=len(futs), desc="Serengeti images"):
            try:
                if f.result():
                    ok.append(futs[f])
            except Exception:
                pass
    print(f"downloaded {len(ok)}/{len(files)} images")
    return sorted(ok)


def cct_to_md(cct: dict, files: set[str] | None = None) -> list[dict]:
    """COCO Camera Traps boxes (absolute [x, y, w, h]) -> MD-format images with conf 1.0."""
    cats = {c["id"]: c["name"].lower() for c in cct.get("categories", [])}
    ims = {im["id"]: im for im in cct["images"] if files is None or im["file_name"] in files}
    dets = {i: [] for i in ims}
    for a in cct.get("annotations", []):
        if a["image_id"] not in ims or "bbox" not in a:
            continue
        im, name = ims[a["image_id"]], cats.get(a.get("category_id"), "animal")
        if name in {"empty", "blank"}:
            continue
        cat = "2" if name in {"human", "person"} else "3" if name in {"vehicle", "car"} else "1"
        x, y, w, h = a["bbox"]
        W, H = im["width"], im["height"]
        dets[a["image_id"]].append({"category": cat, "conf": 1.0, "bbox": [x / W, y / H, w / W, h / H]})
    return [{"file": ims[i]["file_name"], "detections": d} for i, d in dets.items()]


def prepare(out: str | Path, counts: dict[str, tuple[int, int]] | None = None, pos_thr: float = REDWOOD_THRESHOLD,
            results: str = "filtered", base_url: str | None = None, seed: int = 0, workers: int = 16,
            max_side: int | None = 1280, fracs: dict | None = None, cct_boxes: str | None = None,
            n_human: int = 500) -> Path:
    out = Path(out)
    counts, fracs = counts or DEFAULT_COUNTS, fracs or SPLIT_FRACS
    zip_path = download(RESULTS[results], out / "raw" / Path(RESULTS[results]).name)
    sample_path = out / "sample.json"
    if sample_path.exists():
        saved = json.loads(sample_path.read_text())
        sample, splits = saved["sample"], saved["splits"]
    else:
        sample, splits = sample_results(zip_path, counts, pos_thr, seed, fracs)
        sample_path.write_text(json.dumps({"sample": sample, "splits": splits}))
    ok = set(download_images(sorted(splits), out / "images", base_url, workers, max_side))
    write_md_json([s for s in sample if s["file"] in ok], out / "reference.json",
                  {"source": RESULTS[results], "counts": counts, "pos_thr": pos_thr, "seed": seed})
    (out / "splits.json").write_text(json.dumps({f: s for f, s in splits.items() if f in ok}, indent=0))
    print(f"Serengeti ready: {dict(Counter(s for f, s in splits.items() if f in ok))}")

    if cct_boxes:  # human boxes, test sites only
        cct = json.loads(Path(cct_boxes).read_text())
        name_of = {im["id"]: im["file_name"] for im in cct["images"]}
        boxed = {name_of[a["image_id"]] for a in cct.get("annotations", []) if "bbox" in a and a["image_id"] in name_of}
        boxed = [f for f in boxed if hash_split(site_of(f), fracs, seed) == "test"]
        pick = sorted(boxed, key=lambda f: stable_hash(seed, f))[:n_human]
        got = set(download_images(pick, out / "images_human", base_url, workers, max_side))
        write_md_json(cct_to_md(cct, got), out / "reference_human.json", {"source": str(cct_boxes)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/serengeti")
    for s, (p, n) in DEFAULT_COUNTS.items():
        ap.add_argument(f"--{s}", type=int, nargs=2, default=[p, n], metavar=("WITH_ANIMAL", "WITHOUT"))
    ap.add_argument("--pos-thr", type=float, default=REDWOOD_THRESHOLD)
    ap.add_argument("--results", choices=list(RESULTS), default="filtered",
                    help="'filtered' = with repeat-detection elimination (recommended by LILA)")
    ap.add_argument("--base-url", default=None, help="override the image mirror")
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cct-boxes", default=None, help="optional COCO Camera Traps .json with human boxes")
    ap.add_argument("--n-human", type=int, default=500)
    a = ap.parse_args()
    counts = {s: tuple(getattr(a, s)) for s in DEFAULT_COUNTS}
    prepare(a.out, counts, a.pos_thr, a.results, a.base_url, a.seed, a.workers, a.max_side,
            cct_boxes=a.cct_boxes, n_human=a.n_human)


if __name__ == "__main__":
    main()
