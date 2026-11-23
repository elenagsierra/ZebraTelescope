"""Build, split, and load data.

A data folder (default: data/ next to this file) holds one subfolder per source:
    <source>/coco.json      COCO dict; each image also has 'group' (its split group) and 'label_source' ('human' or
                            'redwood'); ignore regions are animal boxes with iscrowd = 1; 'info' records the build inputs
    <source>/images/        images, 1280 px long side
    <source>/labels/        YOLO labels, written by `lists`
plus, written by `splits` and `lists`:
    splits/<source>.json    train / val / test image ids; splits/manifest.json has each coco.json's sha256
    lists/<name>.txt        image paths: train, calib (the first 128 are the small set), stats, scan

    python dataset.py gzcd | serengeti --meta-dir <large scratch dir> | telescope | telescope_long | splits | lists
"""

import argparse
import hashlib
import io
import json
import random
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import checkpoints
from PIL import Image
from urllib.error import HTTPError

DATA_DIR = Path(__file__).resolve().parent / "data"
CATEGORIES = [{"id": 1, "name": "animal"}, {"id": 2, "name": "person"}, {"id": 3, "name": "vehicle"}]
STORE_SIZE = 1280
TEST_FRACTION = VAL_FRACTION = 0.15
TEST_ONLY = ("telescope", "telescope_long")
PSEUDO_CONF = 0.3
N_CALIB, N_STATS, N_SCAN = 512, 256, 500

GZCD_URL = "https://huggingface.co/datasets/imageomics/GZCD/resolve/2586798c00c03ee2629adbafeeff84ec968626d8"
GZCD_NON_ANIMAL = {"ignore", "____", "person", "car"}
GZCD_CELL_DEG = 0.01  # GZCD groups: day + ~1.1 km GPS cell

SERENGETI = "Snapshot Serengeti"
SERENGETI_UNBOXED = 10_000  # zebra images without human boxes, labeled from redwood's results
SERENGETI_REDWOOD = "md1000-redwood_results_raw"

OHIO = Path(__file__).resolve().parents[2] / "data"  # the Ohio telescope clips (Git LFS) and their exported boxes
TELESCOPE_COCO = OHIO / "labelled_ohio_data" / "annotations" / "WIDE" / "coco.json"
TELESCOPE_VIDEOS = OHIO / "unlabelled_Ohio_videos"  # <sighting>/<clip>.mp4: also where clips without a group get theirs
# the test-only telescope sets: their boxes, the folder their clip paths are relative to, and which frames to keep (every n-th)
TELESCOPE_SETS = {
    "telescope": (TELESCOPE_COCO, TELESCOPE_VIDEOS, 1),  # wide lens (6.7 mm), every frame
    "telescope_long": (OHIO / "ohio-has-zebras?" / "long" / "metadata.json", TELESCOPE_VIDEOS, 3),  # 150 mm lens, every 3rd frame
}


# ---------------------------------------------------------------- COCO helpers


def new_coco():
    return {"images": [], "annotations": [], "categories": CATEGORIES}


def add_image(coco, file_name, width, height, group, label_source):
    image_id = len(coco["images"]) + 1
    coco["images"].append(
        {"id": image_id, "file_name": file_name, "width": width, "height": height, "group": group, "label_source": label_source}
    )
    return image_id


def add_box(coco, image_id, xywh, ignore=False):
    """Add an animal box or an ignore region. Ids start at 1, since COCOeval reads id 0 as no match."""
    x, y, w, h = xywh
    ann = {"id": len(coco["annotations"]) + 1, "image_id": image_id, "category_id": 1, "bbox": [x, y, w, h], "area": w * h}
    coco["annotations"].append(ann | {"iscrowd": int(ignore)})


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj))


def read_json(path):
    return json.loads(Path(path).read_text())


def sources(root):
    return sorted(p.parent.name for p in Path(root).glob("*/coco.json"))


# ---------------------------------------------------------------- building the stand-in


def fetch(url, retries=5):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except OSError as e:
            if attempt == retries - 1:
                raise
            time.sleep(300 if isinstance(e, HTTPError) and e.code == 429 else 2**attempt)


def store_image(data, dst, expected_size=None):
    """
    Save downloaded image bytes with save_stored.
    :param expected_size: (width, height) the boxes refer to; a mismatch raises
    :return: (scale, stored (width, height))
    """
    img = Image.open(io.BytesIO(data))
    if expected_size and img.size != tuple(expected_size):
        raise ValueError(f"{dst.name}: size {img.size}, boxes are for {tuple(expected_size)}")
    return save_stored(img, dst)


def save_stored(img, dst):
    """
    Save a PIL image at a STORE_SIZE long side (never upscaled), without EXIF.
    :return: (scale, stored (width, height))
    """
    scale = min(1.0, STORE_SIZE / max(img.size))
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(dst, quality=95)
    return scale, img.size


def download_source(root, source, items, info, workers=16):
    """
    Download and store a source's images, then write its coco.json.
    :param items: dicts with url, name, size, group, label_source, and boxes as (xywh, ignore, normalized)
    :param info: the build inputs, stored in coco.json
    """
    out = Path(root) / source

    def store(item):
        data = fetch(item["url"])  # a failed download stops the build
        try:
            return store_image(data, out / "images" / item["name"], item["size"])
        except Exception as e:  # noqa: BLE001 - a bad image fails the same way every time
            print(f"skipped {item['name']}: {e}")

    with ThreadPoolExecutor(workers) as pool:
        stored = list(pool.map(store, items))
    coco = new_coco() | {"info": info}
    for item, result in zip(items, stored):
        if result is None:
            continue
        scale, (w, h) = result
        image_id = add_image(coco, f"images/{item['name']}", w, h, item["group"], item["label_source"])
        for xywh, ignore, normalized in item["boxes"]:
            factors = (w, h, w, h) if normalized else (scale,) * 4
            add_box(coco, image_id, [v * f for v, f in zip(xywh, factors)], ignore)
    write_json(out / "coco.json", coco)
    print(f"{source}: {len(coco['images'])} images, {len(coco['annotations'])} boxes")


def build_gzcd(root=DATA_DIR, workers=16):
    """Build GZCD: every image has human boxes; non-animal boxes become ignore regions."""
    meta = json.loads(fetch(f"{GZCD_URL}/final_metadata.json"))
    species = {c["id"]: c["species"] for c in meta["categories"]}
    boxes = defaultdict(list)
    for a in meta["annotations"]:
        boxes[a["image_uuid"]].append((a["bbox"], species[a["category_id"]] in GZCD_NON_ANIMAL, False))
    items = [
        {
            "url": f"{GZCD_URL}/{img['image_path']}",
            "name": f"{img['uuid']}.jpg",
            "size": (img["width"], img["height"]),
            "group": f"{img['datetime'][:10]}_{round(img['latitude'] / GZCD_CELL_DEG)}_{round(img['longitude'] / GZCD_CELL_DEG)}",
            "label_source": "human",
            "boxes": boxes[img["uuid"]],
        }
        for img in sorted(meta["images"], key=lambda i: i["uuid"])
    ]
    download_source(root, "gzcd", items, {"url": GZCD_URL}, workers)


def redwood_boxes(detections):
    """Detections at confidence ≥ 0.3 → normalized boxes; person and vehicle become ignore regions."""
    return [(d["bbox"], d["category"] != "1", True) for d in detections if d["conf"] >= PSEUDO_CONF]


def build_serengeti(meta_dir, root=DATA_DIR, workers=16, seed=0, cloud="gcp"):
    """
    Build Snapshot Serengeti zebra images: all with human boxes, plus SERENGETI_UNBOXED random others labeled from redwood's
    results. Groups are camera sites.
    :param meta_dir: where LILA's metadata goes (~10 GB)
    """
    import zipfile

    from megadetector.data_management.lila.lila_common import read_lila_metadata, read_metadata_file_for_dataset
    from megadetector.utils.url_utils import download_url

    table = read_lila_metadata(meta_dir)
    row = table[SERENGETI]
    meta = read_json(read_metadata_file_for_dataset(SERENGETI, meta_dir, table, preferred_cloud=cloud))
    human = read_json(read_metadata_file_for_dataset(SERENGETI, meta_dir, table, json_url=row[f"bbox_url_{cloud}"]))
    zip_path = Path(meta_dir) / Path(row[SERENGETI_REDWOOD]).name
    download_url(row[SERENGETI_REDWOOD], str(zip_path))
    with zipfile.ZipFile(zip_path) as z:
        redwood = read_json(z.extract(z.namelist()[0], meta_dir))
    redwood = {r["file"]: r.get("detections") or [] for r in redwood["images"] if not r.get("failure")}

    zebra_cat = next(c["id"] for c in meta["categories"] if c["name"] == "zebra")
    zebra = {a["image_id"] for a in meta["annotations"] if a["category_id"] == zebra_cat}
    info = {i["id"]: i for i in meta["images"]} | {i["id"]: i for i in human["images"]}
    box_category = {c["id"]: c["name"] for c in human["categories"]}
    human_boxes = defaultdict(list)
    for a in human["annotations"]:
        human_boxes[a["image_id"]].append((a["bbox"], box_category[a["category_id"]] != "animal", False))
    boxed = sorted(zebra & set(human_boxes))
    unboxed = sorted(i for i in zebra - set(human_boxes) if info[i]["file_name"] in redwood)
    sampled = sorted(random.Random(seed).sample(unboxed, min(SERENGETI_UNBOXED, len(unboxed))))

    def item(image_id, label_source, boxes):
        img = info[image_id]
        return {
            "url": f"{row[f'image_base_url_{cloud}']}/{img['file_name']}",
            "name": img["file_name"].replace("/", "_").rsplit(".", 1)[0] + ".jpg",
            "size": (img["width"], img["height"]) if "width" in img else None,
            "group": img["location"],
            "label_source": label_source,
            "boxes": boxes,
        }

    items = [item(i, "human", human_boxes[i]) for i in boxed]
    items += [item(i, "redwood", redwood_boxes(redwood[info[i]["file_name"]])) for i in sampled]
    inputs = {k: row[k] for k in (f"metadata_url_{cloud}", f"bbox_url_{cloud}", SERENGETI_REDWOOD, f"image_base_url_{cloud}")}
    download_source(root, "serengeti", items, inputs | {"unboxed_seed": seed}, workers)


def build_telescope(root=DATA_DIR, coco_path=TELESCOPE_COCO, videos=TELESCOPE_VIDEOS, workers=16, source="telescope", every=1):
    """
    Build a telescope test set from the Ohio clips' exported boxes (data/labelled_ohio_data or data/ohio-has-zebras?): every
    `every`-th frame of each labelled clip, decoded with OpenCV and stored at a STORE_SIZE long side, with its boxes scaled
    to match. Groups are sightings: the exporter's, or for exports without them (data/ohio-has-zebras?, whose clips are only in
    TELESCOPE_VIDEOS), the sighting folder in TELESCOPE_VIDEOS that holds the clip. The clips are in Git LFS, so
    `git lfs pull` them first.
    :param videos: a copy of TELESCOPE_VIDEOS with the clips pulled (paths are <sighting>/<clip>)
    """
    import cv2

    src = read_json(coco_path)
    out = Path(root) / source
    clips = {v["id"]: Path(v["file_name"]).name for v in src.get("videos", [])}  # data/ohio-has-zebras?'s format: a video_id per image
    sighting = {p.name: p.parent.name for p in TELESCOPE_VIDEOS.glob("*/*")}
    by_video = defaultdict(list)
    for img in src["images"]:
        clip = img.get("source_video") or f"{sighting[clips[img['video_id']]]}/{clips[img['video_id']]}"
        group = img.get("group") or Path(clip).parent.name
        by_video[clip].append(img | {"source_video": clip, "group": group, "label_source": img.get("label_source", "human")})

    def store(video):
        """Decode a clip in order (the exporter numbers frames 0, 1, ... as decoded) and store every `every`-th frame."""
        frames = sorted(by_video[video], key=lambda i: i["frame_index"])
        if [i["frame_index"] for i in frames] != list(range(len(frames))):
            raise ValueError(f"{video}: frame indices in {coco_path} aren't 0..{len(frames) - 1}")
        cap = cv2.VideoCapture(str(Path(videos) / video))
        if not cap.isOpened():
            raise ValueError(f"{video}: can't open it (still a Git LFS pointer?)")
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)  # unrotated, as the exporter's ffmpeg -noautorotate frames the boxes are on
        stored = {}
        for img in frames:
            ok, frame = cap.read()
            if not ok or frame.shape[1::-1] != (img["width"], img["height"]):
                raise ValueError(f"{video}: frame {img['frame_index']} is missing or not {img['width']}x{img['height']}")
            if img["frame_index"] % every == 0:
                stored[img["id"]] = (img, save_stored(Image.fromarray(frame[..., ::-1]), out / img["file_name"]))  # BGR → RGB
        if cap.read()[0]:
            raise ValueError(f"{video}: more frames than the {len(frames)} in {coco_path}")
        cap.release()
        return stored

    with ThreadPoolExecutor(workers) as pool:
        stored = {k: v for frames in pool.map(store, sorted(by_video)) for k, v in frames.items()}
    sha256 = hashlib.sha256(Path(coco_path).read_bytes()).hexdigest()
    coco = new_coco() | {"info": {"coco": str(coco_path), "coco_sha256": sha256, "every": every}}
    coco["images"] = [img | dict(zip(("width", "height"), size)) for _, (img, (_, size)) in sorted(stored.items())]
    for a in src["annotations"]:
        if a["image_id"] in stored:
            bbox = [v * stored[a["image_id"]][1][0] for v in a["bbox"]]
            coco["annotations"].append(a | {"bbox": bbox, "area": bbox[2] * bbox[3]})
    write_json(out / "coco.json", coco)
    print(f"{source}: {len(coco['images'])} images, {len(coco['annotations'])} boxes")


# ---------------------------------------------------------------- splits and lists


def make_splits(root=DATA_DIR):
    """Split each source 70 / 15 / 15 into train / val / test by split group, with MegaDetector's location splitter."""
    from megadetector.utils.split_locations_into_train_val import split_locations_into_train_val

    manifest = {}
    for source in sources(root):
        coco = read_json(Path(root) / source / "coco.json")
        by_group = defaultdict(list)
        for img in coco["images"]:
            by_group[img["group"]].append(img["id"])
        if source in TEST_ONLY:
            split_of = dict.fromkeys(by_group, "test")
        else:
            counts = {g: {"image": len(ids)} for g, ids in by_group.items()}
            test, _ = split_locations_into_train_val(counts, target_val_fraction=TEST_FRACTION)
            rest = {g: c for g, c in counts.items() if g not in test}
            val, _ = split_locations_into_train_val(rest, target_val_fraction=VAL_FRACTION / (1 - TEST_FRACTION))
            split_of = dict.fromkeys(test, "test") | dict.fromkeys(val, "val")
        splits = {"train": [], "val": [], "test": []}
        for g, ids in sorted(by_group.items()):
            splits[split_of.get(g, "train")] += sorted(ids)
        write_json(Path(root) / "splits" / f"{source}.json", splits)
        sha256 = hashlib.sha256((Path(root) / source / "coco.json").read_bytes()).hexdigest()
        manifest[source] = {"coco_sha256": sha256, "n_images": {k: len(v) for k, v in splits.items()}}
        print(source, manifest[source]["n_images"])
    write_json(Path(root) / "splits" / "manifest.json", manifest)


def yolo_labels(img, anns):
    """YOLO label lines for an image's boxes, clipped to the image (YOLOv5 drops images with labels outside [0, 1])."""
    W, H = img["width"], img["height"]
    lines = []
    for a in anns:
        x, y, w, h = a["bbox"]
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if not a["iscrowd"] and x1 > x0 and y1 > y0:
            lines.append(f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
    return lines


def write_lists(root=DATA_DIR, n_calib=N_CALIB, n_stats=N_STATS, n_scan=N_SCAN, seed=0):
    """
    Write YOLO labels and the image lists: train, calib and stats (random train images), and scan (val images with human
    boxes, split evenly between sources).
    """
    root = Path(root)
    train, val_human = [], {}
    for source in sources(root):
        coco = read_json(root / source / "coco.json")
        anns = defaultdict(list)
        for a in coco["annotations"]:
            anns[a["image_id"]].append(a)
        images = {img["id"]: img for img in coco["images"]}
        for img in images.values():
            label = root / source / Path(img["file_name"].replace("images/", "labels/", 1)).with_suffix(".txt")
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("\n".join(yolo_labels(img, anns[img["id"]])))
        splits = read_json(root / "splits" / f"{source}.json")
        path = {i: str(root / source / img["file_name"]) for i, img in images.items()}
        train += [path[i] for i in splits["train"]]
        val_human[source] = [path[i] for i in splits["val"] if images[i]["label_source"] == "human"]
    rng = random.Random(seed)
    per_source = n_scan // max(1, sum(1 for v in val_human.values() if v))
    lists = {
        "train": train,
        "calib": rng.sample(train, min(n_calib, len(train))),
        "stats": rng.sample(train, min(n_stats, len(train))),
        "scan": [p for v in val_human.values() for p in rng.sample(v, min(per_source, len(v)))],
    }
    (root / "lists").mkdir(exist_ok=True)
    for name, paths in lists.items():
        (root / "lists" / f"{name}.txt").write_text("\n".join(paths) + "\n")
    print({k: len(v) for k, v in lists.items()})


def image_list(root, name):
    return (Path(root) / "lists" / f"{name}.txt").read_text().split()


# ---------------------------------------------------------------- loading


@dataclass
class EvalSet:
    """A COCO dict to score, its image folder, and each image's split group."""

    coco: dict
    root: Path
    groups: dict

    def path(self, img):
        return str(self.root / img["file_name"])


def _subset(coco, keep):
    return {
        "images": [i for i in coco["images"] if i["id"] in keep],
        "annotations": [a for a in coco["annotations"] if a["image_id"] in keep],
        "categories": coco["categories"],
    }


def load_eval_set(root, name):
    """
    :param name: '<split>_<source>' (images with human boxes), 'agree_<source>' (pseudo-labeled test images), or 'scan'
    """
    root = Path(root)
    if name != "scan":
        split, source = name.split("_", 1)
        coco = read_json(root / source / "coco.json")
        in_split = set(read_json(root / "splits" / f"{source}.json")["test" if split == "agree" else split])
        wanted = "redwood" if split == "agree" else "human"
        sub = _subset(coco, {i["id"] for i in coco["images"] if i["id"] in in_split and i["label_source"] == wanted})
        return EvalSet(sub, root / source, {i["id"]: i["group"] for i in sub["images"]})
    # match by relative path, since absolute paths differ between machines
    scan = {"/".join(Path(p).parts[-3:]) for p in image_list(root, "scan")}
    merged, groups, offset = new_coco(), {}, 0
    for source in sources(root):  # offset ids so they stay unique across sources
        coco = read_json(root / source / "coco.json")
        sub = _subset(coco, {i["id"] for i in coco["images"] if f"{source}/{i['file_name']}" in scan})
        for img in sub["images"]:
            merged["images"].append(img | {"id": img["id"] + offset, "file_name": f"{source}/{img['file_name']}"})
            groups[img["id"] + offset] = f"{source}:{img['group']}"
        merged["annotations"] += [a | {"id": a["id"] + offset, "image_id": a["image_id"] + offset} for a in sub["annotations"]]
        offset += 1 + max([i["id"] for i in coco["images"]] + [a["id"] for a in coco["annotations"]], default=0)
    if len(merged["images"]) != len(scan):
        raise ValueError(f"lists/scan.txt has {len(scan)} images, {len(merged['images'])} of them found in {root}")
    return EvalSet(merged, root, groups)


def default_eval_sets(root):
    """All non-empty val, test, and agree sets."""
    names = [f"{split}_{source}" for source in sources(root) for split in ("val", "test", "agree")]
    return [n for n in names if load_eval_set(root, n).coco["images"]]


def train_loader(root, list_name, img_size, batch_size, stride, hyp, rank=-1, workers=8, augment=True):
    """YOLOv5 dataloader over lists/<list_name>.txt."""
    checkpoints.init_yolov5()
    from yolov5.utils.dataloaders import create_dataloader

    path = str(Path(root) / "lists" / f"{list_name}.txt")
    return create_dataloader(path, img_size, batch_size, stride, hyp=hyp, augment=augment, rank=rank, workers=workers, shuffle=augment)[0]


def stats_batches(root, img_size, stride, batch_size=16):
    """The importance-statistics images as (uint8 images, YOLOv5 targets) batches."""
    loader = train_loader(root, "stats", img_size, batch_size, stride, checkpoints.default_hyp(), augment=False, workers=0)
    return [(imgs, targets) for imgs, targets, _, _ in loader]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["gzcd", "serengeti", *TELESCOPE_SETS, "splits", "lists"])
    p.add_argument("--root", default=str(DATA_DIR), help="data folder")
    p.add_argument("--meta-dir", help="serengeti: where LILA's metadata goes")
    p.add_argument("--workers", type=int, default=16, help="parallel downloads (telescope: clips decoded in parallel)")
    p.add_argument("--videos", help="telescope sets: the folder their clip paths are relative to (default: TELESCOPE_SETS)")
    a = p.parse_args()
    if a.step == "gzcd":
        build_gzcd(a.root, a.workers)
    elif a.step == "serengeti":
        build_serengeti(a.meta_dir, a.root, a.workers)
    elif a.step in TELESCOPE_SETS:
        coco_path, videos, every = TELESCOPE_SETS[a.step]
        build_telescope(a.root, coco_path, a.videos or videos, a.workers, a.step, every)
    elif a.step == "splits":
        make_splits(a.root)
    else:
        write_lists(a.root)
