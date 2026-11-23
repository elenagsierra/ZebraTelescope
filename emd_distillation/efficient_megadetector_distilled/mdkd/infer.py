"""Run a detector over a folder of images and write MegaDetector-format JSON.

Works for the YOLOv5-family MegaDetector models (redwood, spruce), the YOLO11 MegaDetector models (larch, sorrel),
any ultralytics checkpoint (e.g. the distilled students) and exported students (.tflite, .onnx), so the accuracy of
the on-device FP32 / INT8 .tflite models can be measured the same way. Every model goes through the same output format, so
mdkd.evaluate can compare them against the same reference.

    python -m mdkd.infer --model redwood --images data/gzcd/images --out data/gzcd/redwood.json
    python -m mdkd.infer --model runs/detect/kd_fi/weights/best.pt --imgsz 640 --images data/serengeti/images \
        --out results/serengeti/kd_fi.json
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .common import MD_MODELS, NAME_TO_MD, letterbox, list_images, load_rgb, write_md_json
from .teachers import YOLOv5MD, load_md, nms_yolov5


class _LetterboxDataset(Dataset):
    def __init__(self, files, root, imgsz, stride):
        self.files, self.root, self.imgsz, self.stride = files, Path(root), imgsz, stride

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        rel = self.files[i]
        try:
            im0 = load_rgb(self.root / rel)
        except Exception as e:  # unreadable image
            return {"file": rel, "error": str(e)}
        im, r, (dw, dh) = letterbox(im0, self.imgsz, auto=True, scaleup=True, stride=self.stride)
        return {"file": rel, "img": np.ascontiguousarray(im), "r": r, "pad": (dw, dh), "shape0": im0.shape[:2]}


def _first(batch):
    return batch[0]


def _to_md(boxes_xyxy: np.ndarray, conf: np.ndarray, cats: list[str], w0: int, h0: int, conf_thres: float) -> list:
    dets = []
    for (x1, y1, x2, y2), c, cat in zip(boxes_xyxy, conf, cats):
        if c < conf_thres:
            continue
        x1, x2 = np.clip([x1, x2], 0, w0)
        y1, y2 = np.clip([y1, y2], 0, h0)
        if x2 <= x1 or y2 <= y1:
            continue
        dets.append({"category": cat, "conf": round(float(c), 4),
                     "bbox": [round(float(x1 / w0), 4), round(float(y1 / h0), 4),
                              round(float((x2 - x1) / w0), 4), round(float((y2 - y1) / h0), 4)]})
    return dets


@torch.no_grad()
def predict_yolov5(model: YOLOv5MD, files: list[str], root: str | Path, imgsz: int, stride: int,
                   conf: float = 0.005, iou: float = 0.45, max_det: int = 300, workers: int = 4) -> list[dict]:
    """MegaDetector 'classic' inference: letterbox (auto, stride) at imgsz on the long side, per-class NMS."""
    loader = DataLoader(_LetterboxDataset(files, root, imgsz, stride), batch_size=1, num_workers=workers,
                        collate_fn=_first)
    cat_of = [NAME_TO_MD.get(model.names.get(i, ""), str(i + 1)) for i in range(model.nc)]
    images = []
    for item in tqdm(loader, desc="yolov5 inference"):
        if "error" in item:
            images.append({"file": item["file"], "failure": item["error"], "detections": []})
            continue
        x = torch.from_numpy(item["img"]).to(model.device).permute(2, 0, 1)[None].float() / 255.0
        det = nms_yolov5(model(x)["pred"], conf, iou, max_det)[0].cpu().numpy()
        (dw, dh), r = item["pad"], item["r"]
        h0, w0 = item["shape0"]
        boxes = (det[:, :4] - np.array([dw, dh, dw, dh])) / r
        cats = [cat_of[int(c)] for c in det[:, 5]]
        images.append({"file": item["file"], "detections": _to_md(boxes, det[:, 4], cats, w0, h0, conf)})
    return images


def predict_ultralytics(weights: str | Path, files: list[str], root: str | Path, imgsz: int, conf: float = 0.005,
                        iou: float = 0.45, max_det: int = 300, batch: int = 16, device=None, half: bool = True) -> list:
    """Inference with the ultralytics predictor (letterbox at imgsz, NMS), converted to MD format."""
    from ultralytics import YOLO

    exported = Path(weights).suffix != ".pt"  # .tflite / .onnx / ...: fixed batch 1, runs on CPU here
    model = YOLO(str(weights), task="detect")
    names = model.names
    root = Path(root)
    images = []
    kw = {"batch": 1, "device": "cpu"} if exported else {"batch": batch, "device": device}
    if not exported and half:
        kw["quantize"] = 16  # fp16 inference ('half' is deprecated in ultralytics 8.4)
    for i in tqdm(range(0, len(files), batch), desc="ultralytics inference"):
        chunk = files[i:i + batch]
        results = model.predict([str(root / f) for f in chunk], imgsz=imgsz, conf=conf, iou=iou, max_det=max_det,
                                verbose=False, **kw)
        for rel, r in zip(chunk, results):
            h0, w0 = r.orig_shape
            b = r.boxes
            xyxy = b.xyxy.cpu().numpy() if len(b) else np.zeros((0, 4))
            cats = [NAME_TO_MD.get(names[int(c)], str(int(c) + 1)) for c in b.cls.tolist()]
            images.append({"file": rel, "detections": _to_md(xyxy, b.conf.cpu().numpy(), cats, w0, h0, conf)})
    return images


def run(model: str, images_root: str | Path, out: str | Path, imgsz: int | None = None, conf: float = 0.005,
        iou: float = 0.45, files: list[str] | None = None, device: str | None = None, half: bool = True,
        workers: int = 4, batch: int = 16) -> Path:
    images_root = Path(images_root)
    if files is None:
        files = [str(p.relative_to(images_root)).replace("\\", "/") for p in list_images(images_root)]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = str(model)
    name = Path(model).stem.split("-")[-1].lower() if Path(model).suffix else model.lower()
    kind, native_sz, stride = MD_MODELS.get(name, ("ultralytics", 640, 32))
    imgsz = imgsz or native_sz
    t0 = time.time()
    if kind == "yolov5":
        net = load_md(model, device=device, half=half)
        stride = max(net.strides)  # 64 for YOLOv5x6 (redwood), as in MegaDetector; 32 for YOLOv5s (spruce)
        result = predict_yolov5(net, files, images_root, imgsz, stride, conf, iou, workers=workers)
        del net
    else:
        weights = load_md_path(model)
        result = predict_ultralytics(weights, files, images_root, imgsz, conf, iou, batch=batch, device=device,
                                     half=half and device != "cpu")
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    info = {"detector": model, "imgsz": imgsz, "conf_threshold": conf, "nms_iou": iou,
            "seconds": round(time.time() - t0, 1), "n_images": len(files)}
    return write_md_json(result, out, info)


def load_md_path(model: str) -> str:
    """Resolve an MD model name (larch, sorrel) to its checkpoint path; pass other paths through."""
    from .common import md_weights

    if model.lower() in MD_MODELS:
        return str(md_weights(model.lower()))
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="redwood | spruce | larch | sorrel | path/to/checkpoint.pt")
    ap.add_argument("--images", required=True, help="image folder (searched recursively)")
    ap.add_argument("--out", required=True, help="output MD-format .json")
    ap.add_argument("--imgsz", type=int, default=None, help="input size (default: the model's native size)")
    ap.add_argument("--conf", type=float, default=0.005, help="keep detections above this confidence")
    ap.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (MegaDetector uses 0.45)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-half", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    path = run(a.model, a.images, a.out, a.imgsz, a.conf, a.iou, device=a.device, half=not a.no_half,
               workers=a.workers, batch=a.batch)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
