"""MegaDetector models as frozen teachers (and as inference engines for baselines).

* YOLOv5MD wraps the YOLOv5-family MD checkpoints (MDv1000-redwood = YOLOv5x6, MDv1000-spruce = YOLOv5s).
  They cannot be loaded by the ultralytics package, so the pinned YOLOv5 code base is used to unpickle them.
  A forward pre-hook on the Detect layer captures the neck features (P3..P6) that feed the head.
* UltralyticsMD wraps the YOLO11 MD checkpoints (MDv1000-larch = YOLO11L, MDv1000-sorrel = YOLO11s). Their head
  returns the raw DFL box distributions, which is what localization distillation needs.

Both return a dict for a batch of letterboxed RGB images in [0, 1] (B, 3, H, W):
    feats   : list of neck feature maps, one per stride
    strides : list of strides matching feats
    pred    : (YOLOv5MD) decoded dense predictions (B, N, 5 + nc): xywh in input pixels, objectness, class probs
    boxes   : (UltralyticsMD) raw box distribution logits (B, 4 * reg_max, A)
    scores  : (UltralyticsMD) raw class logits (B, nc, A)
"""

from __future__ import annotations

from pathlib import Path

import torch
import torchvision

from .common import MD_MODELS, ensure_yolov5, md_weights


def _freeze(model: torch.nn.Module) -> torch.nn.Module:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class YOLOv5MD:
    """A YOLOv5-family MegaDetector checkpoint (redwood, spruce)."""

    kind = "yolov5"

    def __init__(self, weights: str | Path, device: str | torch.device = "cuda", half: bool = False):
        ensure_yolov5()
        from models.experimental import attempt_load  # YOLOv5 code base

        self.device = torch.device(device)
        self.model = _freeze(attempt_load(str(weights), device=self.device, inplace=True, fuse=True))
        if half and self.device.type == "cuda":
            self.model.half()
        self.half = half and self.device.type == "cuda"
        self.detect = self.model.model[-1]
        self.strides = [int(s) for s in self.detect.stride.tolist()]
        self.channels = [m.in_channels for m in self.detect.m]
        self.nc = int(self.detect.nc)
        names = self.model.names
        self.names = dict(enumerate(names)) if isinstance(names, (list, tuple)) else dict(names)
        self._feats = None
        self.detect.register_forward_pre_hook(self._capture)

    def _capture(self, module, args):
        # Detect.forward overwrites its input list in place, so keep a shallow copy of the list itself.
        self._feats = list(args[0])

    @torch.no_grad()
    def __call__(self, img: torch.Tensor) -> dict:
        if self.half:
            img = img.half()
        out = self.model(img)
        pred = out[0] if isinstance(out, (tuple, list)) else out
        feats, self._feats = self._feats, None
        return {"feats": feats, "strides": self.strides, "pred": pred}


class UltralyticsMD:
    """A YOLO11-family MegaDetector checkpoint (larch, sorrel) or any ultralytics detection checkpoint."""

    kind = "ultralytics"

    def __init__(self, weights: str | Path, device: str | torch.device = "cuda", half: bool = False):
        from ultralytics.nn.tasks import load_checkpoint

        self.device = torch.device(device)
        model, _ = load_checkpoint(str(weights), device=self.device, fuse=False)
        self.model = _freeze(model)
        if half and self.device.type == "cuda":
            self.model.half()
        self.half = half and self.device.type == "cuda"
        head = self.model.model[-1]
        self.strides = [int(s) for s in head.stride.tolist()]
        self.channels = [seq[0].conv.in_channels for seq in head.cv2]
        self.reg_max = int(head.reg_max)
        self.nc = int(head.nc)
        self.names = dict(self.model.names)

    @torch.no_grad()
    def __call__(self, img: torch.Tensor) -> dict:
        if self.half:
            img = img.half()
        out = self.model(img)
        preds = out[1] if isinstance(out, tuple) else out
        if "one2many" in preds:  # end-to-end heads: distil from the one-to-many branch
            preds = preds["one2many"]
        return {"feats": list(preds["feats"]), "strides": self.strides, "boxes": preds["boxes"], "scores": preds["scores"]}


def load_md(name_or_path: str, device: str | torch.device = "cuda", half: bool = False, weights_dir: str = "weights"):
    """Load a MegaDetector model by name (redwood, spruce, larch, sorrel) or by checkpoint path."""
    p = Path(name_or_path)
    if p.suffix == ".pt" and p.exists():
        stem = p.stem.split("-")[-1].lower()
        kind = MD_MODELS.get(stem, ("ultralytics",))[0]
        weights = p
    else:
        name = name_or_path.lower().replace("mdv1000-", "")
        kind = MD_MODELS[name][0]
        weights = md_weights(name, weights_dir)
    return YOLOv5MD(weights, device, half) if kind == "yolov5" else UltralyticsMD(weights, device, half)


def xywh2xyxy(x: torch.Tensor) -> torch.Tensor:
    y = x.clone()
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y


def yolov5_scores(pred: torch.Tensor):
    """Dense YOLOv5 predictions (..., 5 + nc) -> (xyxy boxes, best class score = obj * cls, class index)."""
    pred = pred.float()
    cls_conf = pred[..., 5:] * pred[..., 4:5]
    conf, cls = cls_conf.max(-1)
    return xywh2xyxy(pred[..., :4]), conf, cls


def nms_yolov5(pred: torch.Tensor, conf_thres: float = 0.005, iou_thres: float = 0.45, max_det: int = 300,
               max_nms: int = 30000) -> list[torch.Tensor]:
    """Per-class NMS on dense YOLOv5 predictions. Returns one (n, 6) tensor [x1, y1, x2, y2, conf, cls] per image.

    Same logic as MegaDetector's own nms() (best class score = objectness * class probability), without the
    time limit of the YOLOv5 implementation.
    """
    out = []
    for x in pred:
        boxes, conf, cls = yolov5_scores(x)
        keep = conf > conf_thres
        boxes, conf, cls = boxes[keep], conf[keep], cls[keep]
        if conf.numel() > max_nms:
            top = conf.topk(max_nms).indices
            boxes, conf, cls = boxes[top], conf[top], cls[top]
        k = torchvision.ops.batched_nms(boxes, conf, cls, iou_thres)[:max_det]
        out.append(torch.cat([boxes[k], conf[k, None], cls[k, None].float()], 1))
    return out
