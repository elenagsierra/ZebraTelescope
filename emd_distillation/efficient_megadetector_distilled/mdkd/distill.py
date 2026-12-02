"""Distil MegaDetector v1000-redwood into small YOLO students (ultralytics 8.4.224).

Students: YOLO11s, YOLOv5s (ultralytics' yolov5su: YOLOv5s backbone and neck with the anchor-free head),
YOLO26s and YOLO26n. Three techniques, combinable for the ablation study:

1. Supervised learning on teacher boxes ("pseudo-labels"): the training images are labelled by redwood
   (GZCD with mdkd.infer, Serengeti with LILA's redwood results) and the student trains on those boxes.

2. Feature imitation (Wang et al., "Distilling Object Detectors with Fine-grained Feature Imitation", CVPR 2019):
   a 1x1 adaptation conv maps each student neck level (P3-P5) to the channels of the redwood level with the same
   stride, and an L2 loss is applied only near objects (grid cells inside the teacher boxes). The paper builds the
   imitation mask from anchor/GT IoU; the students are anchor-free, so the mask is the set of cells whose centre
   falls inside an (enlarged) box. Teacher (YOLOv5x6) and student features are on different scales, so both are
   standardised per channel before the L2 (fi_norm, as in PKD, Cao et al. 2022).

3. Localization distillation (Zheng et al., "Localization Distillation for Dense Object Detection", CVPR 2022):
   at the student's positive locations, the student's box edges are pulled to the teacher's edge distributions.
   redwood's YOLOv5 head predicts one box per anchor rather than a distribution, so the teacher distribution of each
   edge is built from redwood's dense (pre-NMS) predictions around the object: every redwood box that overlaps the
   assigned object (IoU >= vote_iou) and contains the location votes for its edge positions with weight = its
   confidence (ld="vote"). The spread of the votes is the teacher's localization uncertainty.
     DFL students (YOLO11s, YOLOv5su; 16 bins per edge): KL(teacher distribution || student distribution).
     YOLO26 students (reg_max = 1, edges regressed directly, no distribution): smooth-L1 to the teacher's expected
     edge, divided by (1 + teacher std), so edges the teacher is unsure about count less.
   ld="dfl" uses a teacher that has a DFL head instead (MDv1000-larch, YOLO11L): LD exactly as in the paper.

The teacher runs online on the same augmented batch as the student (same letterbox/mosaic), so features and
boxes line up pixel for pixel. Teacher weights are frozen; the adaptation convs are trained with the student and
discarded afterwards. Saved checkpoints are plain ultralytics DetectionModels (load with YOLO("best.pt")).

    python -m mdkd.distill --data data/kd/data.yaml --student yolo26n.pt --name yolo26n__fi_ld --fi --ld vote
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import LOGGER, RANK
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss
from ultralytics.utils.torch_utils import unwrap_model

from .teachers import UltralyticsMD, YOLOv5MD, load_md, yolov5_scores

ULTRALYTICS_VERSION = "8.4.224"  # the trainer hooks below were written against this release


@dataclass
class KDConfig:
    teacher: str = "redwood"  # teacher for feature imitation and LD-vote (name or checkpoint path)
    fi: bool = False  # feature imitation
    fi_weight: float = 1.0
    fi_norm: bool = True  # standardise teacher and student features per channel before the L2
    fi_box_scale: float = 1.2  # imitation mask = cells inside the boxes enlarged by this factor ("near objects")
    fi_bg_weight: float = 0.0  # weight of the remaining (background) cells; 0 = Wang et al.
    ld: str = "none"  # none | vote (redwood votes) | dfl (DFL teacher, e.g. larch)
    ld_weight: float = 1.0
    ld_T: float = 10.0  # temperature for ld="dfl" (LD paper)
    ld_teacher: str = "larch"  # teacher for ld="dfl"
    vote_conf: float = 0.05  # teacher boxes below this score do not vote
    vote_iou: float = 0.6  # teacher boxes must overlap the assigned object by this IoU to vote
    half_teacher: bool = True  # run the teacher in fp16 on GPU


class _KDState:
    """Training-time state kept outside the model, so it is never deep-copied into the EMA or saved."""

    def __init__(self):
        self.cfg = KDConfig()
        self.teachers: dict[str, YOLOv5MD | UltralyticsMD] = {}
        self.adapters: nn.ModuleList | None = None
        self.level_map: list[tuple[int, int, int]] = []  # (student level, teacher level, stride)

    def teacher(self, name: str, device) -> YOLOv5MD | UltralyticsMD:
        key = f"{name}@{device}"
        if key not in self.teachers:
            LOGGER.info(f"KD: loading teacher {name}")
            self.teachers[key] = load_md(name, device=device, half=self.cfg.half_teacher)
        return self.teachers[key]


KD = _KDState()


def setup_kd(student: DetectionModel, device) -> None:
    """Load the teachers and build the feature adaptation layers (called once the student is on its device)."""
    cfg = KD.cfg
    head = student.model[-1]
    s_strides = [int(s) for s in head.stride.tolist()]
    if cfg.ld != "none" and head.reg_max <= 1:
        LOGGER.info("KD: student head regresses edges directly (reg_max=1, YOLO26): LD uses the teacher's "
                    "expected edges, weighted by its certainty")
    if cfg.fi or cfg.ld == "vote":
        t = KD.teacher(cfg.teacher, device)
        if cfg.ld == "vote" and not isinstance(t, YOLOv5MD):
            raise ValueError("ld='vote' needs a YOLOv5-family teacher (redwood); use ld='dfl' for YOLO11 teachers")
    if cfg.ld == "dfl":
        t = KD.teacher(cfg.ld_teacher, device)
        if not isinstance(t, UltralyticsMD) or t.reg_max <= 1 or t.strides != s_strides or \
                (head.reg_max > 1 and t.reg_max != head.reg_max):
            raise ValueError(f"ld='dfl' needs a DFL teacher with the student's strides {s_strides} "
                             f"(and reg_max {head.reg_max} for DFL students); got {cfg.ld_teacher}")
    KD.adapters, KD.level_map = None, []
    if cfg.fi:
        t = KD.teacher(cfg.teacher, device)
        s_ch = [seq[0].conv.in_channels for seq in head.cv2]
        convs = []
        for i, (c, s) in enumerate(zip(s_ch, s_strides)):
            if s not in t.strides:
                LOGGER.warning(f"KD: no teacher level with stride {s}; level {i} is not imitated")
                continue
            j = t.strides.index(s)
            KD.level_map.append((i, j, s))
            convs.append(nn.Conv2d(c, t.channels[j], 1))
        KD.adapters = nn.ModuleList(convs).to(device)
        LOGGER.info("KD: feature imitation " + ", ".join(
            f"P{s.bit_length() - 1} {s_ch[i]}->{t.channels[j]}" for i, j, s in KD.level_map))


# --------------------------------------------------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------------------------------------------------


def _teacher_forward(teacher, img: torch.Tensor) -> dict:
    """Run a teacher on the training batch, padding bottom/right to a multiple of its largest stride."""
    s = max(teacher.strides)
    ph, pw = (-img.shape[-2]) % s, (-img.shape[-1]) % s
    if ph or pw:
        img = F.pad(img, (0, pw, 0, ph), value=114 / 255)
    return teacher(img)


def box_mask(batch: dict, b: int, h: int, w: int, stride: int, scale: float) -> torch.Tensor:
    """(B, 1, h, w) mask of grid cells whose centre lies inside a (scaled) target box, plus each box's centre cell."""
    device = batch["img"].device
    mask = torch.zeros(b, h, w, device=device)
    boxes = batch["bboxes"].to(device).float()
    if boxes.numel() == 0:
        return mask[:, None]
    bidx = batch["batch_idx"].to(device).long().view(-1)
    H, W = batch["img"].shape[-2:]
    xc, yc = boxes[:, 0] * W, boxes[:, 1] * H
    hw, hh = boxes[:, 2] * W * scale / 2, boxes[:, 3] * H * scale / 2
    gx = (torch.arange(w, device=device) + 0.5) * stride
    gy = (torch.arange(h, device=device) + 0.5) * stride
    in_x = (gx[None] >= (xc - hw)[:, None]) & (gx[None] <= (xc + hw)[:, None])  # (n, w)
    in_y = (gy[None] >= (yc - hh)[:, None]) & (gy[None] <= (yc + hh)[:, None])  # (n, h)
    inside = in_y[:, :, None] & in_x[:, None, :]  # (n, h, w)
    n = torch.arange(len(boxes), device=device)
    ci = (xc / stride).long().clamp(0, w - 1)
    cj = (yc / stride).long().clamp(0, h - 1)
    inside[n, cj, ci] = True  # tiny (distant) animals still get their centre cell
    mask.index_add_(0, bidx, inside.float())
    return mask.clamp_(max=1.0)[:, None]


def _standardize(x: torch.Tensor) -> torch.Tensor:
    mu = x.mean(dim=(2, 3), keepdim=True)
    sd = x.std(dim=(2, 3), keepdim=True)
    return (x - mu) / (sd + 1e-6)


def feature_imitation_loss(s_feats: list[torch.Tensor], t_feats: list[torch.Tensor], batch: dict) -> torch.Tensor:
    cfg = KD.cfg
    total = s_feats[0].new_zeros((), dtype=torch.float32)
    for k, (i, j, stride) in enumerate(KD.level_map):
        sf, tf = s_feats[i], t_feats[j]
        b, _, h, w = sf.shape
        if tf.shape[-2] >= h and tf.shape[-1] >= w:
            tf = tf[..., :h, :w]  # teacher input was padded bottom/right
        else:
            tf = F.interpolate(tf.float(), size=(h, w), mode="bilinear", align_corners=False)
        sa = KD.adapters[k](sf).float()
        tf = tf.float()
        if cfg.fi_norm:
            sa, tf = _standardize(sa), _standardize(tf)
        m = box_mask(batch, b, h, w, stride, cfg.fi_box_scale)
        wmap = m + cfg.fi_bg_weight * (1 - m)
        denom = (wmap.sum() * sa.shape[1]).clamp(min=1.0)
        total = total + ((sa - tf).pow(2) * wmap).sum() / denom
    return total / max(len(KD.level_map), 1)


def _student_edges(s_boxes: torch.Tensor, fg_mask: torch.Tensor, reg_max: int) -> torch.Tensor:
    """Student box outputs at the positive locations: (P, 4, reg_max) logits, or (P, 4) distances if reg_max == 1."""
    b, _, a = s_boxes.shape
    pos = fg_mask.nonzero(as_tuple=True)
    s = s_boxes.permute(0, 2, 1)
    return (s.reshape(b, a, 4, reg_max)[pos] if reg_max > 1 else s[pos]).float()


@torch.no_grad()
def vote_pairs(fg_mask, target_bboxes, anchor_points, stride_tensor, pred, conf_thr, iou_thr):
    """Pair each positive student location with the redwood boxes that vote for its edges.

    A dense (pre-NMS) redwood box votes for a location when it overlaps the object assigned to that location
    (IoU >= iou_thr), contains the location and scores >= conf_thr; its vote weight is its score.
    Yields (sel, d, w) per image: positive indices (in fg_mask.nonzero() order), edge distances of every candidate
    box in stride units (Ps, C, 4) and vote weights (Ps, C).
    """
    b_idx, a_idx = fg_mask.nonzero(as_tuple=True)
    gt = target_bboxes[b_idx, a_idx].float()  # (P, 4) assigned object, xyxy pixels
    pts = (anchor_points[a_idx] * stride_tensor[a_idx]).float()  # (P, 2) location, pixels
    st = stride_tensor[a_idx, 0].float()  # (P,)
    t_boxes, t_conf, _ = yolov5_scores(pred)  # (B, N, 4), (B, N)
    for bi in range(fg_mask.shape[0]):
        sel = (b_idx == bi).nonzero().squeeze(1)
        if sel.numel() == 0:
            continue
        keep = t_conf[bi] > conf_thr
        tb, tc = t_boxes[bi][keep], t_conf[bi][keep]
        if tc.numel() == 0:
            continue
        ug, inv = torch.unique(gt[sel], dim=0, return_inverse=True)
        iou = torchvision.ops.box_iou(ug, tb)  # (U, C)
        cols = (iou >= iou_thr).any(0)
        if not cols.any():
            continue
        tb, tc, iou = tb[cols], tc[cols], iou[:, cols]
        pt, s = pts[sel], st[sel]
        d = torch.stack([pt[:, None, 0] - tb[None, :, 0], pt[:, None, 1] - tb[None, :, 1],
                         tb[None, :, 2] - pt[:, None, 0], tb[None, :, 3] - pt[:, None, 1]], -1) / s[:, None, None]
        valid = (iou[inv] >= iou_thr) & (d > 0).all(-1)
        yield sel, d, tc[None, :] * valid


@torch.no_grad()
def vote_distributions(fg_mask, target_bboxes, anchor_points, stride_tensor, pred, reg_max, conf_thr, iou_thr):
    """Teacher edge distributions (P, 4, reg_max) from the votes (each vote spread over its two nearest bins)."""
    p = int(fg_mask.sum())
    target = torch.zeros(p, 4, reg_max, device=pred.device)
    has = torch.zeros(p, dtype=torch.bool, device=pred.device)
    for sel, d, w in vote_pairs(fg_mask, target_bboxes, anchor_points, stride_tensor, pred, conf_thr, iou_thr):
        d = d.clamp(0, reg_max - 1 - 0.01)
        lo = d.floor().long()
        wr = d - lo
        tgt = torch.zeros(len(sel), 4, reg_max, device=pred.device)
        tgt.scatter_add_(2, lo.permute(0, 2, 1), ((1 - wr) * w[..., None]).permute(0, 2, 1))
        tgt.scatter_add_(2, (lo + 1).permute(0, 2, 1), (wr * w[..., None]).permute(0, 2, 1))
        ws = w.sum(1)
        target[sel] = tgt / ws.clamp(min=1e-9)[:, None, None]
        has[sel] = ws > 0
    return target, has


@torch.no_grad()
def vote_moments(fg_mask, target_bboxes, anchor_points, stride_tensor, pred, conf_thr, iou_thr):
    """Weighted mean (P, 4) and standard deviation (P, 4) of the voted edge distances, in stride units."""
    p = int(fg_mask.sum())
    mu = torch.zeros(p, 4, device=pred.device)
    sd = torch.zeros(p, 4, device=pred.device)
    has = torch.zeros(p, dtype=torch.bool, device=pred.device)
    for sel, d, w in vote_pairs(fg_mask, target_bboxes, anchor_points, stride_tensor, pred, conf_thr, iou_thr):
        ws = w.sum(1, keepdim=True)  # (Ps, 1)
        m = (w[..., None] * d).sum(1) / ws.clamp(min=1e-9)
        var = (w[..., None] * (d - m[:, None]) ** 2).sum(1) / ws.clamp(min=1e-9)
        mu[sel], sd[sel], has[sel] = m, var.sqrt(), ws.squeeze(1) > 0
    return mu, sd, has


def _kl(target: torch.Tensor, s_logits: torch.Tensor, T: float = 1.0) -> torch.Tensor:
    """KL(target || softmax(s / T)) over the last dim, scaled by T^2 (Hinton et al.)."""
    return (target * (torch.log(target.clamp(min=1e-9)) - F.log_softmax(s_logits / T, -1))).sum(-1) * T * T


def _soft_l1(s: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    """Uncertainty-weighted smooth-L1 to the teacher's edges: edges the teacher is unsure about count less."""
    return F.smooth_l1_loss(s, mu, reduction="none", beta=1.0) / (1.0 + sd)


def localization_distillation_loss(s_boxes, assigned, reg_max: int, t_out: dict | None, t_dfl: dict | None):
    """LD at the student's positive locations.

    student with DFL head (YOLO11, YOLOv5u):  KL between teacher and student edge distributions (LD paper)
    student without (YOLO26, reg_max = 1):    the student regresses each edge directly, so it is pulled to the
                                              teacher's expected edge, weighted by the teacher's certainty
    teacher: redwood votes (t_out) or a DFL teacher such as larch (t_dfl)
    """
    cfg = KD.cfg
    fg_mask, _, target_bboxes, anchor_points, stride_tensor = assigned
    if not fg_mask.any():
        return s_boxes.sum() * 0.0
    s = _student_edges(s_boxes, fg_mask, reg_max)
    if t_dfl is not None:  # DFL teacher: same anchors as the student
        rt = t_dfl["boxes"].shape[1] // 4
        if t_dfl["boxes"].shape[2] != s_boxes.shape[2]:
            raise ValueError("DFL teacher and student have different anchor grids")
        t = _student_edges(t_dfl["boxes"], fg_mask, rt)  # (P, 4, rt) teacher logits
        if reg_max > 1:
            loss = _kl(F.softmax(t / cfg.ld_T, -1), s, cfg.ld_T)
        else:
            p = F.softmax(t, -1)
            bins = torch.arange(rt, device=t.device, dtype=p.dtype)
            mu = (p * bins).sum(-1)
            sd = (p * (bins - mu[..., None]) ** 2).sum(-1).sqrt()
            loss = _soft_l1(s, mu, sd)
        return loss.mean()
    args = (fg_mask, target_bboxes, anchor_points, stride_tensor, t_out["pred"])
    if reg_max > 1:
        target, has = vote_distributions(*args, reg_max, cfg.vote_conf, cfg.vote_iou)
        loss = _kl(target, s)  # (P, 4)
    else:
        mu, sd, has = vote_moments(*args, cfg.vote_conf, cfg.vote_iou)
        loss = _soft_l1(s, mu, sd)
    return (loss.mean(-1) * has).sum() / has.sum().clamp(min=1)


class DistillCriterion:
    """Ultralytics detection loss + feature imitation + localization distillation.

    Returns the same (loss, loss_items) pair as the ultralytics criterion, with 'fi_loss' / 'ld_loss' added to the
    items when enabled. Distillation terms are only computed while gradients are on (training); during validation
    they are reported as 0 so the validator's loss keys match.
    """

    def __init__(self, model: DetectionModel):
        head = model.model[-1]
        self.e2e = getattr(head, "one2one_cv2", None) is not None
        self.base = E2ELoss(model) if self.e2e else v8DetectionLoss(model)
        self.reg_max = int(head.reg_max)

    # E2ELoss keeps a one-to-many/one-to-one schedule that the trainer advances every epoch
    def update(self):
        if hasattr(self.base, "update"):
            self.base.update()

    @property
    def updates(self):
        return getattr(self.base, "updates", 0)

    @updates.setter
    def updates(self, v):
        if hasattr(self.base, "updates"):
            self.base.updates = v

    def __call__(self, preds, batch):
        cfg = KD.cfg
        preds = preds[1] if isinstance(preds, tuple) else preds
        training = torch.is_grad_enabled()
        use_ld = cfg.ld != "none"
        assigned = None
        if self.e2e:
            loss, items = self.base(preds, batch)
            loss, head = loss.sum(), preds["one2many"]
            if training and use_ld:
                assigned = self.base.one2many.get_assigned_targets_and_loss(head, batch)[0]
        else:
            assigned, loss3, items = self.base.get_assigned_targets_and_loss(preds, batch)
            head = preds
            loss = loss3.sum() * head["boxes"].shape[0]
        bs = head["boxes"].shape[0]
        items = dict(items)
        fi = ld = loss.new_zeros(())
        if training and (cfg.fi or use_ld):
            img = batch["img"]
            t_out = _teacher_forward(KD.teacher(cfg.teacher, img.device), img) if (cfg.fi or cfg.ld == "vote") else None
            if cfg.fi:
                fi = feature_imitation_loss(head["feats"], t_out["feats"], batch)
            if use_ld:
                t_dfl = _teacher_forward(KD.teacher(cfg.ld_teacher, img.device), img) if cfg.ld == "dfl" else None
                ld = localization_distillation_loss(head["boxes"], assigned, self.reg_max, t_out, t_dfl)
        if cfg.fi:
            items["fi_loss"] = fi.detach()
        if use_ld:
            items["ld_loss"] = ld.detach()
        return loss + (cfg.fi_weight * fi + cfg.ld_weight * ld) * bs, items


# --------------------------------------------------------------------------------------------------------------------
# Trainer
# --------------------------------------------------------------------------------------------------------------------


class DistillDetectionModel(DetectionModel):
    """A DetectionModel whose criterion adds the distillation terms (saved as a plain DetectionModel)."""

    def init_criterion(self):
        return DistillCriterion(self)


class DistillTrainer(DetectionTrainer):
    """DetectionTrainer with an online teacher. Single GPU only (the teacher and adapters are not wrapped in DDP)."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = DistillDetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        model = self.set_model_names_for_load(model)
        if weights:
            model.load(weights)
        return model

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        optimizer = super().build_optimizer(model, name, lr, momentum, decay, iterations)
        setup_kd(unwrap_model(model), self.device)
        if KD.adapters is not None:
            group = {"params": list(KD.adapters.parameters()), "weight_decay": 0.0, "param_group": "kd"}
            if any("use_muon" in g for g in optimizer.param_groups):
                group["use_muon"] = False
            optimizer.add_param_group(group)
        return optimizer

    def save_model(self):
        # Save the EMA as a plain DetectionModel so the checkpoint loads anywhere without this module.
        ema = self.ema.ema
        cls = ema.__class__
        ema.__class__ = DetectionModel
        try:
            return super().save_model()
        finally:
            ema.__class__ = cls


def ensure_best(run_dir: str | Path) -> Path:
    """Return <run>/weights/best.pt, recreating it from last.pt if it is missing (e.g. a failed write to a
    network drive). Called after every training and for runs that were already finished."""
    best, last = Path(run_dir) / "weights" / "best.pt", Path(run_dir) / "weights" / "last.pt"
    if not best.exists():
        if not last.exists():
            raise FileNotFoundError(f"neither {best} nor {last} exists")
        LOGGER.warning(f"KD: {best} is missing (e.g. a failed write to a network drive); using last.pt instead")
        shutil.copy(last, best)
    return best


def train(data: str, student: str = "yolo11s.pt", name: str = "student", kd: KDConfig | None = None,
          epochs: int = 100, imgsz: int = 640, batch: int = 16, project: str | None = None, resume: bool = False,
          **overrides) -> Path:
    """Train one student. kd=None (all techniques off) = supervised learning on the teacher boxes only.

    resume=True continues <project>/<name>/weights/last.pt (e.g. after a Colab disconnect); kd must be the same.
    A finished run contains kd_config.json.
    """
    import ultralytics

    if ultralytics.__version__ != ULTRALYTICS_VERSION:
        LOGGER.warning(f"KD: written for ultralytics {ULTRALYTICS_VERSION}, found {ultralytics.__version__}")
    KD.cfg = kd or KDConfig()
    if overrides.get("multi_scale"):
        raise ValueError("multi_scale is not supported with an online teacher")
    if resume:
        last = Path(project or "runs/detect") / name / "weights" / "last.pt"
        model = YOLO(str(last))
        model.train(resume=True, trainer=DistillTrainer)
    else:
        extra = {"project": project} if project else {}
        model = YOLO(student)
        model.train(data=data, epochs=epochs, imgsz=imgsz, batch=batch, name=name, trainer=DistillTrainer,
                    **extra, **overrides)
    save_dir = Path(model.trainer.save_dir)
    ensure_best(save_dir)
    (save_dir / "kd_config.json").write_text(json.dumps({"student": student, **asdict(KD.cfg)}, indent=2))
    KD.adapters, KD.level_map = None, []
    return save_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset yaml from mdkd.labels (teacher pseudo-labels)")
    ap.add_argument("--student", default="yolo11s.pt", help="yolo11s.pt, yolov5su.pt, yolo26s.pt, yolo26n.pt, ...")
    ap.add_argument("--name", default="student")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--fi", action="store_true", help="feature imitation")
    ap.add_argument("--fi-weight", type=float, default=1.0)
    ap.add_argument("--ld", choices=["none", "vote", "dfl"], default="none", help="localization distillation")
    ap.add_argument("--ld-weight", type=float, default=1.0)
    ap.add_argument("--teacher", default="redwood")
    ap.add_argument("--ld-teacher", default="larch")
    ap.add_argument("--project", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true", help="continue <project>/<name>/weights/last.pt")
    a = ap.parse_args()
    kd = KDConfig(teacher=a.teacher, fi=a.fi, fi_weight=a.fi_weight, ld=a.ld, ld_weight=a.ld_weight,
                  ld_teacher=a.ld_teacher)
    print(train(a.data, a.student, a.name, kd, a.epochs, a.imgsz, a.batch, project=a.project, resume=a.resume,
                workers=a.workers))


if __name__ == "__main__":
    main()
