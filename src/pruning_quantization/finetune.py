"""Fine-tune after pruning or quantization, for QAT, and for BN-scale sparsity training.

A short loop on YOLOv5's dataloader, loss, and EMA. YOLOv5's train.py would rebuild the model from its YAML and undo
pruning. Multi-GPU runs use DDP under torchrun.
"""

import math
import os
import time

import checkpoints
import dataset
import prune
import quantize
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

LR, QAT_LR = 1e-3, 1e-4  # 1/10 and 1/100 of YOLOv5's lr0
NOMINAL_BATCH = 64  # images per optimizer step
WARMUP_FRACTION = 0.10
QAT_FREEZE_BN, QAT_FREEZE_OBSERVERS = 1 / 2, 2 / 3  # fraction of QAT steps before freezing


def setup_device():
    """Return this process's GPU under torchrun, else cuda:0 or the CPU."""
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        if not dist.is_initialized():
            dist.init_process_group("nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        return torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def is_main():
    return not dist.is_initialized() or dist.get_rank() == 0


def detection_loss(model):
    """YOLOv5's ComputeLoss, with later YOLOv5's build_targets fix for current torch (integer clamp bounds)."""
    from yolov5.utils.loss import ComputeLoss

    class DetectionLoss(ComputeLoss):
        def build_targets(self, p, targets):
            na, nt = self.na, targets.shape[0]
            tcls, tbox, indices, anch = [], [], [], []
            gain = torch.ones(7, device=self.device)
            ai = torch.arange(na, device=self.device).float().view(na, 1).repeat(1, nt)
            targets = torch.cat((targets.repeat(na, 1, 1), ai[..., None]), 2)
            g = 0.5
            off = torch.tensor([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]], device=self.device).float() * g
            for i in range(self.nl):
                anchors, shape = self.anchors[i], p[i].shape
                gain[2:6] = torch.tensor(shape)[[3, 2, 3, 2]]
                t = targets * gain
                if nt:
                    r = t[..., 4:6] / anchors[:, None]
                    t = t[torch.max(r, 1 / r).max(2)[0] < self.hyp["anchor_t"]]
                    gxy = t[:, 2:4]
                    gxi = gain[[2, 3]] - gxy
                    j, k = ((gxy % 1 < g) & (gxy > 1)).T
                    l, m = ((gxi % 1 < g) & (gxi > 1)).T
                    j = torch.stack((torch.ones_like(j), j, k, l, m))
                    t = t.repeat((5, 1, 1))[j]
                    offsets = (torch.zeros_like(gxy)[None] + off[:, None])[j]
                else:
                    t, offsets = targets[0], 0
                bc, gxy, gwh, a = t.chunk(4, 1)
                a, (b, c) = a.long().view(-1), bc.long().T
                gij = (gxy - offsets).long()
                gi, gj = gij.T
                indices.append((b, a, gj.clamp_(0, shape[2] - 1), gi.clamp_(0, shape[3] - 1)))  # the fix
                tbox.append(torch.cat((gxy - gij, gwh), 1))
                anch.append(anchors[a])
                tcls.append(c)
            return tcls, tbox, indices, anch

    return DetectionLoss(model)


def lr_factor(step, total, warmup, final):
    """Linear warm-up, then YOLOv5's cosine decay to `final`."""
    if step < warmup:
        return step / warmup
    from yolov5.utils.general import one_cycle

    return one_cycle(1, final, max(1, total - warmup))(step - warmup)


def finetune(model, data, img, epochs, device, *, loss_model=None, batch_per_gpu=8, workers=8, bn_sparsity=0.0, qat=False):
    """
    Fine-tune on lists/train.txt and return the final EMA weights.
    :param model: float YOLOv5 model, or a QAT-prepared graph
    :param loss_model: the float model that defines the loss (for QAT graphs)
    :param bn_sparsity: λ of the sparsity term λ·Σ|γ|
    """
    from yolov5.utils.torch_utils import ModelEMA

    loss_model = loss_model or model
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = int(os.environ.get("LOCAL_RANK", "-1")) if world > 1 else -1
    hyp = checkpoints.default_hyp()
    loader = dataset.train_loader(data, "train", img, batch_per_gpu, int(loss_model.stride.max()), hyp, rank, workers)
    lr = QAT_LR if qat else LR
    accumulate = max(1, round(NOMINAL_BATCH / (batch_per_gpu * world)))
    total_steps = epochs * math.ceil(len(loader) / accumulate)
    warmup = max(1, round(WARMUP_FRACTION * total_steps))

    model.to(device)
    loss_fn = detection_loss(loss_model.to(device))
    if qat:
        quantize.move_exported_model_to_train(model)
    else:
        model.train()
        prune.detach_masked_weights(model)  # so ModelEMA can copy it
    decay, no_decay = [], []  # no weight decay on biases and BN weights, as in YOLOv5
    for name, p in model.named_parameters():
        (no_decay if name.endswith(".bias") or ".bn." in name else decay).append(p)
    weight_decay = hyp["weight_decay"] * batch_per_gpu * world * accumulate / NOMINAL_BATCH
    optimizer = torch.optim.SGD(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay}], lr=lr, momentum=hyp["momentum"], nesterov=True
    )
    gammas = [p for name, p in model.named_parameters() if name.endswith("bn.weight")] if bn_sparsity else []
    train_model = DistributedDataParallel(model, device_ids=[device.index]) if world > 1 else model
    ema = ModelEMA(model) if is_main() else None
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not qat)

    step, start = 0, time.time()
    for epoch in range(epochs):
        if world > 1:
            loader.sampler.set_epoch(epoch)
        for i, (imgs, targets, _, _) in enumerate(loader):
            with torch.autocast(device.type, enabled=scaler.is_enabled()):
                loss, _ = loss_fn(train_model(imgs.to(device).float() / 255), targets.to(device))
            scaler.scale(loss * world).backward()  # undo DDP's averaging of YOLOv5's summed loss
            if (i + 1) % accumulate and i + 1 < len(loader):
                continue
            scaler.unscale_(optimizer)
            for g in gammas:
                g.grad += bn_sparsity * NOMINAL_BATCH * torch.sign(g.detach())  # λ·Σ|γ| per image
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if ema:
                ema.update(model)
            step += 1
            for group in optimizer.param_groups:
                group["lr"] = lr * lr_factor(step, total_steps, warmup, hyp["lrf"])
                group["momentum"] = hyp["warmup_momentum"] + (hyp["momentum"] - hyp["warmup_momentum"]) * min(1.0, step / warmup)
            if qat and step == math.ceil(QAT_FREEZE_BN * total_steps):
                quantize.freeze_bn_stats(model)
            if qat and step == math.ceil(QAT_FREEZE_OBSERVERS * total_steps):
                quantize.freeze_observers(model)
        if is_main():
            print(f"epoch {epoch + 1}/{epochs}: loss {loss.item():.4f}, {(time.time() - start) / max(1, step):.2f} s/step")
    final = ema.ema if ema else model
    if qat:
        quantize.move_exported_model_to_eval(final)
    else:
        final.eval()
    if is_main():
        print(f"fine-tuned: {step} steps, {(time.time() - start) / max(1, step):.2f} s/step")
    return final
