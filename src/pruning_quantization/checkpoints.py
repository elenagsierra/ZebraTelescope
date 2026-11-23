"""Load MegaDetector v1000 models, and save or load fine-tuned ones.

Saved models are YOLOv5 checkpoints with the run's settings inside, so MegaDetector loads them directly. QAT models are
torch.export programs (.pt2).
"""

import json
import logging
import os
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml

MODELS_DIR = Path(__file__).resolve().parent / "models"
NATIVE_SIZE = {"redwood": 1280, "cedar": 640, "larch": 640, "sorrel": 960, "spruce": 640}
MD_ONLY = ("cedar", "larch", "sorrel")  # not YOLOv5: no pruning or QAT


def init_yolov5():
    """
    Set up the YOLOv5 snapshot so MDv1000 checkpoints unpickle. Call before loading a model or building a dataloader.
    Import `yolov5.*` only inside functions: importing it at the top breaks loading cedar.
    :return: the snapshot's models.yolo module
    """
    from megadetector.detection import pytorch_detector

    for alias, value in (("int", int), ("float", float)):  # removed in NumPy 2, still used by the snapshot
        if not hasattr(np, alias):
            setattr(np, alias, value)
    pytorch_detector._initialize_yolo_imports("yolov5")
    from models import yolo

    yolo.DetectionModel = yolo.Model  # newer checkpoints use this name
    logging.getLogger("yolov5").setLevel(logging.WARNING)
    return yolo


def default_hyp():
    """YOLOv5's hyp.scratch-low with mosaic off."""
    yolo = init_yolov5()
    hyp = yaml.safe_load((Path(yolo.__file__).parents[1] / "data" / "hyps" / "hyp.scratch-low.yaml").read_text())
    return hyp | {"mosaic": 0.0}


def mdv1000_path(name):
    """Path of an MDv1000 checkpoint, downloaded the first time."""
    from megadetector.detection.run_detector import try_download_known_detector

    path = MODELS_DIR / "mdv1000" / f"md_v1000.0.0-{name}.pt"
    if not path.exists():
        downloaded = try_download_known_detector(f"mdv1000-{name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        shutil.copyfile(downloaded, tmp)
        os.replace(tmp, path)  # atomic, for parallel jobs
    return str(path)


def load_model(spec):
    """
    :param spec: an MDv1000 name (redwood, spruce) or the path of a saved .pt
    :return: (float model in eval mode, metadata with 'base_model' and 'image_size')
    """
    from megadetector.detection.pytorch_detector import read_metadata_from_megadetector_model_file

    path = mdv1000_path(spec) if spec in NATIVE_SIZE else spec
    init_yolov5()
    model = torch.load(path, map_location="cpu", weights_only=False)["model"].float().eval()
    model.requires_grad_(True)  # released checkpoints are frozen
    if getattr(model, "hyp", None) is None:
        model.hyp = default_hyp()
    if spec in NATIVE_SIZE:
        return model, {"base_model": spec, "image_size": NATIVE_SIZE[spec]}
    meta = read_metadata_from_megadetector_model_file(str(path))
    return model, meta


def save_model(model, path, metadata):
    """Save the whole model with its metadata."""
    from megadetector.detection.pytorch_detector import add_metadata_to_megadetector_model_file

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.nometa.pt")
    torch.save({"model": model.float().eval()}, tmp)
    add_metadata_to_megadetector_model_file(str(tmp), str(path), metadata)
    tmp.unlink()


def save_exported(program, path, metadata):
    """Save a QAT model with its metadata inside."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.export.save(program, str(path), extra_files={"metadata.json": json.dumps(metadata)})


def load_exported(path):
    """:return: (GraphModule, metadata)"""
    extra = {"metadata.json": ""}
    program = torch.export.load(str(path), extra_files=extra)
    return program.module(), json.loads(extra["metadata.json"])
