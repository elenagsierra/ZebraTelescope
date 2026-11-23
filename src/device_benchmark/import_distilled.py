"""Copy the teammate's distilled students into pruning_quantization/models/distilled/ in a form MegaDetector loads.

Each run's best.pt (emd_distillation/distilled_model_weights/<run>/weights/best.pt, a plain ultralytics checkpoint) is saved as
<pq>/models/distilled/<run>.pt: its EMA model in float, with MegaDetector metadata (model_type 'ultralytics', image_size 640),
so evaluate.load_md_detector loads it as it loads larch and sorrel. YOLO26 students run their one-to-many head, with NMS, like
every other model. Runs already copied are skipped.

From src/device_benchmark:
    python import_distilled.py
"""

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pruning_quantization"))  # reuse the pruning/quantization modules

import checkpoints
import export

WEIGHTS = export.PQ.parents[1] / "emd_distillation" / "distilled_model_weights"
IMAGE_SIZE = 640  # the students' training size


def import_run(run, weights_dir, out_dir):
    """Save one run's best.pt for MegaDetector. :return: the saved path"""
    src = Path(weights_dir) / run / "weights" / "best.pt"
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    model = (ckpt.get("ema") or ckpt["model"]).float()
    model.model[-1].end2end = False  # YOLO26: the one-to-many head + NMS; MegaDetector's fuse() then drops the one-to-one head
    metadata = {"model_type": "ultralytics", "image_size": IMAGE_SIZE, "base_model": str(src), "ultralytics_version": ckpt.get("version")}
    path = Path(out_dir) / f"{run}.pt"
    checkpoints.save_model(model, path, metadata)
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default=str(WEIGHTS), help="folder with <run>/weights/best.pt")
    p.add_argument("--pq", default=str(export.PQ), help="pruning_quantization folder; files go to <pq>/models/distilled/")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    out_dir = Path(args.pq) / "models" / "distilled"
    for run in export.DISTILLED:
        if (out_dir / f"{run}.pt").exists():
            print(f"{run}: already imported")
            continue
        print(f"{run}: {import_run(run, args.weights, out_dir)}")


if __name__ == "__main__":
    main()
