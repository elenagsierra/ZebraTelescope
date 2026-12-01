"""Host mAP of the exported .tflite files, against the same PyTorch model at the same fixed 16:9 input.

The .tflite runs in the LiteRT interpreter (the host build of the phone's runtime); its reference is the FP32 model or the INT8
fake-quant graph it was converted from. Both go through MegaDetector's pipeline with the same fixed-shape preprocessing.
One row per (file, eval set) in results/tflite_eval.csv, with the reference's metrics as ref_* and delta_mAP.

From src/device_benchmark:
    python eval_tflite.py --only spruce_640                # both files of an architecture
    python eval_tflite.py --only spruce_640 --limit 100    # quick check on 100 images per set, printed only
"""

import argparse
import copy
import datetime
import json
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pruning_quantization"))  # reuse the pruning/quantization modules

import checkpoints
import dataset
import evaluate
import export
import quantize
import results_csv

EVAL_SETS = ("test_serengeti", "test_gzcd")


class TFLiteModel(nn.Module):
    """A .tflite as a PyTorch module for MegaDetector: runs the interpreter one image at a time, then decodes in float."""

    def __init__(self, path, info, num_threads=8):
        super().__init__()
        self.interp = export.interpreter(path, num_threads, delegates=True)
        self.info = info
        self.stride = torch.tensor(info["decode"]["stride"])

    def forward(self, x, augment=False):
        shapes, layout = self.info["output_shapes"], self.info.get("layout")
        outs = [export.run_tflite(self.interp, xi[None].float().cpu().numpy(), shapes, layout) for xi in x]
        raw = [torch.from_numpy(np.concatenate(ys)).to(x.device) for ys in zip(*outs)]
        return quantize.decode(raw, self.info["decode"], x.shape), None


class Preprocessed(Sequence):
    """An eval set's images, preprocessed at the fixed shape when read (a whole set at once would take tens of GB)."""

    def __init__(self, detector, paths, img, shape):
        self.detector, self.paths, self.img, self.shape = detector, paths, img, shape

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        return export.preprocess_fixed(self.detector, self.paths[i], self.img, self.shape)


def with_model(detector, model):
    """A copy of MegaDetector's detector running another model (it keeps the original's model-type handling)."""
    det = copy.copy(detector)
    det.model = model
    return det


def evaluate_architecture(arch, models_dir, data, tflite_dir, device, limit=None):
    """
    Evaluate the FP32 and INT8 .tflite of one architecture and their references.
    :param limit: only the first `limit` images of each eval set
    :return: rows for tflite_eval.csv
    """
    _, detector = export.load_float(arch, models_dir, device)
    rows = []
    for precision in ("fp32", "int8"):
        path = Path(tflite_dir) / f"{arch.name}_{precision}.tflite"
        info = json.loads(path.with_suffix(".json").read_text())
        shape = info["input_shape"][2:]
        if precision == "fp32":
            reference = detector
        else:
            pt2 = Path(tflite_dir) / f"{arch.name}_int8.pt2" if arch.int8 == "ptq" else models_dir / arch.int8
            graph, meta = export.load_qat(pt2, device)
            reference = with_model(detector, quantize.QuantDetector(graph, meta))
        tflite = with_model(detector, TFLiteModel(path, info))
        tflite.device = "cpu"
        for name in EVAL_SETS:
            eval_set = dataset.load_eval_set(data, name)
            if not eval_set.coco["images"]:
                continue
            if limit:
                keep = {i["id"] for i in eval_set.coco["images"][:limit]}
                eval_set = dataset.EvalSet(dataset._subset(eval_set.coco, keep), eval_set.root, eval_set.groups)
            images = Preprocessed(detector, [eval_set.path(i) for i in eval_set.coco["images"]], arch.img, shape)
            ours = evaluate.evaluate(tflite, eval_set, arch.img, images=images)
            ref = evaluate.evaluate(reference, eval_set, arch.img, images=images)
            row = {"file": path.name, "arch": arch.name, "precision": precision, "source": info["source"], "eval_set": name}
            row |= {
                "n_images": len(eval_set.coco["images"]),
                "input_shape": f"{shape[1]}x{shape[0]}",
                "delta_mAP": ours["mAP"] - ref["mAP"],
            }
            rows.append(row | ours | {f"ref_{k}": v for k, v in ref.items()})
            print(f"{path.name} {name}: mAP {ours['mAP']:.4f} vs reference {ref['mAP']:.4f} (Δ {row['delta_mAP']:+.4f})", flush=True)
    return rows


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", help="comma-separated architecture names (default: all)")
    p.add_argument("--limit", type=int, help="first N images per eval set; prints results without writing them")
    p.add_argument("--pq", default=str(export.PQ), help="pruning_quantization folder with the models/ and data/ to read")
    p.add_argument("--data", help="data folder (default: <pq>/data)")
    p.add_argument("--tflite", default=str(HERE / "models"), help="folder with the exported .tflite and .json")
    p.add_argument("--out", default=str(HERE / "results" / "tflite_eval.csv"))
    return p.parse_args(argv)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    checkpoints.MODELS_DIR = Path(args.pq) / "models"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    archs = {a.name: a for a in export.architectures()}
    done = {r["file"] for r in results_csv.read_rows(args.out)}
    for name in args.only.split(",") if args.only else archs:
        if not args.limit and {f"{name}_fp32.tflite", f"{name}_int8.tflite"} <= done:
            print(f"{name} is already in {args.out}; skipping (drop its rows to rerun it)")
            continue
        rows = evaluate_architecture(
            archs[name], checkpoints.MODELS_DIR, args.data or Path(args.pq) / "data", args.tflite, device, args.limit
        )
        if not args.limit:
            timestamp = datetime.datetime.now().isoformat(timespec="seconds")
            command = "python eval_tflite.py " + shlex.join(argv)
            results_csv.append_rows([r | {"command": command, "timestamp": timestamp} for r in rows], args.out)


if __name__ == "__main__":
    main()
