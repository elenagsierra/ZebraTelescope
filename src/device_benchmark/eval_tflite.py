"""Host mAP of the exported .tflite files, against the same PyTorch model at the same fixed 16:9 input.

The .tflite runs in the LiteRT interpreter (the host build of the phone's runtime); its reference is the FP32 model or the INT8
fake-quant graph it was converted from. Both go through MegaDetector's pipeline with the same fixed-shape preprocessing.
One row per (file, eval set) in results/tflite_eval.csv, with the reference's metrics as ref_* and delta_mAP, and the
runtime the metrics come from ('litert'; rows from before that column have it empty).

Large eval sets (test_telescope) score each file once, by the runtime that is fast and still matches the phone:
- `--reference`: the PyTorch model a file was converted from, on the GPU, for FP32 and QAT INT8 files (exact_reference);
  rows have runtime 'pytorch' and no ref_*.
- PTQ INT8 files run as .tflite on CPUs in shards: `--shard k/n` saves the detections of every n-th image from the k-th in
  shards/ next to --out (results/shards/), and `--merge n` scores each file's n shards together (runtime 'litert', no ref_*).
With --distilled, the files are the distilled students' (models_distilled/), and rows go to results/distilled/tflite_eval.csv.
All modes report the same metrics (evaluate.score: mAP, AP50, precision and recall overall and per box size; no bootstrap intervals).

From src/device_benchmark:
    python eval_tflite.py --only spruce_640                # both files of an architecture
    python eval_tflite.py --only spruce_640 --limit 100    # quick check on 100 images per set, printed only
    python eval_tflite.py --eval-sets test_telescope --reference     # FP32 and QAT INT8 files, on the GPU
    python eval_tflite.py --eval-sets test_telescope --shard 0/8     # PTQ INT8 files; once all 8 shards are saved, --merge 8
"""

import argparse
import copy
import datetime
import json
import os
import shlex
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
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


def exact_reference(arch, precision):
    """
    Whether the PyTorch model a .tflite was converted from scores like the .tflite: FP32 and QAT INT8 do (within 0.003 mAP on
    test_gzcd and test_serengeti), PTQ INT8 doesn't (sorrel's .tflite scored 0.03 mAP below its fake-quant graph).
    """
    return precision == "fp32" or arch.int8 != "ptq"


def load_reference(arch, precision, detector, models_dir, tflite_dir, device):
    """The PyTorch model a .tflite was converted from: the FP32 model, or the INT8 fake-quant graph (QAT, or PTQ's .pt2)."""
    if precision == "fp32":
        return detector
    pt2 = Path(tflite_dir) / f"{arch.name}_int8.pt2" if arch.int8 == "ptq" else models_dir / arch.int8
    graph, meta = export.load_qat(pt2, device)
    return with_model(detector, quantize.QuantDetector(graph, meta))


def file_row(arch, precision, info, name, eval_set, runtime):
    """A row's identity columns: the file, its eval set, and the runtime its metrics come from."""
    shape = info["input_shape"][2:]
    row = {"file": f"{arch.name}_{precision}.tflite", "arch": arch.name, "precision": precision, "source": info["source"]}
    return row | {"eval_set": name, "runtime": runtime, "n_images": len(eval_set.coco["images"]), "input_shape": f"{shape[1]}x{shape[0]}"}


def evaluate_architecture(arch, models_dir, data, tflite_dir, device, eval_sets=EVAL_SETS, limit=None):
    """
    Evaluate the FP32 and INT8 .tflite of one architecture and their references.
    :param eval_sets: names for dataset.load_eval_set
    :param limit: only the first `limit` images of each eval set
    :return: rows for tflite_eval.csv
    """
    _, detector = export.load_float(arch, models_dir, device)
    rows = []
    for precision in ("fp32", "int8"):
        path = Path(tflite_dir) / f"{arch.name}_{precision}.tflite"
        info = json.loads(path.with_suffix(".json").read_text())
        shape = info["input_shape"][2:]
        reference = load_reference(arch, precision, detector, models_dir, tflite_dir, device)
        tflite = with_model(detector, TFLiteModel(path, info))
        tflite.device = "cpu"
        for name in eval_sets:
            eval_set = dataset.load_eval_set(data, name)
            if not eval_set.coco["images"]:
                continue
            if limit:
                keep = {i["id"] for i in eval_set.coco["images"][:limit]}
                eval_set = dataset.EvalSet(dataset._subset(eval_set.coco, keep), eval_set.root, eval_set.groups)
            images = Preprocessed(detector, [eval_set.path(i) for i in eval_set.coco["images"]], arch.img, shape)
            ours = evaluate.evaluate(tflite, eval_set, arch.img, n_boot=None, images=images)
            ref = evaluate.evaluate(reference, eval_set, arch.img, n_boot=None, images=images)
            row = file_row(arch, precision, info, name, eval_set, "litert") | {"delta_mAP": ours["mAP"] - ref["mAP"]}
            rows.append(row | ours | {f"ref_{k}": v for k, v in ref.items()})
            print(f"{path.name} {name}: mAP {ours['mAP']:.4f} vs reference {ref['mAP']:.4f} (Δ {row['delta_mAP']:+.4f})", flush=True)
    return rows


def shard_path(shards, file, eval_set, k, n):
    """Saved shard detections: <shards>/<eval set>/<file stem>_<k>of<n>.npz"""
    return Path(shards) / eval_set / f"{Path(file).stem}_{k}of{n}.npz"


def predict_shard(arch, models_dir, eval_sets, pending, tflite_dir, device, shard, shards):
    """
    Save the .tflite detections of one architecture's files without an exact reference (PTQ INT8) on shard k of n of each
    eval set (every n-th image from the k-th, so each shard has a similar mix of clips); shards already saved are skipped.
    :param eval_sets: {name: dataset.EvalSet}
    :param pending: (precision, eval set) pairs not yet in the results
    :param shard: (k, n)
    :param shards: folder for the saved detections
    """
    k, n = shard
    detector = None
    for precision in ("fp32", "int8"):
        if exact_reference(arch, precision):
            continue
        path = Path(tflite_dir) / f"{arch.name}_{precision}.tflite"
        info = json.loads(path.with_suffix(".json").read_text())
        for name, eval_set in eval_sets.items():
            out = shard_path(shards, path.name, name, k, n)
            if (precision, name) not in pending or out.exists():
                continue
            if detector is None:
                _, detector = export.load_float(arch, models_dir, device)
            tflite = with_model(detector, TFLiteModel(path, info))
            tflite.device = "cpu"
            images = eval_set.coco["images"][k::n]
            preprocessed = Preprocessed(detector, [eval_set.path(i) for i in images], arch.img, info["input_shape"][2:])
            results = evaluate.to_coco_results(evaluate.predict(tflite, preprocessed, arch.img), images)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.stem + ".tmp.npz")  # renamed when complete, so a killed task leaves no partial shard
            np.savez_compressed(
                tmp,
                image_id=np.array([r["image_id"] for r in results], dtype=np.int64),
                category_id=np.array([r["category_id"] for r in results], dtype=np.int64),
                bbox=np.array([r["bbox"] for r in results], dtype=np.float64).reshape(-1, 4),
                score=np.array([r["score"] for r in results], dtype=np.float64),
            )
            tmp.rename(out)
            print(f"{path.name} {name} shard {k}/{n}: {len(images)} images, {len(results)} detections", flush=True)


def merge_shards(arch, eval_sets, pending, tflite_dir, n, shards):
    """
    Score each sharded file's n saved shards together, as one pass over the whole eval set would (no reference).
    :param eval_sets: {name: dataset.EvalSet}
    :param pending: (precision, eval set) pairs not yet in the results
    :param shards: folder with the saved detections
    :return: rows for tflite_eval.csv
    """
    rows = []
    for precision in ("fp32", "int8"):
        if exact_reference(arch, precision):
            continue
        path = Path(tflite_dir) / f"{arch.name}_{precision}.tflite"
        info = json.loads(path.with_suffix(".json").read_text())
        for name, eval_set in eval_sets.items():
            if (precision, name) not in pending:
                continue
            parts = [shard_path(shards, path.name, name, k, n) for k in range(n)]
            missing = [p.name for p in parts if not p.exists()]
            if missing:
                raise FileNotFoundError(f"{path.name} {name}: {len(missing)} of {n} shards missing, e.g. {missing[0]}")
            results = []
            for p in parts:
                z = np.load(p)
                results += [
                    {"image_id": int(i), "category_id": int(c), "bbox": b.tolist(), "score": float(s)}
                    for i, c, b, s in zip(z["image_id"], z["category_id"], z["bbox"], z["score"])
                ]
            metrics = evaluate.score(eval_set.coco, results, eval_set.groups, n_boot=None)
            rows.append(file_row(arch, precision, info, name, eval_set, "litert") | metrics)
            print(f"{path.name} {name}: mAP {metrics['mAP']:.4f} from {n} shards", flush=True)
    return rows


def evaluate_reference(arch, models_dir, eval_sets, pending, tflite_dir, device):
    """
    Score the PyTorch model each file was converted from instead of the .tflite, where it scores like the .tflite
    (exact_reference), with the .tflite's fixed-shape preprocessing; on the GPU when there is one.
    :param eval_sets: {name: dataset.EvalSet}
    :param pending: (precision, eval set) pairs not yet in the results
    :return: rows for tflite_eval.csv, with runtime 'pytorch'
    """
    detector, rows = None, []
    for precision in ("fp32", "int8"):
        todo = [name for name in eval_sets if (precision, name) in pending]
        if not exact_reference(arch, precision) or not todo:
            continue
        if detector is None:
            _, detector = export.load_float(arch, models_dir, device)
        info = json.loads((Path(tflite_dir) / f"{arch.name}_{precision}.json").read_text())
        reference = load_reference(arch, precision, detector, models_dir, tflite_dir, device)
        for name in todo:
            eval_set = eval_sets[name]
            images = Preprocessed(detector, [eval_set.path(i) for i in eval_set.coco["images"]], arch.img, info["input_shape"][2:])
            metrics = evaluate.evaluate(reference, eval_set, arch.img, n_boot=None, images=images)
            rows.append(file_row(arch, precision, info, name, eval_set, "pytorch") | metrics)
            print(f"{arch.name}_{precision} {name}: mAP {metrics['mAP']:.4f} (PyTorch reference)", flush=True)
    return rows


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", help="comma-separated architecture names (default: all)")
    p.add_argument("--limit", type=int, help="first N images per eval set; prints results without writing them")
    p.add_argument("--eval-sets", default=",".join(EVAL_SETS), help="comma-separated eval sets (e.g. test_telescope)")
    p.add_argument("--reference", action="store_true", help="score FP32 and QAT INT8 files by their PyTorch model (GPU)")
    p.add_argument("--shard", help="k/n: save the .tflite detections of PTQ INT8 files on shard k of n of each eval set")
    p.add_argument("--merge", type=int, metavar="N", help="score the N saved shards of each PTQ INT8 file and write the rows")
    p.add_argument("--pq", default=str(export.PQ), help="pruning_quantization folder with the models/ and data/ to read")
    p.add_argument("--data", help="data folder (default: <pq>/data)")
    p.add_argument("--tflite", help="folder with the exported .tflite and .json (default: models/, or models_distilled/)")
    p.add_argument("--out", help="results CSV (default: results/tflite_eval.csv, or results/distilled/tflite_eval.csv)")
    p.add_argument("--distilled", action="store_true", help="the distilled students instead of the compressed MDv1000 models")
    args = p.parse_args(argv)
    args.tflite = args.tflite or str(HERE / ("models_distilled" if args.distilled else "models"))
    args.out = args.out or str(HERE / "results" / ("distilled" if args.distilled else "") / "tflite_eval.csv")
    return args


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    checkpoints.MODELS_DIR = Path(args.pq) / "models"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    archs = {a.name: a for a in (export.distilled_architectures() if args.distilled else export.architectures())}
    shards = Path(args.out).parent / "shards"
    done = {(r["file"], r["eval_set"]) for r in results_csv.read_rows(args.out)}
    eval_sets = args.eval_sets.split(",")
    data = args.data or Path(args.pq) / "data"
    loaded = {s: dataset.load_eval_set(data, s) for s in eval_sets} if args.reference or args.shard or args.merge else {}

    def write(rows):
        if not args.limit:
            timestamp = datetime.datetime.now().isoformat(timespec="seconds")
            command = "python eval_tflite.py " + shlex.join(argv)
            results_csv.append_rows([r | {"command": command, "timestamp": timestamp} for r in rows], args.out)

    merges = []
    for name in args.only.split(",") if args.only else archs:
        # with --limit nothing is written, so every set runs; otherwise only (file, set) pairs without a row
        arch = archs[name]
        pending = {(p, s) for p in ("fp32", "int8") for s in eval_sets if args.limit or (f"{name}_{p}.tflite", s) not in done}
        todo = [s for s in eval_sets if any((p, s) in pending for p in ("fp32", "int8"))]
        if not todo:
            print(f"{name} is already in {args.out} for {args.eval_sets}; skipping (drop its rows to rerun it)")
            continue
        sets = {s: loaded[s] for s in todo} if loaded else {}
        if args.reference:
            write(evaluate_reference(arch, checkpoints.MODELS_DIR, sets, pending, args.tflite, device))
        elif args.shard:
            k, n = map(int, args.shard.split("/"))
            predict_shard(arch, checkpoints.MODELS_DIR, sets, pending, args.tflite, device, (k, n), shards)
        elif args.merge:
            if any(not exact_reference(arch, p) for p, _ in pending):
                merges.append((arch, sets, pending, args.tflite, args.merge, shards))
        else:
            write(evaluate_architecture(arch, checkpoints.MODELS_DIR, data, args.tflite, device, todo, args.limit))
    # scoring is single-threaded Python (COCOeval), ~15 min per file on test_telescope, so files score in parallel
    if merges:
        with ProcessPoolExecutor(min(len(merges), len(os.sched_getaffinity(0)))) as pool:
            for rows in pool.map(merge_shards, *zip(*merges)):
                write(rows)


if __name__ == "__main__":
    main()
