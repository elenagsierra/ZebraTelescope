"""Run one experiment: load a model → [sensitivity scan | prune → fine-tune → quantize] → evaluate → results rows.

Examples, from this folder:
    python run.py --name e1_redwood_1280 --stage e1 --model redwood --img 1280
    python run.py --name e3a_channel_640 --stage e3a --model redwood --img 640 --scan channel
    torchrun --standalone --nproc_per_node=2 run.py --name e3b_taylor_sens_p40 --stage e3b --model redwood --img 1280 \\
        --prune channel --criterion taylor --ratios sens --pct 40 --finetune 3
    python run.py --name e4a_tensor_p99.9_n512_640 --stage e4a --model redwood --img 640 --quant int8 --w-gran tensor --calib p99.9

Outputs: fine-tuned models in <out>/models/, rows in <out>/results/results.csv, and scans in <out>/results/sensitivity/. Each
row records the full command, so unsaved models can be rebuilt.
"""

import argparse
import copy
import datetime
import random
import shlex
import sys
from pathlib import Path

import checkpoints
import cost
import dataset
import evaluate
import finetune
import numpy as np
import prune
import quantize
import results_csv
import torch


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="run id, also the saved model's file name")
    p.add_argument("--stage", default="", help="experiment id (e1, e3b, ...), used to pick winners")
    p.add_argument("--model", required=True, help="an MDv1000 name, or a saved .pt / .pt2")
    p.add_argument("--img", type=int, help="long-side input size (default: the model's)")
    p.add_argument("--data", default=str(dataset.DATA_DIR), help="data folder (see dataset.py)")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent), help="folder for results/ and models/")
    p.add_argument("--eval", help="comma-separated eval sets (default: every val / test / agree set)")
    p.add_argument("--no-eval", action="store_true")
    g = p.add_argument_group("sensitivity scans (E3a, E4b)")
    g.add_argument("--scan", choices=["channel", "depth", "fine", "quant", "macs"], help="macs: the MACs each scan step removes")
    g = p.add_argument_group("pruning (E3)")
    g.add_argument("--prune", choices=["channel", "depth", "channel+depth", "fine"])
    g.add_argument("--criterion", choices=[*prune.CRITERIA, "magnitude"], help="channel: l1 ... bnscale; fine: magnitude or wanda")
    g.add_argument("--ratios", choices=["uniform", "sens"], default="uniform")
    g.add_argument("--pct", type=float, help="pruning percentage (20, 40, 60, 80)")
    g.add_argument("--iterative", type=int, default=1, help="channel-pruning steps sharing the fine-tuning epochs (3 = ⅓, ⅔, full)")
    g = p.add_argument_group("fine-tuning")
    g.add_argument("--finetune", type=int, default=0, help="epochs")
    g.add_argument("--bn-sparsity", type=float, default=0.0, help="λ of BN-scale's sparsity training")
    g.add_argument("--batch-per-gpu", type=int, default=8, help="images per GPU per step (gradients accumulate to 64)")
    g.add_argument("--workers", type=int, default=8, help="dataloader workers")
    g = p.add_argument_group("quantization (E4, E5)")
    g.add_argument("--quant", choices=["none", "fp16", "int8"], default="none")
    g.add_argument("--w-gran", choices=["channel", "tensor"], default="channel", help="INT8 weight granularity")
    g.add_argument("--calib", choices=quantize.CALIB_METHODS, default="minmax")
    g.add_argument("--n-calib", type=int, default=512, help="calibration images (128 or 512)")
    g.add_argument("--fp16-layers", type=int, default=0, help="keep the k most sensitive Conv blocks in float (E4b scan)")
    g.add_argument("--qat", type=int, default=0, help="QAT epochs")
    args = p.parse_args(argv)
    if args.prune and args.pct is None:
        p.error("--prune needs --pct")
    allowed = {"channel": prune.CRITERIA, "channel+depth": prune.CRITERIA, "fine": prune.FINE_CRITERIA}.get(args.prune)
    if allowed and args.criterion not in allowed:
        p.error(f"--prune {args.prune} needs --criterion {'|'.join(allowed)}")
    unsupported = args.scan or args.prune or args.finetune or args.qat or args.fp16_layers or args.quant == "fp16"
    if args.model in checkpoints.MD_ONLY and unsupported:
        p.error(f"{args.model} is only evaluated as released or with INT8 PTQ (--quant int8)")
    return args


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    args.command = "python run.py " + shlex.join(argv)
    if any(r["run_id"] == args.name for r in results_csv.read_rows(Path(args.out) / "results" / "results.csv")):
        print(f"{args.name} is already in results.csv; skipping (drop its rows to rerun it)")
        return
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    device = finetune.setup_device()

    if args.model in checkpoints.MD_ONLY:
        return md_baseline(args, device)
    if args.model.endswith(".pt2"):  # a saved QAT model
        graph, meta = checkpoints.load_exported(args.model)
        args.img = args.img or meta["image_size"]
        detector = evaluate.md_detector(quantize.QuantDetector(graph, meta), args.img, device)
        return evaluate_and_record(args, detector, meta["base_model"], {"w_bits": 8})

    model, meta = checkpoints.load_model(args.model)
    model.to(device)
    base = meta["base_model"]
    args.img = args.img or meta["image_size"]
    if args.scan:
        return scan(args, model, base, device)
    model, saved_as = prune_and_finetune(args, model, base, device)
    runner, bits, float_blocks, columns = quantize_model(args, model, base, device)
    if args.no_eval or not finetune.is_main():
        return
    dense_float = bits >= 16 and args.prune != "fine"
    columns |= cost.cost_metrics(model, args.img, device, bits, float_blocks, timing=dense_float)
    detector = evaluate.md_detector(runner, args.img, device, half=bits == 16)
    evaluate_and_record(args, detector, base, {"saved_as": saved_as, "w_bits": bits} | columns)


# ---------------------------------------------------------------- stages


def md_baseline(args, device):
    """Evaluate cedar, larch, or sorrel as released or with INT8 PTQ."""
    args.img = args.img or checkpoints.NATIVE_SIZE[args.model]
    detector = evaluate.load_md_detector(checkpoints.mdv1000_path(args.model), device)
    model, bits = detector.model, 32
    if args.quant == "int8":
        calib = calibration_images(args, detector, device, args.n_calib)
        detector.model, bits = quantize.ptq(model, calib, args.w_gran == "channel", args.calib)[0], 8
    evaluate_and_record(args, detector, args.model, {"w_bits": bits} | cost.cost_metrics(model, args.img, device, bits, timing=bits == 32))


def scan(args, model, base, device):
    """Run a sensitivity scan and write its CSV."""
    if args.scan == "macs":  # cost only, no evaluation
        return results_csv.write_csv(scan_csv(args.out, base, args.img, args.scan), cost.scan_savings(model))
    scan_set = dataset.load_eval_set(args.data, "scan")
    images = evaluate.preprocess_md([scan_set.path(i) for i in scan_set.coco["images"]], model, args.img)

    def scan_map(m):
        return evaluate.evaluate(evaluate.md_detector(m, args.img, device), scan_set, args.img, n_boot=0, images=images)["mAP"]

    if args.scan == "channel":
        rows = prune.channel_scan(model, trace_input(device), scan_map)
    elif args.scan == "depth":
        rows = prune.depth_scan(model, scan_map)
    elif args.scan == "fine":
        rows = prune.fine_scan(model, scan_map)
    else:
        rows = quantize.quant_scan(
            model, calibration_images(args, model, device, args.n_calib), scan_map, args.w_gran == "channel", args.calib
        )
    results_csv.write_csv(scan_csv(args.out, base, args.img, args.scan), rows)


def prune_and_finetune(args, model, base, device):
    """Prune and fine-tune, and save the model if it was fine-tuned. :return: (model, saved path or '')"""
    p = None if args.pct is None else args.pct / 100
    if args.prune in ("depth", "channel+depth"):
        prune.drop_bottlenecks(model, prune.select_depth(read_scan(args, base, "depth"), p))
    if args.prune == "fine":
        sparsities, _ = prune.allocate(read_scan(args, base, "fine"), p)
        stats = prune.collect_stats(model, "wanda", stats_batches(args, model), device) if args.criterion == "wanda" else None
        prune.apply_fine_grained(model, sparsities, args.criterion, stats)
    if args.prune in ("channel", "channel+depth"):
        prune_channels(args, model, base, device, p)  # fine-tunes after each step
    elif args.finetune:
        model = tune(args, model, device, args.finetune)
    if not args.finetune or not finetune.is_main():
        return model, ""
    prune.make_permanent(model)
    path = Path(args.out) / "models" / f"{args.name}.pt"
    checkpoints.save_model(model, path, metadata(args, base))
    return model, str(path)


def prune_channels(args, model, base, device, p):
    """Prune channels in --iterative steps that share the --finetune epochs, in place (the pruner tracks these modules)."""
    block_ratios = prune.allocate(read_scan(args, base, "channel"), p)[0] if args.ratios == "sens" else None
    pruner = prune.make_pruner(model, trace_input(device), args.criterion, p, block_ratios, args.iterative)
    batches = stats_batches(args, model) if args.criterion in prune.STATS_CRITERIA else None
    for _ in range(args.iterative):
        stats = prune.collect_stats(model, args.criterion, batches, device, finetune.detection_loss(model)) if batches else None
        prune.prune_step(pruner, stats)
        if args.finetune:
            model.load_state_dict(tune(args, model, device, max(1, args.finetune // args.iterative)).state_dict())
    model.eval()


def tune(args, model, device, epochs):
    return finetune.finetune(
        model, args.data, args.img, epochs, device, batch_per_gpu=args.batch_per_gpu, workers=args.workers, bn_sparsity=args.bn_sparsity
    )


def quantize_model(args, model, base, device):
    """
    Apply FP16, INT8 PTQ, mixed INT8/FP16, or QAT, and save QAT models.
    :return: (model to evaluate, bit width, blocks kept in float, extra results columns)
    """
    if args.quant == "none":
        return model, 32, [], {}
    if args.quant == "fp16":
        return copy.deepcopy(model).half(), 16, [], {}
    float_blocks = most_sensitive_blocks(args, base)
    calib = calibration_images(args, model, device, n=1 if args.qat else args.n_calib)
    per_channel = args.w_gran == "channel"
    if args.qat:
        prepared = quantize.prepare_qat(model, calib[0], per_channel, float_blocks)
        prepared = finetune.finetune(
            prepared,
            args.data,
            args.img,
            args.qat,
            device,
            loss_model=model,
            qat=True,
            batch_per_gpu=args.batch_per_gpu,
            workers=args.workers,
        )
        qmodel, converted = quantize.convert_qat(prepared, model)
    else:
        qmodel, converted = quantize.ptq(model, calib, per_channel, args.calib, float_blocks)
    columns = {"precision_switches": quantize.precision_switches(converted, float_blocks)}
    if args.qat and finetune.is_main():
        path = Path(args.out) / "models" / f"{args.name}.pt2"
        program = quantize.export(converted, calib[0], int(model.stride.max()))
        checkpoints.save_exported(program, path, metadata(args, base) | quantize.detect_meta(model))
        columns["saved_as"] = str(path)
    return qmodel, 8, float_blocks, columns


def evaluate_and_record(args, detector, base, columns):
    """Evaluate on every eval set and append one results row per set."""
    names = args.eval.split(",") if args.eval else dataset.default_eval_sets(args.data)
    row = {"run_id": args.name, **settings(args), "base_model": base, **columns}
    rows = []
    for name in names:
        eval_set = dataset.load_eval_set(args.data, name)
        metrics = evaluate.evaluate(detector, eval_set, args.img)
        rows.append(row | {"eval_set": name, "n_images": len(eval_set.coco["images"])} | metrics)
        print(f"{name}: mAP {metrics['mAP']:.4f} [{metrics['mAP_lo']:.4f}, {metrics['mAP_hi']:.4f}]")
    timestamp = datetime.datetime.now().isoformat(timespec="seconds")
    results_csv.append_rows(
        [r | {"command": args.command, "timestamp": timestamp} for r in rows], Path(args.out) / "results" / "results.csv"
    )


# ---------------------------------------------------------------- helpers


def trace_input(device):
    """A small tracing input for Torch-Pruning (the channel graph doesn't depend on image size)."""
    return torch.rand(1, 3, 256, 256, device=device)


def stats_batches(args, model):
    return dataset.stats_batches(args.data, args.img, int(model.stride.max()))


def calibration_images(args, model, device, n):
    return evaluate.preprocess(dataset.image_list(args.data, "calib")[:n], model, args.img, device)


def most_sensitive_blocks(args, base):
    """The --fp16-layers blocks that recover the most mAP in float, from the quantization scan."""
    rows = sorted(read_scan(args, base, "quant"), key=lambda r: -r["mAP"]) if args.fp16_layers else []
    return [r["block"] for r in rows[: args.fp16_layers]]


def settings(args):
    """The run's flags, minus name and paths."""
    return {k: v for k, v in vars(args).items() if k not in ("name", "data", "out", "command")}


def metadata(args, base):
    """The metadata saved with a model."""
    return {
        "image_size": args.img,
        "base_model": base,
        "parent": args.model,
        "name": args.name,
        "command": args.command,
        "settings": settings(args),
    }


def scan_csv(out, base, img, kind):
    """Path of a sensitivity scan CSV."""
    return Path(out) / "results" / "sensitivity" / f"{base}_{img}_{kind}.csv"


def read_scan(args, base, kind):
    return results_csv.read_csv(scan_csv(args.out, base, args.img, kind))


if __name__ == "__main__":
    main()
