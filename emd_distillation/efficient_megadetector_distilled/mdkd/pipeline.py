"""The whole study as command-line steps, for a Slurm cluster (same steps as the Colab notebook).

    python -m mdkd.pipeline --work $WORK download      # GZCD + Serengeti + all weights (CPU, needs internet)
    python -m mdkd.pipeline --work $WORK label         # redwood labels GZCD, build the training dataset (1 GPU)
    python -m mdkd.pipeline --work $WORK train --index 0..15   # one student x technique run (1 GPU)
    python -m mdkd.pipeline --work $WORK evaluate      # scoring, efficiency, LiteRT/TFLite export (1 GPU)
    python -m mdkd.pipeline --work $WORK report        # report.md + CSV + plots (CPU)
    python -m mdkd.pipeline --work $WORK status        # which runs are finished

Every step skips work that is already done, so a step can be re-submitted after a failure or a time limit.
Add --smoke for a tiny end-to-end check (separate folders).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

STUDENTS = {"yolo11s": "yolo11s.pt", "yolov5s": "yolov5su.pt", "yolo26s": "yolo26s.pt", "yolo26n": "yolo26n.pt"}
TECHNIQUES = {"sup": {}, "fi": {"fi": True}, "ld": {"ld": "vote"}, "fi_ld": {"fi": True, "ld": "vote"}}
RUNS = [(s, t) for s in STUDENTS for t in TECHNIQUES]  # array index -> (student, technique)
BASELINES = {"redwood": ("redwood", 1280), "redwood@640": ("redwood", 640), "larch": ("larch", 640),
             "sorrel": ("sorrel", 960), "spruce": ("spruce", 640)}


@dataclass
class Config:
    work: Path
    smoke: bool = False
    epochs: int = 60
    batch: int = 32
    imgsz: int = 640
    workers: int = 3  # dataloader workers per job (lab limit: 4 CPUs per GPU)
    cache: str = "ram"  # ultralytics image cache for training: ram | disk | none
    threads: int = 4  # CPU threads for latency (a phone app would use ~4 cores)
    patience: int = 20
    tflite_eval_n: int = 500  # test images per set used to score the exported TFLite models
    litert: tuple = ("litert_fp32", "litert_w8a32", "litert_int8")  # which .tflite variants to export and score
    gzcd_images: int = 0  # 0 = all
    ser_counts: dict = field(default_factory=lambda: {"train": (3000, 1000), "val": (300, 100), "test": (1500, 500)})

    def __post_init__(self):
        self.work = Path(self.work).resolve()
        if self.smoke:
            self.epochs, self.gzcd_images, self.tflite_eval_n = 3, 150, 50  # 1 epoch would skip warm-up
            self.ser_counts = {"train": (40, 15), "val": (10, 5), "test": (40, 15)}
        tag = "smoke" if self.smoke else "full"
        self.data = self.work / f"data_{tag}"
        self.res = self.work / f"results_{tag}"
        self.project = self.work / f"runs_{tag}"
        self.dataset = self.data / "kd_dataset" / "data.yaml"
        for p in (self.data, self.res, self.project, self.work / "weights"):
            p.mkdir(parents=True, exist_ok=True)


def _enter_repo(cfg: Config) -> None:
    """Run from the repo (third_party/yolov5, student weights) with weights/ pointing to the shared folder."""
    os.chdir(REPO)
    link = REPO / "weights"
    if not link.exists():
        try:
            link.symlink_to(cfg.work / "weights", target_is_directory=True)
        except FileExistsError:  # another array task created it first
            pass


# --------------------------------------------------------------------------------------------------------------------
# steps
# --------------------------------------------------------------------------------------------------------------------


def download(cfg: Config) -> None:
    from . import gzcd, serengeti
    from .common import MD_MODELS, ensure_yolov5, md_weights

    _enter_repo(cfg)
    ensure_yolov5()
    for name in MD_MODELS:
        md_weights(name)
    from ultralytics.utils.downloads import attempt_download_asset

    for w in STUDENTS.values():  # fetch once here, so 16 parallel jobs do not race to download them
        attempt_download_asset(w)
    gzcd.prepare(cfg.data / "gzcd", max_images=cfg.gzcd_images, max_side=1280)
    serengeti.prepare(cfg.data / "serengeti", counts=cfg.ser_counts, max_side=1280)


def label(cfg: Config) -> None:
    from . import infer, labels
    from .common import REDWOOD_THRESHOLD

    _enter_repo(cfg)
    teacher = cfg.data / "gzcd" / "redwood.json"
    if not teacher.exists():
        infer.run("redwood", cfg.data / "gzcd" / "images", teacher, conf=0.05, workers=cfg.workers)
    labels.build_dataset([
        {"name": "gzcd", "images": cfg.data / "gzcd" / "images", "labels": teacher,
         "splits": cfg.data / "gzcd" / "splits.json"},
        {"name": "serengeti", "images": cfg.data / "serengeti" / "images",
         "labels": cfg.data / "serengeti" / "reference.json", "splits": cfg.data / "serengeti" / "splits.json"},
    ], cfg.dataset.parent, conf=REDWOOD_THRESHOLD)


def train_one(cfg: Config, index: int) -> None:
    from .distill import KDConfig, ensure_best, train

    _enter_repo(cfg)
    student, tech = RUNS[index]
    name = f"{student}__{tech}"
    run = cfg.project / name
    if (run / "kd_config.json").exists():
        ensure_best(run)
        print(f"{name}: already finished")
        return
    resume = (run / "weights" / "last.pt").exists()
    print(f"{name}: {'resuming' if resume else 'starting'}")
    train(str(cfg.dataset), STUDENTS[student], name, KDConfig(**TECHNIQUES[tech]), epochs=cfg.epochs,
          imgsz=cfg.imgsz, batch=cfg.batch, project=str(cfg.project), resume=resume, exist_ok=True,
          workers=cfg.workers, patience=cfg.patience, plots=False,
          cache=False if cfg.cache == "none" else cfg.cache,
          nbs=cfg.batch if cfg.smoke else 64)  # smoke: one optimizer step per batch


def _eval_sets(cfg: Config) -> dict:
    from .common import REDWOOD_THRESHOLD, files_in_split, read_md_json, read_splits, subset_md

    gz, ser = cfg.data / "gzcd", cfg.data / "serengeti"
    gz_test = files_in_split(read_splits(gz / "splits.json"), "test")
    ser_test = files_in_split(read_splits(ser / "splits.json"), "test")
    refs = cfg.res / "references"
    sets = {  # name: (image root, files, reference, reference confidence threshold, prediction key)
        "gzcd_test_teacher": (gz / "images", gz_test, subset_md(gz / "redwood.json", gz_test,
                              refs / "gzcd_test_teacher.json"), REDWOOD_THRESHOLD, "gzcd_test"),
        "gzcd_test_human": (gz / "images", gz_test, subset_md(gz / "gt.json", gz_test, refs / "gzcd_test_human.json"),
                            0.0, "gzcd_test"),
        "serengeti_test_teacher": (ser / "images", ser_test, subset_md(ser / "reference.json", ser_test,
                                   refs / "serengeti_test_teacher.json"), REDWOOD_THRESHOLD, "serengeti_test"),
    }
    if (ser / "reference_human.json").exists():
        files = [i["file"] for i in read_md_json(ser / "reference_human.json")["images"]]
        sets["serengeti_test_human"] = (ser / "images_human", files, ser / "reference_human.json", 0.0,
                                        "serengeti_human")
    return sets


class _Scores:
    """accuracy.csv on disk; one row per (model, precision, eval set)."""

    def __init__(self, cfg: Config):
        import pandas as pd

        self.cfg, self.path = cfg, cfg.res / "accuracy.csv"
        self.df = pd.read_csv(self.path) if self.path.exists() else pd.DataFrame()
        self.sets = _eval_sets(cfg)

    def done(self, model, es, precision) -> bool:
        d = self.df
        return bool(len(d)) and bool(((d.model == model) & (d.eval_set == es) & (d.precision == precision)).any())

    def score(self, model_key, weights, imgsz, student=None, technique=None, precision="fp32", max_images=None):
        import pandas as pd

        from . import evaluate, infer

        rows = []
        for es, (root, files, ref, ref_conf, pkey) in self.sets.items():
            if self.done(model_key, es, precision):
                continue
            files = files[:max_images] if max_images else files
            out = self.cfg.res / "predictions" / pkey / f"{model_key}__{precision}.json"
            if not out.exists():
                infer.run(str(weights), root, out, imgsz=imgsz, files=files, workers=self.cfg.workers)
            r = evaluate.evaluate(ref, out, ref_conf=ref_conf)
            rows.append({"model": model_key, "student": student, "technique": technique, "precision": precision,
                         "eval_set": es, "n_images": r["n_images"], **r["animal"]})
        if rows:
            self.df = pd.concat([self.df, pd.DataFrame(rows)], ignore_index=True)
            self.df.to_csv(self.path, index=False)


def evaluate_all(cfg: Config) -> None:
    import pandas as pd

    from . import benchmark
    from .report import best_technique

    _enter_repo(cfg)
    sc = _Scores(cfg)
    for key, (m, sz) in BASELINES.items():
        sc.score(key, m, sz)
    missing = []
    for s, t in RUNS:
        best = cfg.project / f"{s}__{t}" / "weights" / "best.pt"
        if not (cfg.project / f"{s}__{t}" / "kd_config.json").exists():
            missing.append(f"{s}__{t}")
            continue
        sc.score(f"{s}__{t}", best, cfg.imgsz, s, t)
    if missing:
        print(f"not finished (skipped): {missing}")

    eff_path = cfg.res / "efficiency.csv"
    eff = pd.read_csv(eff_path) if eff_path.exists() else pd.DataFrame()
    models = {k: v for k, v in BASELINES.items() if "@" not in k}
    models.update({f"{s}__{t}": (str(cfg.project / f"{s}__{t}" / "weights" / "best.pt"), cfg.imgsz)
                   for s, t in RUNS if f"{s}__{t}" not in missing})
    for key, (m, sz) in models.items():
        if len(eff) and (eff.model == key).any():
            continue
        print(f"profiling {key}")
        eff = pd.concat([eff, pd.DataFrame([{"model": key, **benchmark.profile(m, cfg.threads, imgsz=sz)}])],
                        ignore_index=True)
        eff.to_csv(eff_path, index=False)

    tfl = cfg.res / "tflite"
    tfl.mkdir(exist_ok=True)
    for student, run in best_technique(sc.df, "serengeti_test_teacher").items():
        w = str(cfg.project / run / "weights" / "best.pt")
        sc.score(run, w, cfg.imgsz, student, run.split("__")[1], precision="pt_subset", max_images=cfg.tflite_eval_n)
        for prec, quantize in [(k, v) for k, v in benchmark.LITERT_VARIANTS.items() if k in cfg.litert]:
            dst = tfl / f"{run}__{prec}.tflite"
            if not dst.exists():
                shutil.copy(benchmark.export_litert(w, cfg.imgsz, quantize, data=str(cfg.dataset)), dst)
            i = eff.index[eff.model == run][0]
            eff.loc[i, f"{prec}_MB"] = round(dst.stat().st_size / 2**20, 2)
            eff.loc[i, f"{prec}_cpu_ms"] = round(benchmark.latency_tflite(dst, cfg.threads), 1)
            eff.to_csv(eff_path, index=False)
            sc.score(run, dst, cfg.imgsz, student, run.split("__")[1], precision=prec, max_images=cfg.tflite_eval_n)
    report(cfg)


def report(cfg: Config) -> Path:
    import pandas as pd

    from . import report as rep

    acc = pd.read_csv(cfg.res / "accuracy.csv")
    eff = pd.read_csv(cfg.res / "efficiency.csv")
    gpu = ""
    try:
        import torch

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    except Exception:
        pass
    epochs = cfg.epochs
    try:  # the epochs the runs were actually trained with
        import yaml

        epochs = yaml.safe_load(next(cfg.project.glob("*/args.yaml")).read_text())["epochs"]
    except Exception:
        pass
    notes = (f"Students trained up to {epochs} epochs (early stop patience {cfg.patience}) at {cfg.imgsz}, "
             f"batch {cfg.batch}, on the GZCD + Snapshot Serengeti train splits labelled by MDv1000-redwood. "
             f"Latency: batch 1, {cfg.threads} CPU threads on the cluster CPU (proxy for a phone CPU)"
             f"{'; GPU = ' + gpu if gpu else ''}. Snapshot Serengeti was part of MegaDetector's training data, so "
             f"teacher-referenced scores measure fidelity to the teacher, not field accuracy.")
    path = rep.build(cfg.res / "report", acc, eff, None, teacher="redwood", notes=notes)
    print(f"report: {path}")
    return path


def status(cfg: Config) -> None:
    for i, (s, t) in enumerate(RUNS):
        run = cfg.project / f"{s}__{t}"
        state = ("done" if (run / "kd_config.json").exists() else
                 "partial" if (run / "weights" / "last.pt").exists() else "not started")
        epochs = ""
        if (run / "results.csv").exists():
            epochs = f"{sum(1 for _ in open(run / 'results.csv')) - 1} epochs"
        print(f"{i:2d}  {s}__{t:6s}  {state:12s} {epochs}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["download", "label", "train", "evaluate", "report", "status"])
    ap.add_argument("--work", required=True, help="shared folder for data, weights, runs and results")
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end check")
    ap.add_argument("--index", type=int, help="train: run index 0-15 (SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--cache", choices=["ram", "disk", "none"], default="ram",
                    help="cache decoded training images (fewer CPUs needed per GPU)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tflite-n", type=int, default=500, help="test images per set for scoring the .tflite files")
    ap.add_argument("--litert", default="litert_fp32,litert_w8a32,litert_int8",
                    help="comma-separated .tflite variants: litert_fp32, litert_w8a32 (dynamic INT8), litert_int8")
    a = ap.parse_args()
    cfg = Config(a.work, smoke=a.smoke, epochs=a.epochs, batch=a.batch, workers=a.workers, threads=a.threads,
                 cache=a.cache, tflite_eval_n=a.tflite_n, litert=tuple(a.litert.split(",")))
    if a.step == "train":
        index = a.index if a.index is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1"))
        if not 0 <= index < len(RUNS):
            raise SystemExit(f"--index must be 0-{len(RUNS) - 1}: " + json.dumps(
                {i: f"{s}__{t}" for i, (s, t) in enumerate(RUNS)}))
        train_one(cfg, index)
    else:
        {"download": download, "label": label, "evaluate": evaluate_all, "report": report, "status": status}[a.step](cfg)


if __name__ == "__main__":
    main()
