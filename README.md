# ZebraTelescope: an on-device MegaDetector for zebra re-identification

**EfficientMegaDetector**: we compress MegaDetector v1000-redwood, the most accurate open animal detector, so it runs in real time on a **Google Pixel 6** that controls a **DWARF 3** smart telescope. We use two approaches, each combined with INT8 quantization:

1. **Pruning:** structured channel pruning of redwood (YOLOv5x6), plus lower input resolution.
2. **Distillation:** redwood is the teacher for four small YOLO students, trained with supervised learning on teacher boxes, feature imitation, and localization distillation.

We evaluate on **OhioHasZebras?**, 45,230 annotated DWARF 3 video frames of Grévy's zebras at 20–620 m. The dataset itself is not in this repository (see [Data](#data-4-of-the-report)).

| Model (Pixel 6) | Latency / frame | Speed-up | mAP@[.5:.95] on OhioHasZebras? |
|---|---:|---:|---:|
| MDv1000-redwood 1280 px, FP32, CPU (baseline) | 7,203 ms | 1× | 0.478 |
| Redwood 960 px, 40% channels pruned, INT8 QAT, Tensor TPU | 40.2 ms (25 FPS) | 179× | 0.422 |
| YOLO11s distilled with localization distillation, INT8 PTQ, Tensor TPU | 22.3 ms (45 FPS) | 322× | 0.413 |

---

## Quick start: reproduce the report's results in about 2 minutes

You only need [uv](https://docs.astral.sh/uv/getting-started/installation/). No GPU, datasets, or phone are required.

```bash
git clone https://github.com/elenagsierra/ZebraTelescope.git
cd ZebraTelescope
./reproduce.sh
```

This regenerates every figure and table in the report from the result files committed in this repository. Those files are the raw outputs of our cluster and phone runs: `results.csv`, the sensitivity scans, Pixel 6 latency logs, and `.tflite` evaluations. The script installs its few plotting dependencies (pandas, matplotlib, nbconvert) into a throwaway environment, runs the analysis notebooks headlessly, and prints the headline numbers.

| Report item | Regenerated file | Made by |
|---|---|---|
| Table 1: MDv1000 architectures | `src/pruning_quantization/README.md` and `results/results.csv` (E1) | `src/pruning_quantization/plots.ipynb` |
| Table 2: pruning ablations, plus the quantization results in §7 | `src/pruning_quantization/results/pareto_frontier.md` | `src/pruning_quantization/plots.ipynb` |
| Figure 3: pruned + quantized models, mAP vs Pixel latency | `src/figures/report/pixel_compression.pdf` | `src/figures/report.ipynb` |
| Figure 4: distilled students, mAP vs Pixel latency | `src/figures/report/pixel_distilled.pdf` | `src/figures/report.ipynb` |
| Figure 5: recall by box size | `src/figures/performance_vs_distance/recall_by_box_size.pdf` | `src/figures/performance_vs_distance/mockup.py` |
| Figure S1: pruning criteria | `src/figures/report/pruning_criteria.pdf` | `src/figures/report.ipynb` |
| Figure S2: per-layer sensitivity scan | `src/figures/report/sensitivity_scan.pdf` | `src/figures/report.ipynb` |
| Figure S3: Pixel latency vs GMACs | `src/figures/report/pixel_latency.pdf` | `src/figures/report.ipynb` |
| Distillation tables (fidelity, technique ablation, exported-model accuracy) | `outputs/distillation/report.md` | `emd_distillation/.../mdkd/report.py` |
| Headline numbers (speed-ups, frontier models, recall by size) | `outputs/headline_numbers.md` | `scripts/headline_numbers.py` |

> **OhioHasZebras? results are stored, not run.** The collection agreement doesn't allow publishing the dataset yet, so its videos and labels are not in this repository. Every OhioHasZebras? number is read from stored results: the `test_telescope` and `test_telescope_long` rows of `src/device_benchmark/results/tflite_eval.csv` (and `distilled/tflite_eval.csv`), and the pooled recalls in `src/figures/performance_vs_distance/box_size_recall.csv` for Figure 5. If the labels are present under `data/`, `mockup.py` recomputes Figure 5's recalls from them; otherwise it plots the stored CSV.

The script also redraws the extra figures for each part, in `src/pruning_quantization/results/figures/` and `src/device_benchmark/results/figures/`. Executed copies of the notebooks go to `outputs/notebooks/`.

---

## Full reproduction: rerunning the experiments

Everything is driven by the same script. Run `./reproduce.sh help` to see all stages. Set `DRY_RUN=1` before any stage to print the commands it would run without running them.

| Stage | Where | What it does |
|---|---|---|
| `./reproduce.sh setup` | anywhere | `uv sync` (CUDA torch if `nvidia-smi` is present, CPU torch otherwise), `git lfs pull`, MegaDetector submodule |
| `./reproduce.sh results` (default) | anywhere | regenerates every figure and table from the result CSVs |
| `./reproduce.sh test` | anywhere | unit tests that need no GPU or data |
| `./reproduce.sh cluster` | Slurm login node | submits `data` → `pruning` → `export` as one chain of jobs with dependencies |
| `./reproduce.sh data` | Slurm (CPU) | downloads and builds GZCD and Snapshot Serengeti, then the grouped 70/15/15 splits; also builds OhioHasZebras? if you have its videos and labels under `data/` (not public) |
| `./reproduce.sh pruning` | Slurm (A100s) | pruning and quantization experiments E0–E6 (below) |
| `./reproduce.sh export` | Slurm | exports the 19 final architectures to FP32/INT8 `.tflite`, runs the Pixel deploy checks, and scores mAP on GZCD and Serengeti (and on both OhioHasZebras? sets, given the data) |
| `./reproduce.sh distill` | Slurm (A100s) | distillation study: download → label with redwood → 16 student trainings → evaluate |
| `./reproduce.sh distill-export` | Slurm | the 16 distilled students go through the same export and evaluation as the compressed models |
| `./reproduce.sh phone` | laptop + USB Pixel 6 | latency sweep on CPU/GPU/TPU, 5-minute sustained thermal runs, parsing into `pixel_latency.csv` |

A complete rerun goes in this order:

```bash
./reproduce.sh setup                 # on the cluster
./reproduce.sh cluster               # data → pruning/quantization → export + evaluation (several GPU-days)
# edit emd_distillation/efficient_megadetector_distilled/cluster/config.sh (partition, WORK), then:
./reproduce.sh distill
AFTER=<last distill job id> ./reproduce.sh distill-export
# copy src/device_benchmark/models*/ to a laptop with the Pixel 6 plugged in over USB:
BENCH=/path/to/benchmark_model ./reproduce.sh phone
./reproduce.sh results               # redraw everything from the new CSVs
```

**Requirements**

- **Python 3.11 with uv.** torch is pinned below 2.15 because of `litert-torch` 0.10.
- **Git LFS**, for the redwood weights and the Pixel models.
- **A Slurm cluster with NVIDIA A100s.** The job scripts request `--gres=gpu:a100:1` or `:2`. If your cluster needs a partition or account, set `SBATCH_PARTITION` and `SBATCH_ACCOUNT`; sbatch reads both automatically.
- **For the phone stage:** Android platform-tools (`adb`), USB debugging enabled on the Pixel, and TFLite's prebuilt Android arm64 `benchmark_model`. The download link is in [src/device_benchmark/README.md](src/device_benchmark/README.md).
- **For distillation:** its own conda environment (ultralytics 8.4.224), created once with `cluster/setup_env.sh` as described in [its README](emd_distillation/efficient_megadetector_distilled/README.md).

Jobs append rows to the result CSVs and skip work that is already recorded. A run whose name is already in `results.csv` is not repeated, so after a failure you can safely resubmit a stage. Slurm logs go to `src/*/jobs/logs/`.

---

## Method overview

### Data (§4 of the report)

| Dataset | Role | Source |
|---|---|---|
| GZCD (Grévy's Zebra Census Dataset) | fine-tuning, validation, test | [Hugging Face `imageomics/GZCD`](https://huggingface.co/datasets/imageomics/GZCD) |
| Snapshot Serengeti | fine-tuning (human-labelled + 10k redwood pseudo-labels), validation, test | [LILA](https://lila.science/megadetector-results-for-camera-trap-datasets/) |
| OhioHasZebras? | test only (wide lens: 6 clips, 20,194 frames; long lens: every 3rd frame of 17 clips, 25,036 frames) | not public (collection agreement); results are stored in this repository, see above |

Splits are made by group (camera site; day + GPS cell; sighting), so near-duplicate frames never cross between train and test.

Metrics follow COCO and count only the animal class: mAP@[.5:.95], plus recall at IoU 0.5 and confidence 0.3 by box size (tiny < 32 px, small 32–96 px, medium 96–256 px, large ≥ 256 px). Confidence intervals come from bootstrapping over split groups.

### Pruning and quantization: [src/pruning_quantization/](src/pruning_quantization/)

`run.py` is a single experiment run: prune, optionally fine-tune and quantize, then evaluate. Each experiment is a Slurm script in `jobs/`. Later stages pick the previous stage's winner automatically, using the best validation mAP (`results_csv.py best`).

| Step | Question | Report |
|---|---|---|
| E1 | accuracy and cost of the five MDv1000 models, and redwood at 1280/960/640 px | Table 1 |
| E2 | fine-tuning alone, without pruning (control) | §5 |
| E3a | per-layer sensitivity scans | Fig. S2 |
| E3b | pruning criteria (L1, L2, Taylor, OBD, Wanda, BN-scale) × uniform vs per-layer ratios | Table 2, Fig. S1 |
| E3c | channel vs depth vs channel+depth (vs fine-grained) pruning | Table 2 |
| E3d | one-shot vs iterative pruning | Table 2 |
| E3e | final recipe (channel, OBD, uniform, one-shot) at 3 sizes × 20–80%, 15 epochs | §5 |
| E4a–c | PTQ ablation (weight granularity × calibration), mixed precision, QAT | §7 |
| E5, E6 | INT8 PTQ and 15-epoch QAT of the pruned models and of the smaller MDv1000 models | Fig. 3 |

### Distillation: [emd_distillation/efficient_megadetector_distilled/](emd_distillation/efficient_megadetector_distilled/)

The students are YOLO11s, YOLOv5su, YOLO26s, and YOLO26n at 640 px. Each is trained four ways: on teacher boxes alone (`sup`), with feature imitation (`fi`), with localization distillation (`ld`), and with both (`fi_ld`), for 16 runs. The training code is `mdkd/distill.py`. Results are committed in `efficient_megadetector_distilled_work/`.

### Pixel 6 deployment and benchmark: [src/device_benchmark/](src/device_benchmark/)

`export.py` converts each model to a `.tflite` file shaped for the Tensor TPU and GPU and checks that it will run on the phone. `eval_tflite.py` verifies that accuracy survives conversion. `bench.sh` measures latency on the phone. The six models we selected for deployment are in [src/pixel_models/](src/pixel_models/), whose README also explains how to feed and decode them in an app.

---

## Repository layout

```
reproduce.sh                      push-button script (this README)
scripts/headline_numbers.py       report's headline numbers from the result CSVs
src/pruning_quantization/         pruning + quantization library, experiments E0–E6, results/results.csv
src/device_benchmark/             .tflite export, deploy checks, host mAP, Pixel 6 benchmark, results/
src/pixel_models/                 the six final INT8 models for the Pixel 6 TPU
src/figures/                      report and poster figures
emd_distillation/                 knowledge-distillation study (code, Slurm scripts, results)
data/                             GZCD metadata (OhioHasZebras? is not public)
MegaDetector/                     redwood weights (LFS) and upstream MegaDetector (submodule)
```

Each subproject has its own detailed README with exact commands, design decisions, and caveats. Start with [src/pruning_quantization/README.md](src/pruning_quantization/README.md), [src/device_benchmark/README.md](src/device_benchmark/README.md), and the [distillation README](emd_distillation/efficient_megadetector_distilled/README.md).

## Authors

Awa Dieng, Antoine Salaun, Aaron Serianni, Elena Sierra (MIT).
