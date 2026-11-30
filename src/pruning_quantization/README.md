# Pruning and quantizing MegaDetector v1000 for the Pixel 6

Compress MegaDetector v1000 redwood (YOLOv5x6, 1280 px) on a Pixel 6 with pruning, lower input resolution, and INT8 quantization.
Results are stored in `results/results.csv`, showing accuracy and cost (MACs, BitOPs, size, A100 latency).

## Setup

```bash
uv sync --extra cuda --group baselines    # for GPUs
source .venv/bin/activate
cd src/pruning_quantization
```

## Data and models

- **Data** (`data/`, or `--data <folder>`): one folder per source with `coco.json` and `images/`.
  Every image has a `group` (its split group, e.g. camera site) and a `label_source`.
  Animal boxes with `iscrowd: 1` are ignore regions.
  Build a new dataset by running `python dataset.py splits` and then `python dataset.py lists`.
- **Splits:** 70 / 15 / 15 within each source, by group so near-duplicates stay in one split (camera site for Serengeti, day + 0.01° GPS cell for GZCD).
  Calibration uses 128 or 512 train images, and sensitivity scans use a fixed 500-image val subset (half per source).
  `telescope` is used just as a test set.
- **Models** (`models/`): fine-tuned models are saved as `<name>.pt`, a YOLOv5 checkpoint with the run's settings inside, which MegaDetector loads directly (`run_detector.load_detector(path)`).
  QAT models are saved as `<name>.pt2` (`torch.export`) and loaded with `checkpoints.load_exported(path)`.
  `quantize.to_tflite` converts a quantized graph to `.tflite`.
- **Evaluation** uses MegaDetector's `PTDetector`.

MegaDetector v1000 models:

| Model | Architecture | Input | GMACs | Params |
|---|---|---|---|---|
| redwood (target) | YOLOv5x6 | 1280 | 416.3 | 140.1 M |
| cedar | YOLOv9c | 640 | 51.3 | 25.4 M |
| larch | YOLOv11L | 640 | 43.4 | 25.3 M |
| sorrel | YOLOv11s | 960 | 24.3 | 9.4 M |
| spruce | YOLOv5s | 640 | 7.9 | 7.0 M |

## Methods

- **Fine-tuning**: SGD with LR 1e-3, effective batch 64 by gradient accumulation, 3 epochs for comparison runs and 15 for final models.
- **Quantization:** static INT8 W8A8 using the TFLite int8 spec (per-channel or per-tensor symmetric weights, per-tensor asymmetric activations) and PT2E and `litert-torch`'s quantizer.
  Box decoding are kept in float outside the graph.

## Evaluation and results

- **Eval sets:** `test_serengeti` and `test_gzcd` (human boxes).
  `agree_serengeti` scores pseudo-labeled test images against LILA's published redwood detections at confidence ≥ 0.3.
- **Metrics** (only using animal class): mAP@[.5:.95], AP50, and precision and recall at IoU 0.5 and confidence 0.3.
  Precision and recall are also reported per box-size bin: tiny (< 32² px), small (32²–96²), medium (96²–256²), and large (> 256²), measured on the stored 1280 px image.
  95% bootstrap interval are calculated 1000 resamples of split groups.
- **`results/results.csv`** has one row per run × eval set, with columns for:
  - identity: `run_id`, one column per `run.py` flag, and `saved_as` (empty if the model isn't saved)
  - `eval_set`
  - accuracy: mAP, AP50, and P/R overall and per size bin, each with `_lo` / `_hi` (95% CI)
  - cost: `params`, `nonzero_params`, `macs`, `effective_macs`, `size_mb`, `bitops`, `lat_fp32_ms`, `lat_fp16_ms`, `throughput`, and `precision_switches` (INT8 ↔ float transitions in mixed precision)
  - provenance: `command` and `timestamp`

## Experiments

Each experiment step is a Slurm script in `jobs/`, logging to `jobs/logs/`.
Run scripts through:

```bash
sbatch jobs/data.sh gzcd
sbatch --array=0-3 --export=ALL,TASKS=4 jobs/e5.sh     # fewer array tasks (each runs every 4th entry)
```

| Step | Script | Description | Dependency |
|---|---|---|---|
| Data | `data.sh gzcd`, `data.sh serengeti`, then `splits`, then `lists` | Builds the GZCD and Snapshot Serengeti data and its splits (CPU) | — |
| E0 | `e0_gpu.sh` | Calculates fine-tuning time | data |
| E1 | `e1.sh` | Accuracy and cost of all five MDv1000 model, and redwood at 1280 / 960 / 640 | data |
| E2 | `e2.sh` | Fine-tuning baseline at 3 and 15 epochs for unpruned redwood | data |
| E3a | `e3a.sh` | Per-layer sensitivity to channel pruning, dropping a block, and fine-grained pruning. Finds the per-layer pruning ratios | data |
| E3b | `e3b_bnsparse.sh`, then `e3b.sh` | Channel criterion (L1, L2, Taylor, Optimal Brain Damage, Wanda, BN-scale) and ratios (uniform vs per-layer sensitivity) | E3a |
| E3c | `e3c.sh` | Channel vs depth vs channel+depth pruning at matched MACs; fine-grained pruning (magnitude, Wanda) at matched non-zero parameters | E3b |
| E3d | `e3d.sh` | One-shot vs iterative pruning | E3c |
| E3e | `e3e.sh` | Runs the best pruning recipe at 1280 / 960 / 640 × 20–80%, 15-epoch fine-tuning | E3d |
| E4a | `e4a.sh` | FP16, and INT8 post-training quantization (PTQ) across weight granularity × calibration method × calibration-set size | data |
| E4b | `e4b.sh` | Per-block INT8 sensitivity, tests keeping k most sensitive blocks in FP16 | E4a |
| E4c | `e4c.sh` | Quantization-aware training on PTQ unpruned redwood | E4b |
| E5 | `e5_ptq.sh`, `e5.sh` | INT8 PTQ, 15-epoch QAT, and pruning from the E3e models | E3e, E4b |
| E6 | `e6_ptq.sh`, `e6.sh` | Smaller MDv1000 models in INT8 (PTQ for all four, QAT for just spruce) | E4b |

Scripts that use an earlier step choose the best model to test on with `python results_csv.py best`, through the highest val mAP@[.5:.95], averaged over `val_serengeti` and `val_gzcd`.
Pruning configurations are compared at matched cost, interpolated at 2×, 3×, and 4× fewer MACs than the unpruned model.

## Run example

```bash
python run.py --name try_l2_p40 --model redwood --img 640 --prune channel --criterion l2 --pct 40 --finetune 3 --quant int8
torchrun --standalone --nproc-per-node=gpu run.py ...
python run.py --help
```

Each run saves one row per eval set to `results/results.csv`, skipping if a run already exists.
Sensitivity scans are saved in `results/sensitivity/`.
Results are plotted in `plots.ipynb`.
