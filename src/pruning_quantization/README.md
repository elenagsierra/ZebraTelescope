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
  It is built by `python dataset.py telescope` (or `sbatch jobs/data.sh telescope`, then `splits`) from the Ohio clips' exported boxes in `data/labelled_ohio_data/`: every frame of the labelled WIDE clips, stored at 1280 × 720, grouped by sighting.
  The clips are in Git LFS, so run `git lfs pull` first.
  `telescope_long` (`python dataset.py telescope_long`) is the same for the long lens (150 mm) from `data/ohio-has-zebras?/long/metadata.json`: every 3rd frame of its 17 clips (4K, stored at 1280 × 720), grouped by sighting.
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

- **Eval sets:** `test_serengeti`, `test_gzcd`, `test_telescope`, and `test_telescope_long` (human boxes).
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
| E3e-pre | `e3e_pre.sh` | The E3e models evaluated right after pruning, to measure what fine-tuning recovers | E3d |
| E4a | `e4a.sh` | FP16, and INT8 post-training quantization (PTQ) across weight granularity × calibration method × calibration-set size | data |
| E4b | `e4b.sh` | Per-block INT8 sensitivity, tests keeping k most sensitive blocks in FP16 | E4a |
| E4c | `e4c.sh` | Quantization-aware training on PTQ unpruned redwood | E4b |
| E5 | `e5_ptq.sh`, `e5.sh` | INT8 PTQ, 15-epoch QAT, and pruning from the E3e models | E3e, E4b |
| E6 | `e6_ptq.sh`, `e6.sh` | Smaller MDv1000 models in INT8 (PTQ for all four, QAT for just spruce) | E4b |

Scripts that use an earlier step choose the best model to test on with `python results_csv.py best`, through the highest val mAP@[.5:.95], averaged over `val_serengeti` and `val_gzcd`.
Pruning configurations are compared at matched cost, interpolated at 2×, 3×, and 4× fewer MACs than the unpruned model.

**Scan limitation:** the E3a channel scans prune without fine-tuning, and the L2 criterion removes channels with near-zero weights but large BN biases, whose constant output later layers rely on.
Torch-Pruning deletes these channels without moving their constant output into the next layer's bias.
This makes blocks 1–6 look much more sensitive than they are (blocks 2 and 4 drop to near-zero mAP at 10%), which likely hurts the sensitivity-based ratios in E3b.
Fine-tuned runs (E3b–E3e) recover from this, so the final models are not affected.
Also, at 90% Torch-Pruning can prune only part of a block, likely because of the rounding to multiples of 8 (block 2 at 90% prunes only `cv3`, 160 → 8 channels), so those points don't match the rest of the scan.

## Figures

`plots.ipynb` makes every figure in `results/figures/` from `results/results.csv`.
It also writes `results/pareto_frontier.md`, which summarizes the methods, the result of each experiment, the Pareto frontier models, and recall by box size.

- **`pareto_<eval set>.png`:** test mAP (with 95% CIs) against GMACs, GBitOPs, and size for the MDv1000 models, pruned redwood, and their INT8 versions, with the Pareto frontier.
  Color shows the precision (FP32, INT8 PTQ, INT8 QAT) and shape shows the model family.
- **`box_size_<eval set>.png`:** precision (top) and recall (bottom) for tiny, small, medium, and large boxes against GMACs.
  Dashed lines join the same model at 640, 960, and 1280 px, showing that smaller inputs mostly cost recall on small and tiny animals.
- **`e3b_criteria.png`:** val mAP against GMACs for each pruning criterion, with uniform and sensitivity ratios, and the 2×, 3×, and 4× budgets used to pick the winner.
- **`e3c_granularity.png`:** val mAP of channel, depth, channel + depth, and fine-grained pruning, against GMACs and against non-zero parameters.
  Depth pruning loses little mAP but can't reach 2× fewer MACs, and fine-grained pruning removes no MACs on dense hardware.
- **`finetune_gain.png`:** val mAP of the E3e pruned models right after pruning and after fine-tuning, per input size, with the gain labeled.
  Unpruned redwood with and without the same fine-tuning (E2) shows how much of the gain comes from fine-tuning alone.
- **`quantization_cost.png`:** FP32, INT8 PTQ, and INT8 QAT val mAP for every model, showing what INT8 costs and how much QAT recovers.
- **`scan_redwood_<px>_<kind>.png`:** the sensitivity scans, with mAP against pruning ratio for each block (`channel`) or 1×1 layer (`fine`), and the mAP change from dropping one block (`depth`) or keeping one block in FP16 (`quant`).
  The `channel`, `fine`, and `depth` figures also show the GMACs each step removes, from `results/sensitivity/redwood_1280_macs.csv` (`sbatch jobs/scan_macs.sh`, CPU only).

## Run example

```bash
python run.py --name try_l2_p40 --model redwood --img 640 --prune channel --criterion l2 --pct 40 --finetune 3 --quant int8
torchrun --standalone --nproc-per-node=gpu run.py ...
python run.py --help
```

Each run saves one row per eval set to `results/results.csv`, skipping if a run already exists.
Sensitivity scans are saved in `results/sensitivity/`.
Results are plotted in `plots.ipynb`.
