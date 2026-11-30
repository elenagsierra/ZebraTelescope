# Pruning and Quantizing MegaDetector v1000 for the Pixel 6: Experiment Plan

## 1. Goal

Compress **MDv1000-redwood** (YOLOv5x6, 1280 px, ≈420 GMACs) to run at **≥10 FPS on a Pixel 6** with high zebra-detection accuracy.
This phase runs only on the A100 cluster, with simulated quantization.
Pixel export, on-device latency, and NetAdapt with a measured latency table come later.

**MACs are the primary cost metric.**
Models are pruned at fixed percentages (§4.3); MACs are measured and compared on the Pareto plots.

**Decisions:** every experimental or research decision not written in this plan is checked with the user before it is used, during planning and implementation.
Small code details don't need checking; larger code-structure choices do.
- **Decided during implementation (2026-11-28):** 10,000 unboxed Serengeti zebra images, labeled from LILA's published MDv1000-redwood results; SiLU and the residual adds quantized to int8 by extending the quantizer (§5); MACs measured on a square img × img input; fine-grained runs excluded from E3d/E3e selection and FP16 from E4 selection; the scan subset is half Serengeti, half GZCD; if BN-scale wins E3b, its 1280 px sparsity-trained parent is reused at 960 / 640.
  No decisions are open.

**Reuse existing code** where it is available and suitable, especially MegaDetector's (§8).

## 2. Models and target hardware

| Model | Architecture | Input | GMACs (E0) | Params | Loads with |
|---|---|---|---|---|---|
| redwood (target) | YOLOv5x6 | 1280 | 416.3 | 140.1 M | `megadetector` |
| cedar | YOLOv9c | 640 | 51.3 | 25.4 M | `megadetector` + `yolov9pip` |
| larch | YOLOv11L | 640 | 43.4 | 25.3 M | `megadetector` + `ultralytics` |
| sorrel | YOLOv11s | 960 | 24.3 | 9.4 M | `megadetector` + `ultralytics` |
| spruce | YOLOv5s | 640 | 7.9 | 7.0 M | `megadetector` |

- **Weights:** downloaded by MegaDetector by name and kept in `models/mdv1000/`.
- **Classes:** animal, person, vehicle.
- **GMACs** measured in E0 with `torchprofile` at the native input (square), matching published FLOPs @640 × (input/640)² ÷ 2.

**Redwood structure** (checked in E0):
- Backbone: Conv + 5 C3 blocks with 32 residual Bottlenecks in total, then SPPF.
- Neck: PAN with 6 C3 blocks without shortcuts, plus concats.
- Detect: 4 scales (P3–P6, strides 8–64), each with 24 output channels = 3 anchors × (5 + 3 classes).
- SiLU activations; 159 BN layers; 98 1×1 convs.

**Pixel 6:**
- Google Tensor SoC: 2× Cortex-X1, 2× Cortex-A76, 4× Cortex-A55.
  The cores support int8 dot-product and fp16 arithmetic.
- GPU: Mali-G78 MP20.
  Plus a Tensor TPU.
- Runtime paths:
  - CPU via LiteRT/XNNPACK: INT8 per-channel and FP16 kernels, and sparse FP32/FP16 inference for 1×1 convs at high sparsity.
  - GPU delegate: FP16.
    INT8 models get dequantized there.
  - NPU: INT8.
- Consequences for the plan:
  - Only dense structural pruning (channel, depth) speeds up every path.
  - Fine-grained sparsity helps only on the XNNPACK sparse path, which is why it's limited to 1×1 convs.
  - Vector- and kernel-level sparsity have no Pixel kernels, so they're not tested.
  - Per-tensor vs per-channel INT8 weights run on the same kernels, so that choice changes accuracy, not speed.
  - Keep pruned channel counts at **multiples of 8**.

## 3. Data and evaluation

### 3.1 Data
- **Interface,** provided by the `finetuning/` part (teammate):
  - an image root
  - COCO JSON per split, with absolute-pixel `[x, y, w, h]` boxes and categories 1 = animal, 2 = person, 3 = vehicle
  - optional `species` and `location` fields per image

  Until it's ready, a stand-in is built here from two zebra sources, with images stored at a 1280 px long side:
- **Snapshot Serengeti** (LILA) zebra images: 352,892 in total.
  The 2,285 with human boxes (11,121 boxes) are all used, plus a random 10,000 of the rest (among those LILA's published MDv1000-redwood results cover), labeled from those results at confidence ≥ 0.3.
- **GZCD** (Grévy's Zebra Census Dataset, Hugging Face `imageomics/GZCD`, CC-BY-4.0): 5,632 images, all with human-reviewed boxes (15,341), so none need pseudo-labels.
- **Only animal boxes are used.**
  Every species box is an animal box.
  Everything else becomes an ignore region (COCO `iscrowd`): GZCD 'ignore' / '____' / person / car boxes, Serengeti person / vehicle / 'group' boxes, and redwood's person / vehicle detections.
- Pseudo-labeled images are used for fine-tuning and for the agreement metric.
- **Telescope images** are test-only: they join as `test_telescope` through the same interface when available.

### 3.2 Splits
- 70 / 15 / 15 train / val / test within each source, by group so near-duplicates stay in one split: camera site for Serengeti (222 sites), day + 0.01° GPS cell (~1.1 km) for GZCD (232 groups; GZCD has no photographer field).
  MD's `split_locations_into_train_val` runs twice (test at 0.15, then val at 0.15/0.85 of the rest).
  Fixed seed.
  Written once to `data/splits/*.json` with a manifest (file list + hash).
- **Calibration set:** 128 and 512 images from **train**.
- **Sensitivity-scan subset:** a fixed 500-image val subset (half per source), used by all sensitivity scans (E3a, E4b).

### 3.3 Metrics (one row per run × eval set, §9)
- **Eval sets,** one per source: `test_serengeti` and `test_gzcd` (human boxes); `agree_serengeti` (pseudo-labeled test images, scored against LILA's redwood results at confidence ≥ 0.3; GZCD has none); later `test_telescope`.
  The matching `val_*` sets are used only for selection (§7).
- **Predictions:** every model runs through MegaDetector's own pipeline in its "default" compatibility mode (resize, then letterbox; NMS IoU 0.6).
  Confidence ≥ 0.001 for mAP; 0.3 for precision/recall and pseudo-labels.
- **Accuracy** (animal class, every eval set):
  - mAP@[.5:.95] and AP50 (pycocotools `COCOeval`).
  - Precision and recall at IoU 0.5 and confidence 0.3, overall and per size bin, from the same COCOeval matching pass (COCO semantics: per bin, boxes outside it are ignored, and so are unmatched detections outside it; a detection overlapping an ignore region by ≥ 50% of its own area is ignored).
  - **95% confidence intervals** for every accuracy metric, on every row: percentile bootstrap with 1000 resamples of split groups (camera sites, GZCD day + GPS cell; videos for telescope data).
    Each resample re-accumulates the per-image matches from one COCOeval pass.
    Intervals cover eval-set sampling only, since each configuration runs with one seed (§6).
- **Size bins** (COCOeval area ranges).
  Box area is measured on the stored image (1280 px long side; smaller images are not upscaled):
  - tiny: < 32²
  - small: 32²–96²
  - medium: 96²–256²
  - large: > 256²
- **Cost:**
  - Parameters: total and non-zero.
  - MACs at the eval resolution, batch size 1 (`torchprofile`).
    For fine-grained models, also effective MACs = Σ dense MACs × layer density.
  - Size in MB at the stored bit width.
  - BitOPs = MACs × b_w × b_a.
- **A100 timing** (dense models only):
  - Latency at batch size 1, FP32 and FP16, using lab2's `measure_latency` (20 warm-up, 100 timed runs).
  - Throughput at batch size 32, FP16.

## 4. Pruning

Hand-written parts follow lab2's style, adapted from Linear layers to Conv2d+BN: all six importance criteria, `fine_grained_prune` (kthvalue on importance), Wanda masks, the sensitivity scans, and depth pruning.
Torch-Pruning does the dependency graph and channel removal; `torch.nn.utils.prune` holds fine-grained masks (§8).

### 4.1 Granularities
- **Channel (filter):** remove output channels of a conv + its BN, and the matching input channels of every consumer.
  - Torch-Pruning's dependency graph keeps coupled layers consistent: residual adds in backbone C3s, and concats in C3, SPPF, and the neck.
  - The stem conv and the Detect output convs (24 channels) are not pruned (`ignored_layers`).
    Detect inputs still shrink when their producers are pruned.
- **Depth:** remove whole residual Bottleneck blocks from backbone C3s, so a removed block becomes the identity.
  - Neck C3s have no shortcut and are excluded.
  - Block importance comes from the drop-one-block val scan (E3a).
- **Fine-grained (exploratory):** element-wise pruning of 1×1 convs only, by magnitude (lab2 `fine_grained_prune`) and by Wanda (lab2 `WandaPruner`), with per-layer sparsities from a sensitivity scan.
  Masks are applied with `prune.custom_from_mask` and hold through fine-tuning (weight = weight_orig · mask, so gradients are masked too); `prune.remove` makes them permanent before saving.
  Reports sparsity, non-zero parameters, and effective MACs.

### 4.2 Criteria
Importance is computed per output channel c of conv k (per element for fine-grained).
Gradient and activation statistics come from the same 256 train images (16 batches of 16) and the YOLOv5 detection loss; OBD squares per-image gradients (256 single-image backward passes).
Within a coupled group, member importances are summed.

All six are written from scratch as one Torch-Pruning `Importance` (`prune.ProducerImportance`): Torch-Pruning's built-ins score every group member on raw weights, which doesn't match the table.
Every group is scored on the unpruned model before a pruning step, since Torch-Pruning prunes groups one after another and later groups would otherwise see already-shrunk layers.

| Criterion | Channel importance |
|---|---|
| L1 | Σ\|W'_k[c]\| on BN-folded weights W' = W·γ/σ |
| L2 | ‖W'_k[c]‖₂ |
| Taylor (first order) | \|Σ_{w∈c} g_w·w\|, averaged over batches |
| OBD (second order) | Σ_{w∈c} ½·h_ww·w², with h ≈ E[g²] (empirical Fisher) |
| Wanda | ‖ \|W_{k+1}[:, c]\| · ‖X_c‖ ‖ over consumers of c (lab2 `get_wanda_importance`). Fine-grained: \|W\|·‖X_in‖ per output filter (lab2 `WandaPruner`) |
| BN-scale | \|γ_c\| after sparsity training with L = L_det + λ·Σ\|γ\|, λ ∈ {1e-5, 1e-4} (λ·sign(γ) added to the γ gradients) |

**BN-scale sparsity training** is the one exception to "no fine-tuning before compression" (§6): the original redwood is trained with the extra λ·Σ|γ| term for 3 extra epochs at 1280 px (one model per λ), then pruned and recovered like every other criterion.

### 4.3 Pruning percentages and per-layer ratios
Models are pruned at fixed percentages **p ∈ {20, 40, 60, 80}%** of channels (rounded to multiples of 8, `round_to=8`).
Depth pruning removes p of the backbone Bottleneck blocks; fine-grained pruning removes p of the 1×1 weights.
- **Uniform:** ratio p in every prunable group.
- **Sensitivity-based:**
  1. Scan each prunable block (11 stand-alone convs, 11 C3 blocks, SPPF: 23 blocks) at ratios 0.1–0.9 without fine-tuning, on the scan subset, using L2.
  2. For each p, choose a degradation threshold T and give every group the largest ratio within T.
     Raise or lower T until p of all prunable channels are removed.
  3. Reuse the same ratios for every criterion.
     Scans run at each resolution.
- **One-shot vs iterative:** reach p in one step, or in 3 steps (⅓, ⅔, full) with a short fine-tune after each.
  Total fine-tuning budget is equal.

## 5. Quantization

Main format: static INT8 W8A8 following the TFLite int8 spec.
FP16 is the reference.

PT2E with `litert-torch`'s `PT2EQuantizer`, configured with `get_symmetric_quantization_config(is_per_channel=..., is_dynamic=False, is_qat=...)`.
The flow:
1. `torch.export`
2. `prepare_pt2e` (PTQ) or `prepare_qat_pt2e` (QAT)
3. calibrate or train
4. `convert_pt2e(fold_quantize=False)`

The same quantizer is later passed to `litert_torch.convert(..., quant_config=QuantConfig(pt2e_quantizer=...))`.
The model is exported with Detect returning its raw maps (dynamic batch and size, multiples of 64), so box decoding stays in float outside the graph.

**E0 LiteRT check (tiny model with redwood's architecture):** static PTQ and QAT parameters carry into the `.tflite`.
Its outputs match the PyTorch fake-quant outputs within one (PTQ) or two (QAT) output quantization steps, no int32 bias saturates, and concat inputs share one scale.
litert-torch's quantizer left SiLU (LOGISTIC + MUL) and the residual ADDs in float (75 DEQUANTIZE → LOGISTIC → MUL → QUANTIZE chains).
**SiLU is now int8:** it is written as x · sigmoid(x) before export, litert-torch's fixed-qparams annotator gives the sigmoid TFLite's int8 LOGISTIC parameters, and `YoloQuantizer` annotates the mul.
The .tflite then has int8 LOGISTIC and MUL and matches fake-quant within one step.
**Residual adds are int8 too:** litert-torch's add annotator doesn't match torch 2.14 exports, so `YoloQuantizer` annotates them (an input coming from a float block in mixed precision gets its own observer).

- **Weights:** int8 symmetric, range [−127, 127], per-channel (axis 0) or per-tensor.
- **Activations:** int8 asymmetric, per-tensor, range [−128, 127].
- **BN:** folded into the conv by PT2E.
  The fold is simulated during QAT.
- **Bias:** float in the quantizer; LiteRT stores it as INT32 (S_b = S_w·S_x).
- **Detect head:** final convs quantized; outputs dequantized before sigmoid and box decoding, which stay in float.
- **Calibration:** on the train calibration set (128 vs 512 images, preprocessed exactly as MegaDetector does), with two methods.
  litert-torch's default activation observer is a HistogramObserver, so it is replaced:
  - min-max: torchao's `MinMaxObserver`
  - percentile (99.9 / 99.99 of |x|): a small lab4-style custom observer
- **FP16:** `model.half()` evaluation.
- **Mixed INT8/FP16:**
  1. Per-layer sensitivity on the scan subset: quantize all YOLOv5 Conv blocks (conv + BN + SiLU) except one and measure how much mAP recovers.
  2. Keep the top-k blocks (k ∈ {1, 3, 5}) in float by removing their annotations (litert-torch can't set a module to None).
  3. Record the number of precision switches.
- **QAT:** `prepare_qat_pt2e` from the best PTQ configuration, at LR 1e-4 (1/10 of the fine-tune LR).
  4 images per GPU (QAT at 1280 doesn't fit 8 in 80 GB; gradients still accumulate to 64).
  BN statistics are frozen for the last half of QAT and observers for the last third.
- **Other MDv1000 models (E6):** INT8 at native size with the best E4 setup, so the small baselines are compared at equal precision.
  spruce (YOLOv5) goes through the same pipeline, PTQ and 15-epoch QAT (as E5).
  cedar (YOLOv9) and larch / sorrel (YOLO11) get PTQ only (QAT would need their own training losses), run through MegaDetector's `PTDetector` as in E1.
  Their DFL heads are exported up to the raw outputs (box-distance bins, class logits); DFL decoding stays in float, as for redwood.
  cedar is quantized as MegaDetector runs it (RepConvN not re-parameterized); its `+ 0` no-op adds are dropped before annotation.

## 6. Fine-tuning (shared recipe)

- **Purpose:** only to recover losses from pruning or quantization (including QAT), and for the E2 comparison controls.
  Models are never fine-tuned before compression, except BN-scale's sparsity training (§4.2).
- **Loop:** built from the YOLOv5 snapshot's `create_dataloader`, `ComputeLoss` (CIoU + objectness BCE + class BCE), and `ModelEMA`.
  Stock `train.py` isn't used: it rebuilds the model from its YAML, which would undo pruning.
  The snapshot's `build_targets` needs upstream YOLOv5's later fix (integer clamp) on current torch, and its removed `np.int` / `np.float` aliases are restored.
- **Labels:** human boxes where available, redwood pseudo-labels otherwise (§3.1).
- **Optimizer:** SGD, momentum 0.937, LR 1e-3 (1/10 of YOLOv5's lr0).
  Effective batch 64 via gradient accumulation (YOLOv5's nominal batch; weight decay scaled to match).
  Warm-up over the first ~10% of the run (bias LR warms from 1e-3, not YOLOv5's from-scratch 0.1), then cosine decay.
  EMA of weights.
- **Augmentation:** the snapshot's `hyp.scratch-low` without mosaic: HSV jitter (h 0.015, s 0.7, v 0.4), horizontal flip 0.5, translate 0.1, scale ±0.5.
  Mosaic, mixup, and copy-paste off.
- **Resolution:** training runs at the target resolution.
  At 960 / 640 the recovery fine-tune also covers the resolution loss.
- **Budget:** 3 epochs for comparison runs (E3b–d, E4) and 15 for final Pareto models (E3e, E5); the E2 controls use the same budgets.
  Identical across methods.
- **Kept weights:** the final epoch's EMA weights; no best-epoch selection.
- **GPUs:** every fine-tune (all are redwood) uses 2 GPUs (DDP via `torchrun`); runs without fine-tuning (E1, PTQ and mixed-precision evaluation, sensitivity scans) use 1.
  The effective batch stays 64 whatever the GPU count.
  Slurm time limit: 7 days.
- **Seed:** one fixed seed per run, no repeats.

## 7. Experiments

Compression combines pruning at 20 / 40 / 60 / 80% of channels (§4.3), input resolution 1280 / 960 / 640, and INT8 on top.
MACs are measured, not targeted.
Every pruning experiment runs at all four percentages.
E3 and E4 start from the original MDv1000 redwood.
E3b–d run at 1280 px; E3e and E4 run at 1280 / 960 / 640.

**Selection:** "best" means the highest val mAP@[.5:.95], averaged equally over `val_serengeti` and `val_gzcd`.
Pruning configurations are compared at matched cost, as is standard (Blalock et al. 2020): each configuration's val mAP is interpolated on log(MACs) through its four pruning percentages and averaged at 2×, 3×, and 4× fewer MACs than the unpruned model; a configuration that doesn't reach every budget isn't a candidate.
Stages without pruning percentages (E4) use the plain mean.
Mixed INT8/FP16 (E4b's k) is chosen under a cost budget too, as in HAQ / HAWQ: INT8 runs with more than 10% more BitOPs than all-INT8 at the same resolution aren't candidates, and more FP16 blocks are only chosen if they gain at least 0.5 point of val mAP (each adds precision switches on the Pixel).
Candidates must have results at every resolution.
Test results are only reported.

| ID | Experiment | Output |
|---|---|---|
| E0 | **Setup:** project venv, data interface + stand-in data, COCO tests, eval and cost-metric sanity checks, MACs of all five MDv1000 models at native input (checks §2). **LiteRT check:** quantize a tiny YOLOv5 with `litert-torch` PT2E (static PTQ and QAT), convert it, run the `.tflite` on CPU, and compare with the PyTorch fake-quant outputs. **Timing run:** a short redwood fine-tune at 1280 px on 1 and 2 GPUs, plus QAT under DDP (`jobs/e0_gpu.sh`, on the stand-in data, one epoch each) | passing tests; go/no-go for PT2E; per-run times for job sizing. Done in the container: tests, LiteRT check, MACs. Pending: data download, then `e0_gpu.sh` on the cluster |
| E1 | **Baselines:** all five MDv1000 at native size; redwood at 1280/960/640 without fine-tuning; (after `data.sh lists`) | baseline rows |
| E2 | **Controls (comparison only):** unpruned redwood fine-tuned with the comparison budgets at 1280 / 960 / 640: 3 epochs (vs E3b–d, E4) and 15 epochs (vs E3e, E5). 6 runs | what fine-tuning alone gives |
| E3a | **Sensitivity scans** (L2) on the original redwood, at each resolution: channel groups; depth (drop one block); fine-grained 1×1 layers | per-layer ratios per pruning percentage; block importance |
| E3b | **Criteria × ratios:** {L1, L2, Taylor, OBD, Wanda, BN-scale} × {uniform, sensitivity} channel pruning, one-shot + fine-tune. BN-scale runs once per λ, on a sparsity-trained redwood (§4.2) | criterion ranking |
| E3c | **Granularity:** channel vs depth vs channel+depth (both at p), best criterion, compared on accuracy vs MACs; fine-grained (magnitude, Wanda) compared on accuracy vs non-zero parameters | granularity ranking |
| E3d | **One-shot vs iterative** for the best configuration | |
| E3e | **Best pruning recipe across resolutions** | pruning Pareto points |
| E4a | **FP16** and **INT8 PTQ:** {per-tensor, per-channel} × {min-max, p99.9, p99.99} × {128, 512} calibration images, on the original redwood | PTQ ranking |
| E4b | **Per-layer quantization sensitivity → mixed INT8/FP16** (k = 1, 3, 5) on the best E4a configuration | |
| E4c | **QAT** from the best E4a/E4b configuration | |
| E5 | **Combined:** each E3e model (3 resolutions × 4 percentages) → best E4 PTQ configuration → QAT; final Pareto (mAP vs MACs, BitOPs, size) | final frontier |
| E6 | **INT8 baselines:** the other MDv1000 models at native size with the best E4 PTQ configuration (spruce, cedar, larch, sorrel), and spruce with 15-epoch QAT (§5). 5 runs | INT8 baseline points |

Order: E0 → E1 → E2, E3, E4 in parallel → E5, E6.

## 8. Code layout and pipeline

**Reused code** (the modules below are thin wrappers around these):
- **MegaDetector** (`megadetector`):
  - `run_detector.load_detector('mdv1000-<name>')`: loading and weight download.
  - `PTDetector.generate_detections_one_batch`: preprocessing, inference, and NMS for every evaluation.
    In-memory models (pruned, PT2E) run through a `PTDetector` built around them; tests check it matches `PTDetector` loading the saved file.
    Pruned FP32 models are saved in YOLOv5 checkpoint format (`{'model': model}`), so MegaDetector loads them directly.
  - `lila_common` for LILA metadata, and LILA's published MDv1000-redwood results; `split_locations_into_train_val` for splits; `integrity_check_json_db` for COCO JSON checks; `add_metadata_to_megadetector_model_file` for one-file checkpoints.
  - Not used: `coco_to_yolo` copies every image (YOLO labels are written next to the images instead), and `md_to_coco` builds a dataset rather than a results list (a few lines convert MD detections to COCO results).
- **YOLOv5 snapshot** `ultralytics-yolov5==0.1.1` (MegaDetector's pinned dependency, imported as `yolov5`): `create_dataloader`, `ComputeLoss` (with the `build_targets` fix, §6), `ModelEMA`, `fuse_conv_and_bn`.
- **Torch-Pruning:** dependency graph and `MetaPruner` (`round_to=8`, `ignored_layers`, `pruning_ratio_dict` for per-group ratios, `iterative_steps=3` for iterative pruning).
- **PyTorch:** `torch.nn.utils.prune` for fine-grained masks.
- **litert-torch** (PT2E), **pycocotools** (`COCOeval`), **torchprofile** (MACs).

```
src/pruning_quantization/
  PLAN.md  plan_sketch.md  README.md  references/
  run.py          # the one entry point (below)
  plots.ipynb     # Pareto and sensitivity plots from results/
  dataset.py      # stand-in build (GZCD, Serengeti + LILA labels), group splits, YOLO labels + lists, eval sets, loaders
  checkpoints.py  # load MDv1000 via MD; save/load one-file checkpoints with MD-embedded metadata
  evaluate.py     # inference via MD's PTDetector → COCO results; COCOeval mAP/AP50; P/R by size bin; bootstrap CIs
  cost.py         # lab2's get_num_parameters, get_model_macs, measure_latency; cost_metrics (the results columns)
  prune.py        # importance criteria + statistics, channel/depth/fine-grained pruning, scans, ratio allocation
  quantize.py     # litert-torch PT2E quantizer setup, PTQ calibration, QAT prepare/convert, percentile observer, mixed precision
  finetune.py     # short loop on YOLOv5 snapshot helpers; mask-preserving fine-tune, BN-γ sparsity training, QAT
  results_csv.py  # append rows to results/results.csv (file lock); the selection rule (`best`) for job scripts
  tests/          # local only (gitignored): conftest.py (synthetic data, tiny model), test_data.py, test_methods.py, test_smoke.py
  jobs/           # one <exp>.sh per experiment (Slurm array, ≤ 20 tasks); Slurm logs in jobs/logs/
  data/           # gitignored: images, coco.json per source, splits, lists (layout in dataset.py's docstring)
  models/         # gitignored: one file per saved model
  results/        # results.csv and sensitivity/*.csv (tracked), figures/
```

- **Module names** avoid `models` and `utils` (YOLOv5 checkpoints unpickle from top-level `models.*` and `utils.*`, which MegaDetector re-imports), `profile` (standard library), and the folder names `data`, `models`, `results`.
- **Data prep (CPU, `jobs/data.sh`):** `python dataset.py gzcd`, `serengeti` (10,000 unboxed), `splits`, `lists`.
  Any other source in the same layout (a folder with `coco.json` and `images/`) is picked up by `splits` and `lists`; `telescope` is test-only.
- **`run.py`** runs the stages back-to-back in one process: load (an MDv1000 name or a saved model) → prune → fine-tune → quantize → evaluate → append a results row.
  Each stage is optional and set by flags, e.g. `--prune channel --criterion taylor --ratios sens --pct 40 --finetune 3 --quant int8 --w-gran channel --calib p99.9`.
  `--name` sets the run_id and, for fine-tuned models, the saved file name.
  `--data` and `--out` point at the data folder and the folder for `results/` and `models/` (default: next to `run.py`).
  `--scan channel|depth|fine|quant` runs a sensitivity scan instead and writes `results/sensitivity/<model>_<img>_<kind>.csv`, which `--ratios sens`, `--prune depth|fine`, and `--fp16-layers` read.
  Non-YOLOv5 MDv1000 models (cedar, larch, sorrel) run only through MegaDetector's own `PTDetector`, as released (E1) or with INT8 PTQ (E6).
- **One job script per experiment:** `jobs/<exp>.sh` builds its list of `run.py` argument strings with bash loops, and array task k runs entries k, k + N, k + 2N, … (N = `$SLURM_ARRAY_TASK_COUNT`, at most 20, set by the script's `#SBATCH --array`).
  Multi-GPU runs call `torchrun --standalone --nproc-per-node=gpu run.py ...` (one process per allocated GPU).
  A new setup is a change to the loops.
  Scripts that depend on a winner read it with `results_csv.py best` (and stop if no complete results exist).
  Scripts, in order: `data`, `e0_gpu`, `e1`, `e2`, `e3a`, `e3b_bnsparse`, `e3b`, `e3c`, `e3d`, `e3e`, `e4a`, `e4b`, `e4c`, `e5_ptq`, `e5`, `e6_ptq`, `e6`.
- **What's saved:** only fine-tuned models (E2 controls, BN-scale sparsity-trained models, pruned + fine-tuned, QAT) and, later, the final models exported for the Pixel.
  Pruned-before-fine-tuning, PTQ, FP16, and mixed-precision models are rebuilt from their parent (an MDv1000 model or a saved fine-tuned model) in each run (seconds to minutes) and only produce results rows.
- **One file per saved model:** `models/<name>.pt`, the whole model in YOLOv5 checkpoint format (pruned shapes differ; fine-grained masks are made permanent first), with the run's settings embedded by MD's `add_metadata_to_megadetector_model_file`.
  `PTDetector` reads `image_size` from it.
  QAT models: one `models/<name>.pt2` via `torch.export.save`, the metadata inside (`extra_files`).
  Pixel exports (later): `models/export/<name>.tflite`.
  Caveat: in its default mode MegaDetector letterboxes with stride 64 only when a model's `image_size` is 1280 (32 otherwise), so loading a saved 960 / 640 redwood checkpoint in MegaDetector directly gives inputs that aren't multiples of 64.
  Our pipeline uses the model's true stride, and matches MegaDetector exactly for redwood's own weights.
- **Reproducibility:** fixed seeds and split manifests.
  Data builds are deterministic (GZCD pinned to a Hugging Face revision, LILA input URLs recorded in `coco.json`, failed downloads stop the build, the manifest holds each `coco.json`'s sha256); pruning statistics use deterministic CUDA kernels; fine-tuning isn't required to be bit-reproducible.
  Each results row stores the full `run.py` command and the parent model, so any unsaved model can be rebuilt.
- **Style:** lab-style names and `:param:` docstrings, ruff-clean (140 columns).

## 9. Results format and Pareto analysis

- `results/results.csv`, one row per (run_id, eval set).
  Columns:
  - identity: run_id, one column per `run.py` flag (so every setting is recorded), saved_as (empty if not saved)
  - eval_set (§3.3)
  - accuracy: mAP, AP50, P/R overall and per size bin, each with `_lo` / `_hi` (95% CI)
  - cost: params, nonzero_params, macs, effective_macs, size_mb, bitops, lat_fp32_ms, lat_fp16_ms, throughput
  - provenance: command, timestamp
- `plots.ipynb`:
  - mAP against MACs, BitOPs, and size, colored by method, with 95% CI error bars, the frontier highlighted, and the redwood, spruce, and sorrel baselines marked.
  - Sensitivity-curve plots in the lab2 style.

## 10. Environment, jobs, tests

- **Environment:** a project venv made with uv from a root `pyproject.toml` + `uv.lock`.
  - Main dependencies: torch (pinned to a version both litert-torch and the YOLOv5 snapshot support), torchvision, megadetector (brings `ultralytics-yolov5==0.1.1`), pycocotools, torchprofile, pandas, matplotlib, tqdm, torch-pruning, litert-torch (with torchao), ai-edge-litert.
  - Optional `baselines` group: ultralytics, yolov9pip.
  - Dev group: pytest, pypdf, ipykernel.
  - torch comes from one of two extras in the same lock: `cpu` (PyTorch's CPU index) for the container, `cuda` (PyPI's CUDA build) for the cluster.
    Container: `uv sync --extra cpu --group baselines` → `.venv`.
    Cluster host: `UV_PROJECT_ENVIRONMENT=.venv-host uv sync --extra cuda --group baselines`.
- **Jobs:** `jobs/<exp>.sh` (§8), portable across clusters: resources, array size, and the log file (`jobs/logs/<exp>_<job>_<task>.log`) are `#SBATCH` lines; no paths, partition, or environment setup inside.
  - Submitted from `src/pruning_quantization` with the project environment active (Slurm passes it to the job): `sbatch [-p <partition>] jobs/<exp>.sh`; command-line options override the `#SBATCH` defaults.
- **Tests** (CPU, pytest; `pythonpath = ["src/pruning_quantization"]` in the root pyproject; local only, gitignored).
  Test-only code (the synthetic two-source data folder, the tiny random-init copy of redwood's architecture, running a `.tflite`) lives in `tests/`:
  - **`test_data.py`, COCO format and data:**
    - JSON schema: MD's `integrity_check_json_db`, plus unique ids, every annotation's image exists, categories 1–3, boxes inside the image with positive w/h.
    - Coordinate round-trips: COCO xywh ↔ xyxy ↔ normalized cxcywh, and letterbox forward/inverse.
    - Split groups are disjoint: no camera site or GZCD day + GPS cell appears in two splits.
    - Downloading a source stores images at a 1280 px long side and scales pixel and normalized boxes to match; LILA's redwood detections become pseudo-labels at confidence ≥ 0.3.
    - Our accumulate equals COCOeval's mAP/AP50; detections on ignore regions don't count; our MegaDetector wrapper matches `PTDetector` loading the saved file.
    - The predictions JSON is a valid COCO results file.
    - COCOeval sanity: ground truth as predictions → mAP = 1.0; shifted boxes → lower.
    - Bootstrap: the interval contains the point estimate, collapses to [1, 1] for ground truth as predictions, and resamples whole split groups.
  - **`test_methods.py`, pruning:**
    - `fine_grained_prune` hits the exact sparsity.
    - Masks survive an optimizer step.
    - Channel pruning with all six criteria, sensitivity ratios, and depth pruning of a tiny random-init copy of redwood's architecture: forward works, MACs drop, channel counts are multiples of 8.
      L1 equals the BN-folded filter norm.
  - **`test_methods.py`, quantization:**
    - The quantizer config matches the TFLite int8 spec.
    - Fake-quant error ≤ S/2 inside the range.
      The percentile observer clips as expected.
    - BN-fold equivalence within 1e-5.
    - The E0 `.tflite` output (PTQ and QAT) matches the PyTorch fake-quant output; no int32 bias saturates; concat scales agree.
    - SiLU lowers to int8 LOGISTIC and MUL and residual adds to int8 ADD, with no DEQUANTIZE left inside the graph; with a residual branch's conv left in float, the add still gets an int8 input.
- **Smoke runs** (`tests/test_smoke.py`, part of pytest): `run.py` with every stage on the tiny model (saved to a file and passed as `--model <path>`) and the synthetic data, 1 epoch, on CPU: saving a fine-tuned model and reloading it through `PTDetector`, BN-scale on a sparsity-trained model, PTQ / mixed / QAT and reloading the `.pt2`, and `best`.
  Scan CSVs come from the real scan functions with a stand-in mAP; `--scan depth` runs through `run.py`.
  pytest runs after every code change and before jobs are submitted.
