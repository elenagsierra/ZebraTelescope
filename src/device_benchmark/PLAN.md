# Pixel 6 latency benchmarking of the compressed MegaDetector models

## Context

`src/pruning_quantization` has finished E0–E6 on the A100, and its final models are saved in `src/pruning_quantization/models/`.
Its PLAN.md deferred Pixel export and on-device latency to later; this plan does that part.
Goal: Pixel 6 latency on CPU, GPU, and Tensor TPU for every final model, plus a check that the `.tflite` files keep their accuracy.
Target: ≥ 10 FPS, i.e. ≤ 100 ms per frame.
The phone app and telescope control (the teammates' `src/device_deployment/`) are out of scope.

## Decisions (checked with the user, 2026-11-30)

### Models

- 19 architectures, each exported as FP32 and INT8 (38 `.tflite` files).
- Each is the final model after its post-pruning fine-tune and post-quantization QAT (checked against `results.csv`).
  Paths are relative to `src/pruning_quantization/models/`.

  | Architecture | FP32 | INT8 |
  |---|---|---|
  | redwood 1280/960/640, unpruned | released weights (`mdv1000/`) | `e4c_qat_<img>.pt2` (3-epoch QAT) |
  | redwood pruned (12) | `e3e_<img>_p<pct>.pt` (15-epoch fine-tune) | `e5_qat_<img>_p<pct>.pt2` (15-epoch QAT) |
  | spruce | released weights | `e6_qat_spruce.pt2` (15-epoch QAT) |
  | cedar, larch, sorrel | released weights | PTQ with `e6_ptq_<name>`'s settings (per-channel, p99.99, 128 calib images) |

- Unpruned FP32 models use the released weights, not the E2 fine-tuned controls.
- cedar, larch, and sorrel end at PTQ because PLAN.md §5 gives YOLOv9 / YOLO11 no QAT.
- **Quantizer fixes found by the deploy checks (2026-11-30)**, in `pruning_quantization/quantize.py`'s `YoloQuantizer`, so the YOLOv9 / YOLO11 INT8 graphs follow the TFLite int8 spec:
  - `avg_pool2d` (YOLOv9's ADown) shares its input's scale (otherwise cedar's .tflite doesn't convert).
  - A SiLU after an add (YOLOv9's RepConvN) gets LOGISTIC's fixed 1/256 output scale (otherwise cedar's .tflite doesn't load).
  - `chunk` / `split` outputs (YOLO11's C3k2, YOLOv9's ELAN) share their input's scale; otherwise the converter drops the halves' requantization but keeps the consumer convs' int32 biases for it (sorrel lost 0.21–0.24 mAP, larch ~0.01, cedar ~0.01).
  - None changes YOLOv5 models (redwood, spruce): bit-identical INT8 outputs with the committed quantizer.
  - `e6_ptq_cedar` was re-run after the first two fixes (mAP changed by ≤ 0.0023); E6 PTQ for cedar, larch, and sorrel is re-run after the split fix.
- PTQ calibration images are letterboxed to the fixed 16:9 deploy shape, as the phone model sees them.

### Distilled students (decided with the user, 2026-12-02)

- The teammate's 16 distilled students (`emd_distillation/`, `best.pt` of each run): YOLO11s, YOLOv5su, YOLO26s, YOLO26n × {teacher boxes, + feature imitation, + localization distillation, + both}.
- Accuracy on `test_telescope` only: their GZCD and Serengeti splits overlap our training data (609 of our 845 GZCD test images are in their training split), and neither pipeline trained on the telescope frames.
- Exported with our `export.py` (672×384, stride 32), FP32 and INT8 PTQ with cedar / larch / sorrel's settings (per-channel, p99.99, 128 train calibration images), same deploy checks and phone run matrix (5 runs × 16 = 80).
- YOLO26: the one-to-many head with MegaDetector's NMS, like every other model (not its NMS-free one-to-one head).
  Two small fixes in `quantize.py` (no change for the other models): `RawModel` takes the one-to-many outputs, and `decode_dfl` reads one-bin (no DFL) box outputs as the distances.
- Their files and results are kept apart from the compressed MDv1000 ones: `models_distilled/` and `results/distilled/` (`--distilled`, `DISTILLED=1`, `MODELS` / `RESULTS` for `bench.sh`).
- Poster: their own figure (`pixel_distilled` in `src/figures/poster.ipynb`): telescope mAP against Pixel latency, with the teacher and the pruned + quantized frontier for reference.

### Input shape

- 16:9, from the DWARF 3 wide-angle camera (1080p, proposal §3).
- Padded as MegaDetector's default mode does: resize so the long side is the model size, then pad each dimension to ⌈dim / stride + 0.5⌉ × stride, using the model's max stride (as the pruning pipeline does).

  | Model | Stride | W×H |
  |---|---|---|
  | redwood 1280 / 960 / 640 | 64 | 1344×768, 1024×576, 704×448 |
  | sorrel 960 | 32 | 992×576 |
  | spruce, cedar, larch 640 | 32 | 672×384 |

- MACs are re-measured at these shapes.
- Test images of other aspect ratios are resized to fit inside the frame's resized area (e.g. 1280×720), then padded to the same shape.

### On-device measurement

- **Harness:** LiteRT's prebuilt Android `benchmark_model`, driven over adb from the user's laptop, with its default warm-up and run counts.
  It times model inference only; preprocessing, box decoding, and NMS aren't timed on the phone.
- **Decode + NMS:** estimated on the host CPU at export, through MegaDetector's own post-processing (`generate_detections_one_batch` on one image's raw outputs: `quantize.decode`, NMS, box rescaling), detection threshold 0.3, median of 20 runs; stored as `postprocess_ms_host`.
  End-to-end FPS for the finalists comes from the teammates' app.
- **Runtime:** the host runs LiteRT 2.3.0 (`ai-edge-litert`, pinned by `litert-torch` 0.10 and `ai-edge-quantizer` 0.10.1).
  The phone runs the prebuilt classic TFLite `benchmark_model` for Android arm64, nightly build of 7 Feb 2025 (`https://storage.googleapis.com/tensorflow-nightly-public/prod/tensorflow/release/lite/tools/nightly/latest/android_aarch64_benchmark_model`); decided 2026-11-30.
  No prebuilt 2.3.0 build of the classic tool exists, and LiteRT's current CompiledModel `benchmark_model` has no NNAPI or CPU-FP16 flags.
  Every exported `.tflite` needs TFLite ≥ 2.9 (`min_runtime_version`), so all load; phone kernel speeds may differ slightly from a 2.3.0 build.
  Building the classic tool from the LiteRT v2.3.0 source (Bazel + Android NDK) would match versions exactly, at the cost of setup.
  LiteRT's newer Google Tensor NPU path supports only Tensor G3–G6, so NNAPI is the Pixel 6's only TPU route.
- **Run matrix (5 runs × 19 architectures = 95):**

  | Path | Precisions |
  |---|---|
  | CPU (XNNPACK, 4 threads) | FP32, FP16, INT8 |
  | GPU (Mali-G78 delegate) | FP16 |
  | Tensor TPU (NNAPI, `google-edgetpu`) | INT8 |

- **FP16:** no separate file; the FP32 `.tflite` runs in FP16 at runtime (XNNPACK force-FP16 on CPU, the GPU delegate's default precision).
  Plots show FP16 points with the FP32 file's host mAP (E4a: FP16 matched FP32).
- **Sustained runs:** after the default sweep, the user picks a short list of (model, path, precision) settings.
  Short list (decided 2026-12-01, `short_list.txt`): the 7 fastest points of the mAP–latency frontier (mean of both test sets), all INT8 on the Tensor TPU: spruce 640, redwood 640 p60, cedar 640, redwood 960 p40, redwood 960 p20, redwood 1280 p40, and redwood 1280 p20 (5.5–117 ms).
  Each runs for 5 minutes as ten back-to-back 30 s calls; each call reloads the model, leaving a gap of up to a few seconds.
  Recorded per 30 s window: mean latency, plus the Android thermal status, skin, battery, and TPU temperatures, the TPU cooling level, and CPU/GPU frequencies at the window's start and end.
  Temperatures come from the live "Current temperatures from HAL" section of `dumpsys thermalservice`; the first sustained runs (2026-12-01) read its earlier "Cached temperatures" section, which only updates when the thermal status changes, so their skin and battery columns are stale (battery 32.3 °C in all 70 windows).
  **TPU speed states (found 2026-12-01):** TPU latency switches between two levels about 19% apart, set by the TPU clock cap (`tpu_cooling` 2 = capped, 0 = uncapped).
  In the second sustained runs the cap came on when the skin reached about 39 °C (thermal status 1, during redwood 960 p20's 9th window: 54.3 → 64.7 ms) and stayed on for about 21 minutes, long after the thermal status was back at 0, so redwood 1280 p40 (98 ms; 82.5 ms uncapped in the sweep) and 1280 p20 (138 ms, 117 ms once released in its last window) ran capped throughout.
  The default sweep's TPU runs mix both states: cedar, redwood 1280 p20, and the rerun 1280 p40 ran uncapped; spruce, redwood 640 p60, and 960 p40/p20 ran capped.
  5 minutes is not a steady state: skin temperature was still rising at the end of every run.
  **Reported TPU latency (decided 2026-12-01):** no reruns; the mAP–latency plots and frontier use the default sweep's latency only, since the difference from the sustained runs is small.
  Steady-state FPS is taken from the last 2 minutes.
  5-minute cooldown between runs.
- **Phone setup:** plugged in over USB (and charging) for all runs, default sweep and sustained.

### Correctness

- **Phone graph (decided 2026-12-01, after op profiling on the phone):** NHWC input and 4-D NHWC head outputs (YOLOv5's head reshape done on the host by `restore`); int8 → int8 QUANTIZE ops rewritten as 1×1 depthwise convs of weight 1 (NNAPI has no int8 requantize, so each split the Edge TPU graph; redwood 640 spent ~33 of 82 ms on the CPU for these and the input/head transposes); grouped convs made dense (cedar's head made every CONV_2D version 6, which the NNAPI delegate rejects, so all its convs ran on the CPU).
  With these changes larch and sorrel compile and run on the Edge TPU (the old graphs crashed its driver).
- **Split TPU graph (decided 2026-12-01):** INT8 redwood 1280 and 1280 p40 miss the Edge TPU driver's 60 s compile deadline as one partition (logcat: `DEADLINE_EXCEEDED: Compilation timed out`), even on a cool phone with the screen on, so `split_for_tpu` inserts identity int8 → int8 QUANTIZE ops at given fractions of the conv MACs (`TPU_SPLIT`); NNAPI can't run them, so the TPU graph becomes partitions compiled separately.
  Outputs are bit-identical; each frame pays one CPU copy of each cut feature map, so their TPU latency is marked `tpu_split` in the `.json`.
  Redwood 1280 is cut at half its conv MACs: 2 partitions, 153 ms per frame.
  Redwood 1280 p40 is cut at 0.07, 0.15, 1/3, and 2/3: 5 partitions, 82.5 ms per frame, all compiled in 13 s.
  Its compile time grows much faster than partition size: its stem and 192×336 stage together miss the deadline (a 4-way split at 0.15, 1/3, 2/3 failed), but compile in about 2 s each once cut at 0.07.
  6- and 9-way splits also compiled but ran slower (86.5 and 88–95 ms), so the 5-way split, the fewest tested that compile, is used.
  Redwood 1280 p20 still compiles unsplit, but in 47 s; if it misses the deadline, it gets the same early cuts.
- **Split tensor shapes (fixed 2026-12-01):** `split_for_tpu` first stored each cut tensor's shape as int64, which the flatbuffer reads as int32 pairs (`[1, 0, 24, 0]` for `[1, 24, 42, 384]`).
  The host interpreter recomputes shapes, so outputs stayed bit-identical and every check passed, but the NNAPI delegate gives the stored shapes to the Edge TPU compiler.
  Fixed with explicit dtypes, and a deploy check now compares stored shapes with LiteRT's; redwood 1280's latency was unchanged by the fix (153 ms).
- **Compile cache (decided 2026-12-01):** `bench.sh` passes NNAPI / GPU delegate serialization flags for GPU and TPU runs, keyed by the model file's checksum, so the sustained runs' ten 30 s calls compile once instead of between every window (compiling took 10–35 s per call on the CPU, a gap with the TPU idle).
  Inference timings are unaffected.
- **Deploy checks** at export, with the host build of the phone's runtime: builtin ops only, CONV_2D below version 6, static batch-1 shapes, stored tensor shapes that match LiteRT's (NNAPI compiles the stored ones), no 64-bit tensors, GPU-delegate compatible (LiteRT's analyzer), under the 2 GB flatbuffer limit, the output shapes box decoding expects; for INT8, an int8 graph end to end with no saturated int32 bias, equal concat scales, and each conv's bias scale = input scale × weight scale.
  YOLO11's attention (BATCH_MATMUL, SOFTMAX in larch and sorrel) stays float, as in E6, and is reported by the int8-graph check; accepted (2026-11-30), so larch and sorrel INT8 are mixed precision, and their TPU runs show any CPU fallback as delegated < total nodes.
- **Numeric check** at export, on 2 calibration images: FP32 within 1e-3 of PyTorch (relative); INT8 within 4 output quantization steps of the fake-quant graph on average.
  Single INT8 values can differ by tens of steps: TFLite's fixed-point requantization rounds a step differently, and coarse scales before sigmoid amplify it layer by layer (spruce: 1.8 steps on average, with mAP within 0.002 of fake-quant).
- **Host mAP** of every `.tflite` (FP32 and INT8) with the LiteRT interpreter on `test_serengeti` and `test_gzcd`.
- Reference: the same PyTorch model (FP32 `.pt`, or the INT8 `.pt2`) letterboxed to the same fixed 16:9 shape.
- Reported as ΔmAP with bootstrap CIs (`evaluate.score`); no pass/fail threshold.
- **Results (2026-11-30):** FP32 |ΔmAP| ≤ 0.0003 for all 19; INT8 |ΔmAP| ≤ 0.003 for the 16 YOLOv5 architectures, cedar, and larch.
  Sorrel INT8 loses 0.032 / 0.033 (test_serengeti / test_gzcd) to rounding differences that build up layer by layer (no structural mismatch left after the split fix); accepted, and the phone plots use each `.tflite`'s own mAP, so this shows in sorrel's INT8 point.
  Cedar INT8 averages 4.09 output steps from fake-quant (over the 4-step tripwire) but its mAP matches (+0.0012 / −0.0014), so the flag is rounding noise.

### Code location and jobs

- New folder `src/device_benchmark/`; its `.gitignore` mirrors `pruning_quantization` (tests and PLAN.md local-only).
- `.tflite` files in its gitignored `models/` (about 5 GB on the quota-limited `/work`).
- The official files come from `jobs/export.sh` on the cluster (CPU only: 8 CPUs, 64 GB, 1 day, no GPU).
- `jobs/eval_tflite.sh`: 1 A100 (for the PyTorch references), 8 CPUs, 64 GB, 1 day.
- The root `pyproject.toml` adds `src/device_benchmark` to pytest's pythonpath and testpaths.

## Code (`src/device_benchmark/`)

Thin wrappers around `src/pruning_quantization` modules, which stay unchanged.

```
src/device_benchmark/
  export.py  eval_tflite.py  bench.sh  parse_bench.py  plots.ipynb  README.md
  jobs/export.sh  jobs/eval_tflite.sh  jobs/logs/
  tests/conftest.py  tests/test_benchmark.py
  models/    # gitignored: <name>.tflite, <name>.json, PTQ <name>_int8.pt2
  results/   # tflite_eval.csv, pixel_latency.csv, pixel_sustained.csv, raw/, figures/
```

- **`export.py`:** source model → `models/<name>.tflite` + `models/<name>.json` (input and output shapes and layouts, stride, decoding constants, MACs, deploy-check results); exits with 1 if a check fails; `--check <file>` checks an existing file.
  `deploy_module` makes the phone graph's layout, `requantize_to_depthwise` rewrites the requantizations after conversion, and `ungroup_convs` makes grouped convs dense.
  - FP32: `litert_torch.convert(quantize.RawModel(model), (example,))`, with `example` at the fixed shape.
  - INT8 from QAT: `load_qat` (`checkpoints.load_exported`, plus loading GPU-saved `.pt2` files on a CPU-only machine) → `quantize.to_tflite`.
  - INT8 PTQ (cedar, larch, sorrel): `quantize.ptq` on the 128 calibration images → `quantize.to_tflite`; the converted graph is saved as `models/<name>_int8.pt2` as the mAP reference.
  - `preprocess_fixed`: MegaDetector's resize, then MegaDetector's (YOLOv5's) `letterbox(..., auto=False, scaleup=False)` to the fixed shape, in MegaDetector's preprocessing dict.
- **`eval_tflite.py`:** host mAP → `results/tflite_eval.csv`; `--limit N` for a quick printed check.
  - `TFLiteModel` (`nn.Module`): the LiteRT interpreter one image at a time, then `quantize.decode`; it replaces the model in a copy of MegaDetector's detector, so YOLOv9 / YOLO11 heads keep MegaDetector's handling.
  - Scored with `evaluate.evaluate` against the same-shape PyTorch reference; one row per (file, eval set) with `ref_*` metrics and `delta_mAP`.
- **`bench.sh`** (laptop, bash 3.2 + adb): the default sweep (rerunning skips completed runs and repeats failed ones; NNAPI `*_TRANSIENT` errors are retried up to twice) and `bench.sh sustained <list>`.
  Flags to confirm with `--help` in step 0: `--num_threads=4`, `--use_xnnpack=true`, `--xnnpack_force_fp16=true`, `--use_gpu=true`, `--use_nnapi=true --nnapi_accelerator_name=google-edgetpu`, `--min_secs=30 --max_secs=30`.
- **`parse_bench.py`:** logs → `results/pixel_latency.csv` (mean/median/std/min/max ms, FPS, memory MB as `benchmark_model`'s overall memory footprint growth, since its monitored peak needs a polling thread that can affect timings, delegated vs total nodes, error, and from each `.json` MACs and `postprocess_ms_host`) and `results/pixel_sustained.csv` (per window: latency, thermal status, temperatures, frequencies).
  The log line formats are to be confirmed on the phone in step 0.
- **`plots.ipynb`:** `.tflite` mAP (16:9) against Pixel latency, one panel per path, with 95% CI error bars, the 100 ms line, and the frontier; Pixel latency against GMACs (16:9 input) per path; latency over time and steady-state FPS for the sustained runs.

## Steps

0. **Checks:**
   - Done in the container (2026-11-30): unit tests pass (16); real exports pass every deploy check (spruce, redwood 1280, redwood 1280 p20, and the rest in progress); quick host mAP on 100 images per set for spruce: FP32 Δ 0.000, INT8 Δ −0.002 / −0.000.
   - Laptop: adb and the prebuilt Android arm64 `benchmark_model` (see Runtime).
   - Phone: export spruce, run its 5 settings, confirm the flags and log formats, and check that NNAPI lists `google-edgetpu`.
1. **Export** all 38 files: `jobs/export.sh` on the cluster.
2. **Host mAP:** `jobs/eval_tflite.sh`.
3. **Default sweep:** copy `models/` to the laptop, run `bench.sh`, copy `results/raw/` back.
4. **Short list:** `parse_bench.py`; the user picks the sustained-run settings from `pixel_latency.csv`.
5. **Sustained runs:** `bench.sh sustained <list>` on the laptop, copy the logs back, `parse_bench.py`, then `plots.ipynb`.

## Verification

- `tests/test_benchmark.py` (reuses `pruning_quantization/tests`' tiny redwood-architecture model and synthetic data):
  - The 16:9 shapes; the 19 architectures and their sources.
  - Fixed-shape preprocessing: a box on a 16:9, a 4:3, and a portrait image lands where MegaDetector's rescaling expects it and maps back; a DWARF 3 frame matches MegaDetector's own letterbox exactly.
  - Export of a QAT `.pt2` and a PTQ rebuild: every deploy check passes; FP32 within 1e-4; INT8 within two output steps (the E0 tolerance, which holds for the tiny model); the checks report wrong output shapes and wrong outputs.
  - `TFLiteModel` matches the PyTorch model's decoding; `eval_tflite.py` writes and skips rows.
  - `bench.sh` with a fake adb: the run matrix and flags, resuming, and sustained windows; `parse_bench.py` on its logs.
- ruff format + check on new files.
