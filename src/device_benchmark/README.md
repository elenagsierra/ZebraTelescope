# Pixel 6 latency of the compressed MegaDetector models

Export the final models from `src/pruning_quantization` to `.tflite`, check they will run on a Pixel 6, measure their latency on the phone's CPU, GPU, and Tensor TPU, and check that their accuracy survives conversion.
The target is ≥ 10 FPS (≤ 100 ms per frame).

## Setup

```bash
uv sync --extra cuda --group baselines    # for GPUs; --extra cpu without one
source .venv/bin/activate
cd src/device_benchmark
```

The scripts import `src/pruning_quantization`'s modules and read its `models/` and `data/` (`--pq <folder>` points elsewhere).
On the laptop, `bench.sh` needs only bash, adb (Android platform-tools), USB debugging on the phone, and the prebuilt Android arm64 `benchmark_model` (the classic TFLite / Interpreter API tool, nightly build of 7 Feb 2025):

```bash
curl -L -o benchmark_model https://storage.googleapis.com/tensorflow-nightly-public/prod/tensorflow/release/lite/tools/nightly/latest/android_aarch64_benchmark_model
```

It is the only prebuilt tool with the flags the run matrix needs (`--use_nnapi`, `--nnapi_accelerator_name`, `--xnnpack_force_fp16`); LiteRT's newer CompiledModel `benchmark_model` has neither NNAPI nor CPU FP16.
Its runtime is older than the host's `ai-edge-litert` 2.3.0, which runs the accuracy checks.
That doesn't affect which models load (every `.tflite` needs TFLite ≥ 2.9), but kernel speeds may differ slightly from a 2.3.0 build.

## Models

19 architectures, each the final model after post-pruning fine-tuning and QAT, exported as FP32 and INT8 (38 files):

| Architecture | FP32 | INT8 |
|---|---|---|
| redwood 1280 / 960 / 640, unpruned | released weights | `e4c_qat_<img>.pt2` (3-epoch QAT) |
| redwood, 20–80% of channels pruned (12) | `e3e_<img>_p<pct>.pt` (15-epoch fine-tune) | `e5_qat_<img>_p<pct>.pt2` (15-epoch QAT) |
| spruce 640 | released weights | `e6_qat_spruce.pt2` (15-epoch QAT) |
| cedar 640, larch 640, sorrel 960 | released weights | PTQ: per-channel, p99.99, 128 calibration images |

Inputs are 16:9, for the DWARF 3 wide-angle camera's 1080p frames, padded as MegaDetector's default mode does: redwood 1344×768, 1024×576, 704×448; sorrel 992×576; spruce, cedar, and larch 672×384.
Box decoding and NMS stay outside the `.tflite`, as in `src/pruning_quantization`.
The graph is shaped for the Edge TPU and GPU, with the same outputs:
- **NHWC input** and **4-D NHWC head outputs**: YOLOv5's reshape to (anchors, ny, nx, 5 + classes) moves to the host (`export.restore`, before decoding), so no TRANSPOSE / RESHAPE ops are left at the input or head.
- **Requantizations** (int8 → int8 QUANTIZE ops the converter adds so concat inputs share a scale) become 1×1 depthwise convs of weight 1, which do the same requantization but run on the Edge TPU instead of splitting its graph.
- **Grouped convs** (YOLOv9's detection head in cedar) become dense convs with block-diagonal weights, since one grouped conv makes every CONV_2D a version the phone's NNAPI delegate rejects.
- **Split TPU graph** (INT8 redwood 1280 and 1280 p40 only, `TPU_SPLIT`): as one partition they miss the Edge TPU driver's 60 s compile deadline, so identity int8 → int8 QUANTIZE ops split them into TPU partitions compiled separately.
  Redwood 1280 has two (cut at half its conv MACs).
  Redwood 1280 p40 has five (cut at 0.07, 0.15, 1/3, and 2/3), the fewest of the splits tested on the phone that compile: its compile time grows much faster than partition size, so its stem and 192×336 stage together miss the deadline, but compile in about 2 s each once cut apart.
  Outputs are bit-identical; each frame pays one CPU copy per split.
  The `.json` records the cut tensors as `tpu_split`.

Each `.json` records the input layout and each output's layout, which `run_tflite` uses to feed the input and restore the outputs.

### Distilled students

The teammate's 16 distilled students (`emd_distillation/distilled_model_weights/<student>__<technique>/weights/best.pt`: YOLO11s, YOLOv5su, YOLO26s, YOLO26n × teacher boxes, + feature imitation, + localization distillation, + both) go through the same export, host evaluation, and phone runs, with their own folders, so their results never mix with the files above:

| | Compressed MDv1000 | Distilled students |
|---|---|---|
| `.tflite`, `.json`, PTQ `.pt2` | `models/` | `models_distilled/` |
| Host accuracy | `results/tflite_eval.csv` | `results/distilled/tflite_eval.csv` |
| Saved shards | `results/shards/` | `results/distilled/shards/` |
| Phone logs and latency | `results/raw/`, `results/pixel_latency.csv` | `results/distilled/raw/`, `results/distilled/pixel_latency.csv` |

- `python import_distilled.py` first copies each `best.pt` to `pruning_quantization/models/distilled/<run>.pt` with MegaDetector metadata (`model_type` 'ultralytics', 640 px), so MegaDetector loads them as it loads larch and sorrel.
- They are exported at 672×384 (stride 32), FP32 and INT8 PTQ with the same settings as cedar, larch, and sorrel (`export.py --distilled`).
- YOLO26 runs its one-to-many head with NMS, like every other model (`end2end` off; MegaDetector's `fuse()` then drops the one-to-one head).
  Its head has no DFL (`reg_max` 1), so `quantize.decode` reads its box outputs as the distances directly.
- Like larch and sorrel, their INT8 files keep the C2PSA attention block in float, which the deploy checks report.
- Every script takes `--distilled` (job scripts: `DISTILLED=1`); `bench.sh` takes `MODELS=models_distilled RESULTS=results/distilled`.

From src/device_benchmark, on the cluster:

```bash
python import_distilled.py
sbatch --array=0-15 --export=ALL,DISTILLED=1,TASKS=16 jobs/export.sh
sbatch --array=0-15 --export=ALL,DISTILLED=1,TASKS=16,EVAL_SETS=test_telescope jobs/eval_reference.sh   # FP32
jid=$(sbatch --parsable --export=ALL,DISTILLED=1,EVAL_SETS=test_telescope jobs/eval_tflite_shards.sh)    # INT8 PTQ
sbatch --dependency=afterok:$jid --export=ALL,DISTILLED=1,EVAL_SETS=test_telescope jobs/eval_tflite_merge.sh
```

On the laptop, with `models_distilled/` copied over: `MODELS=models_distilled RESULTS=results/distilled BENCH=<benchmark_model> ./bench.sh`, then, with `results/distilled/raw/` copied back, `python parse_bench.py --models models_distilled --raw results/distilled/raw --out results/distilled`.
`src/figures/poster.ipynb` draws them in their own figure (`pixel_distilled`).

## Steps

| Step | Where | Command | Output |
|---|---|---|---|
| Export | cluster or container (CPU) | `python export.py` or `sbatch jobs/export.sh` | `models/<arch>_{fp32,int8}.tflite` + `.json` |
| Host mAP | cluster (GPU) | `sbatch jobs/eval_tflite.sh` | `results/tflite_eval.csv` |
| Default sweep | laptop + phone | `BENCH=<benchmark_model> ./bench.sh` | `results/raw/*.txt` |
| Short list | anywhere | `python parse_bench.py`, then pick settings | `results/pixel_latency.csv` |
| Sustained runs | laptop + phone | `BENCH=<benchmark_model> ./bench.sh sustained short_list.txt` | `results/raw/sustained/*.txt` |
| Analysis | anywhere | `python parse_bench.py`, then `plots.ipynb` | `results/pixel_sustained.csv`, `results/figures/` |

- **Deploy checks** (`export.py`, also `python export.py --check <file>`): builtin ops only, CONV_2D below version 6, static batch-1 shapes, stored tensor shapes that match LiteRT's (NNAPI compiles the stored ones), no 64-bit tensors, GPU-delegate compatible (LiteRT's analyzer), under 2 GB, the output shapes box decoding expects, an int8 graph end to end with no saturated int32 bias, equal concat scales, and conv bias scales that match their inputs (INT8), and outputs that match the PyTorch model on two calibration images.
  Results go in each `.json`; the script exits with 1 if any file fails.
- **Default sweep:** each FP32 file on CPU FP32, CPU FP16 (XNNPACK force-FP16), and GPU FP16; each INT8 file on CPU INT8 and the Tensor TPU (NNAPI, `google-edgetpu`).
  Phone latency is model inference only.
  Decode + NMS is estimated on the host CPU at export (MegaDetector's post-processing on one image's outputs, detection threshold 0.3, median of 20 runs) as `postprocess_ms_host`; preprocessing isn't timed.
  CPU runs use 4 threads; warm-up and run counts are `benchmark_model`'s defaults.
  The phone stays plugged in over USB.
  GPU and TPU runs cache the compiled model on the phone (NNAPI / GPU delegate serialization, keyed by the file's checksum), so only a file's first run compiles; this matters for the sustained runs, whose 30 s calls would otherwise recompile between windows.
  Rerunning `bench.sh` skips completed runs and repeats failed or unfinished ones, and a run that hits an NNAPI `*_TRANSIENT` error (e.g. a missed Edge TPU compile deadline on the large redwoods) is retried up to twice.
- **Sustained runs:** each short-list setting (`<file stem> <cpu|gpu|tpu> <fp32|fp16|int8>` per line) runs for 5 minutes as ten 30 s calls, with the thermal status, skin, battery, and TPU temperatures, the TPU cooling level, and CPU/GPU frequencies read between calls (from the live readings in `dumpsys thermalservice`, not its cached ones), then a 5-minute cooldown.
  Steady-state FPS is from the last 2 minutes.
- **Host mAP:** each `.tflite` runs in the LiteRT interpreter on `test_serengeti` and `test_gzcd`, through MegaDetector's pipeline, against the same PyTorch model (FP32, or the INT8 fake-quant graph) at the same input; rows report both and `delta_mAP`, with 95% bootstrap intervals.
  Other eval sets run with `--eval-sets`; sets already in the CSV are skipped per file.
  `test_telescope` (20k frames) scores each file once, with the same metrics, by the faster runtime that still matches the phone (`runtime` column).
  FP32 and QAT INT8 files are scored by the PyTorch model they were converted from, on the GPU (`jobs/eval_reference.sh`, runtime `pytorch`), which was within 0.003 mAP of the `.tflite` on the other sets.
  The PTQ INT8 files (cedar, larch, sorrel), whose PyTorch graphs don't match (sorrel's `.tflite` scored 0.03 mAP lower), run as `.tflite` on CPUs in shards (`jobs/eval_tflite_shards.sh`) that `jobs/eval_tflite_merge.sh` scores together (runtime `litert`).
  These rows have no `ref_*` or `delta_mAP`.

## Results

- `results/tflite_eval.csv`: one row per (file, eval set) with the `.tflite`'s accuracy columns, the reference's as `ref_*`, and `delta_mAP`.
- `results/pixel_latency.csv`: one row per (file, path, precision) with `mean_ms`, `median_ms`, `std_ms`, `min_ms`, `max_ms`, `fps`, `memory_mb` (`benchmark_model`'s memory footprint growth over the run; its monitored peak is left off because the polling thread can affect timings), `delegated_nodes` / `total_nodes` (the GPU and TPU can take part of the graph), `error` if the run failed, and from the model's `.json`: `macs` (16:9 input) and `postprocess_ms_host`.
- `results/pixel_sustained.csv`: one row per 30 s window with its latency, and the thermal status, skin, battery, and TPU temperatures (°C), the TPU cooling level (`tpu_cooling`, 0 = uncapped), and CPU/GPU frequencies at its start and end.
- `plots.ipynb`: mAP against Pixel latency per path, with the 10 FPS line and the frontier; Pixel latency against GMACs per path; and latency over time for the sustained runs.
## Tests

`pytest src/device_benchmark/tests` from the repository root (local only, like `src/pruning_quantization/tests`, whose tiny model and synthetic data they reuse): input shapes and preprocessing, export and deploy checks of a tiny redwood-architecture model (QAT and PTQ), host evaluation, and `bench.sh` with a fake adb.
