# Pixel 6 models

The compressed MegaDetector models picked for the Pixel 6's Tensor TPU: INT8 `.tflite` files exported by `src/device_benchmark` from the final models of `src/pruning_quantization`.
They are the six fastest points of the mAP–latency frontier, all under 100 ms per frame in the default sweep.
Each `.json` holds what an app needs to feed the model and decode its outputs.

| File | Model | Input (W×H) | GMACs | TPU latency (ms) | Slowest sustained 30 s (ms) | Host decode + NMS (ms) | mAP GZCD | mAP Serengeti |
|---|---|---|---|---|---|---|---|---|
| `spruce_640_int8` | MDv1000-spruce, QAT | 672×384 | 5.0 | 5.5 | 4.7 | 3.8 | 0.539 | 0.425 |
| `redwood_640_p60_int8` | MDv1000-redwood 640, 60% of channels pruned, QAT | 704×448 | 14.0 | 13.9 | 11.6 | 3.2 | 0.557 | 0.426 |
| `cedar_640_int8` | MDv1000-cedar, PTQ | 672×384 | 32.5 | 20.1 | 20.1 | 2.8 | 0.593 | 0.504 |
| `redwood_960_p40_int8` | MDv1000-redwood 960, 40% pruned, QAT | 1024×576 | 55.9 | 40.2 | 33.3 | 6.3 | 0.638 | 0.509 |
| `redwood_960_p20_int8` | MDv1000-redwood 960, 20% pruned, QAT | 1024×576 | 97.1 | 64.9 | 64.7 | 4.0 | 0.651 | 0.515 |
| `redwood_1280_p40_int8` | MDv1000-redwood 1280, 40% pruned, QAT | 1344×768 | 97.7 | 82.5 | 98.1 | 7.8 | 0.657 | 0.526 |

- **TPU latency:** mean model inference per frame on the Pixel 6 (NNAPI, `google-edgetpu`), from `benchmark_model`'s default run; preprocessing, decoding, and NMS aren't included.
- **Slowest sustained 30 s:** the slowest 30 s window of a 5-minute run.
  The TPU runs about 19% slower once its clock is capped (when the phone's skin reaches about 39 °C, for about 20 minutes), so a model can land on either side of its default-sweep latency.
- **Host decode + NMS:** MegaDetector's post-processing on one image's outputs, timed on the host CPU (not the phone).
- **mAP:** mAP@[.5:.95] of the `.tflite` itself (host LiteRT) on `test_gzcd` and `test_serengeti`.

Details, the other 32 files, and CPU and GPU results are in `src/device_benchmark` (README, `results/`).

## Running a model

- **Input:** one RGB frame, resized so its long side is the model size and padded to the input size as MegaDetector does (`src/device_benchmark/README.md`), scaled to [0, 1], then quantized to int8 with the `.json`'s `checks.input_quantization` (scale, zero point), as NHWC (1, H, W, 3).
- **Delegate:** NNAPI with accelerator `google-edgetpu`; every op runs on the TPU.
  `redwood_1280_p40_int8` is split into five TPU partitions (four int8 → int8 QUANTIZE ops between them run on the CPU), since as one partition it misses the Edge TPU driver's 60 s compile deadline; its first compile takes about 13 s, so cache the compiled model (NNAPI compilation caching).
- **Outputs:** one int8 tensor per detection scale, NHWC (1, ny, nx, channels); dequantize each with its own quantization parameters, and match them to the `.json`'s `output_shapes` by shape, since the `.tflite` output order can differ.
- **Decoding** (`decode` in the `.json`; `export.restore` and `pruning_quantization/quantize.py`'s `decode` do this on the host):
  - Redwood and spruce (YOLOv5): split the channels into 3 anchors × (x, y, w, h, objectness, 3 classes); after a sigmoid, xy = (2σ + cell − 0.5) · stride and wh = (2σ)² · anchor (`anchors_px`, `stride`).
  - Cedar (YOLOv9): the channels are 4 × 16 box bins (`reg_max`) then 3 classes; each box side is the softmax-weighted mean bin (a distance from the cell center) times the stride, and the classes take a sigmoid.
  - Then MegaDetector's confidence threshold, NMS, and box rescaling to the original frame; classes are animal, person, vehicle.

## Files

- `<name>.tflite`: the model.
- `<name>.json`: `input_shape` (written NCHW; the `.tflite` takes NHWC), `output_shapes` and `layout`, `decode`, `stride`, `macs`, `postprocess_ms_host`, `source` (the `.pt2` it was converted from), `tpu_split`, and `checks` (the deploy checks: ops, input quantization, problems found).
- `<name>.pt2`: the PyTorch INT8 graph the `.tflite` was converted from (`torch.export` with fake quantization, float weights), and its host mAP reference; `pruning_quantization/checkpoints.py`'s `load_exported` returns the graph and its metadata, and `quantize.QuantDetector` runs it through MegaDetector's pipeline.
  Redwood and spruce are the QAT checkpoints from `src/pruning_quantization/models` (`e5_qat_<img>_p<pct>.pt2`, `e6_qat_spruce.pt2`); cedar's is its PTQ graph from `src/device_benchmark/models`.

The `.tflite` and `.json` files are copies of `src/device_benchmark/models/` (regenerated with `python export.py` there).
The `.pt2` files over GitHub's 100 MB file limit (all but spruce's) are stored with Git LFS.
