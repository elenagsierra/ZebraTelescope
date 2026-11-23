## finetuning/
Sets up data and scripts for Grévy's Zebra Census Dataset (GZCD) [GZCD, 2026] and Labeled Information Library of Alexandria: Biology and Conservation (LILA) camera trap images for training and finetuning of models.
Also contains thresholding/calibration scripts.

## distillation/
### Distilling MegaDetector into smaller YOLO
We will use knowledge distillation to train a smaller student model from the teacher MDv1000-redwood model. Depending on our baseline results, we will either use the small architectures (YOLOv11s [Jocher et al., 2024] and YOLOv5s [Jocher et al., 2020]) used in MDv1000-sorrel and MDv1000-spruce, or even smaller and more recent YOLO architectures such as YOLOv26s or YOLOv26n [Sapkota et al., 2026]. We will select candidate student models based on compatibility and performance on the Pixel 6.

We will train the student models using a combination of the following knowledge distillation techniques:
- Supervised learning, using bounding boxes annotated by the teacher model
- Feature imitation [Chen et al., 2017]
- Localization distillation [Zheng et al., 2022]
We will conduct ablation studies to measure the performance of each technique and identify which combination best distills MegaDetector.

Our training set will be composed of Grévy's Zebra Census Dataset (GZCD) [GZCD, 2026] and Labeled Information Library of Alexandria: Biology and Conservation (LILA) camera trap images [MegaDetector Results], which is a subset of the original training data used to train MDv1000.

## pruning_quantization/
###  Quantization and Pruning of MegaDetector
Our second approach will be to quantize and prune the MDv1000-redwood model, with the goal of compressing MegaDetector to enable real-time inference with acceptable battery usage on the Pixel 6, while still maintaining high accuracy.

For pruning, we will test an array of different pruning granularities and criteria, and using per-layer pruning ratios.
We will perform ablation studies to determine which configurations provide the best actual latency and throughput on the Pixel 6, taking into account the kernels and hardware optimizations available on the device.

For quantization, we will identify which quantization formats are supported by the Pixel's kernels, and select a target weight format based on our findings.
We plan to use linear quantization as our technique, as it targets speeding up computation and not just model size.

After pruning and quantization, we will fine-tune the compressed model on the same GZCD and LILA camera trap images used for distillation.
For quantized models, this fine-tuning will use quantization-aware training.

## device_benchmark/
Code to export pruned and quantized models as .tflite files, and testing script to benchmark latency on Pixel 6 using Android SDK

## pixel_models/
The six compressed MegaDetector models picked for the Pixel 6's Tensor TPU (INT8 `.tflite`, with each one's `.json` for input and decoding, and the `.pt2` PyTorch graph it was converted from), and their latency and accuracy.

## device_deployment/
Pixel 6 apps and telescope control logic to put the final models on

## evaluation/
Telescope zebra data, labels, and eval pipeline of detection performance