# Pruning and Quantization MegaDetector v1000 for the Pixel 6

This is a plan sketch for the code and experiment to run the pruning and quantization section of this project. Small code implementation details can be decided by agents without checking, larger code structure decisions should be asked and checked. All experimental decisions must be asked as questions, if they are not already in the plan. References for quantization and pruning are in the references/ folder, and use the project proposal as a guide.

## Overview

I am conducting a set of experiments that is part of a small research project with the goal of a pruned and quantized MegaDetector v1000 model that can run in real time with high accuracy on a Pixel 6 phone. The target model is v1000 redwood, but if it is not possible to run in real time, I will perform pruning and quantization on the smaller v1000 models. The experiments are split into the following parts:
* Generating a baseline of accuracy and latency across all MegaDetector v1000 models on a test set
* Pruning MegaDetector using a variety of pruning strategies, with post-pruning finetuning
* Quantizing MegaDetector using quantizations that are suitable for the Pixel 6 hardware and kernels
* Combining pruning and quantization on the same model, and finding a Pareto frontier of accuracy and efficeincy

Currently I am only focusing on running experiments that I can run on a cluster with A100 GPUs. Deployment and testing on the pixel phone will come later.

## Datasets

Right now a teammate is developing a test set of our collected zebra images which will form our final evaluation metrics. For now, LILA camera trap images and GZCD images will be both the finetuning and test set. For those with no ground-truth bounding boxes, use Megadetector v1000 as ground truth/distillation

## Metrics

* mAP@0.5,0.95
* precision and recall at different zebra sizes
* #params
* MACs
* latency
* throughput (images/s)

## Pruning

* I want to look at fine-grained/vector/kernel/channel/depth pruning for pruning structure, but only if they can potentially lead to speedups on the pixel phone
* Pruning should be tested at different pruning ratios, per-layer and across whole model through sensititivity analysis
* For pruning metrics, weight based/L1, taylor series/optimal brain damage, activation-aware/wanda style, batch-normalization scale magnitude based off SlimYOLO
* Iterative pruning should be tested

## Quantization
* Target quantization should be those that work on pixel hardware/kernels
* Focus on linear quantization
* Test different quantization granularities, if they might lead to speedups
* Test quantization aware training

## Code setup

* Code should be easily readable, shareable, and not complex
* It should be easily extendable, such as using different training/test datasets, and models should be able to be easily deployed and tested on the Pixel phone for latency and correctness
* New experiment setups with different parameters should be able to be run easily
* Have separate pruning, quantization, and finetuning pipelines, that can be both applied to the same model
* Model weights should be saved post-pruning/quantization/finetuning
* Data and models should be processed in a reproducible and generaliziazble matter
* Have separate data, results, model folders
* Results should be saved in a processable format, so that they can be plotted on a pareto curve
* Tests should be made for the data formatting of COCO
* CPU-only experiments, data processing, and tests can be run in the sandbox, for experiments needing GPUs, I will queue them manually using slurm, write jobs scripts in this folder with a log subfolder in this folder