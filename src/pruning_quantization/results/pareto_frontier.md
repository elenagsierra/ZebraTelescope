# Pareto frontier models

Made by `plots.ipynb` from `results/results.csv`; rerun the notebook to update it.
A model is on a frontier when no model that costs the same or less (in GMACs or GBitOPs) has a higher test mAP@[.5:.95].
Brackets show 95% bootstrap confidence intervals.

## Methods

- **Pruning (E3e):** channel pruning of redwood, ranked by OBD, with the same share in every layer, in one step, then 15 epochs of fine-tuning.
  The Pruned column gives the share of channels removed.
  Channel counts stay multiples of 8, and the first conv and the detection head are not pruned.
- **INT8 PTQ:** 8-bit weights and activations in the TFLite int8 format, with one weight scale per channel.
  Activation ranges are clipped at the 99.99th percentile of 128 training images.
  All blocks are INT8.
  BN is folded into the convs, SiLU and residual adds are INT8 too, and box decoding stays in float.
- **INT8 QAT:** the same INT8 setup, trained with simulated quantization for 3 epochs on unpruned redwood (E4c) and 15 epochs on pruned redwood (E5).
  Pruned models start from their fine-tuned weights.
- **Other MDv1000 models** (spruce, sorrel, cedar, larch) are not pruned.

## Experiment results

Scores are val mAP@[.5:.95], averaged over val_serengeti and val_gzcd.
Pruning scores are averaged at 2×, 3× and 4× fewer MACs than unpruned redwood.

- **Criteria and ratios (E3b):** OBD with uniform ratios (0.598) scored best, ahead of Taylor with uniform ratios (0.595) and Wanda with uniform ratios (0.587).
  Uniform ratios beat sensitivity ratios for every criterion.
  The weakest was L1 norm with sensitivity ratios (0.252).
- **Granularity (E3c):** the best scores by type were channel 0.598 and channel+depth 0.582.
  Depth pruning alone removes at most 33% of MACs, short of 2×, so it can't compete.
  Fine-grained pruning doesn't lower MACs on dense hardware, so it isn't a candidate.
- **One-shot vs iterative (E3d):** one-shot scored 0.598 and 3 iterative steps 0.584, with the same 3 epochs of fine-tuning.
- **Input size (E3e):** the winning recipe at each size, fine-tuned for 15 epochs.
  At 1280 px, val mAP went from 0.645 at 270 GMACs (20% pruned) to 0.471 at 17 GMACs (80%), vs 0.630 unpruned.
  At 960 px, val mAP went from 0.635 at 152 GMACs (20% pruned) to 0.460 at 9 GMACs (80%), vs 0.619 unpruned.
  At 640 px, val mAP went from 0.597 at 67 GMACs (20% pruned) to 0.425 at 4 GMACs (80%), vs 0.561 unpruned.
- **PTQ setup (E4a):** FP16 matched FP32 (0.603 vs 0.604, averaged over input sizes).
  The best INT8 setup, one weight scale per channel with 99.99th-percentile clipping on 128 images, scored 0.571.
  Calibration mattered most: 99.99th-percentile clipping 0.571, min-max 0.554 and 99.9th-percentile clipping 0.544.
- **Mixed INT8/FP16 (E4b):** keeping the most sensitive blocks in FP16 changed the score by +0.0002 with 1 block and -0.0002 with 3 blocks.
  None gained the 0.005 needed, so every block stays INT8.
  Keeping 5 blocks in FP16 used over 10% more BitOPs, so it couldn't win.
- **QAT of unpruned redwood (E4c):** at 1280 / 960 / 640 px, QAT scored 0.625 / 0.614 / 0.565, PTQ 0.600 / 0.585 / 0.529 and FP32 0.630 / 0.619 / 0.561.
  QAT also trains on the fine-tuning data, which by itself raises GZCD scores (E2).
- **INT8 on pruned models (E5):** over the 12 pruned models, PTQ lost 0.021 val mAP on average (at most 0.028) and QAT lost 0.011 (at most 0.020).
- **Other MDv1000 models in INT8 (E6):** PTQ changed val mAP by cedar -0.026 and spruce -0.015.

## test_serengeti

| Model | Pruned | Precision | GMACs | GBitOPs | Size (MB) | mAP [95% CI] | Frontier |
|---|---|---|---:|---:|---:|---|---|
| redwood 640 px | 80% | INT8 QAT, 15 epochs | 4.2 | 269 | 5 | 0.366 [0.319, 0.417] | GMACs + GBitOPs |
| spruce 640 px | no | INT8 PTQ | 7.9 | 506 | 7 | 0.453 [0.390, 0.506] | GBitOPs |
| spruce 640 px | no | FP32 | 7.9 | 8,099 | 28 | 0.470 [0.404, 0.529] | GMACs |
| redwood 640 px | 60% | INT8 QAT, 15 epochs | 18.2 | 1,162 | 22 | 0.464 [0.404, 0.523] | GBitOPs |
| redwood 640 px | 60% | FP32 | 18.2 | 18,589 | 90 | 0.475 [0.412, 0.534] | GMACs |
| sorrel 960 px | no | FP32 | 24.3 | 24,858 | 38 | 0.554 [0.476, 0.620] | GMACs |
| redwood 640 px | 40% | INT8 QAT, 15 epochs | 38.8 | 2,482 | 51 | 0.494 [0.428, 0.554] | GBitOPs |
| redwood 960 px | 60% | INT8 QAT, 15 epochs | 40.8 | 2,614 | 22 | 0.502 [0.439, 0.560] | GBitOPs |
| cedar 640 px | no | INT8 PTQ | 51.3 | 3,280 | 25 | 0.533 [0.445, 0.609] | GBitOPs |
| cedar 640 px | no | FP32 | 51.3 | 52,487 | 102 | 0.571 [0.486, 0.643] | GMACs |
| redwood 960 px | 20% | INT8 QAT, 15 epochs | 151.7 | 9,709 | 90 | 0.542 [0.474, 0.601] | GBitOPs |
| redwood 1280 px | 40% | INT8 QAT, 15 epochs | 155.2 | 9,930 | 51 | 0.547 [0.478, 0.605] | GBitOPs |
| redwood 960 px | no | INT8 QAT, 3 epochs | 234.1 | 14,985 | 140 | 0.555 [0.483, 0.619] | GBitOPs |
| redwood 960 px | no | FP32 | 234.1 | 239,765 | 560 | 0.580 [0.500, 0.651] | GMACs |
| redwood 1280 px | 20% | INT8 QAT, 15 epochs | 269.7 | 17,261 | 90 | 0.559 [0.489, 0.616] | GBitOPs |
| redwood 1280 px | no | INT8 PTQ | 416.3 | 26,641 | 140 | 0.582 [0.510, 0.643] | GBitOPs |
| redwood 1280 px | no | FP32 | 416.3 | 426,250 | 560 | 0.618 [0.537, 0.684] | GMACs + GBitOPs |

## test_gzcd

| Model | Pruned | Precision | GMACs | GBitOPs | Size (MB) | mAP [95% CI] | Frontier |
|---|---|---|---:|---:|---:|---|---|
| redwood 640 px | 80% | INT8 QAT, 15 epochs | 4.2 | 269 | 5 | 0.481 [0.409, 0.632] | GBitOPs |
| redwood 640 px | 80% | FP32 | 4.2 | 4,303 | 19 | 0.484 [0.412, 0.634] | GMACs |
| spruce 640 px | no | INT8 PTQ | 7.9 | 506 | 7 | 0.507 [0.453, 0.619] | GBitOPs |
| spruce 640 px | no | FP32 | 7.9 | 8,099 | 28 | 0.521 [0.465, 0.639] | GMACs |
| redwood 960 px | 80% | INT8 QAT, 15 epochs | 9.5 | 605 | 5 | 0.522 [0.462, 0.648] | GMACs + GBitOPs |
| redwood 1280 px | 80% | INT8 QAT, 15 epochs | 16.8 | 1,076 | 5 | 0.536 [0.484, 0.646] | GMACs + GBitOPs |
| redwood 640 px | 60% | INT8 QAT, 15 epochs | 18.2 | 1,162 | 22 | 0.588 [0.518, 0.735] | GBitOPs |
| redwood 640 px | 60% | FP32 | 18.2 | 18,589 | 90 | 0.597 [0.524, 0.748] | GMACs |
| sorrel 960 px | no | FP32 | 24.3 | 24,858 | 38 | 0.601 [0.540, 0.725] | GMACs |
| redwood 640 px | 40% | INT8 QAT, 15 epochs | 38.8 | 2,482 | 51 | 0.619 [0.550, 0.760] | GBitOPs |
| redwood 640 px | 40% | FP32 | 38.8 | 39,719 | 202 | 0.636 [0.565, 0.783] | GMACs |
| redwood 960 px | 60% | INT8 QAT, 15 epochs | 40.8 | 2,614 | 22 | 0.628 [0.564, 0.761] | GBitOPs |
| redwood 960 px | 60% | FP32 | 40.8 | 41,826 | 90 | 0.640 [0.574, 0.772] | GMACs |
| redwood 640 px | 20% | INT8 QAT, 15 epochs | 67.4 | 4,315 | 90 | 0.634 [0.568, 0.768] | GBitOPs |
| redwood 640 px | 20% | FP32 | 67.4 | 69,043 | 359 | 0.652 [0.582, 0.792] | GMACs |
| redwood 1280 px | 60% | INT8 QAT, 15 epochs | 72.6 | 4,647 | 22 | 0.645 [0.586, 0.762] | GBitOPs |
| redwood 1280 px | 60% | FP32 | 72.6 | 74,357 | 90 | 0.654 [0.592, 0.778] | GMACs |
| redwood 960 px | 40% | INT8 QAT, 15 epochs | 87.3 | 5,585 | 51 | 0.656 [0.593, 0.786] | GBitOPs |
| redwood 960 px | 40% | FP32 | 87.3 | 89,367 | 202 | 0.674 [0.609, 0.806] | GMACs |
| redwood 960 px | 20% | INT8 QAT, 15 epochs | 151.7 | 9,709 | 90 | 0.667 [0.606, 0.790] | GBitOPs |
| redwood 960 px | 20% | FP32 | 151.7 | 155,347 | 359 | 0.685 [0.621, 0.814] | GMACs + GBitOPs |
| redwood 1280 px | 40% | INT8 QAT, 15 epochs | 155.2 | 9,930 | 51 | 0.668 [0.609, 0.788] | GBitOPs |
| redwood 1280 px | 20% | INT8 QAT, 15 epochs | 269.7 | 17,261 | 90 | 0.677 [0.617, 0.795] | GBitOPs |
| redwood 1280 px | 20% | FP32 | 269.7 | 276,173 | 359 | 0.695 [0.633, 0.817] | GMACs + GBitOPs |
