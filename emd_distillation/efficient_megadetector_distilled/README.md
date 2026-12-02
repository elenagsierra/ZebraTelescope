# EfficientMegaDetector: distillation

This code distils **MDv1000-redwood** (YOLOv5x6, 831.6 GFLOPs at 1280) into four small students that can run on a Pixel 6. Each student is trained with three knowledge distillation techniques and their combinations. The pipeline measures distillation quality, accuracy and phone-relevant efficiency.

| | |
|---|---|
| Teacher | [MDv1000-redwood](https://github.com/agentmorris/MegaDetector/) |
| Students (640 input) | YOLO11s · YOLOv5s (`yolov5su`) · YOLO26s · YOLO26n |
| Techniques | supervised on teacher boxes (`sup`) · + feature imitation (`fi`) · + localization distillation (`ld`) · + both (`fi_ld`) |
| Data | [GZCD](https://huggingface.co/datasets/imageomics/GZCD) and Snapshot Serengeti (via [LILA's MegaDetector results](https://lila.science/megadetector-results-for-camera-trap-datasets/)), each split train / val / test |
| Baselines | MDv1000-redwood (at 1280 and at 640), larch, sorrel, spruce |

## Run it on a Slurm cluster (ORCD Engaging)

The same study as batch jobs: one download job (CPU), one labelling job, a 16-task training array (one GPU per student × technique) and one evaluation job. Every GPU job asks for 1 GPU, 4 CPUs and 64 GB RAM. Training caches the decoded images in RAM so that 4 CPUs keep the GPU busy.

```bash
cd ~/efficient_megadetector_distilled
nano cluster/config.sh                 # WORK folder (default: ~/scratch/...)
srun -p mit_normal -c 4 --mem=16G -t 01:00:00 --pty bash cluster/setup_env.sh   # conda env, once
srun -p mit_normal -c 4 --mem=16G -t 01:00:00 --pty bash cluster/setup_litert_env.sh   # export env, once; set CONDA_ENV=mdkd-litert in config.sh before the evaluate step

# check the compute nodes can reach the internet (needed for the downloads and the LiteRT export)
srun -p mit_normal -c 1 -t 5 curl -sI https://huggingface.co | head -1

bash cluster/submit.sh                 # download -> label -> train (array 0-15) -> evaluate
squeue -u $USER                        # watch the jobs; logs in logs/
python -m mdkd.pipeline status --work ~/scratch/efficient_megadetector_distilled_work    # which runs are done
```

- Run with `SMOKE=1` first (tiny data, 3 epochs), then set `SMOKE=0` and submit again.
- A job that hits its time limit can be resubmitted. The data steps skip finished work, and training resumes from `last.pt`. To restart from a given stage, run `bash cluster/submit.sh train` or `bash cluster/submit.sh evaluate`.
- `MAX_PARALLEL` (default 8) caps how many training runs use GPUs at once. Raise it when the partition is free.
- If the compute nodes have no internet access, ask ORCD which node to use for downloads (not the login node), run `python -m mdkd.pipeline download --work $WORK` there, then `bash cluster/submit.sh label`.
- The report ends up in `$WORK/results_full/report/report.md`.

## Data and splits

| Dataset | Split by | train / val / test (default) | Training labels | Test references |
|---|---|---|---|---|
| GZCD (5,802 photos) | memory card (`card_id`) | ~70 / 10 / 20 % | redwood at 1280, conf ≥ 0.3 | redwood (fidelity) and GZCD human census boxes (accuracy) |
| Snapshot Serengeti | camera site (hash of `B04` in `S1/B04/...`) | 4,000 / 400 / 2,000 images; 3:1 with/without animals | LILA's redwood results, conf ≥ 0.3 | LILA's redwood results (fidelity); optionally human boxes (`--cct-boxes`) |

Splitting by card and by site keeps near-duplicate burst photos and test cameras out of training.

All images are stored upright (EXIF rotation applied) with the long side at most 1280.

## The three techniques (`mdkd/distill.py`)

**1. Supervised learning on teacher boxes.** The students train on redwood's boxes: GZCD is labelled with this code's redwood inference (MegaDetector "classic" preprocessing), and Serengeti uses LILA's redwood results. Images where redwood finds nothing stay in as background.

**2. Feature imitation** (Wang et al., CVPR 2019). redwood runs online on the same augmented batch as the student.

- For each student neck level (P3–P5), a 1×1 adaptation conv maps the student features to the channels of the redwood level with the same stride (320, 640 and 960 channels).
- The L2 loss only counts grid cells inside the teacher boxes. The boxes are enlarged 1.2×, and each box's centre cell always counts, so distant animals are included.
- The paper builds this mask from anchor IoU. All four students are anchor-free, so the mask comes from the boxes directly.
- YOLOv5x6 and student features are on different scales, so both are standardised per channel before the L2 (as in PKD).
- The adaptation convs are thrown away after training.

**3. Localization distillation** (Zheng et al., CVPR 2022). The student's box edges are pulled towards the teacher's edge distributions at the student's positive locations.

redwood's YOLOv5 head predicts one box per anchor, not a distribution. So each edge's teacher distribution is built from redwood's dense, pre-NMS predictions: a redwood box votes for a location if it overlaps the assigned animal (IoU ≥ 0.6) and contains the location, and its vote is weighted by its confidence. The spread of the votes is how unsure the teacher is about that edge.

- **YOLO11s and YOLOv5su** have DFL heads (16 bins per edge), so the loss is the KL divergence between the teacher and student distributions.
- **YOLO26s and YOLO26n** regress each edge directly (no DFL, `reg_max = 1`), so there is no distribution to match. Instead, the student's edge is pulled to the teacher's expected edge with a smooth-L1 loss divided by (1 + the teacher's standard deviation), so edges the teacher is unsure about count less.
- `ld="dfl"` uses MDv1000-larch (YOLO11L, a DFL head) as the teacher instead. This is LD exactly as in the paper. It is not part of the default grid.

The saved checkpoints are plain ultralytics models, so `YOLO("best.pt")` works without this code.

## What the report contains

**Distillation quality (fidelity).** Every model is scored against redwood on the GZCD test split and the Serengeti test sites, using COCO-style matching:

- AP50-95 and AP50.
- AP50 on small boxes (under 0.5% of the image, i.e. distant animals) and on medium and large boxes.
- Precision, recall and F1 at the best confidence.
- `mIoU_TP`: how tightly the student's boxes match the teacher's.
- Image-level "animal present" AUC and accuracy, which is the camera-trap triage task.

**Accuracy.** The same metrics against the GZCD human boxes, plus "AP retained vs teacher" = student AP / redwood AP.

**Technique table.** Student × technique, with Δ = the gain of each technique over teacher boxes alone.

**Efficiency (phone-relevant):**

- Parameters, GFLOPs and checkpoint size.
- PyTorch latency at batch 1 on the cluster CPU (4 threads, a phone-CPU proxy) and GPU.
- ×smaller / ×fewer / ×faster versus redwood.
- `.tflite` file sizes and CPU latency (XNNPACK) for three LiteRT exports: FP32, dynamic INT8 (int8 weights) and full INT8 (calibrated). Ultralytics 8.4 exports TFLite through Google LiteRT, which has no FP16 option.
- AP of the exported `.tflite` models compared with the PyTorch model on the same test images, which shows the cost of quantization. Full INT8 export drops YOLO26's NMS-free branch, so those files run with NMS.

**Pixel 6 (on device).** `tools/pixel6_benchmark.sh` runs TFLite's `benchmark_model` for each exported model on the CPU (4 threads), GPU and NNAPI delegates, while sampling battery current and voltage. `python -m mdkd.benchmark --pixel-logs` then gives:

- latency, FPS and peak memory;
- active power above idle;
- energy per image.

For power numbers, the phone must run on battery (adb over Wi-Fi) with the screen off; see the script header.

## Things to know

- **The YOLOv5s student is ultralytics' `yolov5su`.** It has YOLOv5s's backbone and neck with the anchor-free head. The original anchor-based YOLOv5s head has no box distribution, and it trains with the separate YOLOv5 trainer, so localization distillation would not apply. The original YOLOv5s is still in the comparison as a baseline: MDv1000-spruce is a YOLOv5s trained by the MegaDetector team.
- **Serengeti scores against LILA measure agreement with the teacher, not field accuracy.** LILA notes that Snapshot Serengeti was part of MegaDetector's training data. LILA's file also has repeat detection elimination applied, so even redwood does not score 1.0 against it. The "redwood" row, which is the teacher run through this code, is the ceiling.
- **The GZCD human boxes come from a semi-automated census pipeline** and may miss some animals. They are only used where the image frame can be matched safely; `gt.json` reports the frame check.
- **Training is single GPU.** The teacher must see the same batch, so `multi_scale` is off.
- **Version pins.** The trainer hooks target **ultralytics 8.4.224**. The YOLOv5 code that loads redwood and spruce is pinned to commit `ab5c55a` (which requires that ultralytics version). MDv1000-cedar (YOLOv9c) is not included.

## Settings worth tuning (`KDConfig`)

| Setting | Default | Notes |
|---|---|---|
| `fi_weight` | 1.0 | Try 0.5–4. The loss is an MSE after standardisation, about 1–2 at the start. |
| `fi_box_scale` / `fi_bg_weight` | 1.2 / 0 | A small background weight (0.05–0.1) may reduce false positives. |
| `ld_weight` | 1.0 | |
| `vote_iou` / `vote_conf` | 0.6 / 0.05 | Which redwood boxes vote. |
| `ld_T` | 10 | Only for `ld="dfl"`. |
| Pseudo-label threshold | 0.3 | Set by `conf` in `labels.build_dataset`. |

## Layout

```
mdkd/common.py     constants, MD-format JSON, splits, image loading, letterbox, weights download
mdkd/teachers.py   MegaDetector models as frozen teachers (YOLOv5: redwood, spruce; YOLO11: larch, sorrel)
mdkd/gzcd.py       GZCD: download, upright + resize, split by card, human boxes -> gt.json
mdkd/serengeti.py  Serengeti: stream LILA results, split by site, sample, download, reference.json
mdkd/infer.py      any model (incl. exported .tflite) -> MD-format JSON
mdkd/labels.py     MD-format JSON + splits -> one ultralytics dataset
mdkd/distill.py    DistillTrainer: teacher boxes + feature imitation + localization distillation
mdkd/evaluate.py   COCO-style scoring against a reference
mdkd/benchmark.py  params, GFLOPs, PyTorch/TFLite latency, TFLite export, Pixel log parsing
mdkd/report.py     report.md, CSV files and plots
mdkd/pipeline.py   the study as command-line steps (used by the Slurm jobs)
cluster/           config.sh, setup_env.sh, submit.sh and the four Slurm job scripts
tools/pixel6_benchmark.sh   on-device latency / memory / power
tests/test_cpu.py  tests for the parts that do not need torch
```
