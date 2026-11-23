#!/bin/bash
#SBATCH --job-name=emd-evaluate
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
# Scores the teacher, MegaDetector baselines and every finished run; profiles size/compute/latency
# (CPU latency with 4 threads); exports each student's best run to .tflite (LiteRT FP32, dynamic INT8, full INT8) and scores those; writes the report.
source cluster/env.sh
python -m mdkd.pipeline evaluate --work "$WORK" $SMOKE_FLAG --workers "$WORKERS" --threads "$CPUS_PER_GPU" \
  --tflite-n "${TFLITE_EVAL_N:-500}" --litert "${LITERT_VARIANTS:-litert_fp32,litert_w8a32,litert_int8}"
