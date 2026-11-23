#!/bin/bash
#SBATCH --job-name=eval_tflite_merge
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=jobs/logs/%x_%j.log
# Score the shards saved by eval_tflite_shards.sh: each PTQ INT8 file's shards together, one process per file, appending
# rows (runtime 'litert') to results/tflite_eval.csv; files already there are skipped. On test_telescope (20k images,
# 20-60 detections each) scoring takes ~15 min and up to ~7 GB per file.
# From src/device_benchmark (after the shards):  sbatch --export=ALL,EVAL_SETS=test_telescope jobs/eval_tflite_merge.sh
set -euo pipefail
TASKS=${TASKS:-8}  # the number of shards, as in eval_tflite_shards.sh
EVAL_SETS=${EVAL_SETS:?usage: sbatch --export=ALL,EVAL_SETS=test_telescope jobs/eval_tflite_merge.sh}
export PYTHONUNBUFFERED=1  # log lines appear as they are printed
export OMP_NUM_THREADS=1  # one scoring process per CPU

echo "=== $(date) merge $TASKS shards of $EVAL_SETS"
D=${DISTILLED:+--distilled}  # DISTILLED=1: the distilled students (rows in results/distilled/tflite_eval.csv)
python eval_tflite.py --eval-sets "$EVAL_SETS" --merge "$TASKS" $D
