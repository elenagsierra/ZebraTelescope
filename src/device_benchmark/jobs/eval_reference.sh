#!/bin/bash
#SBATCH --job-name=eval_reference
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-11
#SBATCH --output=jobs/logs/%x_%A_%a.log
# Accuracy of the FP32 and QAT INT8 files on a large eval set from the PyTorch model each was converted from, on the GPU
# (within 0.003 mAP of the .tflite on test_gzcd and test_serengeti); the PTQ INT8 files run as .tflite in
# eval_tflite_shards.sh. Rows go to results/tflite_eval.csv with runtime 'pytorch'; files already there are skipped.
# From src/device_benchmark:  sbatch --export=ALL,EVAL_SETS=test_telescope jobs/eval_reference.sh
set -euo pipefail
TASKS=${TASKS:-12}  # task k runs entries k, k + TASKS, ...; fewer tasks: sbatch --array=0-5 --export=ALL,TASKS=6,...
EVAL_SETS=${EVAL_SETS:?usage: sbatch --export=ALL,EVAL_SETS=test_telescope jobs/eval_reference.sh}
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

D=${DISTILLED:+--distilled}  # DISTILLED=1: the distilled students (rows in results/distilled/tflite_eval.csv)
RUNS=($(python export.py --list $D))
for ((i = ${SLURM_ARRAY_TASK_ID:-0}; i < ${#RUNS[@]}; i += TASKS)); do
  echo "=== $(date) run $i: ${RUNS[i]}"
  python eval_tflite.py --only "${RUNS[i]}" --eval-sets "$EVAL_SETS" --reference $D
done
