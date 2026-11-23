#!/bin/bash
#SBATCH --job-name=eval_tflite_shards
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --array=0-7
#SBATCH --output=jobs/logs/%x_%A_%a.log
# Accuracy of the PTQ INT8 .tflite files (cedar, larch, sorrel; their PyTorch graphs don't score like them) on a large eval
# set, in LiteRT on CPUs, in TASKS shards: task k saves the detections of shard k (every TASKS-th image from the k-th) of
# each file in results/shards/; then eval_tflite_merge.sh scores each file's shards together. Rerunning skips saved shards.
# The other files run in eval_reference.sh.
# From src/device_benchmark:
#   jid=$(sbatch --parsable --export=ALL,EVAL_SETS=test_telescope jobs/eval_tflite_shards.sh)
#   sbatch --dependency=afterok:$jid --export=ALL,EVAL_SETS=test_telescope jobs/eval_tflite_merge.sh
set -euo pipefail
TASKS=${TASKS:-8}  # the number of shards; other counts: sbatch --array=0-15 --export=ALL,TASKS=16,... (and the same TASKS for merge)
EVAL_SETS=${EVAL_SETS:?usage: sbatch --export=ALL,EVAL_SETS=test_telescope jobs/eval_tflite_shards.sh}
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}  # torch's preprocessing threads stay within the task's CPUs

echo "=== $(date) shard ${SLURM_ARRAY_TASK_ID:-0}/$TASKS of $EVAL_SETS"
D=${DISTILLED:+--distilled}  # DISTILLED=1: the distilled students (shards in results/distilled/shards/)
python eval_tflite.py --eval-sets "$EVAL_SETS" --shard "${SLURM_ARRAY_TASK_ID:-0}/$TASKS" $D
