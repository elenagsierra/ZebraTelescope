#!/bin/bash
#SBATCH --job-name=eval_tflite
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-18
#SBATCH --output=jobs/logs/%x_%A_%a.log
# Host mAP of each architecture's FP32 and INT8 .tflite (LiteRT on the CPUs) against its PyTorch model at the same 16:9 input
# (on the GPU), after export.sh.
# From src/device_benchmark:  sbatch jobs/eval_tflite.sh
# Other eval sets (rows already in the CSV are skipped):  sbatch --export=ALL,EVAL_SETS=<set>,... jobs/eval_tflite.sh
# (test_telescope runs without the reference instead: eval_reference.sh, and eval_tflite_shards.sh then eval_tflite_merge.sh)
set -euo pipefail
TASKS=${TASKS:-19}  # task k runs entries k, k + TASKS, ...; fewer tasks: sbatch --array=0-1 --export=ALL,TASKS=2
EVAL_SETS=${EVAL_SETS:-test_serengeti,test_gzcd}
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

RUNS=($(python export.py --list))
for ((i = ${SLURM_ARRAY_TASK_ID:-0}; i < ${#RUNS[@]}; i += TASKS)); do
  echo "=== $(date) run $i: ${RUNS[i]}"
  python eval_tflite.py --only "${RUNS[i]}" --eval-sets "$EVAL_SETS"
done
