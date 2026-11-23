#!/bin/bash
#SBATCH --job-name=export
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-18
#SBATCH --output=jobs/logs/%x_%A_%a.log
# Export each final model to FP32 and INT8 .tflite at its 16:9 input and run the Pixel deploy checks (one architecture per
# task; CPU only, since LiteRT converts on the CPU).
# From src/device_benchmark:  sbatch jobs/export.sh
set -euo pipefail
TASKS=${TASKS:-19}  # task k runs entries k, k + TASKS, ...; fewer tasks: sbatch --array=0-1 --export=ALL,TASKS=2
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

D=${DISTILLED:+--distilled}  # DISTILLED=1: the 16 distilled students (models_distilled/; sbatch --array=0-15 --export=ALL,DISTILLED=1,TASKS=16)
RUNS=($(python export.py --list $D))
status=0
for ((i = ${SLURM_ARRAY_TASK_ID:-0}; i < ${#RUNS[@]}; i += TASKS)); do
  echo "=== $(date) run $i: ${RUNS[i]}"
  python export.py --only "${RUNS[i]}" $D || status=1  # 1: a deploy check failed (see the log); keep going
done
exit $status
