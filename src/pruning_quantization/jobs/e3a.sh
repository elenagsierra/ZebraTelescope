#!/bin/bash
#SBATCH --job-name=e3a
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
#SBATCH --array=0-8
#SBATCH --output=jobs/logs/%x_%A_%a.log
# E3a sensitivity scans (channel, depth, fine-grained) of redwood at each resolution.
# From src/pruning_quantization:  sbatch jobs/e3a.sh
set -euo pipefail
TASKS=${TASKS:-9}  # task k runs entries k, k + TASKS, ...; fewer tasks: sbatch --array=0-1 --export=ALL,TASKS=2
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

RUNS=()
for img in 1280 960 640; do for kind in channel depth fine; do
  RUNS+=("--name e3a_${kind}_$img --stage e3a --model redwood --img $img --scan $kind")
done; done

for ((i = ${SLURM_ARRAY_TASK_ID:-0}; i < ${#RUNS[@]}; i += TASKS)); do
  echo "=== $(date) run $i: ${RUNS[i]}"
  python run.py ${RUNS[i]}
done
