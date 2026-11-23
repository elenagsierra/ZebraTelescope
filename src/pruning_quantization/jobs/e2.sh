#!/bin/bash
#SBATCH --job-name=e2
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --array=0-5
#SBATCH --output=jobs/logs/%x_%A_%a.log
# E2 controls: unpruned redwood fine-tuned for 3 and 15 epochs at each resolution.
# From src/pruning_quantization:  sbatch jobs/e2.sh
set -euo pipefail
TASKS=${TASKS:-6}  # task k runs entries k, k + TASKS, ...; fewer tasks: sbatch --array=0-1 --export=ALL,TASKS=2
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

RUNS=()
for img in 1280 960 640; do for ep in 3 15; do
  RUNS+=("--name e2_redwood_${img}_ep$ep --stage e2 --model redwood --img $img --finetune $ep")
done; done

for ((i = ${SLURM_ARRAY_TASK_ID:-0}; i < ${#RUNS[@]}; i += TASKS)); do
  echo "=== $(date) run $i: ${RUNS[i]}"
  torchrun --standalone --nproc-per-node=gpu run.py ${RUNS[i]}
done
