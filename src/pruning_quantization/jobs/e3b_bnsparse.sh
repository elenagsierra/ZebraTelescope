#!/bin/bash
#SBATCH --job-name=e3b_bnsparse
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-1
#SBATCH --output=jobs/logs/%x_%A_%a.log
# BN-scale sparsity training for E3b: redwood at 1280 px, 3 epochs, one model per λ.
# From src/pruning_quantization:  sbatch jobs/e3b_bnsparse.sh
set -euo pipefail
TASKS=${TASKS:-2}  # task k runs entries k, k + TASKS, ...; fewer tasks: sbatch --array=0-1 --export=ALL,TASKS=2
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

RUNS=()
for lam in 1e-5 1e-4; do
  RUNS+=("--name e3b_bnsparse_l$lam --stage e3b_bnsparse --model redwood --img 1280 --bn-sparsity $lam --finetune 3 --no-eval")
done

for ((i = ${SLURM_ARRAY_TASK_ID:-0}; i < ${#RUNS[@]}; i += TASKS)); do
  echo "=== $(date) run $i: ${RUNS[i]}"
  torchrun --standalone --nproc-per-node=gpu run.py ${RUNS[i]}
done
