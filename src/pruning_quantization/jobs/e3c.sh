#!/bin/bash
#SBATCH --job-name=e3c
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --array=0-15
#SBATCH --output=jobs/logs/%x_%A_%a.log
# E3c granularity at 1280 px: depth, channel+depth, and fine-grained pruning (after e3b).
# From src/pruning_quantization:  sbatch jobs/e3c.sh
set -euo pipefail
TASKS=${TASKS:-16}  # task k runs entries k, k + TASKS, ...; fewer tasks: sbatch --array=0-1 --export=ALL,TASKS=2
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

BEST=$(python results_csv.py best --stage e3b --keys criterion ratios model)  # run.py flags; stops the job (set -e) if results are incomplete
echo "best: $BEST"
RUNS=()
for p in 20 40 60 80; do
  RUNS+=("--name e3c_depth_p$p --stage e3c --model redwood --img 1280 --prune depth --pct $p --finetune 3")
  RUNS+=("--name e3c_chdepth_p$p --stage e3c --img 1280 --prune channel+depth $BEST --pct $p --finetune 3")
  for c in magnitude wanda; do
    RUNS+=("--name e3c_fine_${c}_p$p --stage e3c --model redwood --img 1280 --prune fine --criterion $c --pct $p --finetune 3")
  done
done

for ((i = ${SLURM_ARRAY_TASK_ID:-0}; i < ${#RUNS[@]}; i += TASKS)); do
  echo "=== $(date) run $i: ${RUNS[i]}"
  torchrun --standalone --nproc-per-node=gpu run.py ${RUNS[i]}
done
