#!/bin/bash
#SBATCH --job-name=e3b
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --array=0-19
#SBATCH --output=jobs/logs/%x_%A_%a.log
# E3b criteria × ratios: one-shot channel pruning at 1280 px with a 3-epoch fine-tune (after e3a and e3b_bnsparse).
# From src/pruning_quantization:  sbatch jobs/e3b.sh
set -euo pipefail
TASKS=${TASKS:-20}  # task k runs entries k, k + TASKS, ...; fewer tasks: sbatch --array=0-1 --export=ALL,TASKS=2
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

RUNS=()
for crit in l1 l2 taylor obd wanda; do for r in uniform sens; do for p in 20 40 60 80; do
  RUNS+=("--name e3b_${crit}_${r}_p$p --stage e3b --model redwood --img 1280 --prune channel --criterion $crit --ratios $r --pct $p --finetune 3")
done; done; done
for lam in 1e-5 1e-4; do for r in uniform sens; do for p in 20 40 60 80; do
  RUNS+=("--name e3b_bnscale_l${lam}_${r}_p$p --stage e3b --model models/e3b_bnsparse_l$lam.pt --img 1280 --prune channel --criterion bnscale --ratios $r --pct $p --finetune 3")
done; done; done

for ((i = ${SLURM_ARRAY_TASK_ID:-0}; i < ${#RUNS[@]}; i += TASKS)); do
  echo "=== $(date) run $i: ${RUNS[i]}"
  torchrun --standalone --nproc-per-node=gpu run.py ${RUNS[i]}
done
