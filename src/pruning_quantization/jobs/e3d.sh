#!/bin/bash
#SBATCH --job-name=e3d
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --array=0-3
#SBATCH --output=jobs/logs/%x_%A_%a.log
# E3d one-shot vs iterative pruning for the best configuration (after e3c).
# From src/pruning_quantization:  sbatch jobs/e3d.sh
set -euo pipefail
TASKS=${TASKS:-4}  # task k runs entries k, k + TASKS, ...; fewer tasks: sbatch --array=0-1 --export=ALL,TASKS=2
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

BEST=$(python results_csv.py best --stage e3b,e3c --keys prune criterion ratios model --exclude prune=fine)  # run.py flags; stops the job (set -e) if results are incomplete
echo "best: $BEST"
RUNS=()
for p in 20 40 60 80; do
  RUNS+=("--name e3d_iter_p$p --stage e3d --img 1280 $BEST --pct $p --iterative 3 --finetune 3")
done

for ((i = ${SLURM_ARRAY_TASK_ID:-0}; i < ${#RUNS[@]}; i += TASKS)); do
  echo "=== $(date) run $i: ${RUNS[i]}"
  torchrun --standalone --nproc-per-node=gpu run.py ${RUNS[i]}
done
