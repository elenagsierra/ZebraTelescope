#!/bin/bash
#SBATCH --job-name=e3e_pre
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-11
#SBATCH --output=jobs/logs/%x_%A_%a.log
# The E3e pruned models before fine-tuning: the same recipe, sizes, and ratios, evaluated right after pruning.
# From src/pruning_quantization:  sbatch jobs/e3e_pre.sh
set -euo pipefail
TASKS=${TASKS:-12}  # task k runs entries k, k + TASKS, ...; fewer tasks: sbatch --array=0-1 --export=ALL,TASKS=2
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

BEST=$(python results_csv.py best --stage e3b,e3c,e3d --keys prune criterion ratios model iterative --exclude prune=fine)  # the E3e recipe
echo "best: $BEST"
RUNS=()
for img in 1280 960 640; do for p in 20 40 60 80; do
  RUNS+=("--name e3e_pre_${img}_p$p --stage e3e_pre --img $img $BEST --pct $p")
done; done

for ((i = ${SLURM_ARRAY_TASK_ID:-0}; i < ${#RUNS[@]}; i += TASKS)); do
  echo "=== $(date) run $i: ${RUNS[i]}"
  python run.py ${RUNS[i]}
done
