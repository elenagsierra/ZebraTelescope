#!/bin/bash
#SBATCH --job-name=e3e
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --array=0-11
#SBATCH --output=jobs/logs/%x_%A_%a.log
# E3e the best pruning recipe at each resolution with a 15-epoch fine-tune (after e3d).
# From src/pruning_quantization:  sbatch jobs/e3e.sh
set -euo pipefail
TASKS=${TASKS:-12}  # task k runs entries k, k + TASKS, ...; fewer tasks: sbatch --array=0-1 --export=ALL,TASKS=2
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

BEST=$(python results_csv.py best --stage e3b,e3c,e3d --keys prune criterion ratios model iterative --exclude prune=fine)  # run.py flags; stops the job (set -e) if results are incomplete
echo "best: $BEST"
RUNS=()
for img in 1280 960 640; do for p in 20 40 60 80; do
  RUNS+=("--name e3e_${img}_p$p --stage e3e --img $img $BEST --pct $p --finetune 15")
done; done

for ((i = ${SLURM_ARRAY_TASK_ID:-0}; i < ${#RUNS[@]}; i += TASKS)); do
  echo "=== $(date) run $i: ${RUNS[i]}"
  torchrun --standalone --nproc-per-node=gpu run.py ${RUNS[i]}
done
