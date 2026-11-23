#!/bin/bash
#SBATCH --job-name=e1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-6
#SBATCH --output=jobs/logs/%x_%A_%a.log
# E1 baselines: the five MDv1000 models at native size, and redwood at 960 and 640.
# From src/pruning_quantization:  sbatch jobs/e1.sh
set -euo pipefail
TASKS=${TASKS:-7}  # task k runs entries k, k + TASKS, ...; fewer tasks: sbatch --array=0-1 --export=ALL,TASKS=2
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

RUNS=(
  "--name e1_redwood_1280 --stage e1 --model redwood --img 1280"
  "--name e1_redwood_960 --stage e1 --model redwood --img 960"
  "--name e1_redwood_640 --stage e1 --model redwood --img 640"
  "--name e1_cedar --stage e1 --model cedar"
  "--name e1_larch --stage e1 --model larch"
  "--name e1_sorrel --stage e1 --model sorrel"
  "--name e1_spruce --stage e1 --model spruce"
)

for ((i = ${SLURM_ARRAY_TASK_ID:-0}; i < ${#RUNS[@]}; i += TASKS)); do
  echo "=== $(date) run $i: ${RUNS[i]}"
  python run.py ${RUNS[i]}
done
