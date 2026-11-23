#!/bin/bash
#SBATCH --job-name=e6
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-0
#SBATCH --output=jobs/logs/%x_%A_%a.log
# E6 15-epoch QAT of spruce (after e4b).
# From src/pruning_quantization:  sbatch jobs/e6.sh
set -euo pipefail
TASKS=${TASKS:-1}  # task k runs entries k, k + TASKS, ...
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

BEST=$(python results_csv.py best --stage e4a,e4b --keys w_gran calib n_calib fp16_layers --exclude quant=fp16)  # run.py flags; stops the job (set -e) if results are incomplete
echo "best: $BEST"
RUNS=("--name e6_qat_spruce --stage e6 --model spruce --quant int8 $BEST --qat 15 --batch-per-gpu 4")

for ((i = ${SLURM_ARRAY_TASK_ID:-0}; i < ${#RUNS[@]}; i += TASKS)); do
  echo "=== $(date) run $i: ${RUNS[i]}"
  torchrun --standalone --nproc-per-node=gpu run.py ${RUNS[i]}
done
