#!/bin/bash
#SBATCH --job-name=e6_ptq
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-3
#SBATCH --output=jobs/logs/%x_%A_%a.log
# E6 INT8 PTQ of spruce, cedar, larch, and sorrel at native size (after e4b).
# From src/pruning_quantization:  sbatch jobs/e6_ptq.sh
set -euo pipefail
TASKS=${TASKS:-4}  # task k runs entries k, k + TASKS, ...; fewer tasks: sbatch --array=0-1 --export=ALL,TASKS=2
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

BEST=$(python results_csv.py best --stage e4a,e4b --keys w_gran calib n_calib fp16_layers --exclude quant=fp16)  # run.py flags; stops the job (set -e) if results are incomplete
echo "best: $BEST"
RUNS=()
for model in spruce cedar larch sorrel; do
  RUNS+=("--name e6_ptq_$model --stage e6 --model $model --quant int8 $BEST")
done

for ((i = ${SLURM_ARRAY_TASK_ID:-0}; i < ${#RUNS[@]}; i += TASKS)); do
  echo "=== $(date) run $i: ${RUNS[i]}"
  python run.py ${RUNS[i]}
done
