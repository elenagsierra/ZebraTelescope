#!/bin/bash
#SBATCH --job-name=e5
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --array=0-11
#SBATCH --output=jobs/logs/%x_%A_%a.log
# E5 15-epoch QAT of each E3e model (after e3e and e4b).
# From src/pruning_quantization:  sbatch jobs/e5.sh
set -euo pipefail
TASKS=${TASKS:-12}  # task k runs entries k, k + TASKS, ...; fewer tasks: sbatch --array=0-1 --export=ALL,TASKS=2
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

BEST=$(python results_csv.py best --stage e4a,e4b --keys w_gran calib n_calib fp16_layers --exclude quant=fp16)  # run.py flags; stops the job (set -e) if results are incomplete
echo "best: $BEST"
RUNS=()
for img in 1280 960 640; do for p in 20 40 60 80; do
  RUNS+=("--name e5_qat_${img}_p$p --stage e5 --model models/e3e_${img}_p$p.pt --img $img --quant int8 $BEST --qat 15 --batch-per-gpu 4")
done; done

for ((i = ${SLURM_ARRAY_TASK_ID:-0}; i < ${#RUNS[@]}; i += TASKS)); do
  echo "=== $(date) run $i: ${RUNS[i]}"
  torchrun --standalone --nproc-per-node=gpu run.py ${RUNS[i]}
done
