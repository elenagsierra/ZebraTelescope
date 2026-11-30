#!/bin/bash
#SBATCH --job-name=e4a
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-9
#SBATCH --output=jobs/logs/%x_%A_%a.log
# E4a FP16 and INT8 PTQ of redwood at each resolution.
# From src/pruning_quantization:  sbatch jobs/e4a.sh
set -euo pipefail
TASKS=${TASKS:-10}  # task k runs entries k, k + TASKS, ...; fewer tasks: sbatch --array=0-1 --export=ALL,TASKS=2
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

RUNS=()
for img in 1280 960 640; do
  RUNS+=("--name e4a_fp16_$img --stage e4a --model redwood --img $img --quant fp16")
  for g in channel tensor; do for c in minmax p99.9 p99.99; do for n in 128 512; do
    RUNS+=("--name e4a_${g}_${c}_n${n}_$img --stage e4a --model redwood --img $img --quant int8 --w-gran $g --calib $c --n-calib $n")
  done; done; done
done

for ((i = ${SLURM_ARRAY_TASK_ID:-0}; i < ${#RUNS[@]}; i += TASKS)); do
  echo "=== $(date) run $i: ${RUNS[i]}"
  python run.py ${RUNS[i]}
done
