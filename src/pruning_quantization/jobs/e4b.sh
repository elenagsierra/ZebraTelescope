#!/bin/bash
#SBATCH --job-name=e4b
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
#SBATCH --array=0-2
#SBATCH --output=jobs/logs/%x_%A_%a.log
# E4b per-block quantization scan, then mixed INT8/FP16 with k = 1, 3, 5 FP16 blocks; one task per resolution (after e4a).
# From src/pruning_quantization:  sbatch jobs/e4b.sh
set -euo pipefail
TASKS=${TASKS:-3}  # task k runs entries k, k + TASKS, ...; fewer tasks: sbatch --array=0-1 --export=ALL,TASKS=2
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

BEST=$(python results_csv.py best --stage e4a --keys w_gran calib n_calib --exclude quant=fp16)  # run.py flags; stops the job (set -e) if results are incomplete
echo "best: $BEST"
IMGS=(1280 960 640)
img=${IMGS[${SLURM_ARRAY_TASK_ID:-0}]}
Q="--stage e4b --model redwood --img $img --quant int8 $BEST"
python run.py --name e4b_scan_$img --scan quant $Q
for k in 1 3 5; do
  python run.py --name e4b_k${k}_$img --fp16-layers $k $Q
done
