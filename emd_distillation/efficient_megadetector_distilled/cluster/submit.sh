#!/usr/bin/env bash
# Submit the whole study as a chain of Slurm jobs: download -> label -> 16 training runs -> evaluate.
#   bash cluster/submit.sh            # everything
#   bash cluster/submit.sh train      # only the training array + evaluation (data already prepared)
#   bash cluster/submit.sh evaluate   # only the evaluation
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/config.sh
mkdir -p logs
acct=(); [ -n "$ACCOUNT" ] && acct=(-A "$ACCOUNT")
gpu=(-p "$GPU_PARTITION" "${acct[@]}" --gres="$GPU_GRES" -c "$CPUS_PER_GPU" --mem="$MEM_PER_GPU")  
[ -n "${NODELIST:-}" ] && gpu+=(-w "$NODELIST")   
cpu=(-p "$CPU_PARTITION" "${acct[@]}")
from=${1:-download}
dep=()

if [ "$from" = "download" ]; then
  j=$(sbatch --parsable "${cpu[@]}" cluster/01_download.sbatch); echo "download  $j"; dep=(--dependency=afterok:$j)
  from=label
fi
if [ "$from" = "label" ]; then
  j=$(sbatch --parsable "${gpu[@]}" "${dep[@]}" cluster/02_label.sbatch); echo "label     $j"; dep=(--dependency=afterok:$j)
  from=train
fi
if [ "$from" = "train" ]; then
  j=$(sbatch --parsable "${gpu[@]}" "${dep[@]}" --array=0-15%"$MAX_PARALLEL" cluster/03_train.sbatch)
  echo "train     $j (array 0-15)"; dep=(--dependency=afterany:$j)
  from=evaluate
fi
if [ "$from" = "evaluate" ]; then
  j=$(sbatch --parsable "${gpu[@]}" "${dep[@]}" cluster/04_evaluate.sbatch); echo "evaluate  $j"
fi
echo "watch: squeue -u \$USER   |   progress: python -m mdkd.pipeline status --work $WORK"
