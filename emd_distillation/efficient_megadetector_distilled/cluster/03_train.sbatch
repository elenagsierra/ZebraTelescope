#!/bin/bash
#SBATCH --job-name=emd-train
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH -o logs/%x-%A_%a.out
# One array task = one student x technique (index 0-15, see: python -m mdkd.pipeline status --work $WORK).
# A run cut off by the time limit or preemption resumes from last.pt when the task is submitted again.
source cluster/env.sh
python -m mdkd.pipeline train --work "$WORK" $SMOKE_FLAG --index "$SLURM_ARRAY_TASK_ID" \
  --epochs "$EPOCHS" --batch "$BATCH" --workers "$WORKERS" --cache "$CACHE"
