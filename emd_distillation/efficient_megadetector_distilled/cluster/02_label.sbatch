#!/bin/bash
#SBATCH --job-name=emd-label
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
source cluster/env.sh
python -m mdkd.pipeline label --work "$WORK" $SMOKE_FLAG --workers "$WORKERS"
