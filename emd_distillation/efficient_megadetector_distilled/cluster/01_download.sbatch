#!/bin/bash
#SBATCH --job-name=emd-download
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
source cluster/env.sh
python -m mdkd.pipeline download --work "$WORK" $SMOKE_FLAG --workers 8
