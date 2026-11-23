#!/usr/bin/env bash
# One-time setup of the conda env (ultralytics 8.4.224 + a CUDA build of PyTorch from PyPI).
# Do not run it on a login node; run it inside a short CPU job:
#   srun -p mit_normal -c 4 --mem=16G -t 01:00:00 --pty bash cluster/setup_env.sh
set -euo pipefail
source "$(dirname "$0")/config.sh"
module load miniforge
eval "$(conda shell.bash hook)"
conda env list | grep -q "^$CONDA_ENV " || conda create -y -n "$CONDA_ENV" python=3.11
conda activate "$CONDA_ENV"
pip install -q ultralytics==8.4.224 huggingface_hub ijson pandas matplotlib
python -c "import torch, ultralytics; print('torch', torch.__version__, '| ultralytics', ultralytics.__version__)"
echo "Optional: 'hf auth login' with a Hugging Face token avoids GZCD download rate limits."
