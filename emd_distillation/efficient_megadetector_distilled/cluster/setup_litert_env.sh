cat > cluster/setup_litert_env.sh <<'EOF'
#!/usr/bin/env bash
# Separate env for the evaluate step (LiteRT export). litert-torch needs torch<2.15; letting ultralytics
# auto-install it into the training env (torch 2.15) swaps torch mid-run ("duplicate registrations").
# Run inside a CPU job:  srun -p mit_normal -c 4 --mem=16G -t 01:00:00 --pty bash cluster/setup_litert_env.sh
# Then set CONDA_ENV=mdkd-litert in cluster/config.sh and run: bash cluster/submit.sh evaluate
set -euo pipefail
module load miniforge
eval "$(conda shell.bash hook)"
conda env list | grep -q "^mdkd-litert " || conda create -y -n mdkd-litert python=3.11
conda activate mdkd-litert
pip install -q "torch>=2.13,<2.15" "litert-torch>=0.10.0" "ai-edge-litert>=2.3.0"
pip install -q ultralytics==8.4.224 huggingface_hub ijson pandas matplotlib dill
python -c "import torch, litert_torch, ultralytics; print('torch', torch.__version__, '| litert_torch', litert_torch.__version__, '| ultralytics', ultralytics.__version__)"
EOF
chmod +x cluster/setup_litert_env.sh
