#!/bin/bash
#SBATCH --job-name=scan_macs
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=jobs/logs/%x_%j.log
# Share of MACs removed by each step of the E3a sensitivity scans, for the scan figures in plots.ipynb.
# CPU only; the shares are the same at every input size, so one run covers the scans at 640, 960, and 1280 px.
# From src/pruning_quantization:  sbatch jobs/scan_macs.sh
set -euo pipefail
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

python run.py --name e3a_macs --stage e3a --model redwood --img 1280 --scan macs
