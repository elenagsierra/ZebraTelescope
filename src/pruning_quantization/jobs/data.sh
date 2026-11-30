#!/bin/bash
#SBATCH --job-name=data
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --output=jobs/logs/%x_%j.log
# Build the data (CPU): gzcd and serengeti in parallel, then splits, then lists. Serengeti needs the memory.
# From src/pruning_quantization:  sbatch jobs/data.sh <gzcd|serengeti|splits|lists>
set -euo pipefail
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

STEP=${1:?usage: sbatch jobs/data.sh gzcd|serengeti|splits|lists}
if [ "$STEP" = serengeti ]; then
  python dataset.py serengeti --meta-dir "${TMPDIR:-/tmp}/lila-meta" --workers 32
else
  python dataset.py "$STEP" --workers 32
fi
