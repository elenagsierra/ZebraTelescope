# Sourced by every job: activate the conda env and go to the repo.
set -eo pipefail   # no -u: conda activation scripts reference unset variables
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$REPO_DIR/cluster/config.sh"
module load miniforge
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"
cd "$REPO_DIR"
SMOKE_FLAG=""
[ "$SMOKE" = "1" ] && SMOKE_FLAG="--smoke"
export PYTHONUNBUFFERED=1
echo "$(date) on $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo none)"
# Keep math libraries within the CPUs Slurm gave this job.
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
