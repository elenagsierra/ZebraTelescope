#!/usr/bin/env bash
# One script to run the ZebraTelescope experiments (pruning, quantization, distillation) and regenerate the report's results.
#
#   ./reproduce.sh                 # = results: every report figure and table from the committed CSVs (CPU, ~minutes)
#   ./reproduce.sh test            # unit tests that need no GPU or data
#   ./reproduce.sh setup           # uv environment, Git LFS files, MegaDetector submodule
#   ./reproduce.sh data            # Slurm: build GZCD, Snapshot Serengeti, OhioHasZebras? and their splits
#   ./reproduce.sh pruning         # Slurm: pruning + quantization experiments E0–E6, chained by dependency
#   ./reproduce.sh export          # Slurm: export final models to .tflite, deploy checks, host mAP on all test sets
#   ./reproduce.sh distill         # Slurm: distillation study (download -> label -> 16 trainings -> evaluate)
#   ./reproduce.sh distill-export  # Slurm: export + evaluate the 16 distilled students like the compressed models
#   ./reproduce.sh phone           # laptop + USB Pixel 6: latency sweep, sustained runs, parse (needs BENCH=<benchmark_model>)
#   ./reproduce.sh cluster         # data -> pruning -> export, all submitted at once with dependencies
#
# Options (environment variables):
#   DRY_RUN=1      print the sbatch / shell commands instead of running them
#   EXTRA=cuda     torch build for setup (cuda on the cluster, cpu elsewhere; default: cuda if nvidia-smi exists)
#   AFTER=<jobid>  make the first submitted Slurm job wait for this job (e.g. chain export after a running pruning stage)
#   SBATCH_PARTITION / SBATCH_ACCOUNT   read by sbatch itself, if your cluster needs them
#   BENCH=<path>   Android arm64 benchmark_model binary, for the phone stage
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PQ=$ROOT/src/pruning_quantization
DB=$ROOT/src/device_benchmark
KD=$ROOT/emd_distillation/efficient_megadetector_distilled
KD_WORK=$ROOT/emd_distillation/efficient_megadetector_distilled_work
OUT=$ROOT/outputs
DRY_RUN=${DRY_RUN:-0}
# light dependencies of the results stage: no torch, no datasets
RESULTS_DEPS=(--with "pandas,numpy,matplotlib,pyyaml,tabulate,nbconvert,ipykernel")

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null || die "$1 not found${2:+ ($2)}"; }
run() { if [ "$DRY_RUN" = 1 ]; then echo "+ $*"; else "$@"; fi; }

# --- Slurm helpers --------------------------------------------------------------------------------------------------------
# submit <dir> <deps (job ids, space-separated, may be empty)> <sbatch args...>: prints the new job id
submit() {
  local dir=$1 deps=$2; shift 2
  local dep=()
  [ -n "$deps" ] && dep=(--dependency="afterok:${deps// /:}")
  if [ "$DRY_RUN" = 1 ]; then
    local id  # a readable stand-in for the job id: the job script and its arguments, e.g. <data-splits>
    id="<$(echo "$*" | sed -E 's|.*jobs/||; s|\.sh||; s| +|-|g')${env:+-${env%%=*}}>"
    echo "+ (cd ${dir#"$ROOT"/} && sbatch --parsable ${dep[*]+"${dep[*]}"} $*)  -> $id" >&2
    echo "$id"
  else
    (cd "$dir" && sbatch --parsable ${dep[@]+"${dep[@]}"} "$@" | cut -d';' -f1)
  fi
}

slurm_env() {
  [ "$DRY_RUN" = 1 ] && return
  need sbatch "run the Slurm stages on the cluster's login node"
  [ -f "$ROOT/.venv/bin/activate" ] || die "no .venv: run ./reproduce.sh setup first"
  # sbatch passes the submitting environment to the jobs, so they run in this venv
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
}

# --- stages ---------------------------------------------------------------------------------------------------------------
stage_setup() {
  need uv "https://docs.astral.sh/uv/getting-started/installation/"
  local extra=${EXTRA:-$(command -v nvidia-smi >/dev/null && echo cuda || echo cpu)}
  say "Python environment (torch: $extra)"
  run uv sync --project "$ROOT" --extra "$extra" --group dev --group baselines
  say "Git LFS files (MegaDetector weights, Ohio clips, Pixel models) and the MegaDetector submodule"
  if command -v git-lfs >/dev/null; then run git -C "$ROOT" lfs pull; else echo "git-lfs not installed: skipping (needed for data and models)"; fi
  run git -C "$ROOT" submodule update --init
}

stage_results() {
  need uv "https://docs.astral.sh/uv/getting-started/installation/"
  mkdir -p "$OUT/notebooks"
  export SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-0} MPLBACKEND=Agg  # reproducible PDF metadata, no display
  local py=(uv run --no-project "${RESULTS_DEPS[@]}" python)
  local nb=(uv run --no-project "${RESULTS_DEPS[@]}" jupyter nbconvert --to notebook --execute
            --ExecutePreprocessor.timeout=1200 --ExecutePreprocessor.kernel_name=python3 --output-dir "$OUT/notebooks")

  say "Pruning and quantization: figures + Table 2 / quantization summary (src/pruning_quantization/results/)"
  run "${nb[@]}" "$PQ/plots.ipynb" --output pruning_quantization_plots.ipynb
  say "Pixel 6 latency and .tflite accuracy figures (src/device_benchmark/results/figures/)"
  run "${nb[@]}" "$DB/plots.ipynb" --output device_benchmark_plots.ipynb
  say "Report figures 3, 4, S1, S2, S3 (src/figures/report/)"
  run "${nb[@]}" "$ROOT/src/figures/report.ipynb" --output report_figures.ipynb
  say "Report figure 5: recall by box size (src/figures/performance_vs_distance/)"
  (cd "$ROOT/src/figures/performance_vs_distance" && run "${py[@]}" mockup.py)
  say "Distillation tables and plots ($OUT/distillation/)"
  (cd "$KD" && run "${py[@]}" -c "
import pandas as pd
from mdkd import report
r = '$KD_WORK/results_full'
print(report.build('$OUT/distillation', pd.read_csv(r + '/accuracy.csv'), pd.read_csv(r + '/efficiency.csv'), teacher='redwood'))")
  say "Headline numbers ($OUT/headline_numbers.md)"
  run "${py[@]}" "$ROOT/scripts/headline_numbers.py" --out "$OUT"

  cat <<EOF

Done. Results:
  Report figures          src/figures/report/*.pdf, src/figures/performance_vs_distance/recall_by_box_size.pdf
  Pruning / quantization  src/pruning_quantization/results/pareto_frontier.md (Table 2), results/figures/
  Pixel 6 benchmark       src/device_benchmark/results/figures/
  Distillation            outputs/distillation/report.md
  Headline numbers        outputs/headline_numbers.md
  Executed notebooks      outputs/notebooks/
EOF
}

stage_test() {
  say "Distillation unit tests (no torch needed)"
  (cd "$KD" && run uv run --no-project --with "numpy,pillow,pandas,opencv-python-headless,tqdm,pyyaml,requests,ijson,matplotlib,pytest" python -m pytest tests -q)
  if [ -d "$PQ/tests" ] || [ -d "$DB/tests" ]; then
    say "Pruning / device-benchmark tests"
    run uv run --project "$ROOT" pytest -q
  else
    echo "(src/*/tests are local-only and not in this checkout: skipped)"
  fi
}

# OhioHasZebras? is not public: its build and evaluation jobs run only if its labels (and videos) are under data/
have_ohio() {
  [ -f "$ROOT/data/labelled_ohio_data/annotations/WIDE/coco.json" ] && [ -f "$ROOT/data/ohio-has-zebras?/long/metadata.json" ]
}

stage_data() {
  slurm_env
  local sources=(gzcd serengeti) ids=() j
  if have_ohio; then
    sources+=(telescope telescope_long)
  else
    echo "OhioHasZebras? labels not under data/: building GZCD and Serengeti only (telescope results stay the stored ones)"
  fi
  say "Data (CPU jobs): ${sources[*]}, then splits, then lists"
  for src in "${sources[@]}"; do
    ids+=("$(submit "$PQ" "${AFTER:-}" jobs/data.sh "$src")")
  done
  j=$(submit "$PQ" "${ids[*]}" jobs/data.sh splits)
  j=$(submit "$PQ" "$j" jobs/data.sh lists)
  echo "data: $j"
  DATA_JOB=$j
}

stage_pruning() {
  slurm_env
  local d=${DATA_JOB:-${AFTER:-}}
  say "Pruning + quantization experiments (GPU jobs, see src/pruning_quantization/README.md#experiments)"
  local e0 e1 e2 e3a bns e3b e3c e3d e3e e3ep macs e4a e4b e4c e5p e5 e6p e6
  e0=$(submit "$PQ" "$d" jobs/e0_gpu.sh)          # timing checks only
  e1=$(submit "$PQ" "$d" jobs/e1.sh)              # MDv1000 baselines
  e2=$(submit "$PQ" "$d" jobs/e2.sh)              # unpruned fine-tuning controls
  e3a=$(submit "$PQ" "$d" jobs/e3a.sh)            # sensitivity scans
  macs=$(submit "$PQ" "$d" jobs/scan_macs.sh)     # MACs removed per scan step (CPU)
  bns=$(submit "$PQ" "$d" jobs/e3b_bnsparse.sh)   # BN-scale sparsity training
  e3b=$(submit "$PQ" "$e3a $bns" jobs/e3b.sh)     # criteria × ratios
  e3c=$(submit "$PQ" "$e3b" jobs/e3c.sh)          # granularity
  e3d=$(submit "$PQ" "$e3c" jobs/e3d.sh)          # one-shot vs iterative
  e3e=$(submit "$PQ" "$e3d" jobs/e3e.sh)          # final recipe × sizes × ratios, 15 epochs
  e3ep=$(submit "$PQ" "$e3d" jobs/e3e_pre.sh)     # the same, before fine-tuning
  e4a=$(submit "$PQ" "$d" jobs/e4a.sh)            # FP16 and INT8 PTQ ablation
  e4b=$(submit "$PQ" "$e4a" jobs/e4b.sh)          # mixed precision
  e4c=$(submit "$PQ" "$e4b" jobs/e4c.sh)          # QAT of unpruned redwood
  e5p=$(submit "$PQ" "$e3e $e4b" jobs/e5_ptq.sh)  # PTQ of pruned models
  e5=$(submit "$PQ" "$e3e $e4b" jobs/e5.sh)       # QAT of pruned models
  e6p=$(submit "$PQ" "$e4b" jobs/e6_ptq.sh)       # PTQ of the smaller MDv1000 models
  e6=$(submit "$PQ" "$e4b" jobs/e6.sh)            # QAT of spruce
  echo "pruning: final models from $e1 $e4c $e5 $e5p $e6 $e6p (all jobs: $e0 $e2 $e3ep $macs ...)"
  PRUNING_JOBS="$e1 $e3e $e4c $e5 $e5p $e6 $e6p"
}

# export_and_eval <deps> <extra env, e.g. DISTILLED=1,> <array size>
export_and_eval() {
  local deps=$1 env=$2 n=$3 ex ref tf sh
  ex=$(submit "$DB" "$deps" --array=0-$((n - 1)) --export="ALL,${env}TASKS=$n" jobs/export.sh)
  if [ -z "$env" ]; then  # GZCD and Serengeti test mAP of each .tflite against its PyTorch model
    tf=$(submit "$DB" "$ex" jobs/eval_tflite.sh)
  fi
  if ! have_ohio; then
    echo "export: $ex, evaluation: ${tf:-} (OhioHasZebras? not under data/: telescope evaluation skipped, stored results kept)"
    return
  fi
  # OhioHasZebras?: FP32 / QAT files scored by their PyTorch graphs on GPUs, PTQ files as .tflite in CPU shards.
  # EVAL_SETS goes through the environment (--export=ALL): sbatch would split a comma list given in --export.
  export EVAL_SETS=test_telescope,test_telescope_long
  ref=$(submit "$DB" "$ex" --array=0-$((n - 1)) --export="ALL,${env}TASKS=$n" jobs/eval_reference.sh)
  sh=$(submit "$DB" "$ex" --export="ALL${env:+,${env%,}}" jobs/eval_tflite_shards.sh)
  submit "$DB" "$sh" --export="ALL${env:+,${env%,}}" jobs/eval_tflite_merge.sh >/dev/null
  unset EVAL_SETS
  echo "export: $ex, evaluation: ${tf:-} $ref $sh (+ merge)"
}

stage_export() {
  slurm_env
  say "Export to .tflite, Pixel deploy checks, host mAP (src/device_benchmark)"
  export_and_eval "${PRUNING_JOBS:-${AFTER:-}}" "" 19
}

stage_distill() {
  # shellcheck disable=SC1091
  source "$KD/cluster/config.sh"
  [ "$GPU_PARTITION" != your_gpu_partition ] || die "set GPU_PARTITION (and WORK, ACCOUNT) in $KD/cluster/config.sh first"
  say "Distillation study (conda env from cluster/setup_env.sh; see $KD/README.md)"
  run bash "$KD/cluster/submit.sh"
}

stage_distill_export() {
  slurm_env
  say "Distilled students through the same export and evaluation as the compressed models"
  (cd "$DB" && run python import_distilled.py)
  export_and_eval "${AFTER:-}" "DISTILLED=1," 16
}

stage_phone() {
  need adb "Android platform-tools"
  [ -n "${BENCH:-}" ] || die "set BENCH=<path to the Android arm64 benchmark_model> (see src/device_benchmark/README.md)"
  [ -d "$DB/models" ] || die "no src/device_benchmark/models: copy the exported .tflite/.json files from the cluster"
  [ -f "$ROOT/.venv/bin/activate" ] && source "$ROOT/.venv/bin/activate"
  say "Pixel 6 default sweep (CPU FP32/FP16/INT8, GPU FP16, TPU INT8), then 5-minute sustained runs"
  (cd "$DB" && run env BENCH="$BENCH" ./bench.sh && run python parse_bench.py \
    && run env BENCH="$BENCH" ./bench.sh sustained short_list.txt && run python parse_bench.py)
  if [ -d "$DB/models_distilled" ]; then
    say "Distilled students on the Pixel 6"
    (cd "$DB" && run env BENCH="$BENCH" MODELS=models_distilled RESULTS=results/distilled ./bench.sh \
      && run python parse_bench.py --models models_distilled --raw results/distilled/raw --out results/distilled)
  fi
  echo "Then: ./reproduce.sh results"
}

stage_cluster() {
  stage_data
  stage_pruning
  stage_export
  echo
  echo "Submitted. Watch with: squeue -u \$USER (logs in src/*/jobs/logs/)."
  echo "Distillation runs separately: ./reproduce.sh distill, then ./reproduce.sh distill-export."
  echo "When the jobs finish: copy src/device_benchmark/models/ to a laptop, ./reproduce.sh phone, then ./reproduce.sh results."
}

case "${1:-results}" in
  setup) stage_setup ;;
  results | figures) stage_results ;;
  test) stage_test ;;
  data) stage_data ;;
  pruning) stage_pruning ;;
  export) stage_export ;;
  distill) stage_distill ;;
  distill-export) stage_distill_export ;;
  phone) stage_phone ;;
  cluster) stage_cluster ;;
  -h | --help | help) sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) die "unknown stage '$1' (./reproduce.sh help)" ;;
esac
