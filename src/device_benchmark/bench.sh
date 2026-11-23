#!/bin/bash
# Pixel 6 latency with LiteRT's benchmark_model over adb: the default sweep, or sustained runs for a short list.
# On the laptop with the phone plugged in over USB, from src/device_benchmark (with models/ copied from the cluster):
#   BENCH=~/Downloads/android_aarch64_benchmark_model ./bench.sh             # every models/*.tflite → results/raw/
#   BENCH=~/Downloads/android_aarch64_benchmark_model ./bench.sh sustained short_list.txt   # → results/raw/sustained/
# Default sweep: <arch>_fp32.tflite on CPU FP32, CPU FP16, and GPU FP16; <arch>_int8.tflite on CPU INT8 and TPU INT8.
# Completed logs are skipped, so an interrupted sweep resumes where it stopped; failed or unfinished runs are run again.
# Runs that hit an NNAPI *_TRANSIENT error (e.g. a missed Edge TPU compile deadline) are retried up to twice.
# GPU and TPU runs cache the compiled model on the phone (keyed by the file's checksum), so only the first run of a file
# compiles; the sustained runs' 30 s calls then don't recompile between windows. Inference timings are unaffected.
# Short list: one "<file stem> <cpu|gpu|tpu> <fp32|fp16|int8>" per line, e.g. "redwood_640_p60_int8 tpu int8".
# Each sustained run is ten back-to-back 30 s calls, with the thermal status, skin, battery, and TPU temperatures, the TPU
# cooling level, and CPU/GPU frequencies read between calls, then a 5-minute cooldown. Works with macOS's bash 3.2.
# MODELS and RESULTS change the folders (default models/ and results/); the distilled students:
#   MODELS=models_distilled RESULTS=results/distilled BENCH=... ./bench.sh
set -euo pipefail
BENCH=${BENCH:?set BENCH to the prebuilt Android arm64 benchmark_model binary (see README)}
MODELS=${MODELS:-models}
RESULTS=${RESULTS:-results}
DEV=/data/local/tmp
THREADS=4

flags() {  # benchmark_model flags for a path and precision
  case "$1_$2" in
    cpu_fp32 | cpu_int8) echo "--num_threads=$THREADS --use_xnnpack=true" ;;
    cpu_fp16) echo "--num_threads=$THREADS --use_xnnpack=true --xnnpack_force_fp16=true" ;;
    gpu_fp16) echo "--num_threads=$THREADS --use_gpu=true" ;;
    tpu_int8) echo "--num_threads=$THREADS --use_nnapi=true --nnapi_accelerator_name=google-edgetpu" ;;
    *)
      printf 'Unknown setting %q %q\n' "$1" "$2" >&2
      return 1
      ;;
  esac
}

validate_model() {
  local LC_ALL=C
  if [[ ! $1 =~ ^[A-Za-z0-9_][A-Za-z0-9_-]*$ ]]; then
    printf 'Invalid model stem %q\n' "$1" >&2
    exit 1
  fi
  if [[ ! -f $MODELS/$1.tflite || -L $MODELS/$1.tflite ]]; then
    printf 'Expected a regular model file at %s/%s.tflite\n' "$MODELS" "$1" >&2
    exit 1
  fi
}

bench() {  # bench <file stem> <path> <precision> [more flags]; adb -n keeps it from reading the short list on stdin
  local cache=""
  if [[ $2 == tpu || $2 == gpu ]]; then  # compile once: NNAPI / GPU delegate cache, keyed by the model file's checksum
    cache="--delegate_serialize_dir=$DEV/cache --delegate_serialize_token=$1_$(cksum <"$MODELS/$1.tflite" | cut -d' ' -f1)"
  fi
  adb shell -n "$DEV/benchmark_model --graph=$DEV/$1.tflite $(flags "$2" "$3") $cache ${4:-}"
}

bench_retry() {  # bench, retried up to twice on NNAPI's *_TRANSIENT errors; prints the last attempt's output
  local out attempt
  for attempt in 1 2 3; do
    out=$(bench "$@" 2>&1) || true
    echo "$out" | grep -q TRANSIENT || break
    echo "transient NNAPI error, retry $attempt" >&2
  done
  echo "$out"
}

state() {  # thermal status, skin, battery, and TPU temperatures, TPU cooling level, CPU (A55, A76, X1) and GPU frequencies
  thermal=$(adb shell -n dumpsys thermalservice)
  # live readings only: the dump's earlier "Cached temperatures" only change when the thermal status does
  live=$(echo "$thermal" | sed -n '/Current temperatures from HAL/,$p')
  echo "thermal: $(echo "$thermal" | grep -m1 'Thermal Status' || echo NA)"
  echo "skin: $(echo "$live" | grep -m1 'Temperature{.*mType=3,' || echo NA)"
  echo "battery: $(echo "$live" | grep -m1 'Temperature{.*mType=2,' || echo NA)"
  echo "tpu: $(echo "$live" | grep -m1 'Temperature{.*mType=9,' || echo NA)"                 # Tensor TPU temperature
  echo "tpu_cooling: $(echo "$live" | grep -m1 'CoolingDevice{.*mName=tpu_cooling' || echo NA)"  # > 0: TPU clock capped
  for cpu in 0 4 6; do
    echo "cpu${cpu}_khz: $(adb shell -n cat /sys/devices/system/cpu/cpu$cpu/cpufreq/scaling_cur_freq 2>/dev/null || echo NA)"
  done
  echo "gpu_khz: $(adb shell -n cat /sys/devices/platform/1c500000.mali/cur_freq 2>/dev/null || echo NA)"
}

if [[ ! -f $BENCH || ! -r $BENCH || ! -d $MODELS || -L $MODELS ]]; then
  printf 'Use a readable BENCH file and a local models directory.\n' >&2
  exit 1
fi

mkdir -p "$RESULTS/raw/sustained"
adb push "$BENCH" $DEV/benchmark_model >/dev/null
adb shell -n chmod +x $DEV/benchmark_model
adb shell -n mkdir -p $DEV/cache
adb shell -n getprop ro.build.fingerprint >"$RESULTS/raw/device.txt"

if [[ ${1:-} == sustained ]]; then
  while read -r stem path precision; do
    [[ -z $stem || $stem == \#* ]] && continue
    validate_model "$stem"
    flags "$path" "$precision" >/dev/null
    log=$RESULTS/raw/sustained/${stem}__${path}_${precision}.txt
    echo "=== $(date) sustained $stem $path $precision"
    adb push "$MODELS/$stem.tflite" $DEV/ >/dev/null
    : >"$log"
    for window in 1 2 3 4 5 6 7 8 9 10; do
      {
        echo "=== window $window start $(date +%s)"
        state
        bench_retry "$stem" "$path" "$precision" "--min_secs=30 --max_secs=30"
        state
      } >>"$log" 2>&1
    done
    sleep 300
  done <"${2:?give the short list file}"
  exit 0
fi

for model in "$MODELS"/*.tflite; do
  stem=${model##*/}
  stem=${stem%.tflite}
  case $stem in
    *_fp32) settings="cpu:fp32 cpu:fp16 gpu:fp16" ;;
    *_int8) settings="cpu:int8 tpu:int8" ;;
    *) continue ;;
  esac
  validate_model "$stem"
  pushed=0
  for setting in $settings; do
    path=${setting%:*} precision=${setting#*:}
    log=$RESULTS/raw/${stem}__${path}_${precision}.txt
    grep -qs 'Inference timings in us' "$log" && continue  # completed
    if [[ $pushed == 0 ]]; then
      adb push "$model" $DEV/ >/dev/null
      pushed=1
    fi
    echo "=== $(date) $stem $path $precision"
    bench_retry "$stem" "$path" "$precision" >"$log"
    grep -qs 'Inference timings in us' "$log" || echo "benchmark_model failed (see $log)"
  done
done
