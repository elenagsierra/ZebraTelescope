 #!/usr/bin/env bash
# On-device benchmark of the exported students (and anything else in a folder of .tflite files) on a Pixel 6.
#
#   tools/pixel6_benchmark.sh <folder with .tflite files> [out folder] [threads]
#
# For every model and delegate (CPU with N threads, GPU, NNAPI = Tensor TPU/DSP) it runs TFLite's benchmark_model
# for $SECS seconds and, at the same time, samples the battery current and voltage. Then:
#   python -m mdkd.benchmark --pixel-logs <out folder>
# gives latency, FPS, peak memory, active power and energy per image (power minus the idle baseline x latency).
#
# For meaningful power numbers the phone must run on battery: connect adb over Wi-Fi (adb tcpip 5555;
# adb connect <phone-ip>:5555), unplug the USB cable, turn the screen off, and keep the phone at room temperature.
# The script waits $COOL seconds between runs so thermal throttling does not penalise later models.
set -euo pipefail

MODELS=${1:?usage: pixel6_benchmark.sh <folder with .tflite files> [out] [threads]}
OUT=${2:-pixel6_logs}
THREADS=${3:-4}
SECS=${SECS:-30}
COOL=${COOL:-60}
DELEGATES=${DELEGATES:-"cpu gpu nnapi"}
BIN_URL=https://storage.googleapis.com/tensorflow-nightly-public/prod/tensorflow/release/lite/tools/nightly/latest/android_aarch64_benchmark_model
BAT=/sys/class/power_supply/battery
DEV=/data/local/tmp

mkdir -p "$OUT"
[ -f benchmark_model ] || curl -fL -o benchmark_model "$BIN_URL"
adb push benchmark_model $DEV/ >/dev/null
adb shell chmod +x $DEV/benchmark_model
adb shell getprop ro.product.model | tee "$OUT/device.txt"

sample_power() {  # sample_power <csv> : t,current_now (uA),voltage_now (uV) every 0.5 s, on the phone
  adb shell "while true; do echo \$(date +%s),\$(cat $BAT/current_now),\$(cat $BAT/voltage_now); sleep 0.5; done" \
    > "$1" 2>/dev/null &
  echo $!
}

echo "idle baseline (${SECS}s)"
PID=$(sample_power "$OUT/idle.power.csv"); sleep "$SECS"; kill "$PID" 2>/dev/null || true

for f in "$MODELS"/*.tflite; do
  name=$(basename "$f" .tflite)
  adb push "$f" "$DEV/$name.tflite" >/dev/null
  for d in $DELEGATES; do
    case $d in
      cpu) flags="--num_threads=$THREADS" ;;
      gpu) flags="--use_gpu=true" ;;
      nnapi) flags="--use_nnapi=true" ;;
    esac
    echo "$name / $d"
    PID=$(sample_power "$OUT/${name}__${d}.power.csv")
    adb shell $DEV/benchmark_model --graph=$DEV/$name.tflite $flags --warmup_runs=10 --num_runs=50 \
      --min_secs="$SECS" --max_secs=$((SECS + 30)) --report_peak_memory_footprint=true \
      > "$OUT/${name}__${d}.log" 2>&1 || echo "  failed (see log)"
    kill "$PID" 2>/dev/null || true
    sleep "$COOL"
  done
  adb shell rm -f "$DEV/$name.tflite"
done
echo "done: python -m mdkd.benchmark --pixel-logs $OUT"
