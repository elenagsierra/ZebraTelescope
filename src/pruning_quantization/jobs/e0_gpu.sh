#!/bin/bash
#SBATCH --job-name=e0_gpu
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=jobs/logs/%x_%j.log
# E0 GPU checks: the MDv1000 models, FP16 and INT8 inference, fine-tuning time on 1 vs 2 GPUs, and QAT under DDP.
# Results go to results/e0/; timing runs print s/step to the log.
# From src/pruning_quantization:  sbatch jobs/e0_gpu.sh
set -euo pipefail
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")  # downloads verify against certifi's CA bundle
export PYTHONUNBUFFERED=1  # log lines appear as they are printed

nvidia-smi
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"
E0="--stage e0 --out results/e0 --eval val_gzcd"
for m in redwood cedar larch sorrel spruce; do
  python run.py --name e0_$m --model $m $E0
done
python run.py --name e0_fp16 --model redwood --quant fp16 $E0
python run.py --name e0_ptq --model redwood --quant int8 --n-calib 8 $E0
TMP=$(mktemp -d)
for b in 8 16; do
  CUDA_VISIBLE_DEVICES=0 python run.py --name e0_time_1gpu_b$b --model redwood --finetune 1 --batch-per-gpu $b --out "$TMP" --no-eval
  torchrun --standalone --nproc-per-node=gpu run.py --name e0_time_2gpu_b$b --model redwood --finetune 1 --batch-per-gpu $b --out "$TMP" --no-eval
done
torchrun --standalone --nproc-per-node=gpu run.py --name e0_qat_ddp --model redwood --quant int8 --qat 1 --n-calib 4 --batch-per-gpu 4 --out "$TMP" --no-eval
rm -rf "$TMP"
