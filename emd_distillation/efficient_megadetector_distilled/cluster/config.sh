# Edit these for your account, then: bash cluster/submit.sh
WORK=$HOME/scratch/efficient_megadetector_distilled_work   # data, weights, runs, results (~15 GB): lab scratch, not home
SMOKE=0                        # 1 = tiny end-to-end check first (separate *_smoke folders), 0 = full study

GPU_PARTITION="your_gpu_partition"   # or your lab's partition with the nodes you listed (check: sinfo -s)
CPU_PARTITION=mit_normal       # for the download step (no GPU needed)
ACCOUNT=""                     # set if your partition needs -A <account>
GPU_GRES=gpu:1            # one A100 per job; gpu:1 = any free GPU (see: sinfo -p <part> -O Gres)
NODELIST=""                    # pin the GPU jobs to node(s), "" = any node

CPUS_PER_GPU=4
MEM_PER_GPU=64G
WORKERS=3                      # dataloader workers per job (CPUS_PER_GPU - 1)
CACHE=ram                      # keep decoded training images in RAM (~8 GB) so 4 CPUs keep the GPU busy; "none" to disable
MAX_PARALLEL=8                 # training runs at the same time (16 total); raise it if the GPUs are free

EPOCHS=25                      # 25 cuts training roughly in half (all 16 runs and all data kept)
TFLITE_EVAL_N=200              # test images per set for scoring the .tflite files (500 = more precise, slower)
LITERT_VARIANTS=litert_fp32,litert_int8   # add litert_w8a32 for dynamic INT8 too
BATCH=32                       # fits a 48-80 GB GPU with the teacher; use 16 on 24 GB GPUs
CONDA_ENV=mdkd-litert
