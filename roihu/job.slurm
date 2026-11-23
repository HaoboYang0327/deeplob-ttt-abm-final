#!/bin/bash
# Resources and dependencies are supplied by scripts.final_seed1337 submit.
set -euo pipefail
PROJECT_ROOT=${PROJECT_ROOT:-/scratch/project_2022841/deeplob_ttt}
cd "${PROJECT_ROOT}"
export ROIHU_USE_GPU=1
export ROIHU_PYTORCH_MODULE=python-pytorch/2.10
source roihu/runtime.sh
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0
export APPTAINERENV_NVIDIA_TF32_OVERRIDE=0
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export APPTAINERENV_TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
# Keep the same single-GPU FP32 and sequential streaming protocol as history.
roihu_python -m scripts.final_seed1337 "$@"
