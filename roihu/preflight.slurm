#!/usr/bin/env bash
#SBATCH --job-name=abm-final-preflight
#SBATCH --account=project_2022841
#SBATCH --partition=gputest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:gh200:1
#SBATCH --mem=32G
#SBATCH --time=00:15:00

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/scratch/project_2022841/deeplob_ttt}
export ROIHU_USE_GPU=1
export ROIHU_PYTORCH_MODULE=python-pytorch/2.10
source "${PROJECT_ROOT}/roihu/runtime.sh"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export ROIHU_PREFLIGHT_JSON=${ROIHU_PREFLIGHT_JSON:-/scratch/project_2022841/deeplob_ttt_outputs/historical_seed1337_protocol_preflight/preflight.json}
# Match the historical V100's effective FP32 arithmetic on GH200. Pass the
# override explicitly into Apptainer as well as to the host process.
export NVIDIA_TF32_OVERRIDE=0
export APPTAINERENV_NVIDIA_TF32_OVERRIDE=0
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export APPTAINERENV_TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0

roihu_python - <<'PY'
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile

import torch
import torch.nn.functional as F

from scripts.train_abm_multisignal import _load_resume_weights, _set_global_seed
from src.models.combined import DeepLobWithMultiAux
from src.training.multi_signal_bundle import LEGACY_TASK_NAMES
from src.ttt.infer_multisignal import load_multisignal_model

versions = {
    name: importlib.import_module(name).__version__
    for name in ("torch", "numpy", "pandas", "scipy", "sklearn", "pyarrow")
}
assert platform.machine() == "aarch64", platform.machine()
assert torch.cuda.is_available(), "CUDA is unavailable in the Slurm allocation"
assert torch.cuda.device_count() == 1, torch.cuda.device_count()
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
assert os.environ.get("NVIDIA_TF32_OVERRIDE") == "0"
assert not torch.backends.cuda.matmul.allow_tf32
assert not torch.backends.cudnn.allow_tf32
_set_global_seed(1337)
device = torch.device("cuda:0")
model = DeepLobWithMultiAux().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
x = torch.randn(2, 1, 100, 40, device=device)
y = torch.tensor([0, 2], device=device)
masked = x.clone()
masked[:, :, 80:, :] = 0
model.train()
main, _ = model(x)
aux = model.forward_aux_only(masked)
weights = (0.15, 0.35, 0.30, 0.20)
loss = F.cross_entropy(main, y) + sum(
    weight * F.cross_entropy(logits, y)
    for weight, logits in zip(weights, aux, strict=True)
)
assert torch.isfinite(loss), loss
loss.backward()
assert all(
    torch.isfinite(parameter.grad).all().item()
    for parameter in model.parameters()
    if parameter.grad is not None
)
optimizer.step()
optimizer.zero_grad(set_to_none=True)

# The adaptation path backpropagates through an eval-mode LSTM with cuDNN off.
model.eval()
with torch.backends.cudnn.flags(enabled=False):
    adaptation_loss = sum(
        F.cross_entropy(logits, y)
        for logits in model.forward_aux_only(masked)
    )
    adaptation_loss.backward()
assert torch.isfinite(adaptation_loss), adaptation_loss

# Exercise both inference and fine-tuning readers under PyTorch's safe-load
# default using the same tensor/primitive payload written by the real trainer.
with tempfile.TemporaryDirectory(prefix="abm_roihu_preflight_") as temporary:
    checkpoint = Path(temporary) / "checkpoint.pt"
    torch.save(
        {
            "epoch": 1,
            "model_state_dict": model.state_dict(),
            "val_f1": 0.5,
            "task_bundle_id": "legacy_vnext",
            "active_task_names": list(LEGACY_TASK_NAMES),
            "n_aux_tasks": 4,
        },
        checkpoint,
    )
    torch.load(checkpoint, map_location="cpu", weights_only=True)
    loaded = load_multisignal_model(str(checkpoint), 100, device)
    resume = _load_resume_weights(
        DeepLobWithMultiAux().to(device),
        str(checkpoint),
        str(device),
        target_task_names=LEGACY_TASK_NAMES,
    )
    with torch.no_grad():
        reloaded_main, _ = loaded(x)
    assert torch.isfinite(reloaded_main).all().item()

torch.cuda.synchronize()
payload = {
    "status": "passed",
    "seed": 1337,
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "hostname": platform.node(),
    "architecture": platform.machine(),
    "python": sys.version,
    "python_executable": sys.executable,
    "versions": versions,
    "pytorch_module": os.environ.get("ROIHU_PYTORCH_MODULE"),
    "container": os.environ.get("ROIHU_IMAGE"),
    "cuda_runtime": torch.version.cuda,
    "cudnn_version": torch.backends.cudnn.version(),
    "torch_precision": {
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "torch_allow_tf32_cublas_override": os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    },
    "cuda_device_count": torch.cuda.device_count(),
    "cuda_device_name": torch.cuda.get_device_name(0),
    "training_loss": loss.item(),
    "adaptation_loss": adaptation_loss.item(),
    "resume_loaded_key_count": resume["loaded_key_count"],
    "checks": [
        "dependency_imports",
        "cuda_single_device",
        "tf32_disabled_in_torch_and_environment",
        "full_and_masked_forward_backward",
        "eval_lstm_backward_without_cudnn",
        "weights_only_checkpoint_load",
        "repository_inference_checkpoint_load",
        "repository_finetune_checkpoint_load",
    ],
}
output = Path(os.environ["ROIHU_PREFLIGHT_JSON"])
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload, indent=2))
PY
