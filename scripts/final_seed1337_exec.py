"""Execute an unchanged experiment module with V100-compatible FP32 policy."""

from __future__ import annotations

import json
import os
from pathlib import Path
import runpy
import sys

import torch


def configure_precision() -> dict:
    """Disable TF32, which the historical V100 hardware could not execute."""
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "torch_version": torch.__version__,
    }


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in (
        "scripts.train_abm_multisignal", "scripts.infer_abm_multisignal_ttt",
    ):
        raise SystemExit("Provide the frozen training or inference module.")
    module = sys.argv[1]
    sys.argv = [module, *sys.argv[2:]]
    precision = configure_precision()
    if "--out-dir" in sys.argv:
        out = Path(sys.argv[sys.argv.index("--out-dir") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "precision.json").write_text(json.dumps(precision, indent=2) + "\n")
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
