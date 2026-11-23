"""Shared parameter helpers retained for multi-signal TTT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F





# ---------------------------------------------------------------------------
# Parameter extraction helpers
# ---------------------------------------------------------------------------




def _get_inception_named_params(
    model: nn.Module,
) -> List[Tuple[str, nn.Parameter]]:
    """Returns all named learnable parameters from backbone.inception."""
    return [
        (f"backbone.inception.{name}", param)
        for name, param in model.backbone.inception.named_parameters()
    ]


def _get_bn_named_params(
    model: nn.Module,
) -> List[Tuple[str, nn.Parameter]]:
    """Returns all named BatchNorm2d affine parameters from backbone."""
    named_params = dict(model.backbone.named_parameters())
    params: List[Tuple[str, nn.Parameter]] = []
    for name, module in model.backbone.named_modules():
        if not isinstance(module, nn.BatchNorm2d):
            continue
        if module.weight is not None:
            params.append((f"backbone.{name}.weight", named_params[f"{name}.weight"]))
        if module.bias is not None:
            params.append((f"backbone.{name}.bias", named_params[f"{name}.bias"]))
    return params


def _dedupe_named_params(
    named_params: List[Tuple[str, nn.Parameter]],
) -> List[Tuple[str, nn.Parameter]]:
    """Deduplicates named params while preserving their first-seen order."""
    deduped: dict[str, nn.Parameter] = {}
    for name, param in named_params:
        deduped.setdefault(name, param)
    return list(deduped.items())






# ---------------------------------------------------------------------------
# State snapshot/restore helpers
# ---------------------------------------------------------------------------




def _restore_target_state(
    model: nn.Module,
    state: Dict[str, torch.Tensor],
) -> None:
    """Overwrites target parameters in-place from a snapshot dict.

    Uses copy_() to preserve the existing parameter object identity
    so that any optimizers referencing those objects remain valid.

    Args:
        model: nn.Module instance.
        state: Snapshot previously returned by _get_target_state().
    """
    named_params = dict(model.named_parameters())
    with torch.no_grad():
        for key, val in state.items():
            if key not in named_params:
                raise KeyError(f"Could not restore unknown parameter {key!r}.")
            named_params[key].copy_(val.to(named_params[key].device))


# ---------------------------------------------------------------------------
# Auxiliary loss helpers
# ---------------------------------------------------------------------------




def _mean_margin(probs: torch.Tensor) -> float:
    """Mean (top-1 prob - top-2 prob) over a batch.

    Args:
        probs: Softmax probabilities of shape (B, C).

    Returns:
        Mean margin as a Python float.
    """
    probs = probs.float()
    top2 = probs.topk(k=min(2, probs.size(-1)), dim=-1).values
    if top2.size(-1) == 1:
        return float(top2[:, 0].mean().item())
    return float((top2[:, 0] - top2[:, 1]).mean().item())


# ---------------------------------------------------------------------------
# LSTMAdapter
# ---------------------------------------------------------------------------


