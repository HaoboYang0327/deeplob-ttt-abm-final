"""Tests for the combined DeepLOB model."""

from __future__ import annotations

import torch

from src.models.combined import DeepLobWithMultiAux






def test_multi_aux_forward_returns_four_aux_logits() -> None:
    """The multi-aux model should emit one main and four aux logits."""
    model = DeepLobWithMultiAux(window=100)
    logits_main, logits_aux_list = model(torch.randn(2, 1, 100, 40))

    assert logits_main.shape == (2, 3)
    assert len(logits_aux_list) == 4
    for logits_aux in logits_aux_list:
        assert logits_aux.shape == (2, 3)
        assert logits_aux.dtype == torch.float32


def test_multi_aux_only_forward_uses_all_aux_heads() -> None:
    """forward_aux_only should preserve the auxiliary head contract."""
    model = DeepLobWithMultiAux(window=100)
    logits_aux_list = model.forward_aux_only(torch.randn(2, 1, 100, 40))

    assert len(logits_aux_list) == 4
    assert all(logits.shape == (2, 3) for logits in logits_aux_list)
