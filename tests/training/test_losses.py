"""Tests for the combined training loss."""

from __future__ import annotations

import torch

from src.training.losses import MultiSignalCombinedLoss








def test_multi_signal_combined_loss_returns_four_aux_components() -> None:
    """Multi-signal combined loss should expose four detached aux losses."""
    criterion = MultiSignalCombinedLoss()
    logits_main = torch.randn(4, 3, requires_grad=True)
    logits_aux_list = [
        torch.randn(4, 3, requires_grad=True)
        for _ in range(4)
    ]
    y_main = torch.tensor([0, 1, 2, 1])
    y_aux_tuple = (
        torch.tensor([2, 1, 0, 1]),
        torch.tensor([1, 1, 2, 0]),
        torch.tensor([0, 2, 1, 1]),
        torch.tensor([1, 0, 2, 2]),
    )

    loss_total, loss_main, aux_losses = criterion(
        logits_main,
        logits_aux_list,
        y_main,
        y_aux_tuple,
    )
    loss_total.backward()

    assert loss_total.ndim == 0
    assert loss_total.requires_grad
    assert not loss_main.requires_grad
    assert len(aux_losses) == 4
    assert all(not loss_aux.requires_grad for loss_aux in aux_losses)
    assert logits_main.grad is not None
    assert all(logits_aux.grad is not None for logits_aux in logits_aux_list)


def test_multi_signal_combined_loss_supports_variable_task_counts() -> None:
    """The multi-signal loss should support smaller active bundles."""
    criterion = MultiSignalCombinedLoss(lambda_aux=(0.6, 0.4))
    logits_main = torch.randn(4, 3, requires_grad=True)
    logits_aux_list = [
        torch.randn(4, 3, requires_grad=True)
        for _ in range(2)
    ]
    y_main = torch.tensor([0, 1, 2, 1])
    y_aux_tuple = (
        torch.tensor([2, 1, 0, 1]),
        torch.tensor([1, 1, 2, 0]),
    )

    loss_total, _, aux_losses = criterion(
        logits_main,
        logits_aux_list,
        y_main,
        y_aux_tuple,
    )

    assert loss_total.ndim == 0
    assert len(aux_losses) == 2
