"""Tests for the classification head module."""

from __future__ import annotations

import torch

from src.models.heads import ClassificationHead


def test_classification_head_output_shape() -> None:
    """The head should map embeddings to class logits."""
    head = ClassificationHead(in_features=64, num_classes=3)
    output = head(torch.randn(4, 64))
    assert output.shape == (4, 3)


def test_classification_head_arbitrary_classes() -> None:
    """The head should support non-default class counts."""
    head = ClassificationHead(in_features=128, num_classes=5)
    output = head(torch.randn(3, 128))
    assert output.shape == (3, 5)
