"""Tests for training metrics."""

from __future__ import annotations

import numpy as np
import pytest

from src.training.metrics import compute_accuracy
from src.training.metrics import compute_confusion_matrix
from src.training.metrics import compute_macro_f1
from src.training.metrics import compute_spearman_correlation


def test_accuracy_perfect() -> None:
    """Perfect predictions should yield 1.0 accuracy."""
    labels = np.array([0, 1, 2])
    assert compute_accuracy(labels, labels) == pytest.approx(1.0)


def test_accuracy_all_wrong() -> None:
    """A full mismatch should yield 0.0 accuracy."""
    assert compute_accuracy([0, 1, 2], [1, 2, 0]) == pytest.approx(0.0)


def test_macro_f1_balanced() -> None:
    """Macro-F1 should stay within the valid probability range."""
    score = compute_macro_f1([0, 1, 2], [0, 2, 1])
    assert 0.0 <= score <= 1.0


def test_confusion_matrix_shape() -> None:
    """Confusion matrix should keep the fixed class dimensions."""
    matrix = compute_confusion_matrix([0, 1, 2], [0, 2, 1])
    assert matrix.shape == (3, 3)


def test_metrics_raise_on_empty() -> None:
    """All metric helpers should reject empty inputs."""
    with pytest.raises(ValueError):
        compute_accuracy([], [])
    with pytest.raises(ValueError):
        compute_macro_f1([], [])
    with pytest.raises(ValueError):
        compute_confusion_matrix([], [])


def test_spearman_correlation_detects_monotonic_relationships() -> None:
    """Spearman correlation should match monotonic label relationships."""
    assert compute_spearman_correlation([0, 1, 2], [10, 20, 30]) == pytest.approx(1.0)
    assert compute_spearman_correlation([0, 1, 2], [30, 20, 10]) == pytest.approx(-1.0)


def test_spearman_correlation_returns_nan_for_constant_input() -> None:
    """Spearman correlation is undefined when one side is constant."""
    score = compute_spearman_correlation([0, 1, 2], [1, 1, 1])
    assert np.isnan(score)
