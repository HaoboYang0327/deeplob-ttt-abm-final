"""Evaluation metrics for baseline classification tasks."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score


def _coerce_labels(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Converts user inputs into validated 1D numpy arrays."""
    y_true_array = np.asarray(y_true).reshape(-1)
    y_pred_array = np.asarray(y_pred).reshape(-1)
    if y_true_array.size == 0 or y_pred_array.size == 0:
        raise ValueError("Metric inputs must be non-empty.")
    if y_true_array.shape[0] != y_pred_array.shape[0]:
        raise ValueError("Metric inputs must have the same length.")
    return y_true_array, y_pred_array


def compute_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Computes top-1 accuracy.

    Args:
        y_true: Ground-truth integer labels, shape (N,).
        y_pred: Predicted integer labels, shape (N,).

    Returns:
        Accuracy as a float in [0, 1].

    Raises:
        ValueError: If arrays have different lengths or are empty.
    """
    y_true_array, y_pred_array = _coerce_labels(y_true, y_pred)
    return float(np.mean(y_true_array == y_pred_array))


def compute_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Computes macro-averaged F1 score.

    Args:
        y_true: Ground-truth integer labels, shape (N,).
        y_pred: Predicted integer labels, shape (N,).

    Returns:
        Macro F1 score as a float in [0, 1].

    Raises:
        ValueError: If arrays have different lengths or are empty.
    """
    y_true_array, y_pred_array = _coerce_labels(y_true, y_pred)
    return float(
        f1_score(
            y_true_array,
            y_pred_array,
            average="macro",
            zero_division=0,
        )
    )


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Returns 1-based average ranks with stable tie handling."""
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.shape[0], dtype=np.float64)

    start = 0
    while start < sorted_values.shape[0]:
        end = start + 1
        while (
            end < sorted_values.shape[0]
            and sorted_values[end] == sorted_values[start]
        ):
            end += 1
        average_rank = 0.5 * (start + end - 1) + 1.0
        ranks[order[start:end]] = average_rank
        start = end
    return ranks


def compute_spearman_correlation(
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    """Computes Spearman's rank correlation coefficient.

    Returns NaN when either input is constant, because the coefficient is
    undefined in that case.
    """
    x_array, y_array = _coerce_labels(x, y)
    x_ranks = _average_ranks(x_array.astype(np.float64, copy=False))
    y_ranks = _average_ranks(y_array.astype(np.float64, copy=False))

    x_centered = x_ranks - x_ranks.mean()
    y_centered = y_ranks - y_ranks.mean()
    denominator = float(
        np.linalg.norm(x_centered) * np.linalg.norm(y_centered)
    )
    if denominator <= np.finfo(np.float64).eps:
        return float("nan")
    return float(np.dot(x_centered, y_centered) / denominator)


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int = 3,
) -> np.ndarray:
    """Computes the (n_classes x n_classes) confusion matrix.

    Args:
        y_true: Ground-truth integer labels, shape (N,).
        y_pred: Predicted integer labels, shape (N,).
        n_classes: Number of classes. Default 3.

    Returns:
        Integer confusion matrix of shape (n_classes, n_classes).

    Raises:
        ValueError: If arrays have different lengths or are empty.
    """
    y_true_array, y_pred_array = _coerce_labels(y_true, y_pred)
    return confusion_matrix(
        y_true_array,
        y_pred_array,
        labels=list(range(n_classes)),
    )
