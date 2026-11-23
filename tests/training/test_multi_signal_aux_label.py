"""Tests for the multi-signal auxiliary label generator."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset

from src.training.multi_signal_aux_label import MultiSignalAuxLabelGenerator


def _make_scaled_window(
    bid_level_1: list[float],
    ask_level_1: list[float],
    depth: int = 10,
    volume_scale_k: float = 10.0,
) -> torch.Tensor:
    """Creates one synthetic feature window with controlled OFI dynamics."""
    bid = np.zeros((len(bid_level_1), depth), dtype=np.float32)
    ask = np.zeros((len(ask_level_1), depth), dtype=np.float32)
    bid[:, 0] = np.asarray(bid_level_1, dtype=np.float32)
    ask[:, 0] = np.asarray(ask_level_1, dtype=np.float32)

    scaled_bid = 1.0 - np.exp(-bid / volume_scale_k)
    scaled_ask = 1.0 - np.exp(-ask / volume_scale_k)
    features = np.concatenate(
        [
            np.zeros((len(bid_level_1), depth), dtype=np.float32),
            scaled_bid.astype(np.float32),
            np.zeros((len(ask_level_1), depth), dtype=np.float32),
            scaled_ask.astype(np.float32),
        ],
        axis=1,
    )
    return torch.from_numpy(features).unsqueeze(0)


def _make_meta_window(
    qi: list[float],
    bid_size_raw: list[float],
    ask_size_raw: list[float],
    bid_price_raw: list[float],
    ask_price_raw: list[float],
) -> torch.Tensor:
    """Creates one synthetic metadata window with 7 channels."""
    window_len = len(qi)
    microprice = np.linspace(100.0, 100.0, window_len, dtype=np.float32)
    spread = np.linspace(0.01, 0.01, window_len, dtype=np.float32)
    meta = np.stack(
        [
            microprice,
            spread,
            np.asarray(qi, dtype=np.float32),
            np.asarray(bid_size_raw, dtype=np.float32),
            np.asarray(ask_size_raw, dtype=np.float32),
            np.asarray(bid_price_raw, dtype=np.float32),
            np.asarray(ask_price_raw, dtype=np.float32),
        ],
        axis=1,
    )
    return torch.from_numpy(meta)


def _make_loader() -> DataLoader:
    """Builds a small loader with varied multi-signal labels."""
    window_len = 24
    windows = torch.stack(
        [
            _make_scaled_window(
                [0, 0, 1, 2] + [6] * (window_len - 4),
                [0, 0, 0, 0] + [1] * (window_len - 4),
            ),
            _make_scaled_window(
                [0, 0, 0, 0] + [1] * (window_len - 4),
                [0, 0, 1, 2] + [6] * (window_len - 4),
            ),
            _make_scaled_window(
                [0, 0, 1, 1] + [2] * (window_len - 4),
                [0, 0, 1, 1] + [2] * (window_len - 4),
            ),
        ],
        dim=0,
    )
    labels = torch.tensor([2, 0, 1], dtype=torch.int64)
    meta = torch.stack(
        [
            _make_meta_window(
                qi=[0.0] * 4 + [0.1] * 10 + [0.3] * 10,
                bid_size_raw=[10.0, 10.0, 10.0, 10.0] + [8.0] * 10 + [2.0] * 10,
                ask_size_raw=[10.0, 10.0, 10.0, 10.0] + [9.0] * 10 + [9.0] * 10,
                bid_price_raw=[100.0, 100.0, 100.0, 100.0]
                + [100.0 + 0.01 * step for step in range(20)],
                ask_price_raw=[100.01, 100.01, 100.01, 100.01]
                + [100.01 + 0.01 * step for step in range(20)],
            ),
            _make_meta_window(
                qi=[0.0] * 4 + [0.3] * 10 + [0.1] * 10,
                bid_size_raw=[10.0, 10.0, 10.0, 10.0] + [9.0] * 10 + [9.0] * 10,
                ask_size_raw=[10.0, 10.0, 10.0, 10.0] + [8.0] * 10 + [2.0] * 10,
                bid_price_raw=[100.3, 100.3, 100.3, 100.3]
                + [100.3 - 0.01 * step for step in range(20)],
                ask_price_raw=[100.31, 100.31, 100.31, 100.31]
                + [100.31 - 0.01 * step for step in range(20)],
            ),
            _make_meta_window(
                qi=[0.0] * 4 + [0.2] * 10 + [0.2] * 10,
                bid_size_raw=[10.0, 10.0, 10.0, 10.0] + [7.0] * 20,
                ask_size_raw=[10.0, 10.0, 10.0, 10.0] + [7.0] * 20,
                bid_price_raw=[100.6] * window_len,
                ask_price_raw=[100.61] * window_len,
            ),
        ],
        dim=0,
    )
    return DataLoader(
        TensorDataset(windows, labels, meta),
        batch_size=3,
        shuffle=False,
    )


def test_generate_returns_expected_vnext_labels() -> None:
    """The generator should emit the v_next task labels in order."""
    generator = MultiSignalAuxLabelGenerator(
        prefix_len=4,
        ofi_neutral_quantile=0.0,
        depletion_neutral_quantile=0.0,
        quote_revision_neutral_quantile=0.0,
    ).fit(_make_loader())
    batch = next(iter(_make_loader()))

    labels = generator.generate(batch[0], batch[2])

    assert len(labels) == 4
    assert labels[1].tolist() == [2, 0, 1]
    assert labels[2].tolist() == [2, 0, 1]
    assert labels[3].tolist() == [2, 0, 1]


def test_generate_masked_input_zeros_only_suffix() -> None:
    """The masked auxiliary input should preserve only the prefix."""
    generator = MultiSignalAuxLabelGenerator(
        prefix_len=4,
        ofi_neutral_quantile=0.0,
        depletion_neutral_quantile=0.0,
        quote_revision_neutral_quantile=0.0,
    ).fit(_make_loader())
    x_batch = next(iter(_make_loader()))[0]

    masked = generator.generate_masked_input(x_batch)

    assert torch.equal(masked[:, :, :4, :], x_batch[:, :, :4, :])
    assert torch.count_nonzero(masked[:, :, 4:, :]) == 0


def test_audit_loader_reports_vnext_task_balance() -> None:
    """audit_loader should summarize class balance for the new tasks."""
    generator = MultiSignalAuxLabelGenerator(
        prefix_len=4,
        ofi_neutral_quantile=0.0,
        depletion_neutral_quantile=0.0,
        quote_revision_neutral_quantile=0.0,
    ).fit(_make_loader())

    audit = generator.audit_loader(_make_loader())

    assert audit["n_samples"] == 3
    assert set(audit).issuperset(
        {"ofi", "depletion", "quote_revision", "pressure_persistence"}
    )
    assert audit["depletion"]["counts"] == [1, 1, 1]
    assert audit["quote_revision"]["counts"] == [1, 1, 1]
    assert audit["pressure_persistence"]["counts"] == [1, 1, 1]


def test_generate_requires_pressure_suffix_of_at_least_20_steps() -> None:
    """pressure_persistence should reject windows with too-short suffixes."""
    generator = MultiSignalAuxLabelGenerator(
        prefix_len=4,
        ofi_neutral_quantile=0.0,
        depletion_neutral_quantile=0.0,
        quote_revision_neutral_quantile=0.0,
    ).fit(_make_loader())
    x = torch.zeros((1, 1, 23, 40), dtype=torch.float32)
    meta = torch.zeros((1, 23, 7), dtype=torch.float32)

    with pytest.raises(ValueError, match="suffix length >= 20"):
        generator.generate(x, meta)


