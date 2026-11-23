"""Tests for multi-signal TTT adaptation."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.mars_dataset import MarsDataset
from src.models.combined import DeepLobWithMultiAux
from src.training.multi_signal_aux_label import MultiSignalAuxLabelGenerator
from src.ttt.multi_signal_adapter import _get_target_state
from src.ttt.multi_signal_adapter import MultiSignalAdapter
from tests.data.helpers import make_mars_dataframe
from tests.data.helpers import write_mars_episode


def _build_loader(root: Path) -> DataLoader:
    """Creates one synthetic loader for multi-signal adaptation tests."""
    write_mars_episode(
        root / "train",
        "episode_000",
        make_mars_dataframe(num_rows=300, depth=10),
    )
    dataset = MarsDataset(
        split_dir=str(root / "train"),
        depth=10,
        window=100,
        horizon=50,
        return_micro_meta=True,
    )
    return DataLoader(dataset, batch_size=2, shuffle=False)


def test_target_state_supports_bn_aux_heads() -> None:
    """Target snapshots should include BatchNorm and auxiliary head params."""
    model = DeepLobWithMultiAux(window=100)

    state = _get_target_state(model, "bn_aux_heads")

    assert state
    assert any(key.startswith("aux_heads.") for key in state)
    assert any("backbone." in key for key in state)


def test_adapter_supports_multi_signal_targets_in_eval_mode(
    workspace_tmp_path: Path,
    monkeypatch,
) -> None:
    """The multi-signal adapter should keep eval mode and disable cuDNN."""
    loader = _build_loader(workspace_tmp_path / "mars")
    aux_gen = MultiSignalAuxLabelGenerator(
        prefix_len=80,
        volume_scale_k=2000.0,
    ).fit(loader)
    x, _, meta = next(iter(loader))

    for adapt_target in (
        "bn_inception",
        "bn_aux_heads",
        "bn_inception_aux_heads",
    ):
        model = DeepLobWithMultiAux(window=100)
        model.eval()
        calls: list[bool] = []

        @contextmanager
        def fake_cudnn_flags(*, enabled: bool):
            calls.append(enabled)
            yield

        monkeypatch.setattr(torch.backends.cudnn, "flags", fake_cudnn_flags)

        adapter = MultiSignalAdapter(
            model=model,
            aux_gen=aux_gen,
            adapt_target=adapt_target,
            adapt_steps=1,
            device="cpu",
        )
        result = adapter.adapt(x, meta, learning_rate=1e-4)

        assert result.n_steps == 1
        assert len(result.task_losses_before) == 4
        assert calls == [False]
        assert not model.training
        assert all(
            not module.training
            for module in model.backbone.modules()
            if isinstance(module, nn.BatchNorm2d)
        )


