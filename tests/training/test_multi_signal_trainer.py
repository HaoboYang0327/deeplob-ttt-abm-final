"""Tests for the multi-signal trainer."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.mars_dataset import MarsDataset
from src.models.combined import DeepLobWithMultiAux
from src.training.multi_signal_aux_label import MultiSignalAuxLabelGenerator
from src.training.trainer import MultiSignalTrainer
from tests.data.helpers import make_mars_dataframe
from tests.data.helpers import write_mars_episode


def _build_loader(
    split_dir: Path,
    batch_size: int,
) -> DataLoader:
    """Builds one synthetic loader with metadata enabled."""
    dataset = MarsDataset(
        split_dir=str(split_dir),
        depth=10,
        window=100,
        horizon=50,
        return_micro_meta=True,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def test_multi_signal_trainer_one_epoch_saves_checkpoint(
    workspace_tmp_path: Path,
) -> None:
    """A one-epoch multi-signal training run should save the best checkpoint."""
    train_dir = workspace_tmp_path / "mars" / "train"
    val_dir = workspace_tmp_path / "mars" / "val"
    write_mars_episode(
        train_dir,
        "episode_000",
        make_mars_dataframe(num_rows=300, depth=10),
    )
    write_mars_episode(
        val_dir,
        "episode_000",
        make_mars_dataframe(num_rows=300, depth=10, price_shift=25.0),
    )

    train_loader = _build_loader(train_dir, batch_size=16)
    val_loader = _build_loader(val_dir, batch_size=16)
    aux_gen = MultiSignalAuxLabelGenerator(
        prefix_len=80,
        volume_scale_k=2000.0,
    ).fit(train_loader)
    trainer = MultiSignalTrainer(
        model=DeepLobWithMultiAux(window=100),
        train_loader=train_loader,
        val_loader=val_loader,
        aux_gen=aux_gen,
        checkpoint_dir=str(workspace_tmp_path / "checkpoints"),
        max_epochs=1,
        device="cpu",
    )

    results = trainer.run()

    assert results["best_epoch"] == 1
    assert (
        workspace_tmp_path / "checkpoints" / "best_checkpoint.pt"
    ).is_file()


