"""Tests for the ABM dataset implementation."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.data import AbmDataset
from src.data.preprocessing import infer_tick_size
from src.data.preprocessing import pick_level_col
from src.data.preprocessing import preprocess_episode
from tests.data.helpers import make_abm_dataframe
from tests.data.helpers import write_abm_episode


_LOCAL_ABM_SPLIT_DIR_CANDIDATES = [
    Path("D:/Projects/lob-abm-simulator-results/test_r0"),
    Path("D:/Projects/lob-abm-simulator/results/test_r0"),
]


def _find_local_abm_split_dir() -> Path | None:
    """Returns the first available local ABM split directory."""
    env_path = os.environ.get("ABM_SAMPLE_SPLIT_DIR")
    if env_path:
        env_dir = Path(env_path)
        if env_dir.is_dir():
            return env_dir

    for candidate in _LOCAL_ABM_SPLIT_DIR_CANDIDATES:
        if candidate.is_dir():
            return candidate
    return None


def test_pick_level_col_resolves_abm_names() -> None:
    """Column resolution should work for ABM naming."""
    dataframe = pd.DataFrame(
        {
            "bid_1_price": [100.0],
            "bid_1_size": [3],
            "ask_1_price": [100.01],
            "ask_1_size": [4],
        }
    )

    assert pick_level_col(dataframe, "bid", "price", 1) == "bid_1_price"
    assert pick_level_col(dataframe, "ask", "size", 1) == "ask_1_size"


def test_abm_preprocess_episode_matches_shared_contract() -> None:
    """ABM snapshots should preprocess into the shared feature contract."""
    dataframe = make_abm_dataframe(num_rows=12, depth=10)

    feats, labels, ofi_steps, micro_meta = preprocess_episode(
        dataframe,
        depth=10,
        horizon=2,
        volume_scale_k=10.0,
    )

    assert feats.shape == (12, 40)
    assert labels.shape == (12,)
    assert ofi_steps.shape == (12,)
    assert micro_meta.shape == (12, 7)
    assert not np.isnan(feats[:, :10]).any()
    assert not np.isnan(feats[:, 20:30]).any()
    assert np.isfinite(micro_meta).all()
    assert np.allclose(micro_meta[:, 3], dataframe["bid_1_size"].to_numpy())
    assert np.allclose(micro_meta[:, 4], dataframe["ask_1_size"].to_numpy())
    assert np.allclose(micro_meta[:, 5], dataframe["bid_1_price"].to_numpy())
    assert np.allclose(micro_meta[:, 6], dataframe["ask_1_price"].to_numpy())


def test_abm_dataset_loads_windows_and_writes_cache(
    workspace_tmp_path: Path,
) -> None:
    """ABM dataset should expose the shared tensor interface."""
    split_dir = workspace_tmp_path / "test_r0"
    write_abm_episode(
        split_dir,
        "episode_000",
        make_abm_dataframe(num_rows=180, depth=10),
    )

    cache_dir = workspace_tmp_path / "cache"
    dataset = AbmDataset(
        split_dir=str(split_dir),
        cache_dir=str(cache_dir),
        limit_episodes=1,
    )

    assert len(dataset) > 0
    x, y_main = dataset[0]
    assert x.shape == (1, 100, 40)
    assert x.dtype == torch.float32
    assert y_main.dtype == torch.int64

    cache_path = cache_dir / "test_r0" / "episode_000.npz"
    assert cache_path.is_file()
    with np.load(cache_path) as cached:
        assert "micro_meta" in cached.files
        assert float(cached["volume_scale_k"]) == pytest.approx(10.0)


def test_abm_dataset_can_return_micro_meta(
    workspace_tmp_path: Path,
) -> None:
    """ABM dataset should optionally return the metadata window."""
    split_dir = workspace_tmp_path / "test_r0"
    write_abm_episode(
        split_dir,
        "episode_000",
        make_abm_dataframe(num_rows=180, depth=10),
    )

    dataset = AbmDataset(
        split_dir=str(split_dir),
        return_micro_meta=True,
    )

    x, y_main, meta = dataset[0]
    assert x.shape == (1, 100, 40)
    assert y_main.dtype == torch.int64
    assert meta.shape == (100, 7)
    assert meta.dtype == torch.float32


def test_abm_dataset_episode_slices_are_disjoint_and_complete(
    workspace_tmp_path: Path,
) -> None:
    """Episode-name subsets should partition a split without overlap."""
    split_dir = workspace_tmp_path / "test_r1"
    episode_names = [f"episode_{index:03d}" for index in range(6)]
    for index, episode_name in enumerate(episode_names):
        write_abm_episode(
            split_dir,
            episode_name,
            make_abm_dataframe(
                num_rows=12,
                depth=2,
                price_shift=10.0 * index,
            ),
        )

    full_dataset = AbmDataset(
        split_dir=str(split_dir),
        depth=2,
        window=4,
        horizon=2,
    )
    train_names = episode_names[:3]
    val_names = episode_names[3:5]
    test_names = episode_names[5:]

    train_dataset = AbmDataset(
        split_dir=str(split_dir),
        episode_names=train_names,
        depth=2,
        window=4,
        horizon=2,
    )
    val_dataset = AbmDataset(
        split_dir=str(split_dir),
        episode_names=val_names,
        depth=2,
        window=4,
        horizon=2,
    )
    test_dataset = AbmDataset(
        split_dir=str(split_dir),
        episode_names=test_names,
        depth=2,
        window=4,
        horizon=2,
    )

    assert set(train_names).isdisjoint(val_names)
    assert set(train_names).isdisjoint(test_names)
    assert set(val_names).isdisjoint(test_names)
    assert len(train_dataset) + len(val_dataset) + len(test_dataset) == len(
        full_dataset
    )
    assert [record.episode_name for record in train_dataset._episodes] == (
        train_names
    )


def test_local_abm_sample_preprocesses_when_available() -> None:
    """The local ABM sample should infer the expected tick size."""
    split_dir = _find_local_abm_split_dir()
    if split_dir is None:
        pytest.skip("Local ABM sample directory is not available.")

    episode_dir = sorted(split_dir.glob("episode_*"))[0]
    dataframe = pd.read_parquet(episode_dir / "lob.parquet")

    tick_size = infer_tick_size(dataframe, depth=10)
    assert tick_size == pytest.approx(0.01, abs=1e-6)

    feats, labels, ofi_steps, micro_meta = preprocess_episode(
        dataframe,
        depth=10,
        horizon=50,
        volume_scale_k=10.0,
    )
    assert feats.shape[1] == 40
    assert labels.shape == (feats.shape[0],)
    assert ofi_steps.shape == (feats.shape[0],)
    assert micro_meta.shape == (feats.shape[0], 7)
    assert not np.isnan(feats[:, :10]).any()
    assert not np.isnan(feats[:, 20:30]).any()


def test_local_abm_sample_dataset_interface_when_available() -> None:
    """The local ABM sample should load through AbmDataset when present."""
    split_dir = _find_local_abm_split_dir()
    if split_dir is None:
        pytest.skip("Local ABM sample directory is not available.")

    dataset = AbmDataset(
        split_dir=str(split_dir),
        limit_episodes=1,
    )

    assert len(dataset) > 0
    x, y_main = dataset[0]
    assert x.shape == (1, 100, 40)
    assert x.dtype == torch.float32
    assert y_main.dtype == torch.int64
