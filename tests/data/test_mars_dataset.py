"""Tests for the MarS dataset implementation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.mars_dataset import MarsDataset
from tests.data.helpers import make_mars_dataframe
from tests.data.helpers import write_mars_episode


def test_mars_dataset_loads_windows_and_writes_cache(
    workspace_tmp_path: Path,
) -> None:
    """MarS dataset should build windows and reuse cache files."""
    split_dir = workspace_tmp_path / "train"
    write_mars_episode(
        split_dir,
        "episode_000",
        make_mars_dataframe(num_rows=10, depth=2),
    )
    write_mars_episode(
        split_dir,
        "episode_001",
        make_mars_dataframe(num_rows=10, depth=2, price_shift=100.0),
    )
    write_mars_episode(
        split_dir,
        "episode_002",
        make_mars_dataframe(num_rows=5, depth=2),
    )

    cache_dir = workspace_tmp_path / "cache"
    with pytest.warns(UserWarning, match="Skipping episode episode_002"):
        dataset = MarsDataset(
            split_dir=str(split_dir),
            depth=2,
            window=4,
            horizon=2,
            cache_dir=str(cache_dir),
        )

    assert len(dataset) == 10
    x, y_main = dataset[0]
    assert x.shape == (1, 4, 8)
    assert x.dtype == torch.float32
    assert y_main.dtype == torch.int64

    cache_path = cache_dir / "train" / "episode_000.npz"
    assert cache_path.is_file()
    with np.load(cache_path) as cached:
        assert "micro_meta" in cached.files
        assert "top_of_book_valid" in cached.files
        assert float(cached["price_missing_sentinel"]) == pytest.approx(-1.0)
        assert int(cached["drop_invalid_top_of_book"]) == 1

    second_episode_first_sample = dataset[5]
    expected_second = torch.from_numpy(
        np.ascontiguousarray(dataset._episodes[1].feats[:4])
    ).unsqueeze(0)
    assert torch.equal(second_episode_first_sample[0], expected_second)

    cached_dataset = MarsDataset(
        split_dir=str(split_dir),
        depth=2,
        window=4,
        horizon=2,
        cache_dir=str(cache_dir),
        limit_episodes=2,
    )
    cached_sample = cached_dataset[0]
    assert torch.equal(cached_sample[0], x)
    assert int(cached_sample[1]) == int(y_main)


def test_mars_dataset_drops_windows_with_invalid_top_of_book(
    workspace_tmp_path: Path,
) -> None:
    """Windows containing invalid top-of-book rows should be excluded."""
    split_dir = workspace_tmp_path / "train"
    dataframe = make_mars_dataframe(num_rows=10, depth=2)
    dataframe.loc[3, "ask_px_1"] = np.nan
    write_mars_episode(split_dir, "episode_000", dataframe)

    dataset = MarsDataset(
        split_dir=str(split_dir),
        depth=2,
        window=4,
        horizon=2,
    )

    assert len(dataset) == 1
    np.testing.assert_array_equal(
        dataset._episodes[0].valid_start_indices,
        np.array([4]),
    )
    x, y_main = dataset[0]
    expected = torch.from_numpy(
        np.ascontiguousarray(dataset._episodes[0].feats[4:8])
    ).unsqueeze(0)
    assert torch.equal(x, expected)
    assert int(y_main) == int(dataset._episodes[0].labels[7])


def test_mars_dataset_can_return_micro_meta(
    workspace_tmp_path: Path,
) -> None:
    """MarS dataset should optionally return the metadata window."""
    split_dir = workspace_tmp_path / "train"
    write_mars_episode(
        split_dir,
        "episode_000",
        make_mars_dataframe(num_rows=12, depth=2),
    )

    dataset = MarsDataset(
        split_dir=str(split_dir),
        depth=2,
        window=4,
        horizon=2,
        return_micro_meta=True,
    )

    x, y_main, meta = dataset[0]
    assert x.shape == (1, 4, 8)
    assert y_main.dtype == torch.int64
    assert meta.shape == (4, 7)
    assert meta.dtype == torch.float32


def test_mars_dataset_rebuilds_incompatible_cache(
    workspace_tmp_path: Path,
) -> None:
    """Cache should be rebuilt when sentinel-related metadata changes."""
    split_dir = workspace_tmp_path / "train"
    dataframe = make_mars_dataframe(num_rows=10, depth=2)
    dataframe.loc[0, "bid_px_2"] = np.nan
    write_mars_episode(split_dir, "episode_000", dataframe)

    cache_dir = workspace_tmp_path / "cache"
    dataset_default = MarsDataset(
        split_dir=str(split_dir),
        depth=2,
        window=4,
        horizon=2,
        cache_dir=str(cache_dir),
    )
    x_default, _ = dataset_default[0]
    assert x_default[0, 0, 1].item() == pytest.approx(-1.0)

    dataset_rebuilt = MarsDataset(
        split_dir=str(split_dir),
        depth=2,
        window=4,
        horizon=2,
        cache_dir=str(cache_dir),
        price_missing_sentinel=1.0,
    )
    x_rebuilt, _ = dataset_rebuilt[0]
    assert x_rebuilt[0, 0, 1].item() == pytest.approx(1.0)

    cache_path = cache_dir / "train" / "episode_000.npz"
    with np.load(cache_path) as cached:
        assert float(cached["price_missing_sentinel"]) == pytest.approx(1.0)


def test_mars_dataset_lists_episode_dirs_in_sorted_order(
    workspace_tmp_path: Path,
) -> None:
    """Episode listing should be deterministic."""
    split_dir = workspace_tmp_path / "val"
    write_mars_episode(
        split_dir,
        "episode_010",
        make_mars_dataframe(num_rows=8, depth=2),
    )
    write_mars_episode(
        split_dir,
        "episode_002",
        make_mars_dataframe(num_rows=8, depth=2),
    )

    episode_dirs = MarsDataset.list_episode_dirs(str(split_dir))
    assert [Path(path).name for path in episode_dirs] == [
        "episode_002",
        "episode_010",
    ]

