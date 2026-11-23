"""Tests for shared ABM script helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scripts import abm_common
from tests.data.helpers import make_abm_dataframe
from tests.data.helpers import write_abm_episode


def _write_split(
    split_dir: Path,
    num_episodes: int,
) -> list[str]:
    """Writes a synthetic ABM split and returns its episode names."""
    episode_names = [
        f"episode_{index:03d}" for index in range(1, num_episodes + 1)
    ]
    for index, episode_name in enumerate(episode_names):
        write_abm_episode(
            split_dir,
            episode_name,
            make_abm_dataframe(
                num_rows=20,
                depth=2,
                price_shift=0.1 * index,
            ),
        )
    return episode_names


@pytest.mark.parametrize(
    ("num_episodes", "expected_test_count"),
    [(79, 9), (80, 10)],
)
def test_partition_episode_names_supports_79_and_80(
    workspace_tmp_path: Path,
    num_episodes: int,
    expected_test_count: int,
) -> None:
    """Default ABM slicing should handle both 79 and 80 episodes."""
    split_dir = workspace_tmp_path / f"test_r{num_episodes}"
    episode_names = _write_split(split_dir, num_episodes)

    partition = abm_common.partition_episode_names(episode_names)

    assert len(partition["train"]) == 60
    assert len(partition["val"]) == 10
    assert len(partition["test"]) == expected_test_count


def test_resolve_episode_names_preserves_explicit_order(
    workspace_tmp_path: Path,
) -> None:
    """Explicit episode order should be preserved for ABM scripts."""
    split_dir = workspace_tmp_path / "test_r0"
    _write_split(split_dir, 3)

    episode_names = abm_common.resolve_episode_names(
        split_dir=split_dir,
        subset="test",
        explicit_episode_names=["episode_003", "episode_001"],
    )

    assert episode_names == ["episode_003", "episode_001"]


def test_resolve_episode_names_rejects_duplicates_and_missing(
    workspace_tmp_path: Path,
) -> None:
    """Duplicate or missing episode names should raise clear errors."""
    split_dir = workspace_tmp_path / "test_r1"
    _write_split(split_dir, 3)

    with pytest.raises(ValueError, match="must not contain duplicates"):
        abm_common.resolve_episode_names(
            split_dir=split_dir,
            subset="test",
            explicit_episode_names=["episode_001", "episode_001"],
        )

    with pytest.raises(FileNotFoundError, match="episode_999"):
        abm_common.resolve_episode_names(
            split_dir=split_dir,
            subset="test",
            explicit_episode_names=["episode_999"],
        )


def test_collect_validation_stats_counts_validation_passed(
    workspace_tmp_path: Path,
) -> None:
    """Validation-pass counting should respect episode_meta.parquet values."""
    split_dir = workspace_tmp_path / "test_r2"
    episode_names = _write_split(split_dir, 3)

    meta_path = split_dir / episode_names[1] / "episode_meta.parquet"
    dataframe = pd.read_parquet(meta_path)
    dataframe["validation_passed"] = [False]
    dataframe.to_parquet(meta_path)

    stats = abm_common.collect_validation_stats(split_dir, episode_names)

    assert stats["validation_passed_episode_count"] == 2
    assert stats["total_episode_count"] == 3
