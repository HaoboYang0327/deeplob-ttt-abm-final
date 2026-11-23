"""Shared helpers for ABM experiment scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Sequence

import pandas as pd
from torch.utils.data import DataLoader

from src.config import defaults as D
from src.data import AbmDataset

DEFAULT_ABM_ROOT = str(Path(__file__).resolve().parents[1] / "data/results")
DEFAULT_ABM_OUT_ROOT = (
    str(Path(__file__).resolve().parents[1] / "new_results/seed_1337")
)
DEFAULT_VOLUME_SCALE_K = 10.0
DEFAULT_TRAIN_EPISODE_COUNT = 60
DEFAULT_VAL_EPISODE_COUNT = 10

SubsetName = Literal["train", "val", "test"]


def resolve_split_dir(abm_root: str | Path, split_dir: str) -> Path:
    """Resolves one ABM split directory from the root plus split name."""
    split_path = Path(split_dir)
    if not split_path.is_absolute():
        split_path = Path(abm_root) / split_dir
    if not split_path.is_dir():
        raise FileNotFoundError(f"ABM split directory does not exist: {split_path}")
    return split_path


def list_episode_names(split_dir: str | Path) -> list[str]:
    """Lists episode directory names in sorted order."""
    split_path = Path(split_dir)
    if not split_path.is_dir():
        raise FileNotFoundError(f"ABM split directory does not exist: {split_path}")

    episode_names = sorted(
        entry.name
        for entry in split_path.iterdir()
        if entry.is_dir() and entry.name.startswith("episode_")
    )
    if not episode_names:
        raise FileNotFoundError(
            f"No episode_* directories were found under {split_path}."
        )
    return episode_names


def partition_episode_names(
    episode_names: Sequence[str],
    train_count: int = DEFAULT_TRAIN_EPISODE_COUNT,
    val_count: int = DEFAULT_VAL_EPISODE_COUNT,
) -> dict[str, list[str]]:
    """Partitions sorted episode names into train, val, and test slices."""
    names = list(episode_names)
    min_required = train_count + val_count + 1
    if len(names) < min_required:
        raise ValueError(
            "ABM default split requires at least "
            f"{min_required} episodes, got {len(names)}."
        )
    return {
        "train": names[:train_count],
        "val": names[train_count : train_count + val_count],
        "test": names[train_count + val_count :],
    }


def validate_episode_names(
    split_dir: str | Path,
    episode_names: Sequence[str],
) -> list[str]:
    """Validates an explicit episode selection against the split directory."""
    selected_names = list(episode_names)
    if not selected_names:
        raise ValueError("episode_names must not be empty.")
    if len(set(selected_names)) != len(selected_names):
        raise ValueError("episode_names must not contain duplicates.")

    available_names = set(list_episode_names(split_dir))
    missing_names = [
        episode_name
        for episode_name in selected_names
        if episode_name not in available_names
    ]
    if missing_names:
        missing_str = ", ".join(missing_names)
        raise FileNotFoundError(
            "Requested ABM episode directories were not found under "
            f"{split_dir}: {missing_str}"
        )
    return selected_names


def resolve_episode_names(
    split_dir: str | Path,
    subset: SubsetName,
    explicit_episode_names: Sequence[str] | None = None,
) -> list[str]:
    """Returns either explicit episode names or the default subset slice."""
    if explicit_episode_names is not None:
        return validate_episode_names(split_dir, explicit_episode_names)
    all_episode_names = list_episode_names(split_dir)
    return partition_episode_names(all_episode_names)[subset]


def build_abm_loader(
    split_dir: str | Path,
    episode_names: Sequence[str],
    batch_size: int,
    shuffle: bool,
    num_workers: int = D.NUM_WORKERS,
    window: int = D.WINDOW,
    horizon: int = D.HORIZON,
    volume_scale_k: float = DEFAULT_VOLUME_SCALE_K,
    return_micro_meta: bool = False,
) -> DataLoader:
    """Builds a DataLoader over an explicit ABM episode subset."""
    dataset = AbmDataset(
        split_dir=str(split_dir),
        episode_names=list(episode_names),
        window=window,
        horizon=horizon,
        volume_scale_k=volume_scale_k,
        return_micro_meta=return_micro_meta,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )


def collect_validation_stats(
    split_dir: str | Path,
    episode_names: Sequence[str],
) -> dict[str, int]:
    """Counts how many selected episodes passed stylized-facts validation."""
    split_path = Path(split_dir)
    passed_count = 0
    total_count = len(list(episode_names))
    for episode_name in episode_names:
        meta_path = split_path / episode_name / "episode_meta.parquet"
        if not meta_path.is_file():
            continue
        dataframe = pd.read_parquet(meta_path)
        if "validation_passed" not in dataframe.columns or dataframe.empty:
            continue
        if bool(dataframe["validation_passed"].iloc[0]):
            passed_count += 1
    return {
        "validation_passed_episode_count": passed_count,
        "total_episode_count": total_count,
    }


def infer_regime_name(split_dir: str | Path) -> str:
    """Infers the short regime name from the split directory name."""
    name = Path(split_dir).name.lower()
    if name.startswith("test_"):
        return name.removeprefix("test_")
    return name


def infer_experiment_id(out_dir: str | Path) -> str:
    """Infers a stable experiment id from the output directory."""
    out_path = Path(out_dir)
    name = out_path.name
    upper_name = name.upper()
    if upper_name.startswith("E"):
        return upper_name
    if name == "eval" and out_path.parent.name.endswith("_finetune"):
        return "finetune"
    return name


def dump_json(path: str | Path, payload: dict | list) -> None:
    """Writes one JSON payload with stable formatting."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
