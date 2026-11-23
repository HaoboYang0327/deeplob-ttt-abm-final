"""Helpers for synthetic LOB parquet fixtures in data tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def make_mars_dataframe(
    num_rows: int,
    depth: int = 2,
    price_shift: float = 0.0,
    volume_shift: float = 0.0,
) -> pd.DataFrame:
    """Creates a synthetic MarS-like dataframe."""
    base_bid = 100.0 + price_shift + np.arange(num_rows, dtype=np.float64)
    base_ask = base_bid + 1.0

    data: dict[str, np.ndarray] = {
        "step": np.arange(num_rows, dtype=np.int64),
        "event": np.array(["trading"] * num_rows),
    }
    for level in range(1, depth + 1):
        data[f"bid_px_{level}"] = base_bid - (level - 1)
        data[f"ask_px_{level}"] = base_ask + (level - 1)
        data[f"bid_sz_{level}"] = (
            100.0 + volume_shift + np.arange(num_rows, dtype=np.float64)
            + 5.0 * level
        )
        data[f"ask_sz_{level}"] = (
            80.0 + volume_shift + np.arange(num_rows, dtype=np.float64)
            + 3.0 * level
        )
    return pd.DataFrame(data)


def make_nasdaq_dataframe(
    num_rows: int,
    depth: int = 2,
    price_shift: float = 0.0,
    volume_shift: float = 0.0,
) -> pd.DataFrame:
    """Creates a synthetic Nasdaq-like snapshot dataframe."""
    base_bid = 1_000.0 + price_shift + np.arange(num_rows, dtype=np.float64)
    base_ask = base_bid + 1.0

    data: dict[str, np.ndarray] = {
        "Time": np.arange(num_rows, dtype=np.uint64) + 1,
        "Step": np.arange(num_rows, dtype=np.uint64),
    }
    for level in range(1, depth + 1):
        data[f"Bid_Price_{level}"] = base_bid - (level - 1)
        data[f"Ask_Price_{level}"] = base_ask + (level - 1)
        data[f"Bid_Size_{level}"] = (
            50.0 + volume_shift + np.arange(num_rows, dtype=np.float64)
            + 4.0 * level
        )
        data[f"Ask_Size_{level}"] = (
            45.0 + volume_shift + np.arange(num_rows, dtype=np.float64)
            + 2.0 * level
    )
    return pd.DataFrame(data)


def make_abm_dataframe(
    num_rows: int,
    depth: int = 2,
    price_shift: float = 0.0,
    volume_shift: int = 0,
) -> pd.DataFrame:
    """Creates a synthetic ABM-like snapshot dataframe."""
    base_bid = (
        100.0
        + price_shift
        + 0.01 * np.arange(num_rows, dtype=np.float64)
    )
    base_ask = base_bid + 0.01
    size_base = np.arange(num_rows, dtype=np.int64) % 10

    data: dict[str, np.ndarray] = {
        "snapshot_index": np.arange(num_rows, dtype=np.int64),
        "snapshot_time": np.arange(num_rows, dtype=np.int64) + 1,
        "best_bid": base_bid,
        "best_ask": base_ask,
        "mid_price": (base_bid + base_ask) / 2.0,
    }
    for level in range(1, depth + 1):
        data[f"bid_{level}_price"] = base_bid - 0.01 * (level - 1)
        data[f"ask_{level}_price"] = base_ask + 0.01 * (level - 1)
        data[f"bid_{level}_size"] = (
            size_base + volume_shift + level + 1
        ).astype(np.int64)
        data[f"ask_{level}_size"] = (
            size_base + volume_shift + level + 2
        ).astype(np.int64)
    return pd.DataFrame(data)


def write_mars_episode(
    split_dir: Path,
    episode_name: str,
    dataframe: pd.DataFrame,
) -> Path:
    """Writes a synthetic MarS episode directory."""
    episode_dir = split_dir / episode_name
    episode_dir.mkdir(parents=True, exist_ok=True)
    dataframe.to_parquet(episode_dir / "lob.parquet")
    meta = {
        "split": split_dir.name,
        "regime": split_dir.name,
        "tick_size": None,
        "price_scale": 1,
    }
    (episode_dir / "meta.json").write_text(
        json.dumps(meta),
        encoding="utf-8",
    )
    return episode_dir


def write_nasdaq_snapshot(
    stock_dir: Path,
    stock: str,
    trade_date: str,
    dataframe: pd.DataFrame,
) -> Path:
    """Writes a synthetic Nasdaq snapshot parquet file."""
    stock_dir.mkdir(parents=True, exist_ok=True)
    path = stock_dir / f"LOBSTER_{stock}_{trade_date}_snapshots_10.parquet"
    dataframe.to_parquet(path)
    return path


def write_abm_episode(
    split_dir: Path,
    episode_name: str,
    dataframe: pd.DataFrame,
) -> Path:
    """Writes a synthetic ABM episode directory."""
    episode_dir = split_dir / episode_name
    episode_dir.mkdir(parents=True, exist_ok=True)
    dataframe.to_parquet(episode_dir / "lob.parquet")

    pd.DataFrame(
        {
            "event_index": np.arange(len(dataframe), dtype=np.int64),
            "event_type": np.array(["noop"] * len(dataframe)),
        }
    ).to_parquet(episode_dir / "order_messages.parquet")
    pd.DataFrame(
        {
            "episode_name": [episode_name],
            "validation_passed": [True],
            "initial_mid": [float(dataframe["mid_price"].iloc[0])],
            "final_valid_mid": [float(dataframe["mid_price"].iloc[-1])],
        }
    ).to_parquet(episode_dir / "episode_meta.parquet")
    return episode_dir
