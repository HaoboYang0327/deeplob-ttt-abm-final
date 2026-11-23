"""PyTorch dataset for preprocessed MarS LOB episodes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.preprocessing import compute_top_of_book_valid
from src.data.preprocessing import compute_valid_start_indices
from src.data.preprocessing import infer_tick_size
from src.data.preprocessing import preprocess_episode

_CACHE_VERSION = 4


@dataclass
class _EpisodeRecord:
    """In-memory arrays and indexing metadata for one episode."""

    episode_name: str
    feats: np.ndarray
    labels: np.ndarray
    micro_meta: np.ndarray
    valid_start_indices: np.ndarray


class MarsDataset(Dataset):
    """Windowed dataset over MarS episode directories."""

    def __init__(
        self,
        split_dir: str,
        depth: int = 10,
        window: int = 100,
        horizon: int = 50,
        volume_scale_k: float = 2000.0,
        price_clip_ticks: float = 20.0,
        price_missing_sentinel: float = -1.0,
        drop_invalid_top_of_book: bool = True,
        cache_dir: str | None = None,
        limit_episodes: int | None = None,
        return_micro_meta: bool = False,
    ):
        """Initializes the MarS dataset.

        Args:
            split_dir: Directory containing episode_* subdirectories.
            depth: Number of LOB levels to preprocess.
            window: Number of snapshots per training example.
            horizon: Future horizon used by the main-task label.
            volume_scale_k: Exponential volume normalization constant.
            price_clip_ticks: Maximum clipped price distance.
            price_missing_sentinel: Sentinel used for missing price-distance
                features after sanitization.
            drop_invalid_top_of_book: Whether to discard windows whose
                input span contains invalid top-of-book prices.
            cache_dir: Optional cache root for preprocessed .npz files.
            limit_episodes: Optional cap on the number of loaded episodes.
            return_micro_meta: Whether __getitem__ should also return the
                window-aligned microstructure metadata tensor.
        """
        self.split_dir = Path(split_dir)
        if not self.split_dir.is_dir():
            raise FileNotFoundError(
                f"split_dir does not exist: {self.split_dir}"
            )

        self.depth = depth
        self.window = window
        self.horizon = horizon
        self.volume_scale_k = volume_scale_k
        self.price_clip_ticks = price_clip_ticks
        self.price_missing_sentinel = price_missing_sentinel
        self.drop_invalid_top_of_book = drop_invalid_top_of_book
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.limit_episodes = limit_episodes
        self.return_micro_meta = return_micro_meta

        self._validate_args()

        episode_dirs = self.list_episode_dirs(str(self.split_dir))
        if self.limit_episodes is not None:
            episode_dirs = episode_dirs[: self.limit_episodes]

        self._episodes: list[_EpisodeRecord] = []
        for episode_dir in episode_dirs:
            record = self._load_episode(Path(episode_dir))
            if record is not None:
                self._episodes.append(record)

        if self._episodes:
            sample_counts = [
                int(record.valid_start_indices.size)
                for record in self._episodes
            ]
            self._cumulative_samples = np.cumsum(
                sample_counts,
                dtype=np.int64,
            )
        else:
            self._cumulative_samples = np.zeros(0, dtype=np.int64)

    def __len__(self) -> int:
        """Returns the total number of windowed samples."""
        if self._cumulative_samples.size == 0:
            return 0
        return int(self._cumulative_samples[-1])

    def __getitem__(
        self,
        idx: int,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        """Returns one windowed sample with the primary label."""
        total = len(self)
        if total == 0:
            raise IndexError("MarsDataset is empty.")
        if idx < 0:
            idx += total
        if idx < 0 or idx >= total:
            raise IndexError(f"Index out of range: {idx}")

        episode_index = int(
            np.searchsorted(self._cumulative_samples, idx, side="right")
        )
        previous_total = (
            0
            if episode_index == 0
            else int(self._cumulative_samples[episode_index - 1])
        )
        local_start = idx - previous_total

        episode = self._episodes[episode_index]
        start_index = int(episode.valid_start_indices[local_start])
        end_index = start_index + self.window - 1
        x_slice = np.ascontiguousarray(
            episode.feats[start_index : start_index + self.window]
        )
        x_tensor = torch.from_numpy(x_slice).unsqueeze(0)
        y_main = torch.tensor(int(episode.labels[end_index]), dtype=torch.int64)
        if self.return_micro_meta:
            meta_slice = np.ascontiguousarray(
                episode.micro_meta[start_index : start_index + self.window]
            )
            meta_tensor = torch.from_numpy(
                meta_slice.astype(np.float32, copy=False)
            )
            return x_tensor, y_main, meta_tensor
        return x_tensor, y_main

    @staticmethod
    def list_episode_dirs(split_dir: str) -> list[str]:
        """Lists episode directories in sorted order."""
        root = Path(split_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"split_dir does not exist: {root}")
        return [
            str(path)
            for path in sorted(root.glob("episode_*"))
            if path.is_dir()
        ]

    def _validate_args(self) -> None:
        """Validates dataset hyperparameters."""
        if self.depth < 1 or self.depth > 10:
            raise ValueError(
                f"depth must be in [1, 10], got {self.depth}."
            )
        if self.window <= 0:
            raise ValueError(f"window must be > 0, got {self.window}.")
        if self.horizon <= 0:
            raise ValueError(f"horizon must be > 0, got {self.horizon}.")
        if self.volume_scale_k <= 0:
            raise ValueError(
                "volume_scale_k must be > 0, "
                f"got {self.volume_scale_k}."
            )
        if self.price_clip_ticks <= 0:
            raise ValueError(
                "price_clip_ticks must be > 0, "
                f"got {self.price_clip_ticks}."
            )
        if not np.isfinite(self.price_missing_sentinel):
            raise ValueError(
                "price_missing_sentinel must be finite, "
                f"got {self.price_missing_sentinel}."
            )
        if not isinstance(self.drop_invalid_top_of_book, bool):
            raise ValueError("drop_invalid_top_of_book must be a bool.")
        if not isinstance(self.return_micro_meta, bool):
            raise ValueError("return_micro_meta must be a bool.")
        if self.limit_episodes is not None and self.limit_episodes <= 0:
            raise ValueError(
                "limit_episodes must be positive when provided."
            )

    def _cache_path_for_episode(self, episode_dir: Path) -> Path | None:
        """Builds the cache path for one episode when caching is enabled."""
        if self.cache_dir is None:
            return None
        split_cache_dir = self.cache_dir / self.split_dir.name
        split_cache_dir.mkdir(parents=True, exist_ok=True)
        return split_cache_dir / f"{episode_dir.name}.npz"

    def _expected_cache_metadata(self) -> dict[str, float | int]:
        """Returns the cache metadata expected for the current settings."""
        return {
            "cache_version": _CACHE_VERSION,
            "depth": self.depth,
            "horizon": self.horizon,
            "volume_scale_k": self.volume_scale_k,
            "price_clip_ticks": self.price_clip_ticks,
            "price_missing_sentinel": self.price_missing_sentinel,
            "drop_invalid_top_of_book": int(self.drop_invalid_top_of_book),
        }

    def _load_compatible_cache(
        self,
        cache_path: Path,
    ) -> dict[str, np.ndarray | int] | None:
        """Loads cached arrays when cache metadata matches current settings."""
        expected = self._expected_cache_metadata()
        required_keys = {
            "feats",
            "labels",
            "micro_meta",
            "top_of_book_valid",
            "num_rows",
            *expected.keys(),
        }

        with np.load(cache_path) as cached:
            if any(key not in cached.files for key in required_keys):
                return None
            for key, expected_value in expected.items():
                cached_value = cached[key].item()
                if isinstance(expected_value, float):
                    if float(cached_value) != float(expected_value):
                        return None
                else:
                    if int(cached_value) != int(expected_value):
                        return None

            return {
                "feats": cached["feats"],
                "labels": cached["labels"],
                "micro_meta": cached["micro_meta"],
                "top_of_book_valid": cached["top_of_book_valid"].astype(bool),
                "num_rows": int(cached["num_rows"]),
            }

    def _compute_valid_start_indices(
        self,
        num_rows: int,
        top_of_book_valid: np.ndarray,
    ) -> np.ndarray:
        """Builds the valid sample index array for one episode."""
        return compute_valid_start_indices(
            num_rows=num_rows,
            window=self.window,
            horizon=self.horizon,
            top_of_book_valid=top_of_book_valid,
            drop_invalid_top_of_book=self.drop_invalid_top_of_book,
        )

    def _load_episode(
        self,
        episode_dir: Path,
    ) -> _EpisodeRecord | None:
        """Loads or preprocesses one episode directory."""
        cache_path = self._cache_path_for_episode(episode_dir)
        cached_data = None
        if cache_path is not None and cache_path.exists():
            cached_data = self._load_compatible_cache(cache_path)

        if cached_data is not None:
            feats = cached_data["feats"]
            labels = cached_data["labels"]
            micro_meta = cached_data["micro_meta"]
            top_of_book_valid = cached_data["top_of_book_valid"]
            num_rows = int(cached_data["num_rows"])
        else:
            parquet_path = episode_dir / "lob.parquet"
            if not parquet_path.is_file():
                raise FileNotFoundError(
                    f"lob.parquet not found under {episode_dir}"
                )
            dataframe = pd.read_parquet(parquet_path)
            tick_size = infer_tick_size(dataframe, depth=self.depth)
            feats, labels, _, micro_meta = preprocess_episode(
                df=dataframe,
                depth=self.depth,
                horizon=self.horizon,
                volume_scale_k=self.volume_scale_k,
                price_clip_ticks=self.price_clip_ticks,
                price_missing_sentinel=self.price_missing_sentinel,
            )
            top_of_book_valid = compute_top_of_book_valid(dataframe)
            num_rows = int(feats.shape[0])
            if cache_path is not None:
                np.savez_compressed(
                    cache_path,
                    feats=feats,
                    labels=labels,
                    micro_meta=micro_meta,
                    top_of_book_valid=top_of_book_valid,
                    tick_size=np.array(tick_size, dtype=np.float64),
                    num_rows=np.array(num_rows, dtype=np.int64),
                    cache_version=np.array(_CACHE_VERSION, dtype=np.int64),
                    depth=np.array(self.depth, dtype=np.int64),
                    horizon=np.array(self.horizon, dtype=np.int64),
                    volume_scale_k=np.array(
                        self.volume_scale_k,
                        dtype=np.float64,
                    ),
                    price_clip_ticks=np.array(
                        self.price_clip_ticks,
                        dtype=np.float64,
                    ),
                    price_missing_sentinel=np.array(
                        self.price_missing_sentinel,
                        dtype=np.float64,
                    ),
                    drop_invalid_top_of_book=np.array(
                        int(self.drop_invalid_top_of_book),
                        dtype=np.int8,
                    ),
                )

        max_candidate_samples = num_rows - self.window - self.horizon + 1
        if max_candidate_samples <= 0:
            warnings.warn(
                (
                    f"Skipping episode {episode_dir.name}: "
                    f"T={num_rows} yields n_samples={max_candidate_samples}."
                ),
                stacklevel=2,
            )
            return None

        valid_start_indices = self._compute_valid_start_indices(
            num_rows=num_rows,
            top_of_book_valid=top_of_book_valid,
        )
        if valid_start_indices.size == 0:
            warnings.warn(
                (
                    f"Skipping episode {episode_dir.name}: "
                    "no valid windows remain after top-of-book filtering."
                ),
                stacklevel=2,
            )
            return None

        return _EpisodeRecord(
            episode_name=episode_dir.name,
            feats=feats,
            labels=labels,
            micro_meta=micro_meta,
            valid_start_indices=valid_start_indices,
        )
