"""PyTorch dataset for preprocessed ABM LOB simulator episodes."""

from __future__ import annotations

from pathlib import Path

from src.data.mars_dataset import MarsDataset


class AbmDataset(MarsDataset):
    """Windowed dataset over ABM episode directories."""

    def __init__(
        self,
        split_dir: str,
        episode_names: list[str] | None = None,
        depth: int = 10,
        window: int = 100,
        horizon: int = 50,
        volume_scale_k: float = 10.0,
        price_clip_ticks: float = 20.0,
        price_missing_sentinel: float = -1.0,
        drop_invalid_top_of_book: bool = True,
        cache_dir: str | None = None,
        limit_episodes: int | None = None,
        return_micro_meta: bool = False,
    ):
        """Initializes the ABM dataset.

        Args:
            split_dir: Directory containing episode_* subdirectories.
            episode_names: Optional ordered subset of episode directory names.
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
            limit_episodes: Optional cap on the number of loaded episodes
                after applying `episode_names`.
            return_micro_meta: Whether __getitem__ should also return the
                microstructure metadata window.
        """
        self.episode_names = (
            None if episode_names is None else list(episode_names)
        )
        super().__init__(
            split_dir=split_dir,
            depth=depth,
            window=window,
            horizon=horizon,
            volume_scale_k=volume_scale_k,
            price_clip_ticks=price_clip_ticks,
            price_missing_sentinel=price_missing_sentinel,
            drop_invalid_top_of_book=drop_invalid_top_of_book,
            cache_dir=cache_dir,
            limit_episodes=limit_episodes,
            return_micro_meta=return_micro_meta,
        )

    def list_episode_dirs(self, split_dir: str) -> list[str]:
        """Lists episode directories, optionally filtered by name."""
        episode_dirs = super().list_episode_dirs(split_dir)
        if self.episode_names is None:
            return episode_dirs

        paths_by_name = {
            Path(path).name: path for path in episode_dirs
        }
        missing_names = [
            name for name in self.episode_names if name not in paths_by_name
        ]
        if missing_names:
            missing_str = ", ".join(missing_names)
            raise FileNotFoundError(
                "Requested ABM episode directories were not found under "
                f"{split_dir}: {missing_str}"
            )

        return [paths_by_name[name] for name in self.episode_names]

    def _validate_args(self) -> None:
        """Validates dataset hyperparameters and episode selection."""
        super()._validate_args()
        if self.episode_names is None:
            return
        if len(set(self.episode_names)) != len(self.episode_names):
            raise ValueError("episode_names must not contain duplicates.")
        for episode_name in self.episode_names:
            if not isinstance(episode_name, str) or not episode_name:
                raise ValueError(
                    "episode_names must contain non-empty strings."
                )


__all__ = ["AbmDataset"]
