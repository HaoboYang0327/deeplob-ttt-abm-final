"""Multi-signal auxiliary label generation for ABM microstructure TTT."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.preprocessing import compute_ofi_steps
from src.training.multi_signal_bundle import DEFAULT_TASK_BUNDLE_ID
from src.training.multi_signal_bundle import LEGACY_TASK_NAMES
from src.training.multi_signal_bundle import find_task_bundle_id
from src.training.multi_signal_bundle import get_task_bundle


TASK_NAMES = LEGACY_TASK_NAMES
_EARLY_SUFFIX_LEN = 10
_LATE_SUFFIX_LEN = 10
_MIN_REQUIRED_SUFFIX_LEN = _EARLY_SUFFIX_LEN + _LATE_SUFFIX_LEN


def _bucketize_scalar(value: float, threshold: float) -> int:
    """Maps one scalar to {negative, neutral, positive}."""
    if value < -threshold:
        return 0
    if value > threshold:
        return 2
    return 1


def _bucketize_array(values: np.ndarray, threshold: float) -> np.ndarray:
    """Maps an array of scalars to three buckets."""
    labels = np.ones(values.shape[0], dtype=np.int64)
    labels[values < -threshold] = 0
    labels[values > threshold] = 2
    return labels


def _compute_depletion_labels(
    meta: np.ndarray,
    prefix_len: int,
    threshold: float,
) -> np.ndarray:
    """Computes top-of-book depletion side labels for one batch."""
    prefix_end_bid = meta[:, prefix_len - 1, 3]
    prefix_end_ask = meta[:, prefix_len - 1, 4]
    suffix_bid = meta[:, prefix_len:, 3]
    suffix_ask = meta[:, prefix_len:, 4]

    dep_bid = np.maximum(prefix_end_bid - suffix_bid.min(axis=1), 0.0)
    dep_ask = np.maximum(prefix_end_ask - suffix_ask.min(axis=1), 0.0)
    score = dep_bid - dep_ask
    return _bucketize_array(score, threshold)


def _compute_quote_revision_labels(
    meta: np.ndarray,
    prefix_len: int,
    threshold: float,
) -> np.ndarray:
    """Computes quote revision side labels for one batch."""
    suffix_bid_price = meta[:, prefix_len:, 5]
    suffix_ask_price = meta[:, prefix_len:, 6]

    delta_bid = np.sign(np.diff(suffix_bid_price, axis=1)).sum(axis=1)
    delta_ask = np.sign(np.diff(suffix_ask_price, axis=1)).sum(axis=1)
    score = delta_bid + delta_ask
    return _bucketize_array(score, threshold)


def _compute_pressure_persistence_labels(
    meta: np.ndarray,
    prefix_len: int,
    threshold: float,
) -> np.ndarray:
    """Computes pressure persistence labels for one batch."""
    qi_early = meta[
        :,
        prefix_len : prefix_len + _EARLY_SUFFIX_LEN,
        2,
    ].mean(axis=1)
    qi_late = meta[:, -_LATE_SUFFIX_LEN:, 2].mean(axis=1)
    score = qi_late - qi_early
    return _bucketize_array(score, threshold)


class MultiSignalAuxLabelGenerator:
    """Generates bundle-specific pseudo-labels per LOB window."""

    def __init__(
        self,
        prefix_len: int = 80,
        ofi_mode: str = "cumulative",
        ofi_tail_len: int = 20,
        ofi_neutral_quantile: float = 0.33,
        volume_scale_k: float = 10.0,
        depletion_neutral_quantile: float = 0.33,
        quote_revision_neutral_quantile: float = 0.33,
        pressure_persistence_threshold: float = 0.05,
        task_bundle_id: str = DEFAULT_TASK_BUNDLE_ID,
    ) -> None:
        if prefix_len < 1:
            raise ValueError(f"prefix_len must be >= 1, got {prefix_len}.")
        if ofi_mode not in {"cumulative", "tail_cumulative"}:
            raise ValueError(
                "ofi_mode must be 'cumulative' or 'tail_cumulative'."
            )
        if ofi_tail_len < 1:
            raise ValueError(
                f"ofi_tail_len must be >= 1, got {ofi_tail_len}."
            )
        if not 0.0 <= ofi_neutral_quantile <= 1.0:
            raise ValueError(
                "ofi_neutral_quantile must be in [0.0, 1.0], "
                f"got {ofi_neutral_quantile}."
            )
        if volume_scale_k <= 0.0:
            raise ValueError(
                f"volume_scale_k must be > 0, got {volume_scale_k}."
            )
        if not 0.0 <= depletion_neutral_quantile <= 1.0:
            raise ValueError(
                "depletion_neutral_quantile must be in [0.0, 1.0], "
                f"got {depletion_neutral_quantile}."
            )
        if not 0.0 <= quote_revision_neutral_quantile <= 1.0:
            raise ValueError(
                "quote_revision_neutral_quantile must be in [0.0, 1.0], "
                f"got {quote_revision_neutral_quantile}."
            )
        if pressure_persistence_threshold < 0.0:
            raise ValueError(
                "pressure_persistence_threshold must be >= 0."
            )

        self._prefix_len = prefix_len
        self._ofi_mode = ofi_mode
        self._ofi_tail_len = ofi_tail_len
        self._ofi_neutral_quantile = ofi_neutral_quantile
        self._volume_scale_k = volume_scale_k
        self._depletion_neutral_quantile = depletion_neutral_quantile
        self._quote_revision_neutral_quantile = (
            quote_revision_neutral_quantile
        )
        self._pressure_persistence_threshold = (
            pressure_persistence_threshold
        )
        self._task_bundle_id = task_bundle_id
        self._restore_bundle_state()

    def __setstate__(self, state: dict[str, object]) -> None:
        """Backfills bundle metadata when loading older pickles."""
        self.__dict__.update(state)
        self._restore_bundle_state()

    def _restore_bundle_state(self) -> None:
        """Restores bundle metadata from the configured bundle id."""
        bundle_id = getattr(self, "_task_bundle_id", DEFAULT_TASK_BUNDLE_ID)
        if not isinstance(bundle_id, str):
            bundle_id = DEFAULT_TASK_BUNDLE_ID

        active_task_names = getattr(self, "_active_task_names", None)
        if not isinstance(active_task_names, tuple):
            if isinstance(active_task_names, list):
                active_task_names = tuple(active_task_names)
            else:
                active_task_names = None

        if active_task_names is not None:
            inferred_bundle_id = find_task_bundle_id(active_task_names)
            if inferred_bundle_id is not None:
                bundle_id = inferred_bundle_id

        bundle = get_task_bundle(bundle_id)
        self._task_bundle_id = bundle.bundle_id
        self._active_task_names = bundle.task_names
        self._key_task_names = bundle.key_tasks
        self._default_loss_weights = bundle.loss_weights
        self._n_aux_tasks = bundle.n_aux_tasks

    @property
    def is_fitted(self) -> bool:
        """Returns True after fit() has populated all fitted thresholds."""
        required_attributes: list[str] = []
        if "ofi" in self._active_task_names:
            required_attributes.append("ofi_threshold_")
        if "depletion" in self._active_task_names:
            required_attributes.append("depletion_threshold_")
        if "quote_revision" in self._active_task_names:
            required_attributes.append("quote_revision_threshold_")
        if "ofi_acceleration" in self._active_task_names:
            required_attributes.append("ofi_acceleration_threshold_")
        return all(
            hasattr(self, attribute) for attribute in required_attributes
        )

    @property
    def prefix_len(self) -> int:
        """Returns the configured prefix length."""
        return self._prefix_len

    @property
    def task_bundle_id(self) -> str:
        """Returns the active task bundle identifier."""
        return self._task_bundle_id

    @property
    def active_task_names(self) -> tuple[str, ...]:
        """Returns the active task names in head order."""
        return self._active_task_names

    @property
    def key_task_names(self) -> tuple[str, ...]:
        """Returns the task names used as key gate tasks."""
        return self._key_task_names

    @property
    def default_loss_weights(self) -> tuple[float, ...]:
        """Returns the default task weights for the active bundle."""
        return self._default_loss_weights

    @property
    def n_aux_tasks(self) -> int:
        """Returns the number of auxiliary tasks in the active bundle."""
        return self._n_aux_tasks

    def fit(self, loader: DataLoader) -> MultiSignalAuxLabelGenerator:
        """Fits the thresholds required by the active bundle."""
        score_lists: dict[str, list[float]] = {
            task_name: []
            for task_name in self._active_task_names
            if task_name != "pressure_persistence"
        }

        for batch in loader:
            if len(batch) < 3:
                raise ValueError(
                    "fit requires loader batches of (x, y_main, meta)."
                )
            x_batch = batch[0]
            meta_batch = batch[2]
            features = self._to_feature_array(x_batch)
            meta_array = self._to_meta_array(meta_batch)
            self._validate_window_shapes(features, meta_array)

            for index in range(features.shape[0]):
                if "ofi" in score_lists:
                    score_lists["ofi"].append(
                        abs(self._compute_ofi_score(features[index]))
                    )
                if "depletion" in score_lists:
                    score_lists["depletion"].append(
                        abs(
                            self._compute_single_depletion_score(
                                meta_array[index]
                            )
                        )
                    )
                if "quote_revision" in score_lists:
                    score_lists["quote_revision"].append(
                        abs(
                            self._compute_single_quote_revision_score(
                                meta_array[index]
                            )
                        )
                    )
                if "ofi_acceleration" in score_lists:
                    score_lists["ofi_acceleration"].append(
                        abs(
                            self._compute_ofi_acceleration_score(
                                features[index]
                            )
                        )
                    )

        if score_lists and not any(score_lists.values()):
            raise ValueError(
                "Cannot fit MultiSignalAuxLabelGenerator on an empty loader."
            )

        if "ofi" in score_lists:
            self.ofi_threshold_ = float(
                np.quantile(
                    score_lists["ofi"],
                    self._ofi_neutral_quantile,
                )
            )
        if "depletion" in score_lists:
            self.depletion_threshold_ = float(
                np.quantile(
                    score_lists["depletion"],
                    self._depletion_neutral_quantile,
                )
            )
        if "quote_revision" in score_lists:
            self.quote_revision_threshold_ = float(
                np.quantile(
                    score_lists["quote_revision"],
                    self._quote_revision_neutral_quantile,
                )
            )
        if "ofi_acceleration" in score_lists:
            self.ofi_acceleration_threshold_ = float(
                np.quantile(
                    score_lists["ofi_acceleration"],
                    self._ofi_neutral_quantile,
                )
            )
        return self

    def generate(
        self,
        x: torch.Tensor,
        meta: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Generates pseudo-label tensors in active head order."""
        if not self.is_fitted:
            raise RuntimeError(
                "MultiSignalAuxLabelGenerator.fit() must be called before "
                "generate()."
            )

        x_array = self._to_feature_array(x)
        meta_array = self._to_meta_array(meta)
        suffix_start = self._validate_window_shapes(x_array, meta_array)

        labels: list[torch.Tensor] = []
        for task_name in self._active_task_names:
            if task_name == "ofi":
                ofi_labels = np.empty(x_array.shape[0], dtype=np.int64)
                for index in range(x_array.shape[0]):
                    ofi_labels[index] = _bucketize_scalar(
                        self._compute_ofi_score(x_array[index]),
                        self.ofi_threshold_,
                    )
                labels.append(torch.from_numpy(ofi_labels))
                continue

            if task_name == "depletion":
                labels.append(
                    torch.from_numpy(
                        _compute_depletion_labels(
                            meta_array,
                            suffix_start,
                            self.depletion_threshold_,
                        )
                    )
                )
                continue

            if task_name == "quote_revision":
                labels.append(
                    torch.from_numpy(
                        _compute_quote_revision_labels(
                            meta_array,
                            suffix_start,
                            self.quote_revision_threshold_,
                        )
                    )
                )
                continue

            if task_name == "pressure_persistence":
                labels.append(
                    torch.from_numpy(
                        _compute_pressure_persistence_labels(
                            meta_array,
                            suffix_start,
                            self._pressure_persistence_threshold,
                        )
                    )
                )
                continue

            if task_name == "ofi_acceleration":
                ofi_acceleration_labels = np.empty(
                    x_array.shape[0],
                    dtype=np.int64,
                )
                for index in range(x_array.shape[0]):
                    ofi_acceleration_labels[index] = _bucketize_scalar(
                        self._compute_ofi_acceleration_score(x_array[index]),
                        self.ofi_acceleration_threshold_,
                    )
                labels.append(torch.from_numpy(ofi_acceleration_labels))
                continue

            raise ValueError(f"Unsupported task name {task_name!r}.")

        return tuple(labels)

    def generate_masked_input(self, x: torch.Tensor) -> torch.Tensor:
        """Returns a copy of x with the suffix zero-masked."""
        if x.ndim != 4:
            raise ValueError(
                "x must have shape (B, 1, W, F), "
                f"got {tuple(x.shape)}."
            )
        if self._prefix_len >= x.shape[2]:
            raise ValueError(
                "prefix_len must be smaller than the window length. "
                f"Got prefix_len={self._prefix_len} and window={x.shape[2]}."
            )

        masked = x.clone()
        masked[:, :, self._prefix_len :, :] = 0.0
        return masked

    def audit_loader(self, loader: DataLoader) -> dict[str, object]:
        """Computes per-task class balance statistics for one loader."""
        counts = {
            task_name: np.zeros(3, dtype=np.int64)
            for task_name in self._active_task_names
        }
        n_samples = 0
        for batch in loader:
            if len(batch) < 3:
                raise ValueError(
                    "audit_loader requires loader batches of "
                    "(x, y_main, meta)."
                )
            labels = self.generate(batch[0], batch[2])
            batch_size = int(labels[0].shape[0])
            n_samples += batch_size
            for task_name, task_labels in zip(self._active_task_names, labels):
                task_counts = np.bincount(
                    task_labels.detach().cpu().numpy(),
                    minlength=3,
                )
                counts[task_name] += task_counts.astype(np.int64, copy=False)

        summary: dict[str, object] = {
            "n_samples": n_samples,
            "task_bundle_id": self._task_bundle_id,
            "active_task_names": list(self._active_task_names),
        }
        for task_name, task_counts in counts.items():
            total = int(task_counts.sum())
            fractions = (
                (task_counts / total).tolist()
                if total > 0
                else [0.0, 0.0, 0.0]
            )
            dominant_fraction = max(fractions) if total > 0 else 0.0
            summary[task_name] = {
                "counts": task_counts.tolist(),
                "fractions": fractions,
                "dominant_fraction": dominant_fraction,
                "is_imbalanced": dominant_fraction > 0.80,
            }
        return summary

    def get_config(self) -> dict[str, object]:
        """Returns a JSON-serializable configuration summary."""
        payload: dict[str, object] = {
            "prefix_len": self._prefix_len,
            "ofi_mode": self._ofi_mode,
            "ofi_tail_len": self._ofi_tail_len,
            "ofi_neutral_quantile": self._ofi_neutral_quantile,
            "volume_scale_k": self._volume_scale_k,
            "depletion_neutral_quantile": self._depletion_neutral_quantile,
            "quote_revision_neutral_quantile": (
                self._quote_revision_neutral_quantile
            ),
            "pressure_persistence_threshold": (
                self._pressure_persistence_threshold
            ),
            "task_bundle_id": self._task_bundle_id,
            "active_task_names": list(self._active_task_names),
            "key_task_names": list(self._key_task_names),
            "n_aux_tasks": self._n_aux_tasks,
            "default_loss_weights": list(self._default_loss_weights),
        }
        if hasattr(self, "ofi_threshold_"):
            payload["ofi_threshold"] = float(self.ofi_threshold_)
        if hasattr(self, "depletion_threshold_"):
            payload["depletion_threshold"] = float(
                self.depletion_threshold_
            )
        if hasattr(self, "quote_revision_threshold_"):
            payload["quote_revision_threshold"] = float(
                self.quote_revision_threshold_
            )
        if hasattr(self, "ofi_acceleration_threshold_"):
            payload["ofi_acceleration_threshold"] = float(
                self.ofi_acceleration_threshold_
            )
        return payload

    def _validate_window_shapes(
        self,
        x_array: np.ndarray,
        meta_array: np.ndarray,
    ) -> int:
        """Validates feature and metadata batch shapes."""
        if x_array.ndim != 3:
            raise ValueError(
                "x must have shape (B, W, F) after squeezing, "
                f"got {x_array.shape}."
            )
        if meta_array.ndim != 3:
            raise ValueError(
                "meta must have shape (B, W, 7), "
                f"got {meta_array.shape}."
            )
        if x_array.shape[0] != meta_array.shape[0]:
            raise ValueError("x and meta batch sizes must match.")
        if x_array.shape[1] != meta_array.shape[1]:
            raise ValueError("x and meta window lengths must match.")
        if meta_array.shape[2] != 7:
            raise ValueError(
                "meta must have exactly seven channels, "
                f"got {meta_array.shape[2]}."
            )
        if self._prefix_len >= x_array.shape[1]:
            raise ValueError(
                "prefix_len must be smaller than the window length. "
                f"Got prefix_len={self._prefix_len} and window={x_array.shape[1]}."
            )
        suffix_len = x_array.shape[1] - self._prefix_len
        if suffix_len < _MIN_REQUIRED_SUFFIX_LEN:
            raise ValueError(
                "Configured task bundle requires suffix length >= "
                f"{_MIN_REQUIRED_SUFFIX_LEN}, got {suffix_len}."
            )
        return self._prefix_len

    def _compute_ofi_score(self, window_features: np.ndarray) -> float:
        """Computes the suffix-only OFI score for one window."""
        suffix_features = window_features[self._prefix_len :, :]
        ofi_steps = compute_ofi_steps(
            suffix_features,
            volume_scale_k=self._volume_scale_k,
        )
        if self._ofi_mode == "cumulative":
            return float(ofi_steps[1:].sum())

        effective_tail_len = min(self._ofi_tail_len, max(ofi_steps.size - 1, 1))
        return float(ofi_steps[-effective_tail_len:].sum())

    def _compute_ofi_acceleration_score(
        self,
        window_features: np.ndarray,
    ) -> float:
        """Computes the early-vs-late OFI acceleration score."""
        suffix_features = window_features[self._prefix_len :, :]
        ofi_steps = compute_ofi_steps(
            suffix_features,
            volume_scale_k=self._volume_scale_k,
        )
        early = ofi_steps[:_EARLY_SUFFIX_LEN]
        late = ofi_steps[-_LATE_SUFFIX_LEN:]
        return float(late.mean() - early.mean())

    def _compute_single_depletion_score(
        self,
        meta_window: np.ndarray,
    ) -> float:
        """Computes the depletion score for one metadata window."""
        prefix_end_bid = float(meta_window[self._prefix_len - 1, 3])
        prefix_end_ask = float(meta_window[self._prefix_len - 1, 4])
        suffix_bid = meta_window[self._prefix_len :, 3]
        suffix_ask = meta_window[self._prefix_len :, 4]
        dep_bid = max(prefix_end_bid - float(np.min(suffix_bid)), 0.0)
        dep_ask = max(prefix_end_ask - float(np.min(suffix_ask)), 0.0)
        return dep_bid - dep_ask

    def _compute_single_quote_revision_score(
        self,
        meta_window: np.ndarray,
    ) -> float:
        """Computes the quote revision score for one metadata window."""
        suffix_bid_price = meta_window[self._prefix_len :, 5]
        suffix_ask_price = meta_window[self._prefix_len :, 6]
        delta_bid = float(np.sign(np.diff(suffix_bid_price)).sum())
        delta_ask = float(np.sign(np.diff(suffix_ask_price)).sum())
        return delta_bid + delta_ask

    @staticmethod
    def _to_feature_array(x: torch.Tensor) -> np.ndarray:
        """Converts a feature tensor to a detached numpy array."""
        if x.ndim != 4:
            raise ValueError(
                "x must have shape (B, 1, W, F), "
                f"got {tuple(x.shape)}."
            )
        return x.squeeze(1).detach().cpu().numpy()

    @staticmethod
    def _to_meta_array(meta: torch.Tensor) -> np.ndarray:
        """Converts a metadata tensor to a detached numpy array."""
        return meta.detach().cpu().numpy()


def labels_to_dict(
    labels: Sequence[torch.Tensor],
    task_names: Sequence[str] | None = None,
) -> dict[str, torch.Tensor]:
    """Maps a label tuple to stable task names."""
    stable_task_names = tuple(task_names or TASK_NAMES)
    return {
        task_name: label
        for task_name, label in zip(stable_task_names, labels)
    }


__all__ = [
    "MultiSignalAuxLabelGenerator",
    "TASK_NAMES",
    "labels_to_dict",
]
