"""Pure preprocessing utilities for MarS, Nasdaq, and ABM LOB data."""

from __future__ import annotations

import numpy as np
import pandas as pd


_VALID_SIDES = {"bid", "ask"}
_VALID_FIELDS = {"price", "size"}


def _validate_depth(depth: int) -> None:
    """Validates the requested LOB depth."""
    if depth < 1 or depth > 10:
        raise ValueError(f"depth must be in [1, 10], got {depth}.")


def _validate_positive(name: str, value: float) -> None:
    """Validates that a numeric hyperparameter is strictly positive."""
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}.")


def _validate_finite(name: str, value: float) -> None:
    """Validates that a numeric hyperparameter is finite."""
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}.")


def _forward_fill_midprice(midprice: np.ndarray) -> np.ndarray:
    """Forward-fills a temporary mid-price array for label computation."""
    mid = np.asarray(midprice, dtype=np.float64).copy()
    if mid.size == 0:
        return mid

    finite_indices = np.flatnonzero(np.isfinite(mid))
    if finite_indices.size == 0:
        mid.fill(0.0)
        return mid

    first_valid = int(finite_indices[0])
    if first_valid > 0:
        mid[:first_valid] = mid[first_valid]

    for index in range(1, mid.size):
        if not np.isfinite(mid[index]):
            mid[index] = mid[index - 1]
    return mid


def _compute_tau(horizon: int) -> float:
    """Computes the horizon-dependent ternary threshold."""
    if horizon <= 10:
        return 0.0
    return float(np.round(100.0 * np.log2(horizon / 10.0)) / 1000.0)


def _scale_volume(
    volume: np.ndarray,
    volume_scale_k: float,
) -> np.ndarray:
    """Applies exponential volume compression."""
    clipped = np.clip(
        np.asarray(volume, dtype=np.float64),
        a_min=0.0,
        a_max=None,
    )
    return 1.0 - np.exp(-clipped / volume_scale_k)


def _sanitize_feature_block(
    block: np.ndarray,
    nan_value: float,
    posinf_value: float,
    neginf_value: float,
) -> np.ndarray:
    """Sanitizes one feature block with block-specific replacement values."""
    sanitized = np.asarray(block, dtype=np.float32)
    np.nan_to_num(
        sanitized,
        copy=False,
        nan=nan_value,
        posinf=posinf_value,
        neginf=neginf_value,
    )
    return sanitized


def pick_level_col(
    df: pd.DataFrame,
    side: str,
    field: str,
    level: int,
) -> str:
    """Returns the first matching column name for a level-wise LOB field.

    Args:
        df: Input dataframe containing LOB columns.
        side: Either "bid" or "ask".
        field: Either "price" or "size".
        level: One-based order book depth level.

    Returns:
        The first matching column name in priority order.

    Raises:
        KeyError: If no candidate column exists in the dataframe.
        ValueError: If the side, field, or level is invalid.
    """
    if side not in _VALID_SIDES:
        raise ValueError(f"side must be one of {_VALID_SIDES}, got {side}.")
    if field not in _VALID_FIELDS:
        raise ValueError(
            f"field must be one of {_VALID_FIELDS}, got {field}."
        )
    if level < 1:
        raise ValueError(f"level must be >= 1, got {level}.")

    if field == "price":
        candidates = [
            f"{side}_px_{level}",
            f"{side}_price_{level}",
            f"{side.capitalize()}_Price_{level}",
            f"{side}_{level}_price",
        ]
    else:
        candidates = [
            f"{side}_sz_{level}",
            f"{side}_size_{level}",
            f"{side.capitalize()}_Size_{level}",
            f"{side}_{level}_size",
        ]

    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    candidate_str = ", ".join(candidates)
    raise KeyError(
        f"Could not resolve {side} {field} column for level {level}. "
        f"Tried: {candidate_str}"
    )


def infer_tick_size(df: pd.DataFrame, depth: int = 10) -> float:
    """Infers the raw tick size from finite prices in levels 1-2.

    Args:
        df: Input dataframe containing book price columns.
        depth: Available depth in the dataframe.

    Returns:
        The minimum positive difference between unique finite price values,
        or 1.0 when insufficient price diversity is present.
    """
    _validate_depth(depth)

    price_columns = []
    for level in range(1, min(depth, 2) + 1):
        for side in ("bid", "ask"):
            price_columns.append(pick_level_col(df, side, "price", level))

    price_values: list[np.ndarray] = []
    for column in price_columns:
        values = df[column].to_numpy(dtype=np.float64, copy=False)
        finite_values = values[np.isfinite(values)]
        if finite_values.size > 0:
            price_values.append(finite_values)

    if not price_values:
        return 1.0

    unique_prices = np.unique(np.concatenate(price_values))
    if unique_prices.size < 2:
        return 1.0

    diffs = np.diff(unique_prices)
    positive_diffs = diffs[np.isfinite(diffs) & (diffs > 0.0)]
    if positive_diffs.size == 0:
        return 1.0
    return float(np.min(positive_diffs))


def compute_top_of_book_valid(df: pd.DataFrame) -> np.ndarray:
    """Returns a mask indicating whether top-of-book prices are present.

    Args:
        df: Input dataframe with bid_1 and ask_1 price columns.

    Returns:
        Boolean array with shape (T,) where True means both best prices
        are finite at that timestep.
    """
    ask_1 = df[pick_level_col(df, "ask", "price", 1)].to_numpy(
        dtype=np.float64,
        copy=False,
    )
    bid_1 = df[pick_level_col(df, "bid", "price", 1)].to_numpy(
        dtype=np.float64,
        copy=False,
    )
    return np.isfinite(ask_1) & np.isfinite(bid_1)


def compute_micro_meta(
    df: pd.DataFrame,
    depth: int = 10,
    qi_depth: int = 3,
    eps: float = 1e-8,
) -> np.ndarray:
    """Computes per-snapshot microstructure metadata from raw LOB rows.

    Args:
        df: Raw LOB dataframe with one row per snapshot.
        depth: Available order-book depth in the dataframe.
        qi_depth: Number of levels aggregated for queue imbalance.
        eps: Denominator floor used for numerical stability.

    Returns:
        Float64 array with shape (T, 7). The columns are:
            0: microprice
            1: spread
            2: queue imbalance
            3: raw bid_1 size
            4: raw ask_1 size
            5: raw bid_1 price
            6: raw ask_1 price
    """
    _validate_depth(depth)
    if qi_depth < 1:
        raise ValueError(f"qi_depth must be >= 1, got {qi_depth}.")
    _validate_positive("eps", eps)

    usable_qi_depth = min(depth, qi_depth)

    ask_1_price = df[pick_level_col(df, "ask", "price", 1)].to_numpy(
        dtype=np.float64,
        copy=False,
    )
    bid_1_price = df[pick_level_col(df, "bid", "price", 1)].to_numpy(
        dtype=np.float64,
        copy=False,
    )
    ask_1_size = df[pick_level_col(df, "ask", "size", 1)].to_numpy(
        dtype=np.float64,
        copy=False,
    )
    bid_1_size = df[pick_level_col(df, "bid", "size", 1)].to_numpy(
        dtype=np.float64,
        copy=False,
    )

    denominator = bid_1_size + ask_1_size + eps
    microprice = (
        ask_1_price * bid_1_size + bid_1_price * ask_1_size
    ) / denominator
    spread = ask_1_price - bid_1_price

    bid_depth = np.zeros(df.shape[0], dtype=np.float64)
    ask_depth = np.zeros(df.shape[0], dtype=np.float64)
    for level in range(1, usable_qi_depth + 1):
        bid_depth += df[pick_level_col(df, "bid", "size", level)].to_numpy(
            dtype=np.float64,
            copy=False,
        )
        ask_depth += df[pick_level_col(df, "ask", "size", level)].to_numpy(
            dtype=np.float64,
            copy=False,
        )
    qi = (bid_depth - ask_depth) / (bid_depth + ask_depth + eps)

    microprice = np.nan_to_num(
        microprice,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    spread = np.nan_to_num(
        spread,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    qi = np.nan_to_num(
        qi,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    bid_1_size_raw = bid_1_size.copy()
    ask_1_size_raw = ask_1_size.copy()
    bid_1_price_raw = bid_1_price.copy()
    ask_1_price_raw = ask_1_price.copy()

    for arr in (
        bid_1_size_raw,
        ask_1_size_raw,
        bid_1_price_raw,
        ask_1_price_raw,
    ):
        arr[:] = np.nan_to_num(
            arr,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

    return np.stack(
        [
            microprice,
            spread,
            qi,
            bid_1_size_raw,
            ask_1_size_raw,
            bid_1_price_raw,
            ask_1_price_raw,
        ],
        axis=1,
    ).astype(
        np.float64,
        copy=False,
    )


def scale_price_distance(
    price: np.ndarray,
    reference_price: np.ndarray,
    tick_size: float,
    d_max: float = 20.0,
    is_bid: bool = False,
) -> np.ndarray:
    """Scales raw prices into clipped normalized tick-distance features.

    Args:
        price: Price array for one book level.
        reference_price: Opposite-side best price array.
        tick_size: Inferred raw tick size.
        d_max: Maximum clip distance in ticks.
        is_bid: Whether the input level is on the bid side.

    Returns:
        A normalized distance array with NaN preserved.
    """
    _validate_positive("tick_size", tick_size)
    _validate_positive("d_max", d_max)

    price_arr = np.asarray(price, dtype=np.float64)
    ref_arr = np.asarray(reference_price, dtype=np.float64)
    if is_bid:
        tick_diff = np.rint((ref_arr - price_arr) / tick_size)
    else:
        tick_diff = np.rint((price_arr - ref_arr) / tick_size)

    distance = np.abs(tick_diff - 1.0)
    return np.minimum(distance, d_max) / d_max


def make_snapshot_features(
    df: pd.DataFrame,
    depth: int = 10,
    volume_scale_k: float = 2000.0,
    price_clip_ticks: float = 20.0,
    price_missing_sentinel: float = -1.0,
) -> tuple[np.ndarray, float]:
    """Builds per-snapshot LOB feature vectors.

    Args:
        df: Input dataframe with one row per LOB snapshot.
        depth: Number of book levels to use.
        volume_scale_k: Exponential compression scale for volumes.
        price_clip_ticks: Maximum price distance in ticks before clipping.
        price_missing_sentinel: Sentinel used for missing price-distance
            features after sanitization.

    Returns:
        A tuple of:
            - features with shape (T, 4 * depth) and dtype float32
            - inferred raw tick size
    """
    _validate_depth(depth)
    _validate_positive("volume_scale_k", volume_scale_k)
    _validate_positive("price_clip_ticks", price_clip_ticks)
    _validate_finite("price_missing_sentinel", price_missing_sentinel)

    tick_size = infer_tick_size(df=df, depth=depth)
    ask_1 = df[pick_level_col(df, "ask", "price", 1)].to_numpy(
        dtype=np.float64,
        copy=False,
    )
    bid_1 = df[pick_level_col(df, "bid", "price", 1)].to_numpy(
        dtype=np.float64,
        copy=False,
    )

    bid_distances: list[np.ndarray] = []
    bid_volumes: list[np.ndarray] = []
    ask_distances: list[np.ndarray] = []
    ask_volumes: list[np.ndarray] = []

    for level in range(1, depth + 1):
        bid_price = df[pick_level_col(df, "bid", "price", level)].to_numpy(
            dtype=np.float64,
            copy=False,
        )
        bid_size = df[pick_level_col(df, "bid", "size", level)].to_numpy(
            dtype=np.float64,
            copy=False,
        )
        ask_price = df[pick_level_col(df, "ask", "price", level)].to_numpy(
            dtype=np.float64,
            copy=False,
        )
        ask_size = df[pick_level_col(df, "ask", "size", level)].to_numpy(
            dtype=np.float64,
            copy=False,
        )

        bid_distances.append(
            scale_price_distance(
                price=bid_price,
                reference_price=ask_1,
                tick_size=tick_size,
                d_max=price_clip_ticks,
                is_bid=True,
            )
        )
        bid_volumes.append(_scale_volume(bid_size, volume_scale_k))
        ask_distances.append(
            scale_price_distance(
                price=ask_price,
                reference_price=bid_1,
                tick_size=tick_size,
                d_max=price_clip_ticks,
                is_bid=False,
            )
        )
        ask_volumes.append(_scale_volume(ask_size, volume_scale_k))

    bid_distance_block = _sanitize_feature_block(
        np.stack(bid_distances, axis=1),
        nan_value=price_missing_sentinel,
        posinf_value=1.0,
        neginf_value=price_missing_sentinel,
    )
    bid_volume_block = _sanitize_feature_block(
        np.stack(bid_volumes, axis=1),
        nan_value=0.0,
        posinf_value=1.0,
        neginf_value=0.0,
    )
    ask_distance_block = _sanitize_feature_block(
        np.stack(ask_distances, axis=1),
        nan_value=price_missing_sentinel,
        posinf_value=1.0,
        neginf_value=price_missing_sentinel,
    )
    ask_volume_block = _sanitize_feature_block(
        np.stack(ask_volumes, axis=1),
        nan_value=0.0,
        posinf_value=1.0,
        neginf_value=0.0,
    )
    features = np.concatenate(
        [
            bid_distance_block,
            bid_volume_block,
            ask_distance_block,
            ask_volume_block,
        ],
        axis=1,
    ).astype(np.float32, copy=False)
    return features, tick_size


def compute_midprice_labels(
    df: pd.DataFrame,
    horizon: int = 50,
    tick_size_raw: float = 1.0,
) -> np.ndarray:
    """Computes 3-class forward mid-price movement labels.

    Args:
        df: Input dataframe with top-of-book prices.
        horizon: Forecast horizon in future snapshots.
        tick_size_raw: Raw tick size used to normalize prices.

    Returns:
        Integer labels with shape (T,) and values in {0, 1, 2}.
    """
    if horizon <= 0:
        raise ValueError(f"horizon must be > 0, got {horizon}.")
    _validate_positive("tick_size_raw", tick_size_raw)

    ask_1 = df[pick_level_col(df, "ask", "price", 1)].to_numpy(
        dtype=np.float64,
        copy=False,
    )
    bid_1 = df[pick_level_col(df, "bid", "price", 1)].to_numpy(
        dtype=np.float64,
        copy=False,
    )

    midprice = (ask_1 + bid_1) / (2.0 * tick_size_raw)
    midprice = _forward_fill_midprice(midprice)

    labels = np.ones(midprice.shape[0], dtype=np.int64)
    valid_count = midprice.shape[0] - horizon
    if valid_count <= 0:
        return labels

    prefix = np.concatenate(([0.0], np.cumsum(midprice, dtype=np.float64)))
    forward_sums = prefix[1 + horizon:] - prefix[1:-horizon]
    forward_means = forward_sums / horizon

    tau = _compute_tau(horizon)
    diff = forward_means - midprice[:valid_count]
    valid_labels = labels[:valid_count]
    valid_labels[diff > tau] = 2
    valid_labels[diff < -tau] = 0
    return labels


def compute_ofi_steps(
    feats: np.ndarray,
    volume_scale_k: float = 2000.0,
    eps: float = 1e-8,
) -> np.ndarray:
    """Computes per-step OFI scores from preprocessed snapshot features.

    Args:
        feats: Feature matrix with shape (T, 4 * depth).
        volume_scale_k: The exponential compression constant used earlier.
        eps: Numerical floor used in inverse scaling.

    Returns:
        A float32 array of shape (T,) where index t stores the OFI
        contribution between snapshots t - 1 and t.
    """
    _validate_positive("volume_scale_k", volume_scale_k)
    _validate_positive("eps", eps)

    feature_array = np.asarray(feats, dtype=np.float32)
    if feature_array.ndim != 2 or feature_array.shape[1] % 4 != 0:
        raise ValueError(
            "feats must have shape (T, 4 * depth). "
            f"Got {feature_array.shape}."
        )

    num_rows, num_features = feature_array.shape
    if num_rows == 0:
        return np.zeros(0, dtype=np.float32)

    depth = num_features // 4
    bid_volumes_scaled = feature_array[:, depth: 2 * depth].astype(
        np.float64,
        copy=False,
    )
    ask_volumes_scaled = feature_array[:, 3 * depth:].astype(
        np.float64,
        copy=False,
    )

    bid_remaining = np.maximum(
        1.0 - np.clip(bid_volumes_scaled, 0.0, 1.0),
        eps,
    )
    ask_remaining = np.maximum(
        1.0 - np.clip(ask_volumes_scaled, 0.0, 1.0),
        eps,
    )
    bid_volumes_raw = -volume_scale_k * np.log(bid_remaining)
    ask_volumes_raw = -volume_scale_k * np.log(ask_remaining)

    delta_bid = bid_volumes_raw[1:] - bid_volumes_raw[:-1]
    delta_ask = ask_volumes_raw[1:] - ask_volumes_raw[:-1]
    weights = 1.0 / (1.0 + np.arange(depth, dtype=np.float64))

    ofi_steps = np.zeros(num_rows, dtype=np.float32)
    if num_rows > 1:
        ofi_steps[1:] = np.sum(
            (delta_bid - delta_ask) * weights[np.newaxis, :],
            axis=1,
            dtype=np.float64,
        ).astype(np.float32)
    return ofi_steps


def aggregate_ofi_scores(
    ofi_steps: np.ndarray,
    window: int,
    mode: str = "cumulative",
    tail_len: int | None = None,
) -> np.ndarray:
    """Aggregates per-step OFI scores into per-window scores.

    Args:
        ofi_steps: Per-step OFI contributions with shape (T,).
        window: Number of snapshots in each window.
        mode: Either "cumulative" or "tail_cumulative".
        tail_len: Number of most recent valid steps to use when
            mode is "tail_cumulative".

    Returns:
        A float32 array of shape (T,) aligned with window end indices.
        Entries before the first complete window remain zero.
    """
    if window <= 0:
        raise ValueError(f"window must be > 0, got {window}.")
    if mode not in {"cumulative", "tail_cumulative"}:
        raise ValueError(
            "ofi_mode must be either 'cumulative' or 'tail_cumulative'."
        )
    if mode == "tail_cumulative":
        if tail_len is None:
            raise ValueError(
                "tail_len must be provided for tail_cumulative OFI."
            )
        if tail_len < 1 or tail_len > window - 1:
            raise ValueError(
                "tail_len must satisfy 1 <= tail_len <= window - 1."
            )

    steps = np.asarray(ofi_steps, dtype=np.float32)
    if steps.ndim != 1:
        raise ValueError("ofi_steps must be a 1D array.")

    scores = np.zeros_like(steps, dtype=np.float32)
    if steps.size == 0 or window > steps.size or window == 1:
        return scores

    prefix = np.concatenate(([0.0], np.cumsum(steps, dtype=np.float64)))
    end_indices = np.arange(window - 1, steps.size, dtype=np.int64)

    if mode == "cumulative":
        start_indices = end_indices - window + 2
    else:
        assert tail_len is not None
        start_indices = end_indices - tail_len + 1

    scores[end_indices] = (
        prefix[end_indices + 1] - prefix[start_indices]
    ).astype(np.float32)
    return scores


def bucketize_ofi_scores(
    ofi_scores: np.ndarray,
    neutral_threshold: float,
) -> np.ndarray:
    """Maps OFI scores to negative, neutral, or positive labels."""
    if neutral_threshold < 0:
        raise ValueError(
            "neutral_threshold must be >= 0, "
            f"got {neutral_threshold}."
        )

    scores = np.asarray(ofi_scores, dtype=np.float32)
    labels = np.ones(scores.shape, dtype=np.int64)
    labels[scores > neutral_threshold] = 2
    labels[scores < -neutral_threshold] = 0
    return labels


def compute_valid_start_indices(
    num_rows: int,
    window: int,
    horizon: int,
    top_of_book_valid: np.ndarray,
    drop_invalid_top_of_book: bool = True,
) -> np.ndarray:
    """Computes valid sample starts under the current window policy.

    Args:
        num_rows: Total number of timesteps T.
        window: Input window length W.
        horizon: Forecast horizon H.
        top_of_book_valid: Boolean array with shape (T,).
        drop_invalid_top_of_book: Whether to reject windows that contain
            invalid top-of-book timesteps.

    Returns:
        Integer array of valid start indices.
    """
    if num_rows < 0:
        raise ValueError(f"num_rows must be >= 0, got {num_rows}.")
    if window <= 0:
        raise ValueError(f"window must be > 0, got {window}.")
    if horizon <= 0:
        raise ValueError(f"horizon must be > 0, got {horizon}.")

    valid_mask = np.asarray(top_of_book_valid, dtype=bool)
    if valid_mask.ndim != 1:
        raise ValueError("top_of_book_valid must be a 1D array.")
    if valid_mask.shape[0] != num_rows:
        raise ValueError(
            "top_of_book_valid length must equal num_rows. "
            f"Got {valid_mask.shape[0]} and {num_rows}."
        )

    max_start = num_rows - window - horizon
    if max_start < 0:
        return np.zeros(0, dtype=np.int64)

    if not drop_invalid_top_of_book:
        return np.arange(max_start + 1, dtype=np.int64)

    invalid_counts = np.cumsum((~valid_mask).astype(np.int64), dtype=np.int64)
    invalid_prefix = np.concatenate(([0], invalid_counts))
    window_invalid_counts = (
        invalid_prefix[window : max_start + window + 1]
        - invalid_prefix[: max_start + 1]
    )
    candidate_starts = np.arange(max_start + 1, dtype=np.int64)
    return candidate_starts[window_invalid_counts == 0]


def count_valid_start_indices(
    num_rows: int,
    window: int,
    horizon: int,
    top_of_book_valid: np.ndarray,
    drop_invalid_top_of_book: bool = True,
) -> int:
    """Counts valid sample starts under the current window policy."""
    if num_rows < 0:
        raise ValueError(f"num_rows must be >= 0, got {num_rows}.")
    if window <= 0:
        raise ValueError(f"window must be > 0, got {window}.")
    if horizon <= 0:
        raise ValueError(f"horizon must be > 0, got {horizon}.")

    valid_mask = np.asarray(top_of_book_valid, dtype=bool)
    if valid_mask.ndim != 1:
        raise ValueError("top_of_book_valid must be a 1D array.")
    if valid_mask.shape[0] != num_rows:
        raise ValueError(
            "top_of_book_valid length must equal num_rows. "
            f"Got {valid_mask.shape[0]} and {num_rows}."
        )

    max_start = num_rows - window - horizon
    if max_start < 0:
        return 0
    if not drop_invalid_top_of_book:
        return max_start + 1

    invalid_counts = np.cumsum((~valid_mask).astype(np.int64), dtype=np.int64)
    invalid_prefix = np.concatenate(([0], invalid_counts))
    window_invalid_counts = (
        invalid_prefix[window : max_start + window + 1]
        - invalid_prefix[: max_start + 1]
    )
    return int(np.count_nonzero(window_invalid_counts == 0))


def preprocess_episode(
    df: pd.DataFrame,
    depth: int = 10,
    horizon: int = 50,
    volume_scale_k: float = 2000.0,
    price_clip_ticks: float = 20.0,
    price_missing_sentinel: float = -1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Runs the full pure preprocessing pipeline for one raw dataframe.

    Args:
        df: Raw LOB dataframe for one MarS episode or Nasdaq trading day.
        depth: Book depth to retain.
        horizon: Forecast horizon for the primary label.
        volume_scale_k: Exponential compression scale for volume features.
        price_clip_ticks: Maximum clipped price distance in ticks.
        price_missing_sentinel: Sentinel used for missing price-distance
            features after sanitization.

    Returns:
        A tuple of:
            - features with shape (T, 4 * depth)
            - primary labels with shape (T,)
            - OFI step scores with shape (T,)
            - microstructure metadata with shape (T, 7)
    """
    features, tick_size = make_snapshot_features(
        df=df,
        depth=depth,
        volume_scale_k=volume_scale_k,
        price_clip_ticks=price_clip_ticks,
        price_missing_sentinel=price_missing_sentinel,
    )
    labels = compute_midprice_labels(
        df=df,
        horizon=horizon,
        tick_size_raw=tick_size,
    )
    ofi_steps = compute_ofi_steps(
        feats=features,
        volume_scale_k=volume_scale_k,
    )
    micro_meta = compute_micro_meta(df=df, depth=depth)
    return features, labels, ofi_steps, micro_meta


__all__ = [
    "aggregate_ofi_scores",
    "bucketize_ofi_scores",
    "count_valid_start_indices",
    "compute_top_of_book_valid",
    "compute_valid_start_indices",
    "compute_midprice_labels",
    "compute_micro_meta",
    "compute_ofi_steps",
    "infer_tick_size",
    "make_snapshot_features",
    "pick_level_col",
    "preprocess_episode",
    "scale_price_distance",
]

