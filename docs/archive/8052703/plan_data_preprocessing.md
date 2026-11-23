# Data Preprocessing Plan

**Document:** plan_data_preprocessing.md
**Version:** 1.0
**Date:** 2026-03-21
**Status:** Draft — approved for implementation
**Scope:** src/data/preprocessing.py, src/data/mars_dataset.py,
          src/data/nasdaq_dataset.py, src/data/dataloader.py

---

## Table of Contents

1. Overview
2. Dataset Formats
3. Column Resolution
4. Feature Extraction
5. Label Generation (Primary Task)
6. OFI Auxiliary Label Generation
7. NaN and Missing Data Handling
8. Sliding Window Construction
9. Data Split Organization
10. Module Interfaces
11. Output Formats and Tensor Shapes

---

## 1. Overview

Preprocessing transforms raw LOB parquet files into tensors ready for
DeepLOB training and TTT inference. The pipeline has five stages:

```
Raw parquet
    |
    v
Column resolution   <- handles MarS vs Nasdaq naming differences
    |
    v
Feature extraction  <- LOBERT-style tick-distance + exponential volume
    |
    v
Label generation    <- mid-price movement (primary) + OFI sign (auxiliary)
    |
    v
NaN sanitization    <- forward-fill midprices; sentinel/zero feature cleanup
    |
    v
Sliding window      <- (window, 40) feature windows with aligned labels
```

Default hyperparameters (overridable via config):

| Parameter        | Symbol  | Default |
|------------------|---------|---------|
| LOB depth        | D       | 10      |
| Window length    | W       | 100     |
| Forecast horizon | H       | 50      |
| Volume scale     | k       | 2000.0  |
| Price clip ticks | D_max   | 20.0    |
| Price sentinel   | S_p     | -1.0    |

---

## 2. Dataset Formats

### 2.1 MarS (Synthetic, Episode-Based)

Each episode is a directory:

```
episode_NNN/
    lob.parquet
    meta.json
```

**meta.json** fields of interest:

| Field       | Example                  | Notes                       |
|-------------|--------------------------|-----------------------------|
| price_scale | 100000                   | prices = raw / 100000       |
| tick_size   | null                     | must be inferred from data  |
| split       | "train"                  | sanity check only           |
| regime      | "train" / "test_R0" etc. | for TTT split labeling      |

**lob.parquet** — 53 columns, lowercase_underscore naming:

    Price: bid_px_1 .. bid_px_10,  ask_px_1 .. ask_px_10
    Size:  bid_sz_1 .. bid_sz_10,  ask_sz_1 .. ask_sz_10
    Other: step, event, best_bid, best_ask, mid, spread,
           order_side, order_price, order_qty, order_type,
           n_tx, tx_qty_sum, tx_vwap  (not used in features)

Sample rows (episode_000, first 3 steps):

    step  event    bid_px_1  bid_sz_1  ask_px_1  ask_sz_1  ...
       0  trading   99900.0       200       NaN       NaN  ...
       1  trading       NaN       NaN   99900.0       300  ...
       2  trading   99800.0       100   99900.0       300  ...

Price encoding: prices are stored as integer-scaled floats.
True price = raw / price_scale. Example: 99900.0 / 100000 = 0.999.
The price_scale cancels in all tick-distance ratios (Section 4.3),
so raw values are used directly without conversion.

**Directory layout on Puhti:**

    RAW_MARS_ROOT = /scratch/project_2017700/MARS_Data

    train/           30 episodes  (seeds 100-129)
    val/             10 episodes  (seeds 200-209)
    test_baseline/   10 episodes  in-distribution
    test_R0/         10 episodes  mild shift
    test_R1/         10 episodes
    test_R2/         10 episodes
    test_R3/         10 episodes  strongest shift

**Local sample:** D:/Projects/MarS_Data  (same layout, subset)

---

### 2.2 Nasdaq (Real LOB, LOBSTER Format)

Per stock, per trading day:

    LOBSTER_{STOCK}_{DATE}_snapshots_10.parquet   <- features + labels
    LOBSTER_{STOCK}_{DATE}_messages_10.parquet    <- order events
    LOBSTER_{STOCK}_{DATE}_meta_10.parquet        <- not used

**Snapshots parquet** — 42 columns, UpperCamelCase naming:

    Time              uint64   nanoseconds since epoch (not used in features)
    Step              uint64   sequential row index
    Ask_Price_1 .. Ask_Price_10   float64
    Ask_Size_1  .. Ask_Size_10    float64
    Bid_Price_1 .. Bid_Price_10   float64
    Bid_Size_1  .. Bid_Size_10    float64

Sample rows (AAPL, 2025-10-01, first 3 steps):

    Time              Step  Ask_Price_1  Ask_Size_1  Bid_Price_1  Bid_Size_1  ...
    14400023989068       0          NaN         NaN          NaN         NaN
    14400028443580       1    3000000.0         1.0          NaN         NaN
    14400276036983       2    2800000.0        20.0          NaN         NaN

Price encoding: integer-scaled (e.g. 3000000 = $300.00, scale=10000).
Tick size is inferred from the data (Section 4.1).

**Messages parquet** — 7 columns (used only for OFI if needed):

    Time, Step, Message_Type (uint32), Order (uint64),
    Price (uint64), Size (uint64), Direction (int32: +1 buy / -1 sell)

    Message_Type codes (LOBSTER standard):
        1 = new limit order
        2 = partial cancellation
        3 = full deletion
        4 = execution vs visible order
        5 = execution vs hidden order
        7 = trading halt / resume

**Available stocks (local sample):** AAPL (~2.7M rows), AMZN (~3.1M),
ASML (~1.9M). Puhti may have additional stocks.

**Directory layout on Puhti:**

    RAW_NASDAQ_ROOT = /scratch/project_2017700/allas_staging/Nasdaq

    AAPL/
        {DATE}_snapshots_10.parquet
        {DATE}_messages_10.parquet
        {DATE}_meta_10.parquet
    AMZN/  ...
    INTC/  ...
    MSFT/  ...

**Local sample:** D:/Projects/NewNasdaq_sample/NewNasdaq_sample/LOBSTER/{STOCK}/

---

## 3. Column Resolution

Both datasets must share a single resolver that tries naming variants in
priority order. If no candidate is found, raise KeyError with all tried
names listed.

For bid price at level i (1..10), try in order:
    bid_px_{i}      (MarS)
    bid_price_{i}
    Bid_Price_{i}   (Nasdaq)

For bid size at level i:
    bid_sz_{i}      (MarS)
    bid_size_{i}
    Bid_Size_{i}    (Nasdaq)

For ask price / size: same pattern with ask/Ask prefix.

Function (in preprocessing.py):

    pick_level_col(df, side: str, field: str, level: int) -> str

    Args:
        side:  "bid" or "ask"
        field: "price" or "size"
        level: 1..10
    Returns: first matching column name
    Raises:  KeyError listing all attempted names if none found

---

## 4. Feature Extraction

### 4.1 Tick Size Inference

Infer per-file from the data (not from meta.json, since tick_size=null
for MarS).

Algorithm:
1. Collect all finite price values from levels 1-2, both sides
   (up to 4 columns: bid_px_1, bid_px_2, ask_px_1, ask_px_2).
2. Unique-sort. Compute consecutive differences.
3. Keep only positive finite differences.
4. Return the minimum.
5. Fallback: return 1.0 if fewer than 2 unique prices found.

    tick_size = min( diff( sort( unique( prices_from_levels_1_2 ) ) ) )
    fallback  = 1.0

Units: same raw units as stored prices (scale does not need to be
removed since it cancels in all downstream ratios).

    infer_tick_size(df: pd.DataFrame, depth: int = 10) -> float

---

### 4.2 Feature Vector Layout

Each snapshot produces a length-40 feature vector (D=10 levels):

    index  0 ..  9 : d_bid_1 .. d_bid_10  (tick-distance, bid)
    index 10 .. 19 : v_bid_1 .. v_bid_10  (volume, bid)
    index 20 .. 29 : d_ask_1 .. d_ask_10  (tick-distance, ask)
    index 30 .. 39 : v_ask_1 .. v_ask_10  (volume, ask)

Flat: [d_bid_1..10,  v_bid_1..10,  d_ask_1..10,  v_ask_1..10]

---

### 4.3 Price Distance Normalization (LOBERT-Style)

Reference prices:
    bid side -> reference = ask_1  (best ask)
    ask side -> reference = bid_1  (best bid)

For bid level i (i = 1..10):

    tick_diff  = round( (ask_1 - bid_i) / tick_size )
    distance   = abs( tick_diff - 1 )
    distance   = min( distance, D_max )          D_max = 20.0
    d_bid_i    = distance / D_max                -> in [0, 1]

For ask level i (i = 1..10):

    tick_diff  = round( (ask_i - bid_1) / tick_size )
    distance   = abs( tick_diff - 1 )
    distance   = min( distance, D_max )
    d_ask_i    = distance / D_max                -> in [0, 1]

Key properties:
- When spread = 1 tick: d_bid_1 = d_ask_1 = 0.
- When level is exactly at the opposite best: tick_diff=0, distance=1,
  d = 1/D_max = 0.05.
- Levels beyond D_max ticks away: d = 1.0 (clipped).
- NaN propagates and is cleaned in Section 7.2.

    scale_price_distance(
        price:           np.ndarray,
        reference_price: np.ndarray,
        tick_size:       float,
        d_max:           float = 20.0,
        is_bid:          bool  = False,
    ) -> np.ndarray

    When is_bid=True:  tick_diff = round( (reference - price) / tick )
    When is_bid=False: tick_diff = round( (price - reference) / tick )

---

### 4.4 Volume Normalization (Exponential Compression)

    v_scaled = 1 - exp( -max(v_raw, 0) / k ),   k = 2000.0

    Maps [0, inf) -> [0, 1).
    v_raw = 0    ->  v_scaled = 0.0
    v_raw = k    ->  v_scaled ~= 0.632
    v_raw >> k   ->  v_scaled -> 1.0

Negative raw volumes are clamped to 0 before applying the formula.

Note: k=2000.0 is calibrated to MarS volume units. Verify against
Nasdaq volumes at integration time; override via config if needed.

---

### 4.5 Assembling the Feature Matrix

    make_snapshot_features(
        df:               pd.DataFrame,
        depth:            int   = 10,
        volume_scale_k:   float = 2000.0,
        price_clip_ticks: float = 20.0,
        price_missing_sentinel: float = -1.0,
    ) -> tuple[np.ndarray, float]

Procedure (vectorized over all T rows):
1. Infer tick_size from df.
2. Extract ask_1, bid_1 arrays (shape T).
3. For level i in 1..depth:
       bid_p = column bid_px_i  (float64, shape T)
       bid_v = column bid_sz_i  (float64, shape T)
       ask_p = column ask_px_i  (float64, shape T)
       ask_v = column ask_sz_i  (float64, shape T)

       d_bid[i] = scale_price_distance(bid_p, ask_1, tick, is_bid=True)
       v_bid[i] = 1 - exp( -clip(bid_v, 0) / k )
       d_ask[i] = scale_price_distance(ask_p, bid_1, tick, is_bid=False)
       v_ask[i] = 1 - exp( -clip(ask_v, 0) / k )

4. Stack:  feats = np.stack([d_bid_1..10, v_bid_1..10,
                              d_ask_1..10, v_ask_1..10], axis=1)
           shape (T, 40), cast to float32.
5. Sanitize by block:
       d_bid / d_ask: nan -> -1.0, posinf -> 1.0, neginf -> -1.0
       v_bid / v_ask: nan ->  0.0, posinf -> 1.0, neginf ->  0.0

Returns: (feats shape (T,40) float32, tick_size_raw float)

---

## 5. Label Generation (Primary Task)

### 5.1 Mid-Price (Tick-Normalized)

    m(t) = ( ask_1(t) + bid_1(t) ) / ( 2 * tick_size )

Units: half-ticks. NaN values are forward-filled before use
(see Section 7.1). The normalization by tick_size cancels the
integer-scaling of raw prices.

---

### 5.2 Forward Average

    bar_m_H(t) = (1/H) * sum_{i=1}^{H} m(t+i)

Efficient computation via cumulative sum:

    cumsum = np.cumsum(m)
    bar_m_H[t] = ( cumsum[t+H] - cumsum[t] ) / H
    valid range: t = 0 .. T-H-1

---

### 5.3 Threshold Schedule (Tau)

    if H <= 10:
        tau(H) = 0.0
    else:
        tau(H) = (1/1000) * round( 100 * log2(H/10) )

Values at standard horizons:

    H=10:   tau = 0.0
    H=20:   tau = (1/1000) * round(100.0)  = 0.100
    H=50:   tau = (1/1000) * round(232.2)  = 0.232   (default)
    H=100:  tau = (1/1000) * round(332.2)  = 0.332

---

### 5.4 Ternary Label

    diff(t) = bar_m_H(t) - m(t)

    label(t) = 2  if diff(t) >  tau    (up)
               0  if diff(t) < -tau    (down)
               1  otherwise            (flat)

Class mapping:
    0 = down
    1 = flat
    2 = up

---

### 5.5 Truncation Rule

Labels for t in [T-H, T-1] are set to 1 (placeholder flat). These rows
are excluded from training by the sliding window (Section 8.1).

Valid sample count per episode: n = T - W - H + 1.
Episodes with T <= W + H - 1 yield n <= 0 and are skipped with a
logged warning.

    compute_midprice_labels(
        df:            pd.DataFrame,
        horizon:       int   = 50,
        tick_size_raw: float = 1.0,
    ) -> np.ndarray   # shape (T,), int64, values {0,1,2}

---

## 6. OFI Auxiliary Label Generation

### 6.1 Definition

In this project, OFI is constructed from the preprocessed order-book tensor `x_book`,
not from message events and not from the best-price branch rules in Cont, Kukanov,
and Stoikov (2014).

Each snapshot has 40 features arranged as:

    [d_bid_1..d_bid_10, v_bid_1..v_bid_10, d_ask_1..d_ask_10, v_ask_1..v_ask_10]

For OFI, the implementation uses only the 10 bid-side volume levels and the
10 ask-side volume levels

These stored volumes are exponentially scaled during preprocessing:

    v_scaled = 1 - exp(-v_raw / 2000)

Therefore, OFI is computed after inverse-scaling back to raw volume:

    v_raw = -2000 * log(max(1 - v_scaled, eps))
    eps = 1e-8

For each time step `t = 1..T-1` and each depth level `l = 0..9`:

    delta_V_bid(t, l) = V_bid_raw(t, l) - V_bid_raw(t-1, l)
    delta_V_ask(t, l) = V_ask_raw(t, l) - V_ask_raw(t-1, l)

The per-step OFI is then defined as a depth-weighted sum:

    w_l = 1 / (1 + l)

    OFI_step(t) = sum_{l=0}^9 w_l * [delta_V_bid(t, l) - delta_V_ask(t, l)]

This project supports two sequence-level aggregation modes:

    cumulative:
        OFI_score = sum_t OFI_step(t)

    tail_cumulative:
        OFI_score = sum of the last `tail_len` valid OFI_step values

So the auxiliary target is a single sequence-level OFI score per sample, not a
per-timestep OFI label.

---

### 6.2 OFI Label

The sequence-level OFI score is mapped to a 3-class label using a symmetric
neutral band:

    ofi_label = 0  if OFI_score < -neutral_threshold
                1  if |OFI_score| <= neutral_threshold
                2  if OFI_score >  neutral_threshold

Class mapping:

    0 = negative OFI
    1 = neutral OFI
    2 = positive OFI

Implementation-wise, this is equivalent to:

    initialize all labels as 1
    set label = 2 where OFI_score >  neutral_threshold
    set label = 0 where OFI_score < -neutral_threshold

Important: in this project, the neutral class is not defined by `OFI_score == 0`.
Instead, it is defined by the interval `[-neutral_threshold, +neutral_threshold]`.

Also, `neutral_threshold` is not intended to be a fixed constant. The current
workflow calibrates it from the train split using quantiles of `|OFI_score|`
(for example Q10, Q25, or Q33), separately for `cumulative` and
`tail_cumulative` OFI.

---


### 6.3 Padding / Invalid Handling


Each sample is a fixed-length LOB window, so all adjacent snapshot pairs inside
the window are treated as valid:

    valid_step(t) = True    for all t = 1..T-1

Therefore, every per-step OFI contribution is included in the sequence-level
aggregation.

For sequence-level aggregation:

    cumulative:
        sum over all steps in the window

    tail_cumulative:
        sum over the last `tail_len` steps in the window

Since DeepLOB uses fixed-length windows without padding, there is no separate
mask-based invalid-step handling in OFI label generation.

If NaNs are present in the underlying LOB features, they should be handled
during dataset preprocessing before OFI labels are constructed(see Section 7.1). The OFI label
generation step assumes that the input window is already numerically valid.



## 7. NaN and Missing Data Handling

### 7.1 Mid-Price Forward Fill (Label Computation Only)

Applied to the temporary mid-price array inside compute_midprice_labels.
Does NOT modify the original DataFrame.

Algorithm:
1. If mid[0] is NaN: set to first non-NaN value in mid.
   If all NaN: set all to 0.0.
2. For t >= 1: if mid[t] is NaN, set mid[t] = mid[t-1].

---

### 7.2 Feature NaN Sanitization

After assembling feature blocks in `make_snapshot_features`, price and
volume blocks are sanitized separately:

    d_bid / d_ask:
        nan    -> -1.0
        posinf ->  1.0
        neginf -> -1.0

    v_bid / v_ask:
        nan    ->  0.0
        posinf ->  1.0
        neginf ->  0.0

Rationale:
- `-1.0` is outside the legal distance range `[0, 1]`, so deeper-level
  missing prices do not collide with valid distance values such as `0.0`.
- volume missingness remains mapped to `0.0`, which is acceptable for
  "absent size" semantics.

---

### 7.3 Top-of-Book Validity

Per timestep:

    top_of_book_valid(t) =
        isfinite(bid_1(t)) and isfinite(ask_1(t))

This validity mask is not used to repair prices. Instead, the dataset
layer drops any input window whose span contains one or more invalid
top-of-book timesteps.

---

### 7.4 Per-Dataset NaN Characteristics

MarS:
- Rows 0-N are common for one-sided NaN (book warming up).
- Steps where only bid OR ask is posted: one side is fully NaN.
- Sizes can be NaN even when price is present.

Nasdaq:
- First O(hundreds) rows per daily file are all-NaN (pre-open).
- NaN volumes with valid prices can occur rarely; treated as absent.
- Time column (uint64) is never NaN; do not use in features.

---

## 8. Sliding Window Construction

### 8.1 Indexing

Given per-episode arrays:
    feats              shape (T, 40)  float32
    labels             shape (T,)     int64
    top_of_book_valid  shape (T,)     bool

Candidate sample indices: s in [0, T - W - H]

Actual valid sample starts are:

    valid_start_indices =
        { s | 0 <= s <= T-W-H and all(top_of_book_valid[s:s+W]) }

For sample s:
    x        = feats[s : s+W]          shape (W, 40)
    y_main   = labels[s + W - 1]       scalar

Label is at the LAST timestep of the window. The window ending at
s+W-1 is paired with the label for that snapshot. This ensures the
window extends into the H-step future only via the label, not via
any feature leakage.

---

### 8.2 Tensor Shapes

Single sample from __getitem__:

    x:       torch.Tensor  (1, W, 40)  float32   (channel dim unsqueezed)
    y_main:  torch.Tensor  ()          int64

Batch of size B from DataLoader:

    x:       torch.Tensor  (B, 1, W, 40)  float32
    y_main:  torch.Tensor  (B,)            int64

The unsqueeze(0) adding the channel dimension is done inside
__getitem__: torch.from_numpy(x_slice).unsqueeze(0).

---

### 8.3 Memory-Efficient Lazy Loading

Per-episode arrays (feats, labels, top_of_book_valid) are precomputed and held
in memory. Window slicing happens at __getitem__ time — no precomputed
windows are stored.

Memory per MarS episode (~18 000 rows):
    feats:      18 000 * 40 * 4 B  ~= 2.9 MB
    labels:     18 000 * 8 B       ~= 0.14 MB
    top_of_book_valid: 18 000 * 1 B ~= 0.02 MB
    Total:      ~3.1 MB / episode, ~93 MB for 30 train episodes.

Memory per Nasdaq day (AAPL ~2.7M rows):
    feats:      2.7M * 40 * 4 B  ~= 432 MB per day.
    Load one day at a time; do NOT load all days simultaneously.

Multi-episode index lookup:
    cum = np.cumsum([len(ep.valid_start_indices) for ep in episodes])
    ep_id, local_idx = np.searchsorted(cum, idx, side="right"), idx - cum[ep_id-1]
    s = episodes[ep_id].valid_start_indices[local_idx]

---

## 9. Data Split Organization

### 9.1 MarS Splits

Fixed by directory structure. Dataset module enumerates episode_* dirs.

| Split         | Episodes | Role                   |
|---------------|----------|------------------------|
| train         | 30       | supervised training    |
| val           | 10       | early-stop / tuning    |
| test_baseline | 10       | in-distribution test   |
| test_R0       | 10       | mild shift             |
| test_R1       | 10       | moderate shift         |
| test_R2       | 10       | moderate shift         |
| test_R3       | 10       | strong shift           |

Sliding windows do NOT cross episode boundaries.

---

### 9.2 Nasdaq Splits

No pre-defined directory splits. Split by trading date (chronological):

    train: first 70% of days per stock
    val:   next  15% of days per stock
    test:  last  15% of days per stock

The dataset module accepts an explicit list of snapshot file paths.
The caller (dataloader.py or a preprocessing script) assembles the list
with the correct date range. Sliding windows do NOT cross daily file
boundaries.

Multiple stocks: use torch.utils.data.ConcatDataset across per-stock
NasdaqDataset instances. Stocks are kept independent; no cross-stock
windows.

---

### 9.3 Preprocessed Cache

Format: one .npz per episode (MarS) or per stock-day (Nasdaq).

    MarS:   {OUT_ROOT}/preprocessed/mars/{split}/episode_{NNN}.npz
    Nasdaq: {OUT_ROOT}/preprocessed/nasdaq/{STOCK}/{DATE}.npz

Keys per file include:
    feats (T,40) float32
    labels (T,) int64
    top_of_book_valid (T,) bool
    tick_size scalar float64
    num_rows scalar int64

Cache metadata must also encode:
    depth
    horizon
    volume_scale_k
    price_clip_ticks
    price_missing_sentinel
    drop_invalid_top_of_book

Save: np.savez_compressed. Load: np.load.
Cache is read if it exists; written if it does not.
Dataset modules accept cache_dir: str | None (None = no caching).
Cache lives under OUT_ROOT, which is gitignored.

---

## 10. Module Interfaces

### 10.1 src/data/preprocessing.py

All functions are pure (no I/O, no side effects):

    pick_level_col(
        df: pd.DataFrame, side: str, field: str, level: int
    ) -> str

    infer_tick_size(df: pd.DataFrame, depth: int = 10) -> float

    compute_top_of_book_valid(df: pd.DataFrame) -> np.ndarray

    scale_price_distance(
        price: np.ndarray, reference_price: np.ndarray,
        tick_size: float, d_max: float = 20.0, is_bid: bool = False,
    ) -> np.ndarray

    make_snapshot_features(
        df: pd.DataFrame, depth: int = 10,
        volume_scale_k: float = 2000.0, price_clip_ticks: float = 20.0,
        price_missing_sentinel: float = -1.0,
    ) -> tuple[np.ndarray, float]   # (feats (T,40) float32, tick_size)

    compute_midprice_labels(
        df: pd.DataFrame, horizon: int = 50, tick_size_raw: float = 1.0,
    ) -> np.ndarray   # (T,) int64, {0,1,2}

    compute_valid_start_indices(
        num_rows: int, window: int, horizon: int,
        top_of_book_valid: np.ndarray,
        drop_invalid_top_of_book: bool = True,
    ) -> np.ndarray

    preprocess_episode(
        df: pd.DataFrame, depth: int = 10, horizon: int = 50,
        volume_scale_k: float = 2000.0, price_clip_ticks: float = 20.0,
        price_missing_sentinel: float = -1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]
    # Convenience wrapper returning (feats, labels, ofi_steps).

---

### 10.2 src/data/mars_dataset.py

    class MarsDataset(torch.utils.data.Dataset):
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
        ): ...

        def __len__(self) -> int: ...

        def __getitem__(
            self, idx: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # Returns: (x (1,W,40) float32, y_main scalar int64)
            ...

        @staticmethod
        def list_episode_dirs(split_dir: str) -> list[str]: ...

---

### 10.3 src/data/nasdaq_dataset.py

    class NasdaqDataset(torch.utils.data.Dataset):
        def __init__(
            self,
            snapshot_paths: list[str],
            depth: int = 10,
            window: int = 100,
            horizon: int = 50,
            volume_scale_k: float = 2000.0,
            price_clip_ticks: float = 20.0,
            price_missing_sentinel: float = -1.0,
            drop_invalid_top_of_book: bool = True,
            cache_dir: str | None = None,
        ): ...

        def __len__(self) -> int: ...

        def __getitem__(
            self, idx: int
        ) -> tuple[torch.Tensor, torch.Tensor]: ...

        @staticmethod
        def find_snapshot_files(
            stock_dir: str, dates: list[str] | None = None
        ) -> list[str]:
            # Returns sorted *_snapshots_10.parquet paths.
            # Filters to dates (YYYY-MM-DD) if provided.
            ...

---

### 10.4 src/data/dataloader.py

    def make_mars_loaders(
        data_root: str,
        splits: list[str],
        batch_size: int = 64,
        shuffle_train: bool = True,
        num_workers: int = 0,
        cache_dir: str | None = None,
        **dataset_kwargs,          # depth, window, horizon, etc.
    ) -> dict[str, DataLoader]:
        # Returns {"train": DataLoader, "val": DataLoader, ...}
        ...

    def make_nasdaq_loaders(
        nasdaq_root: str,
        stocks: list[str],
        train_dates: list[str],
        val_dates: list[str],
        test_dates: list[str],
        batch_size: int = 64,
        shuffle_train: bool = True,
        num_workers: int = 0,
        cache_dir: str | None = None,
        **dataset_kwargs,
    ) -> dict[str, DataLoader]:
        # Creates NasdaqDataset per stock per split, combines with
        # ConcatDataset across stocks.
        # Returns {"train": DataLoader, "val": DataLoader, "test": DataLoader}
        ...

---

## 11. Output Formats and Tensor Shapes

### 11.1 Summary Table

| Name        | Shape          | dtype   | Range    | Description              |
|-------------|----------------|---------|----------|--------------------------|
| x           | (B, 1, W, 40)  | float32 | {-1} U [0,1] | LOB feature windows  |
| y_main      | (B,)           | int64   | {0,1,2}  | Mid-price movement label |
| feats       | (T, 40)        | float32 | {-1} U [0,1] | Per-snapshot features |
| labels      | (T,)           | int64   | {0,1,2}  | Primary labels           |
| ofi_steps   | (T,)           | float32 | R        | Per-step OFI scores      |

Default: W=100, D=10, 4*D=40.

---

### 11.2 Class Mappings

Primary task:
    0 = down  (diff < -tau)
    1 = flat  (|diff| <= tau)
    2 = up    (diff > tau)
    For H=50: tau = 0.232

OFI auxiliary task:
    0 = negative OFI  (sell pressure)
    1 = neutral OFI   (balanced)
    2 = positive OFI  (buy pressure)

---

### 11.3 Feature Axis Breakdown (40 dims)

    cols  0- 9:  d_bid_1..d_bid_10  tick-distance, bid levels
    cols 10-19:  v_bid_1..v_bid_10  volume, bid levels
    cols 20-29:  d_ask_1..d_ask_10  tick-distance, ask levels
    cols 30-39:  v_ask_1..v_ask_10  volume, ask levels

Distance features use `-1.0` as the missing-price sentinel.
Volume features remain in `[0, 1]` after sanitization.

---

### 11.4 DeepLOB Conv2d Compatibility Note

The reference implementation (run_deeplob_eval.py) uses the BLOCK layout
[d_bid_1..10, v_bid_1..10, d_ask_1..10, v_ask_1..10] and trains a
DeepLOB Conv2d(kernel=(1,2), stride=(1,2)) on top of it. This first
Conv2d pairs adjacent columns within each block. Reproduce this layout
exactly. Do NOT switch to an interleaved layout without also modifying
the model architecture.
