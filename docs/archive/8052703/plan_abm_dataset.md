# ABM LOB Simulator Dataset — Preprocessing Specification

## 1. Background

The `lob-abm-simulator` project generates synthetic limit order book (LOB) datasets
using agent-based models (ABMs). The authoritative dataset lives on **Puhti**; the
local Windows path holds only a partial sample used for development testing.

| Environment | Path |
|-------------|------|
| Puhti (primary) | TBD — confirm after data is staged to scratch |
| Local (testing only) | `D:\Projects\lob-abm-simulator-results\` |

This document describes the data structure, how it differs from the existing MarS
and Nasdaq datasets, and the minimal changes required to run it through the shared
preprocessing pipeline without altering the model interface.

---

## 2. Directory Structure

The dataset on Puhti contains four test splits only. There are no pre-built
`Train_r0` or `Val_r0` directories; train/val/test subsets are derived by episode
index at load time (see Section 6).

```
[ABM_ROOT]/
  test_r0/
    episode_001/
      lob.parquet                  ← LOB snapshots (main input)
      order_messages.parquet       ← per-event order log (unused by training)
      episode_meta.parquet         ← episode-level metadata and diagnostics
    episode_002/ ... episode_079/
  test_r1/
  test_r2/
  test_r3/
```

Each split holds 80 episodes (`episode_001` to `episode_079`).
Episodes within a split are temporally chained:
`episode_(k+1).initial_mid == episode_k.final_valid_mid`.
**Do not mix episodes from different splits within a single train/val set.**

### Split descriptions

| Split | Episodes | Total LOB rows | Trader composition |
|-------|----------|----------------|--------------------|
| `test_r0` | 80 | 131,990 | Noise + market maker + market taker (baseline) |
| `test_r1` | 80 | 299,607 | Baseline + 20x market maker activity |
| `test_r2` | 80 | 346,461 | Baseline + chartist traders |
| `test_r3` | 80 | 304,499 | Baseline + fundamentalist traders |

---

## 3. `lob.parquet` Schema

Each `lob.parquet` has 43 columns and one row per LOB snapshot.

| Column | Type | Description |
|--------|------|-------------|
| `snapshot_index` | int64 | Sequential row index within the episode |
| `snapshot_time` | int64 | Simulation clock at this snapshot |
| `best_bid` | float64 | Convenience copy of `bid_1_price` |
| `best_ask` | float64 | Convenience copy of `ask_1_price` |
| `mid_price` | float64 | Pre-computed `(best_bid + best_ask) / 2` |
| `bid_k_price` | float64 | Bid price at depth level k (k = 1..10) |
| `bid_k_size` | int64 | Bid quantity at depth level k |
| `ask_k_price` | float64 | Ask price at depth level k |
| `ask_k_size` | int64 | Ask quantity at depth level k |

The LOB levels cover 10 depths per side (40 LOB columns total plus 5 metadata columns).

Price range across all episodes: approximately 96–104 (initial mid ~100).

### Tick size

The ABM simulator uses a fixed tick size of **0.01**. `infer_tick_size()` should
return 0.01 when called on any valid ABM episode. Use this as a sanity check:

```python
tick = infer_tick_size(df, depth=10)
assert abs(tick - 0.01) < 1e-6, f"Unexpected tick size: {tick}"
```

If `infer_tick_size()` returns a materially different value (e.g., 1.0 or NaN)
the episode likely has data quality issues and should be skipped.

---

## 4. Column Name Comparison

The three datasets use different naming conventions for the same logical fields.

| Field | MarS | Nasdaq (LOBSTER) | ABM |
|-------|------|------------------|-----|
| Bid price, level k | `bid_px_k` | `Bid_Price_k` | `bid_k_price` |
| Bid size, level k | `bid_sz_k` | `Bid_Size_k` | `bid_k_size` |
| Ask price, level k | `ask_px_k` | `Ask_Price_k` | `ask_k_price` |
| Ask size, level k | `ask_sz_k` | `Ask_Size_k` | `ask_k_size` |
| Time column | `step` | `Time` / `Step` | `snapshot_time` |

ABM uses `{side}_{level}_{field}` (e.g., `bid_1_price`).
MarS and Nasdaq both use `{side}_{field}_{level}` (e.g., `bid_px_1`).

---

## 5. Root Incompatibility

`pick_level_col()` in `src/data/preprocessing.py` tries a fixed priority list of
candidate column names. For bid price at level 1 it currently tries:

```
bid_px_1      ← MarS
bid_price_1   ← (unused)
Bid_Price_1   ← Nasdaq
```

The ABM column `bid_1_price` is absent, so calling any preprocessing function on
an ABM dataframe raises `KeyError`. All other preprocessing logic is already
dataset-agnostic; fixing column resolution unblocks the entire pipeline.

---

## 6. Required Change — `pick_level_col()`

**File:** `src/data/preprocessing.py`, function `pick_level_col()`, lines ~120-131.

Add `f"{side}_{level}_price"` and `f"{side}_{level}_size"` as a fourth candidate:

```python
# price candidates (add last entry)
candidates = [
    f"{side}_px_{level}",                   # MarS
    f"{side}_price_{level}",
    f"{side.capitalize()}_Price_{level}",   # Nasdaq
    f"{side}_{level}_price",               # ABM lob-abm-simulator  ← ADD
]

# size candidates (add last entry)
candidates = [
    f"{side}_sz_{level}",                   # MarS
    f"{side}_size_{level}",
    f"{side.capitalize()}_Size_{level}",   # Nasdaq
    f"{side}_{level}_size",               # ABM lob-abm-simulator  ← ADD
]
```

This two-line addition is backward-compatible: existing MarS and Nasdaq names are
tried first; ABM names are only used as a fallback. After this change the following
functions become ABM-compatible automatically:
`infer_tick_size()`, `make_snapshot_features()`, `compute_midprice_labels()`,
`compute_top_of_book_valid()`, `compute_ofi_steps()`, `preprocess_episode()`.

---

## 7. New Dataset Class — `AbmDataset`

**File to create:** `src/data/abm_dataset.py`

`MarsDataset` is structurally compatible with ABM data (same `episode_*/lob.parquet`
layout, same `list_episode_dirs()` glob, same `__getitem__` contract). `AbmDataset`
subclasses or delegates to the same internal machinery with ABM-appropriate defaults.

### Train / Val / Test Episode Split

Since there are no pre-built split directories, `AbmDataset` accepts an explicit
list of episode names (or a numeric range) to define which subset to load.
The recommended default for a single test split (80 episodes) is:

| Subset | Episodes | Count | Slice |
|--------|----------|-------|-------|
| Train | episode_001 – episode_060 | 60 | `[:60]` |
| Val | episode_061 – episode_070 | 10 | `[60:70]` |
| Test | episode_071 – episode_079 | 10 | `[70:]` |

This follows a 60:10:10 ratio. The exact boundary is flexible — pass a custom
`episode_names: list[str] | None` argument to override.

### Constructor signature

```python
class AbmDataset(Dataset):
    def __init__(
        self,
        split_dir: str,
        episode_names: list[str] | None = None,  # None = use all episodes
        depth: int = 10,
        window: int = 100,
        horizon: int = 50,
        volume_scale_k: float = 10.0,     # differs from MarsDataset default
        price_clip_ticks: float = 20.0,
        price_missing_sentinel: float = -1.0,
        drop_invalid_top_of_book: bool = True,
        cache_dir: str | None = None,
        limit_episodes: int | None = None,
    ): ...
```

When `episode_names` is provided, only those episode subdirectories are loaded
(in the supplied order). This is the primary mechanism for train/val/test splitting.

### Why `volume_scale_k = 10.0`

ABM order sizes are small integers (typical range ~1–20 units per level).
The exponential compression formula `1 - exp(-volume / k)` saturates near 1.0
when `volume >> k`. With `k = 2000` an ABM size of 10 maps to only 0.005 —
nearly indistinguishable from zero. A value of `k = 10` centers the compression
at the typical ABM order size, using the full `[0, 1]` range effectively.

This default should be re-evaluated empirically once training begins on Puhti.

### `__getitem__` return (unchanged)

```
x_tensor : torch.Tensor — shape (1, window, 4 * depth), dtype float32
y_main   : torch.Tensor — scalar int64, value in {0, 1, 2}
```

---

## 8. Data Compatibility Notes

| Aspect | Detail |
|--------|--------|
| Extra columns | `best_bid`, `best_ask`, `mid_price`, `snapshot_index`, `snapshot_time` ignored by preprocessing |
| No `event` column | `MarsDataset` does not filter rows by event; all rows used as-is |
| Integer sizes | Cast to `float64` inside `_scale_volume()` — no issue |
| Pre-computed `mid_price` | Not used; labels recomputed from `bid_1_price` / `ask_1_price` via `compute_midprice_labels()`, yielding the same value |
| Tick size | Known ground truth: 0.01; `infer_tick_size()` serves as a double-check |
| Episode chaining | Temporal order is meaningful — maintain contiguous index ranges for train/val/test |
| Stylized facts coverage | 209 / 320 test episodes pass return autocorrelation checks; optionally pre-filter by reading `episode_meta.parquet` and checking `validation_passed == True` |

---

## 9. Exports

Add `AbmDataset` to `src/data/__init__.py` alongside `MarsDataset` and `NasdaqDataset`.

---

## 10. Verification Steps

All integration tests use the local sample at `D:\Projects\lob-abm-simulator-results\`.

1. **Column resolution unit test** (`tests/data/test_abm_dataset.py`):
   Build a minimal DataFrame with `bid_1_price`, `ask_1_size`, etc.
   Assert `pick_level_col(df, "bid", "price", 1) == "bid_1_price"`.

2. **Tick size sanity check**:
   Call `infer_tick_size()` on one local episode.
   Assert the returned value is within 1e-6 of 0.01.

3. **Preprocessing integration test**:
   Call `preprocess_episode()` on a local `lob.parquet` file.
   Assert output shapes `(T, 40)`, `(T,)`, `(T,)` with no unexpected NaN
   in price-distance features.

4. **Dataset interface test**:
   Instantiate `AbmDataset(split_dir="D:/Projects/lob-abm-simulator-results/test_r0",
   limit_episodes=1)`.
   Assert `len(ds) > 0`, `ds[0][0].shape == (1, 100, 40)`,
   `ds[0][1].dtype == torch.int64`.

5. **Episode-range split test**:
   Construct train/val/test subsets via `episode_names`.
   Assert they are disjoint and their total length equals the full-split length.

6. **Backward compatibility**:
   `pytest tests/data/` must pass green before and after the `pick_level_col()` change.
