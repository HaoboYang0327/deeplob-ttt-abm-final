# Engineering Spec: Candidate A & B Auxiliary Tasks

**Date:** 2026-04-05
**Status:** Design — pending developer review
**Prerequisite:** `docs/plan_abm_aux_task_candidates.md`

---

## Context

The first `outputs_abm_multisignal/` batch revealed two critical weaknesses:

1. **Microprice endpoint delta** is negatively correlated with main-task error
   on `r2/r3` — it actively hurts alignment on harder regimes.
2. **Static QI level** collapses to 85 % in one class on `r2`, making it
   unreliable as an adaptation signal.

This spec defines the implementation for two replacement auxiliary tasks:

- **Candidate A: Top-of-Book Depletion Side** (replaces microprice)
- **Candidate B: Quote Revision Side** (replaces QI level)

Both are pure TTT tasks (current-window self-supervision only).

---

## Scope of Changes

The v_next auxiliary task bundle will contain four tasks:

```text
TASK_NAMES = ("ofi", "depletion", "quote_revision", "pressure_persistence")
```

This spec covers only **depletion** and **quote_revision**. The OFI task is
kept unchanged; pressure_persistence is a separate, lower-cost change (reuses
existing `qi` metadata channel) and is not detailed here.

---

## Part 1: Preprocessing — New Raw Metadata Channels

### 1.1 Current State

`compute_micro_meta()` in `src/data/preprocessing.py:206-290` produces a
`(T, 3)` array:

| Column | Channel | Source columns |
|--------|---------|---------------|
| 0 | microprice | `bid_1_price`, `ask_1_price`, `bid_1_size`, `ask_1_size` |
| 1 | spread | `ask_1_price - bid_1_price` |
| 2 | qi | Sum of `bid_{1..3}_size` vs `ask_{1..3}_size` |

### 1.2 Required New Channels

Both new tasks need **raw (un-normalized) top-of-book values** preserved
alongside the existing 3 computed channels.

| New channel index | Name | Source column | Notes |
|-------------------|------|---------------|-------|
| 3 | `bid_1_size_raw` | `bid_1_size` | Before volume compression |
| 4 | `ask_1_size_raw` | `ask_1_size` | Before volume compression |
| 5 | `bid_1_price_raw` | `bid_1_price` | Raw tick price |
| 6 | `ask_1_price_raw` | `ask_1_price` | Raw tick price |

### 1.3 Implementation: `compute_micro_meta()`

**File:** `src/data/preprocessing.py`, function `compute_micro_meta()`

Expand the return array from `(T, 3)` to `(T, 7)`:

```python
# --- existing channels (indices 0, 1, 2) ---
# microprice, spread, qi — unchanged

# --- new raw channels (indices 3, 4, 5, 6) ---
bid_1_size_raw = bid_1_size.copy()  # already loaded as float64
ask_1_size_raw = ask_1_size.copy()
bid_1_price_raw = bid_1_price.copy()
ask_1_price_raw = ask_1_price.copy()

# sanitize new channels identically
for arr in (bid_1_size_raw, ask_1_size_raw,
            bid_1_price_raw, ask_1_price_raw):
    arr[:] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

return np.stack(
    [microprice, spread, qi,
     bid_1_size_raw, ask_1_size_raw,
     bid_1_price_raw, ask_1_price_raw],
    axis=1,
).astype(np.float64, copy=False)
```

**Docstring update:** Returns shape `(T, 7)`. Document all 7 columns.

### 1.4 Downstream Cache Invalidation

The `micro_meta` array shape changes from `(T, 3)` to `(T, 7)`.

**File:** `src/data/mars_dataset.py`

- **Line 19:** Bump `_CACHE_VERSION` from `3` to `4`.
- No other cache logic changes needed — the existing `.npz` save/load stores
  `micro_meta` as an opaque array; the shape change propagates automatically.

### 1.5 Dataset `__getitem__`

**File:** `src/data/mars_dataset.py:149-156`

No code change needed. The `meta_tensor` returned to the aux generator will
automatically become `(W, 7)` instead of `(W, 3)`.

### 1.6 Test Updates

**File:** `tests/data/test_preprocessing.py`

- Update `compute_micro_meta` test assertions: expected shape `(T, 7)`.
- Add value-level assertions for channels 3-6 (match raw bid/ask price/size).

**File:** `tests/data/helpers.py`

- If helper `make_abm_dataframe()` is used to generate test data, verify it
  already produces `bid_1_price`, `ask_1_price`, `bid_1_size`, `ask_1_size`
  columns (it does, per the exploration).

---

## Part 2: Candidate A — Top-of-Book Depletion Side

### 2.1 Concept

Measures which side of the best queue is more strongly depleted in the suffix
window. A future mid-price move usually requires one side of the best quote to
become fragile first — this is a direct mechanical precursor.

### 2.2 Label Definition

Given `prefix_len = P = 80`, `suffix = [P : W)`, and metadata channels:

- `bid_1_size_raw` = `meta[:, :, 3]`
- `ask_1_size_raw` = `meta[:, :, 4]`

For each sample `i` in the batch:

```python
# Size at the boundary between prefix and suffix
prefix_end_bid = meta[i, P-1, 3]   # bid_1_size_raw at last prefix step
prefix_end_ask = meta[i, P-1, 4]   # ask_1_size_raw at last prefix step

# Maximum drawdown in the suffix
suffix_bid = meta[i, P:, 3]
suffix_ask = meta[i, P:, 4]

dep_bid = max(prefix_end_bid - min(suffix_bid), 0)
dep_ask = max(prefix_end_ask - min(suffix_ask), 0)

score = dep_bid - dep_ask
```

**Interpretation:**

- `score > 0`: bid side depleted more → downward pressure → class 2
- `score < 0`: ask side depleted more → upward pressure → class 0
- `score ~ 0`: balanced depletion → class 1

### 2.3 Vectorized NumPy Implementation

```python
def _compute_depletion_labels(
    meta: np.ndarray,
    prefix_len: int,
    threshold: float,
) -> np.ndarray:
    """Computes top-of-book depletion side labels.

    Args:
        meta: Shape (B, W, 7). Channels 3, 4 are bid/ask_1_size_raw.
        prefix_len: Prefix length (default 80).
        threshold: Neutral band half-width (fitted from training).

    Returns:
        Int64 array of shape (B,) with values in {0, 1, 2}.
    """
    prefix_end_bid = meta[:, prefix_len - 1, 3]       # (B,)
    prefix_end_ask = meta[:, prefix_len - 1, 4]       # (B,)

    suffix_bid = meta[:, prefix_len:, 3]               # (B, S)
    suffix_ask = meta[:, prefix_len:, 4]               # (B, S)

    dep_bid = np.maximum(
        prefix_end_bid - suffix_bid.min(axis=1), 0.0,
    )                                                   # (B,)
    dep_ask = np.maximum(
        prefix_end_ask - suffix_ask.min(axis=1), 0.0,
    )                                                   # (B,)

    score = dep_bid - dep_ask                           # (B,)
    return _bucketize_array(score, threshold)
```

### 2.4 Threshold Fitting

The depletion threshold `tau_dep` must be **fitted from R0 training data**
(same approach as OFI):

- Compute `|score|` for every training window.
- Set `tau_dep = quantile(|score|, 0.33)`.
- Keep fitted value fixed across all target regimes.

**Implementation:** Add a `depletion_threshold_` fitted attribute to the
generator, alongside the existing `ofi_threshold_`. The `fit()` method must
iterate over the training loader and compute depletion scores in parallel with
OFI scores.

### 2.5 Risk: Confounding from Rapid Refill

If the queue is hit and replenished repeatedly inside the suffix, `min(suffix)`
may not reflect the actual fragility. This is acceptable for v1 — ABM simulator
dynamics make rapid refill less likely than on real data.

---

## Part 3: Candidate B — Quote Revision Side

### 3.1 Concept

Measures whether quoting behavior in the suffix is net upward or net downward.
Directional quote revisions are closer to the mechanism of price discovery than
spread state alone.

### 3.2 Label Definition

Given `suffix = [P : W)` and metadata channels:

- `bid_1_price_raw` = `meta[:, :, 5]`
- `ask_1_price_raw` = `meta[:, :, 6]`

For each sample `i`:

```python
suffix_bid_price = meta[i, P:, 5]
suffix_ask_price = meta[i, P:, 6]

delta_bid = sum(sign(diff(suffix_bid_price)))
delta_ask = sum(sign(diff(suffix_ask_price)))

score = delta_bid + delta_ask
```

**Interpretation:**

- `score > 0`: net upward quote revision pressure → class 2
- `score < 0`: net downward quote revision pressure → class 0
- `score ~ 0`: flat or mixed → class 1

### 3.3 Vectorized NumPy Implementation

```python
def _compute_quote_revision_labels(
    meta: np.ndarray,
    prefix_len: int,
    threshold: float,
) -> np.ndarray:
    """Computes quote revision side labels.

    Args:
        meta: Shape (B, W, 7). Channels 5, 6 are bid/ask_1_price_raw.
        prefix_len: Prefix length (default 80).
        threshold: Neutral band half-width (fitted from training).

    Returns:
        Int64 array of shape (B,) with values in {0, 1, 2}.
    """
    suffix_bid_price = meta[:, prefix_len:, 5]         # (B, S)
    suffix_ask_price = meta[:, prefix_len:, 6]         # (B, S)

    # sign(diff) along the time axis, then sum
    delta_bid = np.sign(
        np.diff(suffix_bid_price, axis=1)
    ).sum(axis=1)                                       # (B,)
    delta_ask = np.sign(
        np.diff(suffix_ask_price, axis=1)
    ).sum(axis=1)                                       # (B,)

    score = delta_bid + delta_ask                       # (B,)
    return _bucketize_array(score, threshold)
```

### 3.4 Threshold Fitting

The quote revision threshold `tau_quote` must be **fitted from R0 training
data**:

- Compute `|score|` for every training window.
- Set `tau_quote = quantile(|score|, 0.33)`.
- Keep fitted value fixed across all target regimes.

**Implementation:** Add a `quote_revision_threshold_` fitted attribute to the
generator. The `fit()` method computes quote revision scores alongside OFI and
depletion scores in a single pass.

### 3.5 Risk: High-Variance Target in Noisy Regimes

Frequent small tick revisions may create a noisy target. If this happens (label
balance audit shows > 60 % neutral on all regimes), consider smoothing by
rounding diff values below a tick-size threshold to zero.

---

## Part 4: Generator Class Changes

### 4.1 File: `src/training/multi_signal_aux_label.py`

#### 4.1.1 Task Name Registry

```python
# Line 14 — replace
TASK_NAMES = ("ofi", "depletion", "quote_revision", "pressure_persistence")
```

#### 4.1.2 Constructor Changes

Add two new threshold parameters (to replace `microprice_threshold` and
`qi_threshold`):

```python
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
) -> None:
```

Note: `microprice_threshold` and `qi_threshold` are removed.
`depletion` and `quote_revision` use quantile-based fitting (like OFI), not
hand-set thresholds.

#### 4.1.3 `fit()` Method

The `fit()` method must now compute three fitted thresholds in one pass:

```python
def fit(self, loader: DataLoader) -> MultiSignalAuxLabelGenerator:
    all_abs_ofi: list[float] = []
    all_abs_dep: list[float] = []
    all_abs_qr: list[float] = []

    for batch in loader:
        x_batch = batch[0]
        meta_batch = batch[2]  # micro_meta tensor
        features = x_batch.squeeze(1).detach().cpu().numpy()
        meta_array = meta_batch.detach().cpu().numpy()

        for i in range(features.shape[0]):
            # OFI (unchanged)
            ofi_score = self._compute_ofi_score(features[i])
            all_abs_ofi.append(abs(ofi_score))

            # Depletion score
            dep_score = self._compute_single_depletion_score(
                meta_array[i],
            )
            all_abs_dep.append(abs(dep_score))

            # Quote revision score
            qr_score = self._compute_single_quote_revision_score(
                meta_array[i],
            )
            all_abs_qr.append(abs(qr_score))

    self.ofi_threshold_ = float(
        np.quantile(all_abs_ofi, self._ofi_neutral_quantile)
    )
    self.depletion_threshold_ = float(
        np.quantile(all_abs_dep, self._depletion_neutral_quantile)
    )
    self.quote_revision_threshold_ = float(
        np.quantile(all_abs_qr, self._quote_revision_neutral_quantile)
    )
    return self
```

#### 4.1.4 `generate()` Method

Replace microprice and QI label generation with depletion and quote revision:

```python
def generate(
    self,
    x: torch.Tensor,
    meta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x_array = self._to_feature_array(x)
    meta_array = self._to_meta_array(meta)
    suffix_start = self._validate_window_shapes(x_array, meta_array)

    # Task 0: OFI (unchanged)
    ofi_labels = np.empty(x_array.shape[0], dtype=np.int64)
    for index in range(x_array.shape[0]):
        ofi_labels[index] = _bucketize_scalar(
            self._compute_ofi_score(x_array[index]),
            self.ofi_threshold_,
        )

    # Task 1: Top-of-book depletion side (NEW)
    y_depletion = _compute_depletion_labels(
        meta_array, suffix_start, self.depletion_threshold_,
    )

    # Task 2: Quote revision side (NEW)
    y_quote_revision = _compute_quote_revision_labels(
        meta_array, suffix_start, self.quote_revision_threshold_,
    )

    # Task 3: Pressure persistence (replaces spread or QI)
    # ... (separate spec, uses existing qi channel)

    return (
        torch.from_numpy(ofi_labels),
        torch.from_numpy(y_depletion),
        torch.from_numpy(y_quote_revision),
        torch.from_numpy(y_pressure_persistence),
    )
```

#### 4.1.5 `_to_meta_array()` Validation

Update the shape check to expect 7 channels instead of 3:

```python
# Currently checks meta.shape[-1] == 3
# Change to meta.shape[-1] == 7
```

#### 4.1.6 `audit_loader()` Method

No structural change needed — it already iterates over `TASK_NAMES`.

#### 4.1.7 `get_config()` Method

Add fitted thresholds to the returned config dict:

```python
{
    ...,
    "depletion_threshold": self.depletion_threshold_,
    "quote_revision_threshold": self.quote_revision_threshold_,
}
```

---

## Part 5: Downstream Pipeline Changes

### 5.1 Config Defaults

**File:** `src/config/defaults.py`

```python
# Remove:
MULTI_SIGNAL_MICROPRICE_THRESHOLD = 0.01
MULTI_SIGNAL_QI_THRESHOLD = 0.15

# Add:
MULTI_SIGNAL_DEPLETION_NEUTRAL_QUANTILE = 0.33
MULTI_SIGNAL_QUOTE_REVISION_NEUTRAL_QUANTILE = 0.33
MULTI_SIGNAL_PRESSURE_PERSISTENCE_THRESHOLD = 0.05

# Update weights:
MULTI_SIGNAL_LAMBDA_AUX = (
    0.15,   # ofi (was 0.20, now ofi_acceleration continuity)
    0.35,   # depletion (was microprice 0.35)
    0.30,   # quote_revision (was qi 0.25)
    0.20,   # pressure_persistence (was spread 0.20)
)
```

### 5.2 Loss Function

**File:** `src/training/losses.py:57`

Change the hardcoded `4` check to use `TASK_NAMES`:

```python
# Before:
if len(lambda_aux) != 4:

# After:
from src.training.multi_signal_aux_label import TASK_NAMES
if len(lambda_aux) != len(TASK_NAMES):
```

Or, simpler: keep `!= 4` since the task count is still 4.

### 5.3 Model Architecture

**File:** `src/models/combined.py:85`

No change — `n_aux_tasks` remains `4`.

### 5.4 TTT Adapter Weights

**File:** `src/ttt/multi_signal_adapter.py:22`

```python
DEFAULT_MULTI_SIGNAL_WEIGHTS = (0.15, 0.35, 0.30, 0.20)
```

### 5.5 Inference Result Dataclass

**File:** `src/ttt/infer_multisignal.py:31-65`

Replace field names:

```python
@dataclass
class MultiSignalTTTSampleResult:
    ...
    aux_loss_ofi: float
    aux_loss_depletion: float           # was aux_loss_microprice
    aux_loss_quote_revision: float      # was aux_loss_qi
    aux_loss_pressure_persistence: float # was aux_loss_spread
    ...
```

### 5.6 Training Script CLI

**File:** `scripts/train_abm_multisignal.py`

- Replace `--microprice-threshold` and `--qi-threshold` arguments with
  `--depletion-neutral-quantile` and `--quote-revision-neutral-quantile`.
- Update `--lambda-aux` metavar to
  `("OFI", "DEPLETION", "QUOTE_REV", "PERSIST")`.

### 5.7 Inference Script Hardcoded Task Accessors

**File:** `scripts/infer_abm_multisignal_ttt.py:424-427`

Replace hardcoded field names:

```python
per_task_losses["ofi"].append(result.aux_loss_ofi)
per_task_losses["depletion"].append(result.aux_loss_depletion)
per_task_losses["quote_revision"].append(result.aux_loss_quote_revision)
per_task_losses["pressure_persistence"].append(
    result.aux_loss_pressure_persistence,
)
```

---

## Part 6: Pre-Training Gate — Label Balance Audit

Before committing to a full training run, run `audit_loader()` on
`r0/r1/r2/r3` and verify:

| Criterion | Threshold | Action if violated |
|-----------|-----------|-------------------|
| Any class < 10 % | Hard gate | Adjust quantile or switch to per-regime quantile fitting |
| Neutral class > 60 % | Soft warning | Consider tightening the quantile from 0.33 to 0.25 |
| Class distribution identical across regimes | Soft warning | May indicate the task carries regime identity, not decision info |

This audit must be performed **after** fitting thresholds on R0 training data
and **before** training the model.

---

## Part 7: Files Modified (Summary)

| File | Change |
|------|--------|
| `src/data/preprocessing.py` | Expand `compute_micro_meta()` output from `(T,3)` to `(T,7)` |
| `src/data/mars_dataset.py` | Bump `_CACHE_VERSION` to 4 |
| `src/training/multi_signal_aux_label.py` | Replace `TASK_NAMES`; rewrite `__init__`, `fit`, `generate`; add `_compute_depletion_labels`, `_compute_quote_revision_labels` |
| `src/config/defaults.py` | Replace threshold constants, update weights |
| `src/training/losses.py` | (Optional) make length check dynamic |
| `src/ttt/multi_signal_adapter.py` | Update `DEFAULT_MULTI_SIGNAL_WEIGHTS` |
| `src/ttt/infer_multisignal.py` | Rename result dataclass fields |
| `scripts/train_abm_multisignal.py` | Update CLI args |
| `scripts/infer_abm_multisignal_ttt.py` | Update hardcoded field names |
| `tests/data/test_preprocessing.py` | Update `compute_micro_meta` assertions |

---

## Part 8: Verification Plan

1. **Unit tests:** Run `pytest tests/data/test_preprocessing.py` — verify new
   `(T, 7)` shape and channel values.
2. **Label audit:** Run `audit_loader()` on all 4 regimes; confirm no class
   below 10 %.
3. **Smoke training:** 1-epoch training on R0 with the new 4-task bundle;
   verify per-task loss decreases and no NaN.
4. **TTT inference dry run:** Run on a small slice of `test_r1`; verify
   adaptation triggers and per-task loss logging uses correct field names.
5. **Full batch:** Locked-batch comparison against
   `outputs_abm_multisignal/` baseline using the same adaptation arms
   (BN-only, BN + aux heads).
