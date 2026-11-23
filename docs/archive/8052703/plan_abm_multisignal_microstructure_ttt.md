# ABM Pure TTT: Multi-Signal Microstructure Pseudo-Labels

**Date:** 2026-04-05
**Dataset:** `lob-abm-simulator` (`test_r0` - `test_r3`)
**Focus:** pure test-time training using current-window microstructure
pseudo-labels only

---

## 1. Objective

The current ABM TTT path uses a single OFI-based auxiliary task. That setup
is too brittle on `r2` and `r3` because the auxiliary loss is not a stable
proxy for main-task error under shift.

This plan proposes a stricter TTT-compatible alternative:

```text
Keep OFI as one weak continuity signal, but combine it with several
additional microstructure pseudo-labels constructed only from the current
input window, and adapt the model by predicting those pseudo-labels from
a restricted view of the same window.
```

This is intended to remain pure TTT:

- no future main-task labels
- no delayed supervision
- no target-regime train labels
- no information from outside the current inference window

---

## 2. Core Hypothesis

- The current OFI sign target is too narrow to characterize the local market
  state under `r2/r3`.
- OFI should not be discarded completely, because it still captures useful
  order-flow pressure information and keeps continuity with the current
  system.
- A bundle of microstructure pseudo-labels should better describe the local
  state that precedes correct main-task decisions.
- If the model is adapted to preserve several microstructure relations at
  once, the update direction should be less regime-fragile than a single
  OFI loss.
- The main expected benefit is not a higher raw accuracy ceiling, but a more
  stable recovery of class balance and macro F1 on the hard regimes.

---

## 3. Why This Plan Still Qualifies as TTT

All pseudo-labels in this plan are derived from the current inference sample
itself.

Given one input window `x` of length `100`:

- the main-task prediction still uses the current sample
- the pseudo-labels are computed from statistics of the same current sample
- no future snapshots beyond the window are used
- no realized price outcome beyond the current sample is used

To avoid trivial identity mapping, the auxiliary predictor does not see the
entire unmodified window. Instead it receives a restricted view:

- prefix-only view, or
- masked-suffix view

The pseudo-labels are computed from the full current window. This makes the
task self-supervised rather than tautological.

---

## 4. Information Recovery Problem and Solution

### 4.1 Problem statement

The model operates on a preprocessed 40-dimensional feature vector per
snapshot. The 40 features are arranged as:

```text
dim  0- 9: bid_distance[1..10]  = |round((ask_1 - bid_k) / tick) - 1| / d_max
dim 10-19: bid_volume[1..10]    = 1 - exp(-raw_volume / k)
dim 20-29: ask_distance[1..10]  = |round((ask_k - bid_1) / tick) - 1| / d_max
dim 30-39: ask_volume[1..10]    = 1 - exp(-raw_volume / k)
```

This normalization discards absolute price levels. The recoverability of
each pseudo-label signal from these features is:

| Signal | Recoverable? | Detail |
|--------|-------------|--------|
| OFI | Yes (exact) | `compute_ofi_steps()` already inverts volumes |
| Queue imbalance | Yes (accurate) | Invert `v_raw = -k * log(1 - v_scaled)` for levels 1-3 |
| Spread | Yes (exact) | `spread_ticks = distance[0] * d_max + 1` for typical spreads |
| Microprice | **No** | Requires absolute `ask_1_price`, `bid_1_price` |

Microprice is the blocker. It equals
`(ask_1 * bid_1_vol + bid_1 * ask_1_vol) / (bid_1_vol + ask_1_vol)`,
which needs the raw quote prices that normalization discards.

### 4.2 Solution: pre-compute metadata at preprocessing time

The preprocessing pipeline already has access to the raw dataframe.
Compute the microstructure metadata before normalization and store it
as a side-channel array alongside the 40-dim features.

This follows the same pattern already used for OFI step scores:
`preprocess_episode()` receives the raw `df`, computes derived signals,
and returns them alongside `feats` and `labels`.

Concrete change: extend `preprocess_episode()` to also return a
per-snapshot metadata array of shape `(T, 3)`:

```text
col 0: microprice  — volume-weighted mid-price (float64)
col 1: spread      — best_ask - best_bid (float64)
col 2: qi          — (bid_depth_3 - ask_depth_3)
                     / (bid_depth_3 + ask_depth_3 + eps) (float64)
```

These three scalars per snapshot cost ~24 bytes/row, negligible relative
to the 160-byte feature row. The 40-dim model input is unchanged.

---

## 5. Task Construction

### 5.1 View split

Recommended v1 split:

- full window length: `W = 100`
- prefix length: `P = 80` (adaptation view)
- suffix length: `S = 20` (pseudo-label source)

Implementation: keep the full `(1, 1, 100, 40)` tensor shape. For the
auxiliary forward pass, zero-mask positions `[80:100]` in the time
dimension. The main prediction always uses the full unmasked window.

### 5.2 Pseudo-label set

The v1 plan uses four pseudo-label tasks, each producing a 3-class label.

#### Task A: OFI sign bucket

Compute OFI on the suffix portion of the feature window only.

```text
ofi_steps = compute_ofi_steps(feats[80:100])
ofi_score = sum(ofi_steps[1:])
```

Label mapping (reuses existing threshold fitted on `R0_train`):

- class `0`: `ofi_score < -threshold`
- class `1`: `|ofi_score| <= threshold`
- class `2`: `ofi_score > threshold`

#### Task B: Microprice trend bucket

Use the pre-computed `microprice` column from the metadata array.

```text
delta = meta[99].microprice - meta[80].microprice
```

Label:

- class `0`: `delta < -0.01` (down)
- class `1`: `|delta| <= 0.01` (neutral, one tick)
- class `2`: `delta > 0.01` (up)

#### Task C: Queue imbalance bucket

Use the pre-computed `qi` column from the metadata array.

```text
qi_mean = mean(meta[80:100].qi)
```

Label:

- class `0`: `qi_mean < -0.15` (ask-heavy)
- class `1`: `-0.15 <= qi_mean <= 0.15` (balanced)
- class `2`: `qi_mean > 0.15` (bid-heavy)

#### Task D: Spread regime

Use the pre-computed `spread` column from the metadata array.

```text
prefix_median = median(meta[0:80].spread)
suffix_median = median(meta[80:100].spread)
delta_spread  = suffix_median - prefix_median
```

Label:

- class `0`: `delta_spread < -0.01` (narrowed)
- class `1`: `|delta_spread| <= 0.01` (unchanged)
- class `2`: `delta_spread > 0.01` (widened)

### 5.3 Optional v2 task

If v1 is promising, add suffix realized volatility bucket.
Do not include in the first implementation round.

---

## 6. Model Design

### 6.1 Shared backbone

Reuse the standard `DeepLobBackbone` and `main_head` unchanged.

### 6.2 Auxiliary heads

Replace the single `aux_head` with four lightweight heads, all
`ClassificationHead(lstm_hidden=64, num_classes=3)`:

- `aux_ofi_head`
- `aux_microprice_head`
- `aux_qi_head`
- `aux_spread_head`

All four heads share the same backbone embedding.

### 6.3 Train-time objective

```text
L_total = L_main
        + 0.20 * L_ofi
        + 0.35 * L_microprice
        + 0.25 * L_qi
        + 0.20 * L_spread
```

The auxiliary losses are computed from the **masked-input embedding**
(prefix-only view). The main loss is computed from the **full-input
embedding**. This requires two backbone forward passes per sample.

---

## 7. Test-Time Adaptation Protocol

### 7.1 Combined auxiliary loss

At test time, compute:

```text
L_ms = 0.20 * L_ofi
     + 0.35 * L_microprice
     + 0.25 * L_qi
     + 0.20 * L_spread
```

Use `L_ms` in place of the current single OFI loss for:

- shift detection
- learning-rate gating
- adaptation acceptance gate

The main prediction is still logged from the full unmasked input.

### 7.2 Candidate adaptation targets

| ID | Adapt target | Purpose |
|---|---|---|
| `S1_BN` | `bn_affine` | conservative control |
| `S2_BN_HEADS` | `bn_affine + 4 aux heads` | target-specific calibration |
| `S3_BN_INC_HEADS` | `bn_inception + 4 aux heads` | stronger capacity test |

Do not update LSTM in v1.

---

## 8. Locked Batch Rules

- Train exactly one `R0_baseline` checkpoint with `--seed 1337`
- Use that checkpoint for every zero-shot and TTT arm in the batch
- Use the same `r1/r2/r3` test episode lists for all arms
- Do not use target-regime labels
- Do not overwrite earlier ABM output roots

Fresh output root:

```bash
OUT=/scratch/project_2017700/deeplob_ttt_outputs/abm_multisignal_ttt_v1
```

---

## 9. Experiment Matrix

### 9.1 Controls

| ID | Split | Purpose |
|---|---|---|
| `E0` | `r1` | zero-shot control |
| `E0` | `r2` | zero-shot control |
| `E0` | `r3` | zero-shot control |

If compute budget allows, also rerun `E12_BN` (OFI-only TTT) on
`r1/r2/r3` as a same-batch comparison.

### 9.2 Multi-signal TTT arms

| ID | Target | Regimes |
|---|---|---|
| `S1_BN` | `bn_affine` | `r1`, `r2`, `r3` |
| `S2_BN_HEADS` | `bn_affine + aux heads` | `r1`, `r2`, `r3` |
| `S3_BN_INC_HEADS` | `bn_inception + aux heads` | `r1`, `r2`, `r3` |

---

## 10. Required Outputs

### 10.1 Standard outputs

`accuracy`, `macro_f1`, per-class precision/recall/F1, prediction counts,
`detection_rate`, `adaptation_rate`, `acceptance_rate`, `rollback_rate`,
`mean_eta`, `mean_loss_reduction`, `mean_kl_post_pre`, `mean_delta_margin`.

### 10.2 New target-quality outputs

Per regime per run:

- `spearman(ofi_loss, main_error)`
- `spearman(microprice_loss, main_error)`
- `spearman(qi_loss, main_error)`
- `spearman(spread_loss, main_error)`
- `spearman(L_ms, main_error)`
- per-task auxiliary accuracy for all four pseudo-labels

The most important comparison is:

```text
Is spearman(L_ms, main_error) stronger and more stable than
the standalone spearman(ofi_loss, main_error)?
```

---

## 11. Success Criteria

- `L_ms` is more positively correlated with main-task error than OFI loss
- at least one arm improves `r2` macro F1 over `E0`
- at least one arm improves or preserves `r3` macro F1 over `E0`
- gains come with healthier per-class metrics, not a new class collapse

Strongest positive outcome: `S2_BN_HEADS` or `S3_BN_INC_HEADS` beats
same-batch `E12_BN` on both `r2` and `r3`.

---

## 12. Failure Interpretation

If this plan fails:

- current-window pseudo-labels are still too weakly aligned with
  main-task errors
- the restricted-view design is too hard or too easy
- the adaptation target is still too shallow
- the baseline representation itself is too shift-fragile

Next steps would be consistency-based objectives or delayed supervision.

---

## 13. Engineering Specification

This section maps every planned change to concrete files, classes, methods,
and data shapes. Each subsection corresponds to one layer of the existing
pipeline. The developer should implement them in the order listed.

### 13.1 Layer 0: Preprocessing — metadata computation

**Goal:** compute raw microprice, spread, and queue imbalance per snapshot
before the normalization step discards absolute prices.

**File:** `src/data/preprocessing.py`

**New function:**

```python
def compute_micro_meta(
    df: pd.DataFrame,
    depth: int = 10,
    qi_depth: int = 3,
    eps: float = 1e-8,
) -> np.ndarray:
    """Computes per-snapshot microstructure metadata from raw LOB.

    Args:
        df: Raw LOB dataframe, one row per snapshot.
        depth: Available book depth (used for column resolution).
        qi_depth: Number of levels aggregated for queue imbalance.
        eps: Denominator floor for queue imbalance.

    Returns:
        Array of shape (T, 3) with dtype float64.
        Column 0: microprice
        Column 1: spread (best_ask - best_bid)
        Column 2: queue imbalance (bid - ask) / (bid + ask + eps)
    """
```

Implementation details:

```python
ask_1_price = df[pick_level_col(df, "ask", "price", 1)].to_numpy(
    dtype=np.float64)
bid_1_price = df[pick_level_col(df, "bid", "price", 1)].to_numpy(
    dtype=np.float64)
ask_1_size = df[pick_level_col(df, "ask", "size", 1)].to_numpy(
    dtype=np.float64)
bid_1_size = df[pick_level_col(df, "bid", "size", 1)].to_numpy(
    dtype=np.float64)

# Microprice
denom = bid_1_size + ask_1_size + eps
microprice = (ask_1_price * bid_1_size
              + bid_1_price * ask_1_size) / denom

# Spread
spread = ask_1_price - bid_1_price

# Queue imbalance (levels 1..qi_depth)
bid_depth = np.zeros(len(df), dtype=np.float64)
ask_depth = np.zeros(len(df), dtype=np.float64)
for level in range(1, qi_depth + 1):
    bid_depth += df[pick_level_col(df, "bid", "size", level)
                    ].to_numpy(dtype=np.float64)
    ask_depth += df[pick_level_col(df, "ask", "size", level)
                    ].to_numpy(dtype=np.float64)
qi = (bid_depth - ask_depth) / (bid_depth + ask_depth + eps)

# Sanitize NaN/Inf
microprice = np.nan_to_num(microprice, nan=0.0,
                           posinf=0.0, neginf=0.0)
spread = np.nan_to_num(spread, nan=0.0,
                       posinf=0.0, neginf=0.0)
qi = np.nan_to_num(qi, nan=0.0, posinf=0.0, neginf=0.0)

meta = np.stack([microprice, spread, qi], axis=1)
# shape (T, 3), dtype float64
return meta.astype(np.float64)
```

**Modify `preprocess_episode()`** to call `compute_micro_meta()` and
return it as a fourth element:

```python
def preprocess_episode(
    df, depth=10, horizon=50, volume_scale_k=2000.0,
    price_clip_ticks=20.0, price_missing_sentinel=-1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (feats, labels, ofi_steps, micro_meta)."""
    feats, tick_size = make_snapshot_features(...)
    labels = compute_midprice_labels(...)
    ofi_steps = compute_ofi_steps(...)
    micro_meta = compute_micro_meta(df, depth=depth)
    return feats, labels, ofi_steps, micro_meta
```

**Update `__all__`** to export `compute_micro_meta`.

**Backward compatibility:** the existing call sites that do
`feats, labels, _ = preprocess_episode(...)` will continue to work
because unpacking three from a 4-tuple raises `ValueError`. Every call
site must be updated to unpack four values or use
`feats, labels, ofi_steps, *_ = preprocess_episode(...)`.

Existing call sites to update:

| File | Current usage |
|------|---------------|
| `src/data/mars_dataset.py:277` | `feats, labels, _ = preprocess_episode(...)` |

Update to:

```python
feats, labels, _, micro_meta = preprocess_episode(...)
```

---

### 13.2 Layer 1: Cache — store and load metadata

**Goal:** persist `micro_meta` in the `.npz` episode cache so that it is
computed once from the raw parquet and reused thereafter.

**File:** `src/data/mars_dataset.py`

**Step 1 — bump cache version** (line 19):

```python
_CACHE_VERSION = 3   # was 2
```

This forces automatic cache regeneration on next load.

**Step 2 — extend `_EpisodeRecord`** (line 23):

```python
@dataclass
class _EpisodeRecord:
    episode_name: str
    feats: np.ndarray           # (T, 40)
    labels: np.ndarray          # (T,)
    micro_meta: np.ndarray      # (T, 3)
    valid_start_indices: np.ndarray
```

**Step 3 — extend `_load_episode()`** (line 254):

In the `else` branch (preprocessing from parquet), capture `micro_meta`:

```python
feats, labels, _, micro_meta = preprocess_episode(
    df=dataframe,
    depth=self.depth,
    horizon=self.horizon,
    volume_scale_k=self.volume_scale_k,
    price_clip_ticks=self.price_clip_ticks,
    price_missing_sentinel=self.price_missing_sentinel,
)
```

When writing the `.npz`, add:

```python
np.savez_compressed(
    cache_path,
    feats=feats,
    labels=labels,
    micro_meta=micro_meta,       # <-- NEW
    top_of_book_valid=top_of_book_valid,
    tick_size=...,
    num_rows=...,
    # ... existing metadata fields ...
)
```

**Step 4 — extend `_load_compatible_cache()`** (line 207):

Add `"micro_meta"` to `required_keys`. In the return dict:

```python
return {
    "feats": cached["feats"],
    "labels": cached["labels"],
    "micro_meta": cached["micro_meta"],   # <-- NEW
    "top_of_book_valid": ...,
    "num_rows": ...,
}
```

In the `_load_episode()` cache-hit path, load:

```python
micro_meta = cached_data["micro_meta"]
```

And pass to the record:

```python
return _EpisodeRecord(
    episode_name=episode_dir.name,
    feats=feats,
    labels=labels,
    micro_meta=micro_meta,
    valid_start_indices=valid_start_indices,
)
```

---

### 13.3 Layer 2: Dataset — expose metadata to DataLoader

**Goal:** make `micro_meta` accessible per-window alongside `(x, y_main)`
without breaking existing code that consumes 2-tuples.

**File:** `src/data/mars_dataset.py`

**Approach:** add a boolean flag `return_micro_meta` to the constructor.
When `True`, `__getitem__` returns a 3-tuple `(x, y_main, meta_window)`.
When `False` (default), behavior is unchanged.

**Constructor change:**

```python
def __init__(
    self,
    split_dir: str,
    ...,
    return_micro_meta: bool = False,    # <-- NEW
):
    ...
    self.return_micro_meta = return_micro_meta
```

**`__getitem__` change:**

```python
def __getitem__(self, idx):
    ...  # existing episode/index resolution unchanged
    x_tensor = torch.from_numpy(x_slice).unsqueeze(0)
    y_main = torch.tensor(
        int(episode.labels[end_index]), dtype=torch.int64)

    if self.return_micro_meta:
        meta_slice = np.ascontiguousarray(
            episode.micro_meta[
                start_index : start_index + self.window
            ]
        )
        meta_tensor = torch.from_numpy(
            meta_slice.astype(np.float32, copy=False))
        return x_tensor, y_main, meta_tensor

    return x_tensor, y_main
```

`meta_tensor` shape: `(W, 3)` where `W = 100`.

**File:** `src/data/abm_dataset.py`

Pass `return_micro_meta` through to `super().__init__()`:

```python
class AbmDataset(MarsDataset):
    def __init__(
        self,
        split_dir: str,
        ...,
        return_micro_meta: bool = False,
    ):
        ...
        super().__init__(
            ...,
            return_micro_meta=return_micro_meta,
        )
```

---

### 13.4 Layer 3: Pseudo-label generator

**Goal:** replace `AuxLabelGenerator` with a new class that produces
four 3-class labels from the feature tensor and the metadata tensor.

**New file:** `src/training/multi_signal_aux_label.py`

**Class: `MultiSignalAuxLabelGenerator`**

```python
class MultiSignalAuxLabelGenerator:
    """Generates four microstructure pseudo-labels per window.

    Tasks:
        A: OFI sign (from 40-dim features, suffix only)
        B: Microprice trend (from metadata)
        C: Queue imbalance (from metadata)
        D: Spread regime (from metadata)

    Args:
        prefix_len: Adaptation view length. Default 80.
        ofi_mode: OFI aggregation mode. Default "cumulative".
        ofi_neutral_quantile: Quantile for OFI threshold.
            Default 0.33.
        volume_scale_k: Matches preprocessing. Default 10.0.
        microprice_threshold: Neutral band. Default 0.01.
        qi_threshold: QI neutral band. Default 0.15.
        spread_threshold: Spread change neutral band. Default 0.01.
    """

    def __init__(self, ...): ...

    def fit(self, loader: DataLoader) -> MultiSignalAuxLabelGenerator:
        """Fits OFI neutral threshold on training data.

        Args:
            loader: DataLoader yielding (x, y_main, meta) 3-tuples.
        """

    def generate(
        self,
        x: torch.Tensor,
        meta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor]:
        """Generates four pseudo-labels for a batch.

        Args:
            x: Feature batch (B, 1, W, 40).
            meta: Metadata batch (B, W, 3).

        Returns:
            (y_ofi, y_microprice, y_qi, y_spread),
            each of shape (B,) with values in {0, 1, 2}.
        """

    def generate_masked_input(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Returns the prefix-only masked copy of x.

        Zeros out positions [prefix_len:] in the time dimension.

        Args:
            x: (B, 1, W, 40).

        Returns:
            x_masked: (B, 1, W, 40) with suffix zeroed.
        """
```

**`generate()` pseudo-code:**

```python
def generate(self, x, meta):
    B, _, W, _ = x.shape
    suffix_start = self.prefix_len  # 80

    # Task A: OFI (from features, suffix only)
    feats_np = x.squeeze(1).detach().cpu().numpy()
    ofi_labels = []
    for i in range(B):
        suffix_feats = feats_np[i, suffix_start:]  # (S, 40)
        ofi_steps = compute_ofi_steps(
            suffix_feats, volume_scale_k=self._volume_scale_k)
        score = float(ofi_steps[1:].sum())
        ofi_labels.append(
            _bucketize_scalar(score, self.ofi_threshold_))
    y_ofi = torch.tensor(ofi_labels, dtype=torch.int64)

    # Task B-D: from metadata
    meta_np = meta.detach().cpu().numpy()  # (B, W, 3)
    suffix_meta = meta_np[:, suffix_start:]  # (B, S, 3)
    prefix_meta = meta_np[:, :suffix_start]  # (B, P, 3)

    # B: microprice trend
    delta_mp = suffix_meta[:, -1, 0] - suffix_meta[:, 0, 0]
    y_mp = _bucketize_array(
        delta_mp, self.microprice_threshold)

    # C: queue imbalance
    qi_mean = suffix_meta[:, :, 2].mean(axis=1)
    y_qi = _bucketize_array(qi_mean, self.qi_threshold)

    # D: spread regime
    prefix_spread_median = np.median(
        prefix_meta[:, :, 1], axis=1)
    suffix_spread_median = np.median(
        suffix_meta[:, :, 1], axis=1)
    delta_spread = suffix_spread_median - prefix_spread_median
    y_spread = _bucketize_array(
        delta_spread, self.spread_threshold)

    return (y_ofi,
            torch.from_numpy(y_mp),
            torch.from_numpy(y_qi),
            torch.from_numpy(y_spread))
```

**Helper functions** (module-level in the same file):

```python
def _bucketize_scalar(value, threshold):
    if value < -threshold:
        return 0
    if value > threshold:
        return 2
    return 1

def _bucketize_array(values, threshold):
    labels = np.ones(len(values), dtype=np.int64)
    labels[values < -threshold] = 0
    labels[values > threshold] = 2
    return labels
```

---

### 13.5 Layer 4: Model — multi-head architecture

**Goal:** extend `DeepLobWithAux` from 1 aux head to 4 aux heads.

**File:** `src/models/combined.py`

**New class: `DeepLobWithMultiAux`**

```python
class DeepLobWithMultiAux(nn.Module):
    """DeepLOB backbone with main head and four auxiliary heads.

    Args:
        Same as DeepLobWithAux, plus:
        n_aux_tasks: Number of auxiliary tasks. Default 4.
    """

    def __init__(
        self,
        window=100, n_features=40, cnn_channels=32,
        inception_out_channels=64, lstm_hidden=64,
        lstm_layers=1, leaky_slope=0.01,
        n_classes_main=3, n_classes_aux=3,
        n_aux_tasks=4,
    ):
        super().__init__()
        self.backbone = DeepLobBackbone(...)
        self.main_head = ClassificationHead(
            lstm_hidden, n_classes_main)
        self.aux_heads = nn.ModuleList([
            ClassificationHead(lstm_hidden, n_classes_aux)
            for _ in range(n_aux_tasks)
        ])

    def forward(self, x):
        """Full-view forward: main head + all aux heads.

        Returns:
            (logits_main, [logits_aux_0, ..., logits_aux_3])
        """
        emb = self.backbone(x)
        logits_main = self.main_head(emb)
        logits_aux = [head(emb) for head in self.aux_heads]
        return logits_main, logits_aux

    def forward_aux_only(self, x):
        """Restricted-view forward: aux heads only.

        Used during training and TTT. Caller is responsible
        for masking x before passing it in.

        Returns:
            [logits_aux_0, ..., logits_aux_3]
        """
        emb = self.backbone(x)
        return [head(emb) for head in self.aux_heads]
```

**Aux head ordering convention** (fixed by index):

| Index | Head name | Task |
|-------|-----------|------|
| 0 | `aux_heads[0]` | OFI sign |
| 1 | `aux_heads[1]` | Microprice trend |
| 2 | `aux_heads[2]` | Queue imbalance |
| 3 | `aux_heads[3]` | Spread regime |

---

### 13.6 Layer 5: Loss — multi-signal combined loss

**File:** `src/training/losses.py`

**New class: `MultiSignalCombinedLoss`**

```python
class MultiSignalCombinedLoss(nn.Module):
    """Weighted sum of main CE + four auxiliary CE losses.

    L_total = CE_main + sum(lambda_i * CE_aux_i)

    Args:
        lambda_aux: Tuple of 4 aux weights.
            Default (0.20, 0.35, 0.25, 0.20) for
            (ofi, microprice, qi, spread).
    """

    def __init__(
        self,
        lambda_aux: tuple[float, ...] = (0.20, 0.35, 0.25, 0.20),
    ):
        super().__init__()
        self.lambda_aux = lambda_aux
        self._ce = nn.CrossEntropyLoss()

    def forward(
        self,
        logits_main,
        logits_aux_list,
        y_main,
        y_aux_tuple,
    ):
        """Computes combined loss.

        Args:
            logits_main: (B, 3).
            logits_aux_list: List of 4 tensors, each (B, 3).
            y_main: (B,).
            y_aux_tuple: Tuple of 4 tensors, each (B,).

        Returns:
            (loss_total, loss_main_detached,
             [loss_aux_0_detached, ..., loss_aux_3_detached])
        """
        loss_main = self._ce(logits_main, y_main)
        loss_total = loss_main.clone()
        aux_losses = []
        for i, (logits, y, w) in enumerate(zip(
                logits_aux_list, y_aux_tuple, self.lambda_aux)):
            loss_i = self._ce(logits, y)
            loss_total = loss_total + w * loss_i
            aux_losses.append(loss_i.detach())
        return loss_total, loss_main.detach(), aux_losses
```

---

### 13.7 Layer 6: Training — multi-signal trainer

**Goal:** train `DeepLobWithMultiAux` with the multi-signal loss. Two
forward passes per batch: full view for main head, masked view for aux
heads.

**File:** `src/training/trainer.py`

**New class: `MultiSignalTrainer`** (or add as a mode to existing
`BaselineTrainer` — developer's choice).

**Training loop core logic** (per-batch):

```python
x, y_main, meta = batch
x = x.to(device)
y_main = y_main.to(device)
meta = meta.to(device)

# Generate four pseudo-labels
y_ofi, y_mp, y_qi, y_sp = aux_gen.generate(x, meta)
y_aux_tuple = (y_ofi.to(device), y_mp.to(device),
               y_qi.to(device), y_sp.to(device))

# Full-view forward for main head
logits_main, _ = model(x)

# Masked-view forward for aux heads
x_masked = aux_gen.generate_masked_input(x)
logits_aux_list = model.forward_aux_only(x_masked)

# Combined loss
loss_total, _, _ = criterion(
    logits_main, logits_aux_list, y_main, y_aux_tuple)

loss_total.backward()
clip_grad_norm_(model.parameters(), grad_clip)
optimizer.step()
```

**Important:** the two forward passes share the same backbone parameters
and both contribute gradients through `loss_total.backward()`.

---

### 13.8 Layer 7: TTT inference — replace single OFI with L_ms

**Goal:** modify `TTTInference` to compute the combined `L_ms` loss and
use it for shift detection, LR gating, and adaptation.

**File:** `src/ttt/infer_ttt.py`

**Key changes:**

1. **Constructor** now accepts:
   - `MultiSignalAuxLabelGenerator` instead of `AuxLabelGenerator`
   - `DeepLobWithMultiAux` instead of `DeepLobWithAux`

2. **Replace `_compute_ofi_aux_loss()`** with:

```python
def _compute_multisignal_aux_loss(
    self,
    x: torch.Tensor,
    meta: torch.Tensor,
) -> tuple[float, list[float]]:
    """Computes L_ms and per-task losses for one window.

    Args:
        x: (1, 1, W, 40).
        meta: (1, W, 3).

    Returns:
        (L_ms_scalar, [ofi_loss, mp_loss, qi_loss, sp_loss])
    """
    y_ofi, y_mp, y_qi, y_sp = self._aux_gen.generate(x, meta)
    x_masked = self._aux_gen.generate_masked_input(x)
    with torch.no_grad():
        logits_aux_list = self._model.forward_aux_only(x_masked)

    weights = (0.20, 0.35, 0.25, 0.20)
    labels = (y_ofi, y_mp, y_qi, y_sp)
    ce = nn.CrossEntropyLoss()
    per_task = []
    L_ms = 0.0
    for logits, y, w in zip(logits_aux_list, labels, weights):
        loss = float(ce(logits.to(self._device),
                        y.to(self._device)).item())
        per_task.append(loss)
        L_ms += w * loss
    return L_ms, per_task
```

3. **`process_window()`** now receives `meta` alongside `x`:

```python
def process_window(
    self,
    x: torch.Tensor,
    meta: torch.Tensor,
) -> TTTSampleResult:
```

4. **Shift detector** receives `L_ms` (a single float) as the loss
   signal. No change to the detector API is needed.

5. **Adaptation step** in `LSTMAdapter.adapt()`:

   The adapter currently calls `self._model(x)` to get `logits_aux`,
   computes OFI CE loss, and runs backward. Change this to call
   `model.forward_aux_only(x_masked)`, compute `L_ms` from four heads,
   and run backward on `L_ms`.

**File:** `src/ttt/adapt_lstm.py`

The `adapt()` method currently:

```python
# Before update
_, logits_aux_before = model(x)
loss_before = ce(logits_aux_before, y_aux)

# Gradient step
loss_before.backward()
optimizer.step()

# After update
_, logits_aux_after = model(x)
loss_after = ce(logits_aux_after, y_aux)
```

Change to:

```python
# Before update
logits_aux_list_before = model.forward_aux_only(x_masked)
loss_before = sum(w * ce(l, y)
    for l, y, w in zip(logits_aux_list_before,
                       y_aux_tuple, weights))

# Gradient step
loss_before.backward()
optimizer.step()

# After update
logits_aux_list_after = model.forward_aux_only(x_masked)
loss_after = sum(w * ce(l, y)
    for l, y, w in zip(logits_aux_list_after,
                       y_aux_tuple, weights))
```

**For `_get_target_named_params()`**: add new adapt_target options
that include aux heads:

```python
if adapt_target == "bn_aux_heads":
    return _dedupe_named_params(
        _get_bn_named_params(model)
        + _get_aux_heads_named_params(model))
if adapt_target == "bn_inception_aux_heads":
    return _dedupe_named_params(
        _get_bn_named_params(model)
        + _get_inception_named_params(model)
        + _get_aux_heads_named_params(model))
```

New helper:

```python
def _get_aux_heads_named_params(model):
    params = []
    for name, param in model.named_parameters():
        if name.startswith("aux_heads."):
            params.append((name, param))
    return params
```

---

### 13.9 Layer 8: Inference DataLoader

**Goal:** the TTT inference loop iterates batch_size=1 over episodes.
It must now yield `(x, y_main, meta)` 3-tuples.

**File:** `scripts/infer_abm_ttt.py` (and `src/data/dataloader.py` if
a build-loader helper is modified).

When constructing the inference dataset, pass `return_micro_meta=True`:

```python
dataset = AbmDataset(
    split_dir=...,
    episode_names=...,
    return_micro_meta=True,
    ...,
)
```

The inference loop changes from:

```python
for x, y_main in loader:
    result = ttt.process_window(x)
```

To:

```python
for x, y_main, meta in loader:
    result = ttt.process_window(x, meta)
```

---

### 13.10 Layer 9: Training script

**New file:** `scripts/train_abm_multisignal.py`

This script mirrors `scripts/train_abm_baseline.py` but:

1. Builds datasets with `return_micro_meta=True`.
2. Creates `MultiSignalAuxLabelGenerator`, fits it on the training
   loader.
3. Creates `DeepLobWithMultiAux` instead of `DeepLobWithAux`.
4. Uses `MultiSignalCombinedLoss` instead of `CombinedLoss`.
5. Uses `MultiSignalTrainer` instead of `BaselineTrainer`.
6. Saves the fitted `MultiSignalAuxLabelGenerator` to pickle alongside
   the checkpoint.

---

### 13.11 Layer 10: Inference script

**New file:** `scripts/infer_abm_multisignal_ttt.py`

Mirrors `scripts/infer_abm_ttt.py` but:

1. Loads `DeepLobWithMultiAux` checkpoint.
2. Loads pickled `MultiSignalAuxLabelGenerator`.
3. Builds datasets with `return_micro_meta=True`.
4. Calls `ttt.process_window(x, meta)`.
5. Logs per-task Spearman correlations in the output JSON.

---

## 14. Implementation Order and Verification

### Phase 1: Data pipeline (Layers 0-3)

| Step | Task | Verify |
|------|------|--------|
| 1 | Implement `compute_micro_meta()` | Unit test: load one ABM episode parquet, check output shape `(T, 3)`, no NaN, spread > 0 |
| 2 | Extend `preprocess_episode()` return | Unit test: unpack 4-tuple, check shapes match |
| 3 | Bump `_CACHE_VERSION`, extend `.npz` | Delete old cache, reload dataset, confirm new `.npz` contains `micro_meta` |
| 4 | Extend `_EpisodeRecord` and `__getitem__` | Unit test: `AbmDataset(return_micro_meta=True)[0]` returns 3-tuple with shapes `(1, 1, 100, 40)`, `()`, `(100, 3)` |
| 5 | Implement `MultiSignalAuxLabelGenerator` | Unit test: `.fit()` on one loader, `.generate(x, meta)` returns 4 tensors of shape `(B,)` with values in {0, 1, 2} |
| 6 | **Offline class-balance audit** | Run generator on full `r0/r1/r2/r3`, print 3-class distribution for each task per regime. Flag any task with >80% in one class. |

### Phase 2: Model and training (Layers 4-6, 9)

| Step | Task | Verify |
|------|------|--------|
| 7 | Implement `DeepLobWithMultiAux` | Unit test: `forward(x)` returns `(logits_main, [4 x logits])`, `forward_aux_only(x)` returns `[4 x logits]` |
| 8 | Implement `MultiSignalCombinedLoss` | Unit test: gradient flows through all 5 loss terms |
| 9 | Implement `MultiSignalTrainer` | Run 1-epoch training on a small subset of `R0_train`. Confirm loss decreases. |
| 10 | Train full `R0_baseline` with `--seed 1337` | Compare main-task val accuracy/F1 against current single-task baseline. Report delta. |
| 11 | Save checkpoint + pickled aux_gen | Verify files exist and can be reloaded |

### Phase 3: TTT pipeline (Layers 7-8, 10)

| Step | Task | Verify |
|------|------|--------|
| 12 | Extend `_get_target_named_params()` with new targets | Unit test: param count for `bn_aux_heads`, `bn_inception_aux_heads` |
| 13 | Modify `_compute_multisignal_aux_loss()` | Unit test: returns `(L_ms, [4 floats])`, all non-negative |
| 14 | Modify `process_window()` to accept `meta` | Unit test: one window through `plain` mode returns valid result |
| 15 | Modify `adapt()` to use `L_ms` | Unit test: one window through `ttt` mode, verify param diff before/after |
| 16 | Run `E0` zero-shot on `r1/r2/r3` | Sanity: numbers should be close to the BN+Inception batch baseline |
| 17 | Run `S1_BN` on `r1/r2/r3` | Check Spearman outputs present in JSON |
| 18 | Run `S2_BN_HEADS`, `S3_BN_INC_HEADS` | Full batch |
| 19 | Compare against same-batch `E12_BN` | Write results table |

### Phase 4: Analysis

| Step | Task |
|------|------|
| 20 | Per-regime Spearman comparison: `L_ms` vs standalone OFI |
| 21 | Accuracy/F1 delta table (same format as Section 4.1 of experiment report) |
| 22 | Prediction distribution shift table |
| 23 | Write experiment report |
