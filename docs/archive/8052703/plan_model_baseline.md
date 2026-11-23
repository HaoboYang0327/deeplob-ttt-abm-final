# Engineering Specification: DeepLOB Baseline with OFI Auxiliary Task

<!-- meta -->
| Field        | Value                                       |
|--------------|---------------------------------------------|
| Document     | `docs/plan_model_baseline.md`               |
| Version      | 1.1                                         |
| Date         | 2026-03-21                                  |
| Status       | Approved for implementation                 |
| Scope        | `src/models/`, `src/training/`, `src/config/`, `tests/models/`, `tests/training/` |

---

## Table of Contents

1. [Overview and Design Principles](#1-overview-and-design-principles)
2. [Hyperparameter Table](#2-hyperparameter-table)
3. [Module File Specifications](#3-module-file-specifications)
   - 3.0 Required Changes to Existing Dataset Files
   - 3.1 `src/config/__init__.py`
   - 3.2 `src/config/defaults.py`
   - 3.3 `src/models/__init__.py`
   - 3.4 `src/models/deeplob.py`
   - 3.5 `src/models/heads.py`
   - 3.6 `src/models/combined.py`
   - 3.7 `src/training/__init__.py`
   - 3.8 `src/training/losses.py`
   - 3.9 `src/training/metrics.py`
   - 3.10 `src/training/aux_label.py`
   - 3.11 `src/training/trainer.py`
   - 3.12 `src/training/train_baseline.py`
4. [Architecture — Layer-by-Layer Tensor Flow](#4-architecture--layer-by-layer-tensor-flow)
5. [Training Loop Pseudocode](#5-training-loop-pseudocode)
6. [Metrics Implementation Details](#6-metrics-implementation-details)
7. [Testing Checklist](#7-testing-checklist)
8. [Integration Notes](#8-integration-notes)

---

## 1. Overview and Design Principles

This specification defines all modules needed to train a DeepLOB model with a
shared backbone and two classification heads:

| Task | Output | Labels |
|------|--------|--------|
| Primary (main) | Mid-price movement | 0 = down, 1 = flat, 2 = up |
| Auxiliary (aux) | OFI sign | 0 = negative, 1 = neutral, 2 = positive |

The auxiliary task provides a self-supervised signal that will later enable
Test-Time Training (TTT). The baseline trains both tasks jointly.

**Input tensor shape:** `(B, 1, W, 40)` where `W = 100` (window size),
`40 = 4 * 10` (bid/ask price-distance + volume for 10 levels each side).

The leading channel dimension `1` is required by PyTorch `Conv2d`, which
expects `(B, C, H, W)` input. DeepLOB treats the LOB window as a
single-channel 2D "image": time steps on the height axis (H = W = 100) and
LOB features on the width axis (W_feat = 40). A `Conv2d` with kernel `(4, 1)`
slides along the time axis; a kernel `(1, 2)` slides along the feature axis
(mixing adjacent bid/ask levels). The data is NOT projected into a shared
sequence embedding before the CNN — the raw LOB feature grid is processed
directly.

**Self-supervised auxiliary task:** The OFI sign label `y_aux` is derived
entirely from the same feature tensor `x` that is fed to the model.
`compute_ofi_steps(feats)` from `src/data/preprocessing.py` inverse-scales
the compressed volumes in `x` to recover raw volume changes, then computes
depth-weighted order-flow imbalance — all without any external label.
Therefore `y_aux` must be generated at runtime by a dedicated
`AuxLabelGenerator`, NOT pre-stored in the dataset. This is what makes the
auxiliary task self-supervised and enables TTT: at test time, `y_aux` is
computed from `x` without any ground-truth labels.

**Design rules:**

- All files: English only; Google Python Style Guide; 80-char line limit.
- Backbone, heads, and combined model are in separate files to allow
  independent substitution in TTT experiments.
- The trainer is a class (not a standalone function) to allow subclassing.
- `train_baseline.py` is a pure CLI wire-up — no business logic.
- The dataset returns only `(x, y_main)` — a 2-tuple. `y_aux` is never stored
  in the dataset; it is generated on-the-fly by `AuxLabelGenerator` in the
  training loop (and at test time during TTT).
- No circular imports. Import direction:
  `train_baseline` -> `trainer` -> `losses`, `metrics`, `aux_label`;
  `trainer` -> `combined`; `combined` -> `deeplob`, `heads`.
- Docstrings: Google-style with Args / Returns / Raises sections.
- All class attributes that future TTT code needs to access
  (`backbone`, `main_head`, `aux_head`) are public named attributes on
  `DeepLobWithAux`.

---

## 2. Hyperparameter Table

All constants below live in `src/config/defaults.py` as module-level
`UPPER_SNAKE_CASE` names. The CLI in `train_baseline.py` reads these as
defaults and allows override via `--flag` arguments.

| Constant | Value | Notes |
|---|---|---|
| `WINDOW` | 100 | Snapshot window W |
| `HORIZON` | 50 | Label forecast horizon H |
| `N_LEVELS` | 10 | LOB depth |
| `N_FEATURES` | 40 | 4 * N_LEVELS |
| `CNN_CHANNELS` | 32 | Conv block output channels |
| `INCEPTION_OUT_CHANNELS` | 64 | Per-branch channels (branches 1-3) |
| `LSTM_HIDDEN` | 64 | LSTM hidden size = embedding dim |
| `LSTM_LAYERS` | 1 | LSTM num_layers |
| `N_CLASSES_MAIN` | 3 | Primary task classes |
| `N_CLASSES_AUX` | 3 | Auxiliary task classes |
| `BATCH_SIZE` | 64 | Training batch size |
| `LEARNING_RATE` | 1e-4 | Adam initial LR |
| `WEIGHT_DECAY` | 1e-5 | Adam L2 weight decay |
| `LAMBDA_AUX` | 1.0 | Auxiliary loss weight |
| `MAX_EPOCHS` | 20 | Training epoch cap |
| `EARLY_STOP_PATIENCE` | 10 | Epochs without val_main_f1 improvement |
| `LR_REDUCE_FACTOR` | 0.5 | ReduceLROnPlateau factor |
| `LR_REDUCE_PATIENCE` | 5 | ReduceLROnPlateau patience |
| `GRAD_CLIP_MAX_NORM` | 1.0 | Gradient clipping max norm |
| `OFI_MODE` | `"cumulative"` | Choices: `"cumulative"` \| `"tail_cumulative"` |
| `OFI_TAIL_LEN` | 50 | Steps aggregated in tail_cumulative (= W // 2) |
| `OFI_NEUTRAL_QUANTILE` | 0.33 | Quantile of \|OFI_score\| for neutral-band threshold; choices: 0.10, 0.25, 0.33 (Q10 / Q25 / Q33 of training-set \|OFI_score\|) |
| `VOLUME_SCALE_K` | 2000.0 | Exponential compression constant (must match preprocessing) |
| `NUM_WORKERS` | 0 | DataLoader workers (0 = main process) |
| `LEAKY_RELU_SLOPE` | 0.01 | Negative slope for all LeakyReLU layers |

---

## 3. Module File Specifications

### 3.0 Required Changes to Existing Dataset Files

The following existing pipeline files must be updated by the developer
(changes to `src/data/`, not to the new model/training modules):

**`src/data/mars_dataset.py`** and **`src/data/nasdaq_dataset.py`**:
- Remove all OFI-related constructor parameters:
  `ofi_mode`, `ofi_neutral_threshold`, `band_frac`, etc.
- Remove `compute_ofi_steps`, `aggregate_ofi_scores`, and
  `bucketize_ofi_scores` calls from `__getitem__`.
- `__getitem__` must return a **2-tuple** `(x_tensor, y_main)`.

**`src/data/dataloader.py`**:
- Remove `ofi_mode` and `ofi_neutral_threshold` keyword arguments from
  `make_mars_loaders()` and `make_nasdaq_loaders()`.

These changes are prerequisite to the `AuxLabelGenerator` approach. Until they
are made, the trainer will fail to unpack 2-tuple batches correctly.

---

### 3.1 `src/config/__init__.py`

```python
"""Configuration defaults for DeepLOB-TTT models and training."""
```

Single-line docstring only. No symbols exported. Empty `__all__ = []`.

---

### 3.2 `src/config/defaults.py`

Module docstring: `"""Hyperparameter constants for baseline training."""`

Contains every constant from Section 2 as a module-level assignment with a
one-line inline comment. No classes or functions. Only import allowed:
`from __future__ import annotations` (optional guard).

---

### 3.3 `src/models/__init__.py`

```python
"""Model components for DeepLOB-TTT."""

from src.models.combined import DeepLobWithAux
from src.models.deeplob import DeepLobBackbone
from src.models.heads import ClassificationHead

__all__ = [
    "ClassificationHead",
    "DeepLobBackbone",
    "DeepLobWithAux",
]
```

---

### 3.4 `src/models/deeplob.py`

Module docstring: `"""DeepLOB convolutional backbone with Inception and LSTM."""`

**Imports required:**

```python
from __future__ import annotations
import torch
import torch.nn as nn
```

#### Private class: `_InceptionModule(nn.Module)`

Defined **above** `DeepLobBackbone` in the same file. Not exported.

```python
class _InceptionModule(nn.Module):
    """Four-branch Inception module on (B, C, T', 1) tensors.

    Concatenates a max-pool branch and three convolution branches
    along the channel dimension. All branches preserve T'.

    Args:
        in_channels: Number of input channels C.
        out_channels_per_branch: Output channels for each of the three
            conv branches. The max-pool branch preserves in_channels.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels_per_branch: int,
    ) -> None: ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Runs four branches and concatenates along dim=1.

        Args:
            x: Input tensor of shape (B, in_channels, T', 1).

        Returns:
            Tensor of shape
            (B, in_channels + 3 * out_channels_per_branch, T', 1).
        """
        ...

    @property
    def out_channels(self) -> int:
        """Total output channels after concatenation."""
        ...
```

Branch definitions (all preserve T' via appropriate padding):

| Branch | Layers | Output channels |
|--------|--------|----------------|
| 0 (MaxPool) | `MaxPool2d(kernel=(3,1), stride=(1,1), padding=(1,0))` | `in_channels` |
| 1 (1x1 Conv) | `Conv2d(in_ch, out_ch, (1,1))` | `out_channels_per_branch` |
| 2 (3x1 Conv) | `Conv2d(in_ch, out_ch, (1,1))` -> `Conv2d(out_ch, out_ch, (3,1), padding=(1,0))` | `out_channels_per_branch` |
| 3 (5x1 Conv) | `Conv2d(in_ch, out_ch, (1,1))` -> `Conv2d(out_ch, out_ch, (5,1), padding=(2,0))` | `out_channels_per_branch` |

No BN or activation inside Inception branches. Branches 1-3 use default
`bias=True`.

`out_channels` property returns `in_channels + 3 * out_channels_per_branch`.

#### Class: `DeepLobBackbone(nn.Module)`

```python
class DeepLobBackbone(nn.Module):
    """CNN + Inception + LSTM encoder for LOB feature sequences.

    Processes input tensors of shape (B, 1, W, 40) through three
    convolutional blocks, one Inception module, and one LSTM layer,
    producing a fixed-size embedding of shape (B, lstm_hidden).

    Args:
        window: Number of snapshots per sample W. Must be >= 19.
        n_features: LOB features per snapshot. Default 40.
        cnn_channels: Output channels for all Conv2d layers. Default 32.
        inception_out_channels: Per-branch output channels for Inception
            branches 1-3. Default 64.
        lstm_hidden: LSTM hidden state size. Default 64.
        lstm_layers: Number of stacked LSTM layers. Default 1.
        leaky_slope: Negative slope for all LeakyReLU. Default 0.01.

    Raises:
        ValueError: If window < 19.
    """

    def __init__(
        self,
        window: int = 100,
        n_features: int = 40,
        cnn_channels: int = 32,
        inception_out_channels: int = 64,
        lstm_hidden: int = 64,
        lstm_layers: int = 1,
        leaky_slope: float = 0.01,
    ) -> None: ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encodes a batch of LOB windows into embeddings.

        Args:
            x: Input tensor of shape (B, 1, W, 40).

        Returns:
            Embedding tensor of shape (B, lstm_hidden).
        """
        ...

    @property
    def embedding_dim(self) -> int:
        """Output embedding dimension (equals lstm_hidden)."""
        ...
```

`__init__` must build these named attributes:

| Attribute | Type | Role |
|-----------|------|------|
| `self.conv_block1` | `nn.Sequential` | Conv block 1 (feature 40->20) |
| `self.conv_block2` | `nn.Sequential` | Conv block 2 (feature 20->10) |
| `self.conv_block3` | `nn.Sequential` | Conv block 3 (feature 10->1) |
| `self.inception` | `_InceptionModule` | Inception module |
| `self.lstm` | `nn.LSTM` | `batch_first=True` |

**`ValueError` guard in `__init__`:**

```python
if window < 19:
    raise ValueError(
        f"window must be >= 19, got {window}."
    )
```

**`forward` implementation steps:**

```python
x = self.conv_block1(x)           # (B, 32, W-6,  20)
x = self.conv_block2(x)           # (B, 32, W-12, 10)
x = self.conv_block3(x)           # (B, 32, W-18,  1)
x = self.inception(x)             # (B, 224, W-18, 1)
x = x.squeeze(-1)                 # (B, 224, W-18)
x = x.permute(0, 2, 1)           # (B, W-18, 224)
_, (h_n, _) = self.lstm(x)       # h_n: (layers, B, 64)
return h_n[-1]                    # (B, 64)
```

**LSTM input size:** Derive as `self.inception.out_channels` (do not hardcode
224).

---

### 3.5 `src/models/heads.py`

Module docstring: `"""Classification head for multi-task DeepLOB."""`

**Imports:** `from __future__ import annotations`, `import torch`,
`import torch.nn as nn`.

#### Class: `ClassificationHead(nn.Module)`

```python
class ClassificationHead(nn.Module):
    """Single linear classification head.

    Args:
        in_features: Dimension of the input embedding.
        num_classes: Number of output classes.
    """

    def __init__(
        self,
        in_features: int,
        num_classes: int,
    ) -> None: ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Projects embedding to class logits.

        Args:
            x: Embedding tensor of shape (B, in_features).

        Returns:
            Logit tensor of shape (B, num_classes). No softmax applied.
        """
        ...
```

Implementation: `self.fc = nn.Linear(in_features, num_classes)`.
`forward` returns `self.fc(x)` — **no** softmax.

---

### 3.6 `src/models/combined.py`

Module docstring:
`"""Combined DeepLOB model with main and auxiliary heads."""`

**Imports:** `from __future__ import annotations`, `import torch`,
`import torch.nn as nn`, `from src.models.deeplob import DeepLobBackbone`,
`from src.models.heads import ClassificationHead`.

#### Class: `DeepLobWithAux(nn.Module)`

```python
class DeepLobWithAux(nn.Module):
    """DeepLOB backbone with main and auxiliary classification heads.

    Encodes a window of LOB snapshots and simultaneously predicts the
    primary mid-price movement class and the auxiliary OFI sign class.

    Args:
        window: Input window length W. Default 100.
        n_features: Feature dimension per snapshot. Default 40.
        cnn_channels: Channels in Conv blocks. Default 32.
        inception_out_channels: Per-branch Inception channels. Default 64.
        lstm_hidden: LSTM hidden size (= embedding dim). Default 64.
        lstm_layers: LSTM layer count. Default 1.
        leaky_slope: LeakyReLU negative slope. Default 0.01.
        n_classes_main: Primary task class count. Default 3.
        n_classes_aux: Auxiliary task class count. Default 3.
    """

    def __init__(
        self,
        window: int = 100,
        n_features: int = 40,
        cnn_channels: int = 32,
        inception_out_channels: int = 64,
        lstm_hidden: int = 64,
        lstm_layers: int = 1,
        leaky_slope: float = 0.01,
        n_classes_main: int = 3,
        n_classes_aux: int = 3,
    ) -> None: ...

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through backbone and both heads.

        Args:
            x: Input tensor of shape (B, 1, W, 40).

        Returns:
            Tuple (logits_main, logits_aux), each of shape (B, 3).
        """
        ...
```

`__init__` constructs:

- `self.backbone = DeepLobBackbone(...)`
- `self.main_head = ClassificationHead(lstm_hidden, n_classes_main)`
- `self.aux_head = ClassificationHead(lstm_hidden, n_classes_aux)`

`forward`:

```python
emb = self.backbone(x)
return self.main_head(emb), self.aux_head(emb)
```

---

### 3.7 `src/training/__init__.py`

```python
"""Training utilities for DeepLOB-TTT baseline."""
```

No re-exports. Empty `__all__ = []`.

---

### 3.8 `src/training/losses.py`

Module docstring:
`"""Combined multi-task loss for DeepLOB baseline training."""`

**Imports:** `from __future__ import annotations`, `import torch`,
`import torch.nn as nn`.

#### Class: `CombinedLoss(nn.Module)`

```python
class CombinedLoss(nn.Module):
    """Weighted sum of cross-entropy losses for both tasks.

    total = CE(logits_main, y_main) + lambda_aux * CE(logits_aux, y_aux)

    Args:
        lambda_aux: Weight for the auxiliary CE term. Default 1.0.
    """

    def __init__(self, lambda_aux: float = 1.0) -> None: ...

    def forward(
        self,
        logits_main: torch.Tensor,
        logits_aux: torch.Tensor,
        y_main: torch.Tensor,
        y_aux: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes combined and component losses.

        Args:
            logits_main: Shape (B, n_classes_main).
            logits_aux:  Shape (B, n_classes_aux).
            y_main: Shape (B,), values in {0, 1, 2}.
            y_aux:  Shape (B,), values in {0, 1, 2}.

        Returns:
            Tuple (loss_total, loss_main, loss_aux).
            loss_total has grad. loss_main and loss_aux are detached
            scalars for logging only.
        """
        ...
```

Implementation:

```python
self._ce = nn.CrossEntropyLoss()

# in forward:
loss_main  = self._ce(logits_main, y_main)
loss_aux   = self._ce(logits_aux, y_aux)
loss_total = loss_main + self.lambda_aux * loss_aux
return loss_total, loss_main.detach(), loss_aux.detach()
```

---

### 3.9 `src/training/metrics.py`

Module docstring:
`"""Evaluation metrics for baseline classification tasks."""`

**Imports:** `from __future__ import annotations`, `import numpy as np`,
`from sklearn.metrics import confusion_matrix`,
`from sklearn.metrics import f1_score`.

All functions accept Python lists **or** numpy arrays (not tensors).
All functions raise `ValueError` when inputs are empty or have mismatched
lengths.

#### Function signatures

```python
def compute_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Computes top-1 accuracy.

    Args:
        y_true: Ground-truth integer labels, shape (N,).
        y_pred: Predicted integer labels, shape (N,).

    Returns:
        Accuracy as a float in [0, 1].

    Raises:
        ValueError: If arrays have different lengths or are empty.
    """
    ...


def compute_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Computes macro-averaged F1 score.

    Args:
        y_true: Ground-truth integer labels, shape (N,).
        y_pred: Predicted integer labels, shape (N,).

    Returns:
        Macro F1 score as a float in [0, 1].

    Raises:
        ValueError: If arrays have different lengths or are empty.
    """
    ...


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int = 3,
) -> np.ndarray:
    """Computes the (n_classes x n_classes) confusion matrix.

    Args:
        y_true: Ground-truth integer labels, shape (N,).
        y_pred: Predicted integer labels, shape (N,).
        n_classes: Number of classes. Default 3.

    Returns:
        Integer confusion matrix of shape (n_classes, n_classes).

    Raises:
        ValueError: If arrays have different lengths or are empty.
    """
    ...
```

**Implementation notes:**

- `compute_accuracy`:
  `np.mean(np.asarray(y_true) == np.asarray(y_pred))`

- `compute_macro_f1`:
  `sklearn.metrics.f1_score(y_true, y_pred, average='macro', zero_division=0)`
  (`zero_division=0` silences warnings for absent predicted classes)

- `compute_confusion_matrix`:
  `sklearn.metrics.confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))`

> **Spearman correlation is NOT a baseline metric.** In this project, Spearman
> rank correlation is used during the TTT phase to measure the alignment between
> the gradient direction of the auxiliary task and the gradient direction of the
> main task. That metric operates on gradient vectors, not on predicted class
> indices, and will be specified in the TTT plan document.

---

### 3.10 `src/training/aux_label.py`

Module docstring:
`"""On-the-fly OFI auxiliary label generator for TTT-compatible training."""`

**Imports:**

```python
from __future__ import annotations
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.data.preprocessing import bucketize_ofi_scores, compute_ofi_steps
```

#### Class: `AuxLabelGenerator`

```python
class AuxLabelGenerator:
    """Generates OFI-sign auxiliary labels from LOB feature tensors.

    Computes Order Flow Imbalance (OFI) from the compressed-volume
    feature columns of the input tensor x, aggregates over the window,
    and maps the result to a 3-class label using a neutral band whose
    width is determined by fitting on training data.

    This class is intentionally stateless before fitting — call fit()
    on the training DataLoader before calling generate().

    Args:
        mode: OFI aggregation mode. Either "cumulative" (sum over full
            window) or "tail_cumulative" (sum over last tail_len steps).
        tail_len: Number of most-recent steps to aggregate when mode is
            "tail_cumulative". Ignored for "cumulative". Default 50.
        neutral_quantile: Quantile q of |OFI_score| (training set) used
            as the symmetric neutral-band threshold. Choices: 0.10,
            0.25, 0.33. Default 0.33.
        volume_scale_k: Exponential compression constant matching the
            preprocessing pipeline. Default 2000.0.
    """

    def __init__(
        self,
        mode: str = "cumulative",
        tail_len: int = 50,
        neutral_quantile: float = 0.33,
        volume_scale_k: float = 2000.0,
    ) -> None: ...

    def fit(self, loader: DataLoader) -> AuxLabelGenerator:
        """Fits the neutral-band threshold on training data.

        Iterates over the DataLoader (which yields (x, y_main) 2-tuples),
        computes one OFI score per window, collects |score| values, then
        sets self.neutral_threshold_ = quantile(|scores|, neutral_quantile).

        Args:
            loader: Training DataLoader yielding (x, y_main) 2-tuples
                where x has shape (B, 1, W, 40).

        Returns:
            self, to allow chaining: gen.fit(loader).generate(x).
        """
        ...

    def generate(self, x: torch.Tensor) -> torch.Tensor:
        """Generates auxiliary labels for a batch of LOB windows.

        Args:
            x: Feature batch of shape (B, 1, W, 40), float32.

        Returns:
            Integer label tensor of shape (B,), dtype int64,
            with values in {0 = negative, 1 = neutral, 2 = positive}.

        Raises:
            RuntimeError: If fit() has not been called yet.
        """
        ...

    @property
    def is_fitted(self) -> bool:
        """True after fit() has been called successfully."""
        ...
```

**`fit` implementation notes:**

```python
all_abs_scores = []
for batch in loader:
    x_batch = batch[0]                           # (B, 1, W, 40)
    features = x_batch.squeeze(1).cpu().numpy()  # (B, W, 40)
    for b in range(features.shape[0]):
        ofi_steps = compute_ofi_steps(
            features[b], volume_scale_k=self._volume_scale_k,
        )                                         # (W,)
        score = self._aggregate(ofi_steps)
        all_abs_scores.append(abs(float(score)))
self.neutral_threshold_ = float(
    np.quantile(all_abs_scores, self._neutral_quantile)
)
return self
```

**Private helper `_aggregate(ofi_steps: np.ndarray) -> float`:**

- mode `"cumulative"`:
  `float(ofi_steps[1:].sum())`
  (skip index 0, which is always 0 by construction of `compute_ofi_steps`)
- mode `"tail_cumulative"`:
  `float(ofi_steps[-self._tail_len:].sum())`

**`generate` implementation notes:**

```python
if not self.is_fitted:
    raise RuntimeError(
        "AuxLabelGenerator.fit() must be called before generate()."
    )
features = x.squeeze(1).cpu().numpy()            # (B, W, 40)
scores = np.array(
    [self._aggregate(compute_ofi_steps(features[b]))
     for b in range(features.shape[0])],
    dtype=np.float32,
)
labels = bucketize_ofi_scores(scores, self.neutral_threshold_)
return torch.from_numpy(labels)
```

---

### 3.11 `src/training/trainer.py`

Module docstring:
`"""Baseline supervised trainer for DeepLOB with auxiliary task."""`

**Imports:**

```python
from __future__ import annotations
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from src.models.combined import DeepLobWithAux
from src.training.aux_label import AuxLabelGenerator
from src.training.losses import CombinedLoss
from src.training.metrics import compute_accuracy
from src.training.metrics import compute_confusion_matrix
from src.training.metrics import compute_macro_f1
```

#### Class: `BaselineTrainer`

```python
class BaselineTrainer:
    """Supervised multi-task trainer for DeepLOB baseline.

    Trains DeepLobWithAux using Adam, combined cross-entropy loss,
    ReduceLROnPlateau scheduling, gradient clipping, and early stopping
    on val_main_f1. y_aux is generated on-the-fly from input features
    by the provided AuxLabelGenerator.

    Args:
        model: Initialized DeepLobWithAux model.
        train_loader: DataLoader yielding (x, y_main) 2-tuples.
        val_loader: DataLoader for validation, same format.
        aux_gen: Fitted AuxLabelGenerator for on-the-fly y_aux generation.
        checkpoint_dir: Directory for saving best_checkpoint.pt.
        lr: Adam learning rate. Default 1e-4.
        weight_decay: Adam L2 weight decay. Default 1e-5.
        lambda_aux: Auxiliary loss weight. Default 1.0.
        max_epochs: Training epoch cap. Default 50.
        early_stop_patience: Non-improvement epochs before stop.
            Default 10.
        lr_reduce_factor: ReduceLROnPlateau factor. Default 0.5.
        lr_reduce_patience: ReduceLROnPlateau patience. Default 5.
        grad_clip_max_norm: Max gradient norm. Default 1.0.
        device: Torch device string. Default "cpu".
    """

    def __init__(
        self,
        model: DeepLobWithAux,
        train_loader: DataLoader,
        val_loader: DataLoader,
        aux_gen: AuxLabelGenerator,
        checkpoint_dir: str,
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
        lambda_aux: float = 1.0,
        max_epochs: int = 50,
        early_stop_patience: int = 10,
        lr_reduce_factor: float = 0.5,
        lr_reduce_patience: int = 5,
        grad_clip_max_norm: float = 1.0,
        device: str = "cpu",
    ) -> None: ...

    def run(self) -> dict[str, float]:
        """Runs the full training loop.

        Returns:
            Dict with best validation metrics:
            {"best_epoch": int, "best_val_main_f1": float,
             "best_val_main_acc": float}.
        """
        ...

    def _train_epoch(self) -> dict[str, float]:
        """One training epoch over train_loader.

        Returns:
            Dict with keys: loss_total, loss_main, loss_aux,
            acc_main, acc_aux.
        """
        ...

    def _eval_epoch(
        self, loader: DataLoader,
    ) -> dict[str, float]:
        """Evaluates model on a DataLoader.

        Args:
            loader: DataLoader yielding (x, y_main) 2-tuples.

        Returns:
            Dict with keys: loss_total, loss_main, loss_aux,
            acc_main, f1_main, acc_aux, f1_aux.
        """
        ...

    def _save_checkpoint(self, epoch: int, val_f1: float) -> None:
        """Saves model state as best_checkpoint.pt.

        Args:
            epoch: Current epoch number.
            val_f1: Validation macro-F1 at this epoch.
        """
        ...
```

**`__init__` initialisation details:**

```python
self._device = torch.device(device)
self._model = model.to(self._device)
self._train_loader = train_loader
self._val_loader = val_loader
self._aux_gen = aux_gen
self._ckpt_dir = Path(checkpoint_dir)
self._ckpt_dir.mkdir(parents=True, exist_ok=True)
# ... store other hyperparams as private attrs
self._optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
self._scheduler = ReduceLROnPlateau(
    self._optimizer, mode='max',
    factor=lr_reduce_factor, patience=lr_reduce_patience,
)
self._criterion = CombinedLoss(lambda_aux=lambda_aux)
self._logger = logging.getLogger(__name__)
```

**`_train_epoch` implementation notes:**

- `model.train()`
- For each batch `(x, y_main)`:
  - Move `x` and `y_main` to `self._device`
  - `y_aux = self._aux_gen.generate(x).to(self._device)`
  - `optimizer.zero_grad()`
  - `logits_main, logits_aux = model(x)`
  - `loss_total, loss_main, loss_aux = criterion(logits_main, logits_aux, y_main, y_aux)`
  - `loss_total.backward()`
  - `nn.utils.clip_grad_norm_(model.parameters(), grad_clip_max_norm)`
  - `optimizer.step()`
  - Accumulate `loss_total.item() * x.size(0)` (weighted sum for average)
  - `pred_main = logits_main.argmax(dim=1)` -> append `.cpu().tolist()` to list

**`_eval_epoch` implementation notes:**

- `model.eval()` + `torch.no_grad()` context
- 2-tuple unpack: `x, y_main = batch`
- Compute `y_aux = self._aux_gen.generate(x).to(self._device)` inside loop
- Collect `y_true_main`, `y_pred_main`, `y_true_aux`, `y_pred_aux` as Python
  lists via `.cpu().tolist()`
- After loop: compute `f1_main`, `f1_aux`
- Log confusion matrix at `DEBUG` level (not included in return dict)

**`run` implementation notes:**

```python
best_val_f1 = float("-inf")
no_improve = 0
best_metrics = {}

for epoch in range(1, max_epochs + 1):
    train_m = self._train_epoch()
    val_m   = self._eval_epoch(self._val_loader)
    self._scheduler.step(val_m["f1_main"])

    current_lr = self._optimizer.param_groups[0]["lr"]
    self._logger.info(
        "Epoch %03d/%d | train  loss=%.4f  acc_main=%.4f",
        epoch, max_epochs, train_m["loss_total"], train_m["acc_main"],
    )
    self._logger.info(
        "Epoch %03d/%d | val    f1_main=%.4f  acc_main=%.4f  lr=%.2e",
        epoch, max_epochs,
        val_m["f1_main"], val_m["acc_main"], current_lr,
    )

    if val_m["f1_main"] > best_val_f1:
        best_val_f1 = val_m["f1_main"]
        no_improve  = 0
        self._save_checkpoint(epoch, best_val_f1)
        best_metrics = {
            "best_epoch": epoch,
            "best_val_main_f1":  val_m["f1_main"],
            "best_val_main_acc": val_m["acc_main"],
        }
    else:
        no_improve += 1
        if no_improve >= early_stop_patience:
            self._logger.info("Early stopping at epoch %d.", epoch)
            break

return best_metrics
```

**`_save_checkpoint` implementation:**

```python
ckpt_path = self._ckpt_dir / "best_checkpoint.pt"
torch.save(
    {
        "epoch": epoch,
        "model_state_dict": self._model.state_dict(),
        "val_f1": val_f1,
    },
    ckpt_path,
)
self._logger.info("Checkpoint saved: %s", ckpt_path)
```

---

### 3.12 `src/training/train_baseline.py`

Module docstring: `"""CLI entry point for DeepLOB baseline training."""`

**Imports:**

```python
from __future__ import annotations
import argparse
import logging
from pathlib import Path

import torch

from src.config.defaults import (
    BATCH_SIZE, EARLY_STOP_PATIENCE, GRAD_CLIP_MAX_NORM,
    HORIZON, LAMBDA_AUX, LEARNING_RATE, LR_REDUCE_FACTOR,
    LR_REDUCE_PATIENCE, MAX_EPOCHS, N_CLASSES_AUX, N_CLASSES_MAIN,
    N_FEATURES, LSTM_HIDDEN, LSTM_LAYERS, CNN_CHANNELS,
    INCEPTION_OUT_CHANNELS, LEAKY_RELU_SLOPE, NUM_WORKERS,
    OFI_MODE, OFI_NEUTRAL_QUANTILE, OFI_TAIL_LEN,
    VOLUME_SCALE_K, WEIGHT_DECAY, WINDOW,
)
from src.data.dataloader import make_mars_loaders, make_nasdaq_loaders
from src.models.combined import DeepLobWithAux
from src.training.aux_label import AuxLabelGenerator
from src.training.trainer import BaselineTrainer
```

#### Function: `build_arg_parser() -> argparse.ArgumentParser`

Required CLI flags (all optional with defaults from `defaults.py`):

| Flag | Type | Default | Help |
|---|---|---|---|
| `--dataset` | str | (required) | `"mars"` or `"nasdaq"` |
| `--data-root` | str | (required) | Dataset root directory |
| `--out-dir` | str | (required) | Output dir for checkpoints and logs |
| `--batch-size` | int | `BATCH_SIZE` | Batch size |
| `--lr` | float | `LEARNING_RATE` | Adam learning rate |
| `--weight-decay` | float | `WEIGHT_DECAY` | Adam weight decay |
| `--lambda-aux` | float | `LAMBDA_AUX` | Auxiliary loss weight |
| `--max-epochs` | int | `MAX_EPOCHS` | Max epochs |
| `--early-stop-patience` | int | `EARLY_STOP_PATIENCE` | Early stop patience |
| `--lr-reduce-factor` | float | `LR_REDUCE_FACTOR` | LR reduce factor |
| `--lr-reduce-patience` | int | `LR_REDUCE_PATIENCE` | LR reduce patience |
| `--grad-clip` | float | `GRAD_CLIP_MAX_NORM` | Gradient clip norm |
| `--window` | int | `WINDOW` | Window W |
| `--horizon` | int | `HORIZON` | Horizon H |
| `--ofi-mode` | str | `OFI_MODE` | OFI aggregation mode |
| `--ofi-tail-len` | int | `OFI_TAIL_LEN` | Steps for tail_cumulative |
| `--ofi-neutral-quantile` | float | `OFI_NEUTRAL_QUANTILE` | Neutral-band quantile |
| `--volume-scale-k` | float | `VOLUME_SCALE_K` | Exponential compression constant |
| `--num-workers` | int | `NUM_WORKERS` | DataLoader workers |
| `--device` | str | `"cpu"` | `"cpu"`, `"cuda"`, or `"cuda:N"` |
| `--stocks` | str (nargs='+') | None | Nasdaq: stock symbols to include |
| `--train-dates` | str (nargs='+') | None | Nasdaq: training date strings |
| `--val-dates` | str (nargs='+') | None | Nasdaq: validation date strings |

#### Function: `main() -> None`

Steps:

1. `args = build_arg_parser().parse_args()`
2. `logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")`
3. Create `Path(args.out_dir) / "checkpoints"` with `mkdir(parents=True, exist_ok=True)`
4. Build DataLoaders (no OFI-related arguments; datasets return 2-tuples):
   - If `args.dataset == "mars"`: call
     `make_mars_loaders(args.data_root, window=args.window, horizon=args.horizon,
     batch_size=args.batch_size, num_workers=args.num_workers, splits=["train", "val"])`,
     select `loaders["train"]` and `loaders["val"]`.
   - If `args.dataset == "nasdaq"`: call `make_nasdaq_loaders(...)` with date
     filters from `--train-dates` / `--val-dates` and stock filter from
     `--stocks`.
5. Build and fit `AuxLabelGenerator` on training data:
   ```python
   aux_gen = AuxLabelGenerator(
       mode=args.ofi_mode,
       tail_len=args.ofi_tail_len,
       neutral_quantile=args.ofi_neutral_quantile,
       volume_scale_k=args.volume_scale_k,
   )
   aux_gen.fit(train_loader)
   ```
6. Instantiate `DeepLobWithAux` with `window=args.window` and all other
   defaults from `defaults.py`.
7. `model = model.to(torch.device(args.device))`
8. Instantiate `BaselineTrainer` wiring all `args` fields, passing
   `aux_gen=aux_gen`.
9. `results = trainer.run()`
10. Log `"Training complete. Best results: %s", results`

End file:

```python
if __name__ == "__main__":
    main()
```

---

## 4. Architecture — Layer-by-Layer Tensor Flow

**Input:** `x` of shape `(B, 1, W, 40)` — `W = 100` by default.

### Conv Block 1 — feature axis 40 -> 20

All Conv2d layers use `bias=False` (followed by BatchNorm).

```
Layer                   kernel   stride  padding  Output shape
Conv2d(1->32)           (1,2)    (1,2)   0        (B, 32, 100, 20)
BatchNorm2d(32)                                   (B, 32, 100, 20)
LeakyReLU(0.01)                                   (B, 32, 100, 20)
Conv2d(32->32)          (4,1)    (1,1)   0        (B, 32,  97, 20)
BatchNorm2d(32)                                   (B, 32,  97, 20)
LeakyReLU(0.01)                                   (B, 32,  97, 20)
Conv2d(32->32)          (4,1)    (1,1)   0        (B, 32,  94, 20)
BatchNorm2d(32)                                   (B, 32,  94, 20)
LeakyReLU(0.01)                                   (B, 32,  94, 20)
```

Time: 100 -> 97 -> 94. Feature: 40 -> 20.

### Conv Block 2 — feature axis 20 -> 10

```
Layer                   kernel   stride  padding  Output shape
Conv2d(32->32)          (1,2)    (1,2)   0        (B, 32, 94, 10)
BatchNorm2d(32)                                   (B, 32, 94, 10)
LeakyReLU(0.01)                                   (B, 32, 94, 10)
Conv2d(32->32)          (4,1)    (1,1)   0        (B, 32, 91, 10)
BatchNorm2d(32)                                   (B, 32, 91, 10)
LeakyReLU(0.01)                                   (B, 32, 91, 10)
Conv2d(32->32)          (4,1)    (1,1)   0        (B, 32, 88, 10)
BatchNorm2d(32)                                   (B, 32, 88, 10)
LeakyReLU(0.01)                                   (B, 32, 88, 10)
```

Time: 94 -> 91 -> 88. Feature: 20 -> 10.

### Conv Block 3 — feature axis 10 -> 1

```
Layer                   kernel   stride  padding  Output shape
Conv2d(32->32)          (1,10)   (1,1)   0        (B, 32, 88,  1)
BatchNorm2d(32)                                   (B, 32, 88,  1)
LeakyReLU(0.01)                                   (B, 32, 88,  1)
Conv2d(32->32)          (4,1)    (1,1)   0        (B, 32, 85,  1)
BatchNorm2d(32)                                   (B, 32, 85,  1)
LeakyReLU(0.01)                                   (B, 32, 85,  1)
Conv2d(32->32)          (4,1)    (1,1)   0        (B, 32, 82,  1)
BatchNorm2d(32)                                   (B, 32, 82,  1)
LeakyReLU(0.01)                                   (B, 32, 82,  1)
```

Time: 88 -> 85 -> 82. Feature: 10 -> 1.
After Conv Block 3: `(B, 32, T', 1)` where **`T' = W - 18`** (`= 82` for
`W = 100`).

### Inception Module

Input: `(B, 32, 82, 1)`

```
Branch 0 (MaxPool):   MaxPool2d((3,1), s=(1,1), p=(1,0))   -> (B, 32, 82, 1)
Branch 1 (1x1 Conv):  Conv2d(32->64, (1,1))                 -> (B, 64, 82, 1)
Branch 2 (3x1 Conv):  Conv2d(32->64, (1,1))
                      Conv2d(64->64, (3,1), p=(1,0))         -> (B, 64, 82, 1)
Branch 3 (5x1 Conv):  Conv2d(32->64, (1,1))
                      Conv2d(64->64, (5,1), p=(2,0))         -> (B, 64, 82, 1)
Concat dim=1:         [32, 64, 64, 64] = 224 channels        -> (B, 224, 82, 1)
```

Total channels: `32 + 3*64 = 224`.

### LSTM

```
squeeze(-1):           (B, 224, 82, 1) -> (B, 224, 82)
permute(0, 2, 1):      (B, 224, 82)    -> (B, 82, 224)
LSTM(224->64, layers=1, batch_first=True):
  h_n[-1]:             (1, B, 64)      -> (B, 64)
```

**Backbone output:** `(B, 64)`

### Heads

```
main_head: Linear(64->3) -> (B, 3)   [logits_main]
aux_head:  Linear(64->3) -> (B, 3)   [logits_aux]
```

### Shape Verification Formula

For arbitrary window W:

```
T_after_block1 = W - 6
T_after_block2 = W - 12
T_after_block3 = W - 18  =  T'
```

Constraint: `W - 18 >= 1` -> **`W >= 19`**.

---

## 5. Training Loop Pseudocode

```
PROCEDURE run():
  CREATE optimizer = Adam(lr, weight_decay)
  CREATE scheduler = ReduceLROnPlateau(mode='max', factor, patience)
  CREATE criterion = CombinedLoss(lambda_aux)
  SET best_val_f1 = -inf,  no_improve = 0,  best_metrics = {}

  FOR epoch IN 1..max_epochs:
    train_m = _train_epoch()
    val_m   = _eval_epoch(val_loader)
    scheduler.step(val_m["f1_main"])
    LOG train_m, val_m, current_lr

    IF val_m["f1_main"] > best_val_f1:
      best_val_f1 = val_m["f1_main"]
      no_improve  = 0
      _save_checkpoint(epoch, best_val_f1)
      best_metrics = {epoch, f1, acc}
    ELSE:
      no_improve += 1
      IF no_improve >= early_stop_patience: BREAK

  RETURN best_metrics


PROCEDURE _train_epoch():
  model.train()
  INIT accumulators (loss sums, prediction lists)

  FOR (x, y_main) IN train_loader:
    MOVE x, y_main TO device
    y_aux = aux_gen.generate(x).to(device)     # self-supervised label
    optimizer.zero_grad()
    logits_main, logits_aux = model(x)
    loss_total, loss_main, loss_aux = criterion(
        logits_main, logits_aux, y_main, y_aux)
    loss_total.backward()
    clip_grad_norm_(model.parameters(), grad_clip_max_norm)
    optimizer.step()
    ACCUMULATE loss * batch_size
    COLLECT argmax predictions as Python lists

  RETURN per-sample averages + acc_main + acc_aux


PROCEDURE _eval_epoch(loader):
  model.eval()
  WITH torch.no_grad():
    FOR (x, y_main) IN loader:
      y_aux = aux_gen.generate(x).to(device)   # self-supervised label
      SAME accumulation as _train_epoch (no backward)

  COMPUTE:
    f1_main = compute_macro_f1(y_true_main, y_pred_main)
    f1_aux  = compute_macro_f1(y_true_aux,  y_pred_aux)
    LOG confusion_matrix at DEBUG level

  RETURN {loss_total, loss_main, loss_aux,
          acc_main, f1_main,
          acc_aux, f1_aux}
```

---

## 6. Metrics Implementation Details

### Accuracy

```
accuracy = mean(y_pred[i] == y_true[i]  for i in 1..N)
```

`np.mean(np.asarray(y_pred) == np.asarray(y_true))` -> Python `float`.

### Macro-F1

`sklearn.metrics.f1_score(y_true, y_pred, average='macro', zero_division=0)`

`zero_division=0` silences warnings when the flat class is absent in
predictions (common for imbalanced LOB data).

### Confusion Matrix

`sklearn.metrics.confusion_matrix(y_true, y_pred, labels=[0, 1, 2])`

Forces `(3, 3)` shape even when some classes are absent in a mini-batch.

### Spearman Correlation (TTT phase only)

Spearman rank correlation is **not** a baseline training metric. In this
project, Spearman measures the alignment between the gradient direction of the
auxiliary task and the gradient direction of the main task during TTT.
Specifically, given the parameter-space gradient vectors grad(L_aux) and
grad(L_main), the Spearman correlation between their components reveals whether
the auxiliary gradient pushes the model in the same ordinal direction as the
main-task gradient. This metric and its implementation are specified in the TTT
plan document.

---

## 7. Testing Checklist

New directories to create alongside implementation:

```
tests/
  models/
    __init__.py
    test_deeplob.py
    test_heads.py
    test_combined.py
  training/
    __init__.py
    test_losses.py
    test_metrics.py
    test_aux_label.py
    test_trainer.py
```

### 7.1 `tests/models/test_deeplob.py`

| Test | Assertion |
|------|-----------|
| `test_backbone_output_shape_standard_window` | `backbone(randn(2,1,100,40)).shape == (2,64)` |
| `test_backbone_output_shape_minimal_window` | `backbone(randn(2,1,19,40)).shape == (2,64)` (W=19) |
| `test_backbone_rejects_small_window` | `pytest.raises(ValueError)` for `DeepLobBackbone(window=18)` |
| `test_inception_branch_shapes` | input `(2,32,82,1)` -> output `(2,224,82,1)`, `out_channels==224` |
| `test_conv_block1_output_shape` | `conv_block1(randn(2,1,100,40)).shape == (2,32,94,20)` |
| `test_conv_block2_output_shape` | `conv_block2(randn(2,32,94,20)).shape == (2,32,88,10)` |
| `test_conv_block3_output_shape` | `conv_block3(randn(2,32,88,10)).shape == (2,32,82,1)` |

### 7.2 `tests/models/test_heads.py`

| Test | Assertion |
|------|-----------|
| `test_classification_head_output_shape` | `head(randn(4,64)).shape == (4,3)` |
| `test_classification_head_arbitrary_classes` | `ClassificationHead(128,5)(randn(3,128)).shape == (3,5)` |

### 7.3 `tests/models/test_combined.py`

| Test | Assertion |
|------|-----------|
| `test_combined_forward_returns_two_logits` | both `(2,3)`, `dtype==float32` |
| `test_combined_logits_are_not_probabilities` | softmax sums NOT all 1.0 (guards against accidental softmax in head) |

### 7.4 `tests/training/test_losses.py`

| Test | Assertion |
|------|-----------|
| `test_combined_loss_is_scalar_and_finite` | `loss_total.ndim==0`, `isfinite(loss_total)` |
| `test_combined_loss_lambda_zero_ignores_aux` | `loss_total ~= loss_main` when `lambda_aux=0` |
| `test_combined_loss_components_detached` | `loss_main.requires_grad==False`, `loss_total.requires_grad==True` |

### 7.5 `tests/training/test_metrics.py`

| Test | Assertion |
|------|-----------|
| `test_accuracy_perfect` | `compute_accuracy(y, y) ~= 1.0` |
| `test_accuracy_all_wrong` | `compute_accuracy([0,1,2],[1,2,0]) ~= 0.0` |
| `test_macro_f1_balanced` | result in `[0.0, 1.0]` |
| `test_confusion_matrix_shape` | `cm.shape == (3,3)` |
| `test_metrics_raise_on_empty` | `compute_accuracy`, `compute_macro_f1`, `compute_confusion_matrix` all raise `ValueError` on `[]` |

### 7.6 `tests/training/test_aux_label.py`

| Test | Assertion |
|------|-----------|
| `test_fit_sets_threshold` | After `fit(loader)`, `aux_gen.neutral_threshold_` is a positive finite float |
| `test_generate_output_shape` | Input `(4, 1, 100, 40)` -> output shape `(4,)` dtype int64 |
| `test_generate_classes_valid` | All output values in `{0, 1, 2}` |
| `test_generate_raises_before_fit` | `pytest.raises(RuntimeError)` if `generate()` called before `fit()` |
| `test_tail_mode_differs_from_cumulative` | With synthetic skewed OFI data, tail and cumulative produce different scores |
| `test_neutral_quantile_affects_threshold` | Higher `neutral_quantile` -> larger `neutral_threshold_` |

### 7.7 `tests/training/test_trainer.py`

| Test | Assertion |
|------|-----------|
| `test_trainer_one_epoch_mars` | `best_checkpoint.pt` exists after `run()` with `max_epochs=1` |
| `test_trainer_checkpoint_loadable` | `torch.load` succeeds; `"model_state_dict"` key present; loads into fresh model |
| `test_one_batch_correct_shapes` | batch unpacks as 2-tuple `(x, y_main)`; `x.shape==(B,1,100,40)`; forward output `(B,3)` |

**Trainer test setup:**
- Build minimal `MarsDataset` via `tests/data/helpers.py` (`make_mars_dataframe`,
  `write_mars_episode`) with `num_rows >= 300`, `depth=10`, `window=100`,
  `horizon=50`.
- Instantiate `AuxLabelGenerator` and call `fit(train_loader)` before passing to
  `BaselineTrainer`.
- Import helpers from existing module — do not duplicate code.

---

## 8. Integration Notes

### 8.1 Dataset Return Format

Both `MarsDataset.__getitem__` and `NasdaqDataset.__getitem__` return a
2-tuple `(x_tensor, y_main)` as `torch.Tensor`. The trainer loop unpacks as:

```python
x, y_main = batch
```

`y_aux` is NOT stored in the dataset. It is generated at the start of each
batch iteration via `AuxLabelGenerator.generate(x)`.

### 8.2 `T' = W - 18` Derivation

Each of the three Conv Blocks contains two `(4,1)` convolutions with no
padding. Each reduces the time axis by 3 (kernel 4, stride 1, no pad
-> `T_out = T_in - 3`). Three blocks x two such layers:
net time reduction = `6 * 3 = 18`.

### 8.3 Inception Channel Derivation

`_InceptionModule.out_channels` returns
`in_channels + 3 * out_channels_per_branch`. Inside
`DeepLobBackbone.__init__`, derive LSTM `input_size` as:

```python
self.inception = _InceptionModule(cnn_channels, inception_out_channels)
self.lstm = nn.LSTM(
    input_size=self.inception.out_channels,
    hidden_size=lstm_hidden,
    ...
)
```

Do not hardcode the literal `224`.

### 8.4 Device Consistency

`BaselineTrainer.__init__` calls `self._model = model.to(self._device)`.
All batch tensors (`x`, `y_main`, `y_aux`) are moved to `self._device` at the
start of each iteration. `y_aux` is generated on CPU and moved to device
immediately after.

### 8.5 No Internal Random Seeds

No `torch.manual_seed` inside any module. Callers (test fixtures or
`train_baseline.py`) set seeds if reproducibility is needed.

### 8.6 Relation to Future TTT Modules

`DeepLobWithAux` exposes `backbone`, `main_head`, `aux_head` as public
attributes. TTT code will use `model.backbone.parameters()` and
`model.aux_head.parameters()` to create separate parameter groups. The
baseline trainer optimises all parameters uniformly; TTT will subclass or
replace the trainer without modifying any model files.

### 8.7 Self-Supervised Nature of the Auxiliary Task

OFI is computed from `x` using `compute_ofi_steps()` in `preprocessing.py`,
which inverse-scales the compressed volume columns of the feature tensor.
No external label source is required. This self-supervised property is what
enables TTT: at test time, `y_aux` can be computed from any unlabelled `x`
batch, providing a gradient signal for online adaptation.

The neutral-band threshold is fitted once on the training set (via
`AuxLabelGenerator.fit(train_loader)`) and then frozen. It is NOT re-fitted
at test time — only the model weights are updated during TTT.

### 8.8 Spearman Gradient Alignment (TTT phase)

The Spearman correlation in this project measures how well the gradient
direction of the auxiliary loss (grad(L_aux) over model parameters) aligns
with the gradient direction of the main loss (grad(L_main)). A positive
Spearman correlation indicates that the auxiliary task is a valid proxy for
improving the primary task during TTT. This metric is specified in the TTT
plan document and does not appear in the baseline training loop.
