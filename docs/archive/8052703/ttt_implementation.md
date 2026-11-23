# TTT Module Implementation Notes

**Path:** `src/ttt/`
**Date:** 2026-03-21

---

## 1. Overview

The TTT module adds online distribution-shift adaptation to the trained
`DeepLobWithAux` model at inference time. It is a pure add-on: no existing
model, data, or training files are modified.

The pipeline per window is:

```
x (1, 1, W, 40)
  -> compute OFI CE loss          (shift_detection.py)
  -> ShiftDetector.detect()       (rolling stats + state machine)
  -> LRGating.compute()           (z-score gated LR)
  -> if should_adapt:
       LSTMAdapter.adapt()        (gradient step + acceptance gate)
  -> ShiftDetector.observe_outcome()
  -> model(x) forward main head   -> prediction
```

---

## 2. File Structure

```
src/ttt/
  __init__.py           Exports 10 public names
  shift_detection.py    RollingStats + ShiftDetector
  lr_gating.py          LRGating
  adapt_lstm.py         LSTMAdapter (core adaptation logic)
  prepare_aux_gen.py    CLI: fit + pickle AuxLabelGenerator
  infer_ttt.py          TTTInference class + CLI entry point
```

`src/config/defaults.py` has a new TTT section appended at the bottom
(38 new constants, no existing lines changed).

---

## 3. Shift Detection (`shift_detection.py`)

### 3.1 Rolling Statistics

`RollingStats` maintains a fixed-length deque of recent OFI CE loss values.

```
buffer: deque(maxlen=buffer_size)   default 50
count:  total observations so far
_freeze_remaining: countdown after onset trigger
```

Key methods:

| Method | Behavior |
|--------|----------|
| `maybe_append(v)` | Appends if not frozen; decrements freeze counter |
| `mark_trigger(freeze_k)` | Sets `_freeze_remaining = max(current, freeze_k)` |
| `replace_buffer(values)` | Full buffer replacement for re-anchoring |
| `get_mean/std/median/mad/quantile` | Statistics over current buffer |
| `is_warmed_up()` | `count >= warmup_steps` |

The freeze mechanism is the central contamination-protection device:
immediately after an onset trigger, up to `freeze_k` values from the
shifted distribution are blocked from entering the baseline buffer.

### 3.2 Threshold Modes

Three modes are supported (set via `TTT_THRESHOLD_MODE`):

```
zscore:   trigger if z_t = (m_t - mu) / sigma > k
quantile: trigger if m_t > Q_p(buffer)
mad:      trigger if m_t > median + k * 1.4826 * MAD
```

Each mode has a separate onset threshold and a release threshold
(with a lower multiplier/quantile) to implement hysteresis.

### 3.3 Hysteretic State Machine

Four states with the following transitions:

```
normal
  above onset threshold  -> shift_confirming (if confirm_steps > 1)
                         -> shifted          (if confirm_steps == 1)
  else                   -> stay normal, append to buffer

shift_confirming
  confirm_count >= confirm_steps  -> shifted
  below onset             -> normal

shifted
  below release threshold -> recovering (if recover_steps > 1)
                          -> normal      (if recover_steps == 1)

recovering
  below release for recover_steps consecutive steps -> normal
  above onset             -> back to shifted
```

`trigger_onset_event = True` only on the single step that transitions
into "shifted". `shift_state_active = state in {shifted, recovering}`.

### 3.4 Baseline Re-anchoring (Optional)

When `candidate_buffer_size > 0`, the detector accumulates "safe"
post-shift OFI losses (passed in via `observe_outcome()`). Once the
candidate buffer is full, `_reanchor_baseline()` blends it into the
rolling buffer using `reanchor_blend`:

```
n_new = round(buffer_size * reanchor_blend)
n_old = buffer_size - n_new
new_buffer = old_values[-n_old:] + candidate_values[-n_new:]
```

This shifts the detection baseline toward the new regime so that
long-duration shifts do not keep firing unnecessarily. Disabled by
default (`TTT_CANDIDATE_BUFFER_SIZE = 0`).

---

## 4. LR Gating (`lr_gating.py`)

When `is_shifted = False`, the gating immediately returns `eta = 0`
and `should_adapt = False`. No adaptation happens outside a shift.

When `is_shifted = True` with gating enabled:

```
gate_value = clip(z_score / k_threshold, 0.0, 1.0)
eta_t      = max(eta_min, eta_base * gate_value)
```

This scales the learning rate proportionally to how far the loss is
from the normal baseline. A barely-triggered onset uses a small LR;
a strongly anomalous window uses the full `eta_base`.

When `enabled = False`, `eta_t = eta_base` flat.

Default values: `eta_base = 3e-5`, `eta_min = 1e-6`, `k_threshold = 3.0`.

---

## 5. LSTM/BN Adaptation (`adapt_lstm.py`)

### 5.1 Adapt Target

Three configurations supported via `TTT_ADAPT_TARGET`:

| Value | Parameters updated | ~Param count |
|-------|-------------------|-------------|
| `"lstm"` | `weight_ih_l0, weight_hh_l0, bias_ih_l0, bias_hh_l0` | 74,240 |
| `"bn_affine"` | All `BatchNorm2d.weight` and `.bias` in backbone | 576 |
| `"lstm_bn"` | Union of both | 74,816 |

The default is `"lstm"`. The three options enable ablation experiments
to determine which parameter group benefits from online adaptation.

### 5.2 Critical Constraint: `eval()` Mode Throughout

The model stays in `eval()` mode for every line of `adapt()`. This is
non-obvious but essential:

- `eval()` forces `BatchNorm2d` to use its frozen `running_mean` and
  `running_var` from training, rather than batch statistics.
- `eval()` does **not** block gradient computation. In eval mode,
  BN computes a deterministic affine transform
  `(x - running_mean) / sqrt(running_var + eps) * weight + bias`,
  which is fully differentiable. Gradients flow backwards through BN
  into the LSTM parameters.
- Only the target parameters have `requires_grad = True` during the
  gradient step. BN affine params (`weight`, `bias`) always have
  `requires_grad = False` (unless `adapt_target` includes `"bn_affine"`).
- After `adapt()` returns, all parameters are frozen again.

### 5.3 The 8-Step `adapt()` Sequence

```
1. snapshot = _get_target_state(model, adapt_target)
   # Deep copy of current LSTM/BN weights

2. y_aux = aux_gen.generate(x).to(device)
   with no_grad:
     logits_main_before, logits_aux_before = model(x)
     loss_before = CE(logits_aux_before, y_aux)
     margin_before = mean(top1_prob - top2_prob)

3. Freeze all params; unfreeze only target_params

4. optimizer = Adam(target_params, lr=learning_rate)

5. model.eval()  # stays eval
   for _ in range(adapt_steps):
     _, logits_aux = model(x)
     loss = CE(logits_aux, y_aux)
           + pullback_lambda * sum(||theta - theta_ref||^2)
     loss.backward()
     clip_grad_norm_(target_params, grad_clip)
     optimizer.step()

6. with no_grad:
     logits_main_after, logits_aux_after = model(x)
     loss_after = CE(logits_aux_after, y_aux)
     margin_after = mean(top1_prob - top2_prob)
     kl = KL(probs_after || probs_before)
        = F.kl_div(probs_before.log(), probs_after, reduction='batchmean')

7. Acceptance gate:
     accept_aux    = (loss_before - loss_after) > eps_aux   [default: > 0]
     accept_kl     = kl < tau_kl                            [default: < 0.1]
     accept_margin = delta_margin >= -eps_margin            [default: off]
     accepted = accept_aux AND accept_kl AND accept_margin

   if not accepted:
     _restore_target_state(model, snapshot)   # rollback
   elif online_pullback:
     pullback_state = _get_target_state(model, adapt_target)

8. Freeze all params (requires_grad = False)
```

### 5.4 Pullback Regularization

The pullback loss prevents unbounded drift from the last accepted state:

```
L_pullback = sum_p ||theta_p - theta_ref_p||^2
```

`theta_ref` is initialized to the checkpoint state and updated to the
current model state after each accepted adaptation. This means the model
can drift cumulatively with the data distribution, but each individual
step is anchored to the previous accepted state.

Setting `pullback_lambda = 0` disables the regularization entirely.

### 5.5 Acceptance Gate Details

The gate checks three criteria in order. All must pass for the update
to be committed.

**Criterion (a) — Auxiliary loss decrease:**
The OFI CE loss must decrease by at least `eps_aux` after the gradient
step. `eps_aux = 0.0` means any non-worsening is accepted. This
ensures the adaptation is actually learning from the auxiliary signal.

**Criterion (b) — KL divergence:**
`KL(main_after || main_before) < tau_kl`.
This measures how much the main classification head's output distribution
changed as a result of the LSTM update. A large KL indicates the
adaptation disrupted the main task's decision boundary.

The KL is computed as:
```
F.kl_div(probs_before.log(), probs_after, reduction='batchmean')
```
which equals `KL(probs_after || probs_before)` — the posterior
(adapted) distribution diverging from the prior (original).

**Criterion (c) — Softmax margin (optional):**
Checks that `delta_margin >= -eps_margin`, i.e., the gap between the
top-1 and top-2 class probabilities did not collapse by more than
`eps_margin`. Disabled by default (`TTT_EPS_MARGIN = None`).

### 5.6 Snapshot / Restore

Parameter snapshots are deep copies keyed by name string:

```
"backbone.lstm.weight_ih_l0" -> tensor (256, 224)
"backbone.lstm.weight_hh_l0" -> tensor (256, 64)
"backbone.lstm.bias_ih_l0"   -> tensor (256,)
"backbone.lstm.bias_hh_l0"   -> tensor (256,)
```

Restore uses `copy_()` in-place to preserve the parameter object
identity referenced by the optimizer. Reassigning `lstm.weight_ih_l0 = ...`
would break the optimizer's parameter reference.

---

## 6. AuxLabelGenerator Serialization (`prepare_aux_gen.py`)

The `AuxLabelGenerator.fit()` call iterates over the entire training
DataLoader to determine `neutral_threshold_` (the `neutral_quantile`
quantile of `|OFI_score|` over all training windows). This threshold
is needed at TTT inference time but the existing training code cannot
be modified to save it.

Solution: a standalone CLI script that:
1. Builds the training DataLoader (same args as training)
2. Calls `aux_gen.fit(train_loader)`
3. Pickles the entire `AuxLabelGenerator` object (preserving `neutral_threshold_`)

```bash
python -m src.ttt.prepare_aux_gen \
    --dataset mars \
    --data-root /scratch/.../MARS_Data \
    --out-path /scratch/.../outputs/aux_gen.pkl
```

Pickle is used because `AuxLabelGenerator` has no JSON serialization
method and modifying it is not allowed.

---

## 7. Inference Orchestration (`infer_ttt.py`)

### 7.1 Three Inference Modes

| Mode | What runs |
|------|-----------|
| `plain` | Forward pass only, no OFI loss, no detection |
| `detect_only` | OFI loss + shift detection, no parameter update |
| `ttt` | Full pipeline: detection + gating + adaptation |

### 7.2 `TTTSampleResult`

Every `process_window()` call returns a `TTTSampleResult` dataclass
with 26 fields. Fields irrelevant to the current mode are zero-filled.
This makes it easy to log and compare all three modes uniformly.

### 7.3 Per-Window Logic (mode `ttt`)

```python
aux_loss = CE(model_aux_output, aux_gen.generate(x))   # no_grad
det  = shift_detector.detect(aux_loss)
gate = lr_gating.compute(det.z_score, det.is_shifted)

if gate.should_adapt:
    ar = adapter.adapt(x, gate.eta)
    candidate = ar.loss_after if ar.accepted_update else aux_loss
    su = shift_detector.observe_outcome(candidate, ar.candidate_safe)
else:
    su = shift_detector.observe_outcome(None, False)

pred, probs = forward_main(x)   # no_grad, model.eval()
```

The final prediction uses the model state **after** adaptation (or
after rollback — which restores the previous state). Either way,
`model.eval()` is guaranteed at the time of the main forward pass.

### 7.4 CLI Entry Point

```bash
python -m src.ttt.infer_ttt \
    --mode ttt \
    --checkpoint /scratch/.../best_checkpoint.pt \
    --aux-gen /scratch/.../aux_gen.pkl \
    --dataset mars \
    --data-root /scratch/.../MARS_Data \
    --split-dir test_baseline \
    --adapt-target lstm \
    --out-dir /scratch/.../outputs/ttt_results/
```

Outputs two JSON files:
- `ttt_results_{mode}.json` — list of `TTTSampleResult` dicts
- `ttt_stats_{mode}.json` — aggregate statistics

---

## 8. Harm Prevention Summary

| Mechanism | Location | Description |
|-----------|----------|-------------|
| Snapshot & rollback | `adapt_lstm.py` | LSTM/BN state copied before gradient steps; restored if gate rejects |
| Pullback regularization | `adapt_lstm.py` | `lambda * sum(||theta - theta_ref||^2)` anchors each step to last accepted state |
| Aux loss criterion | `adapt_lstm.py` | OFI loss must decrease; prevents gradient steps that hurt the auxiliary objective |
| KL divergence criterion | `adapt_lstm.py` | Main head output distribution must not shift far from pre-adaptation baseline |
| Softmax margin criterion | `adapt_lstm.py` | Optional floor on classification confidence (off by default) |
| LR gating | `lr_gating.py` | LR = 0 when no shift; scales with z-score magnitude when shifted |
| Buffer freeze | `shift_detection.py` | Rolling baseline locked for `freeze_k` steps after onset event |
| Gradient clipping | `adapt_lstm.py` | `clip_grad_norm_(target_params, grad_clip)` default 1.0 |
| BN running stat protection | `adapt_lstm.py` | `model.eval()` never changes; BatchNorm uses frozen running stats |

---

## 9. Configurable Constants (`src/config/defaults.py`)

All TTT hyperparameters are exposed in `defaults.py` under four groups.

```python
# Shift Detection
TTT_THRESHOLD_MODE       = "quantile"   # zscore | quantile | mad
TTT_K_THRESHOLD          = 3.0
TTT_QUANTILE_P           = 0.95
TTT_RELEASE_K            = 2.0
TTT_RELEASE_QUANTILE_P   = 0.80
TTT_BUFFER_SIZE          = 50
TTT_WARMUP_STEPS         = 10
TTT_FREEZE_K             = 5
TTT_CONFIRM_STEPS        = 1
TTT_RECOVER_STEPS        = 1
TTT_CANDIDATE_BUFFER_SIZE = 0          # 0 = re-anchoring disabled
TTT_REANCHOR_BLEND       = 1.0

# LR Gating
TTT_ETA_BASE             = 3e-5
TTT_ETA_MIN              = 1e-6
TTT_LR_GATING_ENABLED    = True

# Adaptation
TTT_ADAPT_TARGET         = "lstm"      # lstm | bn_affine | lstm_bn
TTT_ADAPT_STEPS          = 1
TTT_PULLBACK_LAMBDA      = 1e-3
TTT_GRAD_CLIP            = 1.0
TTT_OPTIMIZER_TYPE       = "adam"

# Acceptance Gate
TTT_EPS_AUX              = 0.0
TTT_TAU_KL               = 0.1
TTT_EPS_MARGIN           = None        # None = disabled
TTT_ONLINE_PULLBACK      = True
```

---

## 10. Key Differences from Reference Project

The design follows `midprice_ttt_mmm/src/ttt/` closely. The two
intentional deviations are:

**No LayerNorm → LSTM parameters.**
The reference adapts LN affine params (~small). DeepLOB uses
`BatchNorm2d` with no `LayerNorm`. LSTM parameters (~74K) are the
natural adaptation target for temporal distribution shifts. The
`adapt_target` flag also allows BN affine adaptation for ablation.

**OFI CE loss only → no masking infrastructure.**
The reference supports MMM (masked modeling), PAP, LSP, and OFI as
auxiliary objectives. DeepLOB-TTT uses only OFI CE loss, so masking,
snapshot-mask infrastructure, and the `beta_pool`/`beta_logit`
consistency losses from the reference are not needed. The `adapt()`
method is correspondingly simpler.

---

## 11. Ablation Workflow

The `adapt_target` argument is designed for ablation experiments.
After training a baseline checkpoint and preparing `aux_gen.pkl`,
run three inference jobs:

```bash
# Baseline: no adaptation
python -m src.ttt.infer_ttt --mode plain ...

# LSTM only
python -m src.ttt.infer_ttt --mode ttt --adapt-target lstm ...

# BN affine only
python -m src.ttt.infer_ttt --mode ttt --adapt-target bn_affine ...

# Both
python -m src.ttt.infer_ttt --mode ttt --adapt-target lstm_bn ...
```

Compare macro-F1 on the main task across the four runs. The
`ttt_stats_ttt.json` files also report `acceptance_rate`,
`rollback_rate`, `mean_loss_reduction`, and `mean_kl_post_pre`
for diagnostic purposes.
