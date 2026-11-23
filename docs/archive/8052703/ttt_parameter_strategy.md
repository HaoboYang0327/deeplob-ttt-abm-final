# TTT Parameter Update Strategy for DeepLOB

## 1. Problem Statement

The ABM experiment report (`outputs_abm/abm_experiment_report.md`)
shows that the current TTT configuration — updating LSTM parameters
via the OFI auxiliary loss — consistently **degrades** classification
accuracy relative to the zero-shot plain baseline:

| Regime | Zero-shot Acc | Best TTT Acc | Delta |
|--------|---------------|--------------|-------|
| R1     | 0.6490        | 0.4542 (E12) | -0.195 |
| R2     | 0.5665        | 0.5556 (E12) | -0.011 |
| R3     | 0.5790        | 0.5565 (E12) | -0.023 |

The shift detector fires on 85-93% of all windows, and
`detection_rate == adaptation_rate`, meaning the model is in
near-continuous adaptation mode. Combined with the LSTM comprising
49% of the shared encoder, this creates a recipe for catastrophic
forgetting: each gradient step from `loss_aux` overwrites temporal
representations that the main head relies on.

The core question: **which encoder parameters should TTT update
to achieve safe, incremental online adaptation?**

---

## 2. DeepLOB Shared Encoder Architecture

The model (`src/models/combined.py`) consists of a shared backbone
encoder plus two linear heads. Only the encoder is relevant for
TTT adaptation; the main head has no gradient signal at test time
(no labels), and updating the aux head alone does not change the
shared representation.

```text
Input (B, 1, W, 40)
  |
  v
Conv Block 1  (1 -> 32 ch, stride-2 halves features: 40 -> 20)
  |                                            8,448 params
  v
Conv Block 2  (32 -> 32 ch, stride-2: 20 -> 10)
  |                                           10,432 params
  v
Conv Block 3  (32 -> 32 ch, kernel (1,10): 10 -> 1)
  |                                           18,624 params
  v
Inception     (32 -> 224 ch, 4-branch multi-scale)
  |                                           39,232 params
  v
LSTM          (224 -> 64, single-layer)
  |                                           74,240 params
  v
Embedding (B, 64)
  |         |
  v         v
Main Head   Aux Head
(64->3)     (64->3)
195 params  195 params
```

**Total model: 151,366 parameters.  Shared encoder: 150,976.**

Each Conv Block contains 3 x (Conv2d + BatchNorm2d + LeakyReLU).
All Conv2d layers in the blocks use `bias=False`; BN provides the
affine transform. The Inception Conv2d layers DO have bias.

### BatchNorm Affine Parameters

9 BatchNorm2d layers (3 per block), each with 32 channels:

```text
BN affine = 9 layers x (32 gamma + 32 beta) = 576 params
```

These gamma/beta parameters are a subset of the Conv Block totals.

---

## 3. Parameter Update Gradient: Stable to Aggressive

The table below orders adaptation targets from lowest risk of
main-task degradation to highest. The key principle: **layers
closer to the LSTM output have more direct influence on the
embedding that both heads consume, so modifying them carries
higher risk.**

| Tier | Target | Params | % Enc | Risk | Literature |
|------|--------|-------:|------:|------|------------|
| 1 | BN affine only | 576 | 0.4% | Lowest | TENT |
| 2 | Inception | 39,232 | 26.0% | Low-Med | — |
| 3 | BN affine + Inception | 39,808 | 26.4% | Medium | — |
| 4 | All CNN + Inception | 76,736 | 50.8% | Med-High | — |
| 5 | LSTM (current `"lstm"`) | 74,240 | 49.2% | High | TTT |
| 6 | LSTM + BN (`"lstm_bn"`) | 74,816 | 49.6% | Highest | — |

### Tier 1 — BN Affine Only (576 params, 0.4%)

**What it does.** Updates only the scale (gamma) and shift (beta)
of all 9 BatchNorm2d layers. Running mean and running variance
remain frozen at their training-time values (model stays in
eval mode).

**Why it helps.** When input feature distributions shift (e.g.,
depth and imbalance statistics change across ABM regimes), the
frozen running statistics produce activations with a different
mean/variance than what the downstream layers expect. Updating
gamma and beta re-centers and re-scales these activations without
modifying any learned convolutional filter or temporal pattern.

**Risk assessment.** Minimal. BN affine parameters are a linear
transform on already-normalized activations. Changing them cannot
create qualitatively new feature responses; it can only rescale
existing ones. The 576 parameters are 0.4% of the encoder, so
even with an aggressive learning rate, the total weight change
is inherently bounded.

**Precedent.** TENT (Wang et al., 2021) demonstrated that
updating only BN affine parameters via entropy minimization
is sufficient for effective test-time adaptation on image
classification under common corruptions. The same principle
applies here: distribution shift in LOB features primarily
manifests as scale/location changes in depth, spread, and
imbalance statistics — exactly the kind of shift that BN
affine adaptation can absorb.

**When to use.** Start here. If BN-only TTT already closes
part of the gap between zero-shot and fine-tune, it validates
the TTT pipeline without risking the learned representations.

### Tier 2 — Inception Only (39,232 params, 26.0%)

**What it does.** Updates the five Conv2d layers inside the
Inception module: the 1x1, 3x1, and 5x1 branches that capture
multi-scale temporal patterns from the 32-channel CNN output.

**Why it helps.** The Inception module determines which temporal
scales (short-, medium-, long-range patterns in the LOB sequence)
are emphasized before the LSTM processes them. When the market
microstructure changes (e.g., chartist traders create different
autocorrelation patterns), the relative importance of different
temporal scales may shift. Adapting Inception allows the model to
re-weight these scales.

**Risk assessment.** Moderate. Inception sits between the spatial
CNN and the temporal LSTM. Changes here affect the LSTM's input
distribution, which indirectly changes the embedding. However,
the LSTM itself acts as a buffer: its trained gate dynamics can
partially absorb moderate changes in input statistics. The risk
is higher than Tier 1 but substantially lower than modifying
the LSTM directly.

**When to use.** If Tier 1 shows that the TTT pipeline works
(acceptance rates are healthy, loss reduction is positive) but
the accuracy improvement is insufficient.

### Tier 3 — BN Affine + Inception (39,808 params, 26.4%)

**What it does.** Combines Tier 1 and Tier 2: BN re-normalizes
intermediate activations while Inception adapts multi-scale
feature extraction.

**Why it helps.** BN affine handles the shift in feature
statistics (first-order correction), while Inception handles
changes in temporal pattern structure (second-order correction).
Together they cover both types of input-level adaptation without
touching the temporal dynamics encoder.

**Risk assessment.** Slightly higher than Tier 2 alone because
BN changes propagate through the entire network. In practice the
additional 576 BN parameters add negligible risk over the 39,232
Inception parameters.

**When to use.** Preferred over Tier 2 when the shift involves
both scale changes (e.g., depth statistics) and structural
changes (e.g., different autocorrelation patterns).

### Tier 4 — All CNN + Inception (76,736 params, 50.8%)

**What it does.** Updates Conv Blocks 1-3 (all Conv2d weights
plus all BN affine) and the Inception module. The LSTM is the
only encoder component that remains frozen.

**Why it helps.** Full spatial feature adaptation. If the
distribution shift fundamentally alters the spatial structure
of the LOB snapshot (e.g., a regime with dramatically different
depth profiles at all 10 levels), then early convolutional
filters may also need adjustment.

**Risk assessment.** Medium-High. Updating 50.8% of the encoder
is aggressive, but critically, **the LSTM remains frozen**. The
LSTM is the final encoding stage that directly produces the
embedding consumed by both heads. Keeping it fixed provides a
stability anchor: even if CNN features change substantially,
the LSTM's trained gate dynamics constrain how those changes
propagate to the output.

**When to use.** Diagnostic or ablation setting. If Tiers 1-3
show that spatial-only adaptation is the right direction but the
adaptation magnitude is insufficient, this tier tests the upper
bound of spatial adaptation.

### Tier 5 — LSTM Only (74,240 params, 49.2%) [Current Default]

**What it does.** Updates all four LSTM parameter matrices:
`weight_ih`, `weight_hh`, `bias_ih`, `bias_hh`. This is the
current default (`TTT_ADAPT_TARGET = "lstm"`).

**Why it is risky.** The LSTM output IS the embedding. Every
change to LSTM parameters directly modifies the 64-dimensional
representation that both the main head and aux head consume.
There is no downstream buffer to absorb or filter the changes.

The ABM experiments demonstrate the consequence: despite
positive `mean_loss_reduction` on the OFI auxiliary task (the
self-supervised objective improves), main-task accuracy drops.
This indicates that the auxiliary gradient direction, while
beneficial for OFI prediction, is not aligned with — and
actively harms — the main classification boundary.

The LSTM's 74,240 parameters represent 49.2% of the encoder.
With detection rates of 85-93% and near-continuous adaptation,
the cumulative parameter drift is substantial even with pullback
regularization (lambda = 1e-3).

**When to use.** Only after confirming that spatial-only
adaptation (Tiers 1-4) is insufficient AND after tightening
the adaptation gating (higher quantile-p, lower eta_base,
stronger pullback, stricter KL acceptance threshold).

### Tier 6 — LSTM + BN (74,816 params, 49.6%) [Current `lstm_bn`]

**What it does.** Updates both LSTM parameters and all BN affine
parameters simultaneously. This is the current `"lstm_bn"` option.

**Risk assessment.** Highest. Adds BN drift on top of LSTM drift,
compounding the instability of Tier 5.

**When to use.** Ablation only. Useful for isolating whether
BN adaptation helps or hurts when combined with LSTM adaptation,
but not recommended as a production configuration.

---

## 4. Recommended Progression

```text
Start: Tier 1 (BN affine)
  |
  | Does not improve? Shift is structural, not just scale.
  v
Try:  Tier 2 (Inception) or Tier 3 (BN + Inception)
  |
  | Still insufficient?
  v
Try:  Tier 4 (All CNN + Inception, LSTM frozen)
  |
  | Spatial adaptation saturated?
  v
Last: Tier 5 (LSTM) with much tighter gating
  - Reduce eta_base (e.g., 1e-6 instead of 3e-5)
  - Increase quantile-p (e.g., 0.999)
  - Increase pullback_lambda (e.g., 1e-1 or 1e-2)
  - Lower tau_kl (e.g., 0.01 instead of 0.1)
```

The general principle: **exhaust safe, low-parameter updates
before touching the LSTM.** The ABM results show that the
zero-shot baseline is already strong, so TTT must first
demonstrate it can help at all (Tier 1) before risking the
representations the model already has.

---

## 5. Why Distribution Shift Hurts Financial Models

### 5.1 Non-Stationarity of Financial Time Series

Financial markets are fundamentally non-stationary systems.
Statistical properties that hold during one period routinely
change in another:

- **Volatility clustering.** Periods of high volatility tend to
  cluster together, followed by calm periods. A model trained on
  a calm regime sees systematically different activation magnitudes
  when deployed in a volatile regime.

- **Regime switching.** Markets alternate between trending,
  mean-reverting, and random-walk states. Each state produces
  different relationships between LOB features and future price
  direction.

- **Structural breaks.** Changes in market rules, participant
  composition, or macroeconomic conditions create discontinuous
  shifts in data-generating processes.

In formal terms, a model trained on data from distribution
`P_train(X, Y)` is deployed on `P_test(X, Y)`, where
`P_train != P_test`. The performance guarantee of empirical
risk minimization (ERM) — that low training loss implies low
test loss — holds only under the assumption that train and test
distributions match.

### 5.2 Two Modes of Shift

Distribution shift in financial data decomposes into two
components:

**Covariate shift: P(X) changes, P(Y|X) stable.**

The INPUT features change their marginal distribution, but the
mapping from features to labels remains the same. For LOB data,
this means:

- Depth profiles (how much volume sits at each level) shift
- Spread statistics (bid-ask gap) widen or narrow
- Order flow imbalance magnitude changes

If a model has learned a truly general decision rule like
"when bid-side depth grows much faster than ask-side depth,
predict upward movement," this rule may still be correct under
P_test, but the model's internal feature normalizations are
calibrated to the wrong scale. The BN running statistics expect
depth values in range [a, b] but receive values in [c, d].

**Concept drift: P(Y|X) changes.**

The RELATIONSHIP between features and labels shifts. In a
market-maker-dominated regime, a large depth imbalance might
not predict price movement because market makers constantly
rebalance the book. But when chartist traders dominate, the
same imbalance pattern signals momentum that drives directional
moves.

In practice, financial distribution shift is almost always a
**mixture** of both modes. The ABM data provides a controlled
setting where we can attribute the shift to specific causes
(changed trader composition), which is rare in real markets.

### 5.3 Why Neural Networks Are Vulnerable

A neural network learns decision boundaries calibrated to the
joint distribution P_train(X, Y). Several internal mechanisms
break down when this distribution shifts:

1. **BatchNorm calibration.** Running mean and variance are
   fixed at training-time estimates. Under covariate shift,
   the normalization produces activations with incorrect
   centering and spread, distorting all downstream features.

2. **LSTM hidden dynamics.** The LSTM's gate parameters (input,
   forget, output gates) are tuned to the temporal statistics
   of training data. When autocorrelation structure or volatility
   patterns change, the gates may over- or under-respond,
   producing embeddings in a region of the 64-d space that the
   heads were not trained on.

3. **Linear decision boundary.** The main head is a single
   linear layer (64 -> 3). Even small shifts in the embedding
   distribution can move samples across the decision boundary,
   flipping predictions.

### 5.4 The TTT Hypothesis

Test-time training addresses distribution shift by using a
self-supervised signal (the OFI auxiliary task) to adapt the
shared encoder on incoming test data:

```text
loss_aux(encoder(x_test), y_aux_test) -> grad -> update encoder
```

The hypothesis is that minimizing the auxiliary loss on shifted
data will realign the encoder's internal representations,
producing embeddings that are compatible with the frozen main
head's decision boundaries.

This hypothesis requires a critical assumption: **the auxiliary
loss gradient direction is aligned with the main task.**
Concretely, moving the encoder parameters in the direction that
reduces OFI prediction error should also move the main-task
embedding toward the correct classification region.

The ABM results suggest this assumption does not currently hold.
The OFI auxiliary loss does decrease (positive `mean_loss_reduction`
across all 9 TTT runs), but main-task accuracy drops. The
auxiliary gradient is not just unhelpful — it is actively
adversarial to the main task when applied to the LSTM.

---

## 6. ABM Regime Shift: Evidence from Data

### 6.1 Shift Magnitude

Source: `D:\Projects\lob-abm-simulator\results\dataset_summary.md`

Shift metrics computed on pooled marginal distributions of six
snapshot features: `spread`, `top_depth`, `depth_10`,
`imbalance_10`, `abs_mid_return`, `zero_return`.

| Regime | Mean KL | Mean JS | Mean KS | Most Shifted | JS |
|--------|--------:|--------:|--------:|--------------|-------:|
| R1 | 2.852 | 0.134 | 0.258 | `depth_10` | 0.323 |
| R2 | 1.311 | 0.318 | 0.380 | `imbalance_10` | 0.688 |
| R3 | 0.806 | 0.303 | 0.403 | `imbalance_10` | 0.574 |

R1 is a mild shift; R2 and R3 are strong shifts.

### 6.2 What Changes Across Regimes

Average active message counts per episode:

| Agent Type | R0 | R1 | R2 | R3 |
|---|---:|---:|---:|---:|
| Noise | 700 | 694 | 665 | 687 |
| MarketMaker | 2,256 | 1,075 | 1,035 | 1,767 |
| MarketTaker | 50 | 51 | 51 | 50 |
| Fundamentalist | 0 | 0 | 349 | 1,220 |
| Chartist | 0 | 538 | 4,920 | 863 |

**R1:** Market makers reduced by half; 538 chartist messages
added. Sparse-book regime with `depth_10` as most shifted
feature (JS = 0.323).

**R2:** Explosive chartist activity (4,920 messages). Largest
dataset (749K rows). `imbalance_10` is the most shifted feature
(JS = 0.688), likely driven by strong directional order flow
from trend-following chartists.

**R3:** Fundamentalist-heavy (1,220 messages). `imbalance_10`
also dominates the shift (JS = 0.574), but the mechanism differs:
fundamentalists trade against mispricing rather than following
trends.

### 6.3 The Zero-Shot Paradox

Despite measurable distribution shift, the R0-trained model
generalizes surprisingly well:

| Regime | Acc | Acc vs R0 | Macro F1 | F1 vs R0 |
|--------|----:|----------:|---------:|---------:|
| R0 | 0.592 | — | 0.487 | — |
| R1 | 0.649 | +0.058 | 0.603 | +0.115 |
| R2 | 0.567 | -0.025 | 0.566 | +0.079 |
| R3 | 0.579 | -0.013 | 0.570 | +0.083 |

R1 actually **outperforms** R0. R2 and R3 show only mild
accuracy drops, and macro F1 improves in all shifted regimes.

**Interpretation.** In these ABM regimes, the shift is
predominantly **covariate shift** — P(X) changes but the
relationship P(Y|X) is relatively preserved. The model's
learned decision rules (map LOB state to price direction)
remain approximately valid; it is the input statistics that
move. This is precisely the scenario where lightweight
adaptation (BN affine, Tier 1) should be sufficient.

### 6.4 Why LSTM Updates Are Counterproductive

Given that:

1. Zero-shot generalization is already strong (P(Y|X) is
   approximately stable across ABM regimes)
2. The shift detector fires near-continuously (85-93%)
3. The LSTM constitutes 49% of the encoder
4. The OFI auxiliary gradient is not aligned with the main task

...updating LSTM parameters is the worst possible strategy.
The model's temporal representations are already approximately
correct for the shifted regimes. Continuous LSTM modification
via a misaligned auxiliary signal systematically destroys the
learned decision boundaries.

The right strategy is to correct for P(X) shift (BN affine
or shallow spatial adaptation) while **preserving** the learned
P(Y|X) mapping (keep LSTM frozen).

---

## 7. Summary

| Key Finding | Implication |
|---|---|
| LSTM = 49% of encoder | Updating it is inherently high-risk |
| TTT fires 85-93% of windows | Near-continuous adaptation amplifies drift |
| Aux loss improves, main acc drops | Gradient directions are misaligned |
| Zero-shot is already strong | P(Y|X) is approximately stable |
| R1/R2/R3 shift is mostly P(X) | BN affine adaptation should suffice |

**Recommendation:** Begin TTT experiments with Tier 1 (BN
affine only) to establish whether the pipeline can help at all
without risking the learned representations. Progress through
tiers only after confirming that lighter-weight adaptation is
insufficient.

---

## References

- Wang, D., Shelhamer, E., Liu, S., Olshausen, B., & Darrell,
  T. (2021). Tent: Fully test-time adaptation by entropy
  minimization. ICLR.
- Sun, Y., Wang, X., Liu, Z., Miller, J., Efros, A., & Hardt,
  M. (2020). Test-time training with self-supervision for
  generalization under distribution shifts. ICML.
- Boudiaf, M., Mueller, R., Ben Ayed, I., & Bertinetto, L.
  (2022). Parameter-free online test-time adaptation. CVPR.
