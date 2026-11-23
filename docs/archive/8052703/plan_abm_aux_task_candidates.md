# ABM Auxiliary Task Candidates for Better Main-Task Alignment

**Date:** 2026-04-05
**Dataset:** `lob-abm-simulator` (`test_r0` - `test_r3`)
**Context:** follow-up design note after the first
`outputs_abm_multisignal/` batch

---

## 1. Objective

The current ABM multi-signal TTT batch showed that:

- multi-signal TTT can beat the same-batch plain baseline on some regimes
- the gains are modest and regime-dependent
- `spearman(L_ms, main_error)` is still weak
- `microprice` loss is negatively aligned with main-task error on `r2/r3`

This document converts the earlier candidate-task ranking into an
implementation-facing plan. The goal is to identify auxiliary tasks that are
more likely to align with the main task:

`future mid-price movement classification at horizon = 50`

The guiding principle is:

```text
The best auxiliary task is not the one that is easiest to predict from the
current window. It is the one whose loss grows when the main task is likely
to be wrong, and whose optimization pushes the representation toward a better
main-task boundary.
```

---

## 2. Selection Criteria

Each candidate below is ranked using four criteria.

### 2.1 Causal Distance

How close the auxiliary label is to the actual mechanism that produces the
future main-task move.

- Very near: direct precursor of a price move
- Near: strong local driver or immediate state transition
- Medium: useful state descriptor, but not a direct move driver
- Far: descriptive signal with weak causal commitment

### 2.2 Pure TTT Feasibility

Whether the task can be constructed from the current window only.

- High: current-window self-supervision only
- Medium: needs richer current-window metadata
- Low: requires delayed or future information

### 2.3 Expected Spearman

Expected qualitative strength of:

`spearman(aux_loss, main_error)`

under target shift.

- High
- Medium-high
- Medium
- Low

### 2.4 Implementation Cost

Relative effort to add the task cleanly to the current codebase.

- Low
- Medium
- High

---

## 3. Ranked Candidate Table

### 3.1 Pure TTT Candidates

| Rank | Candidate | Core label idea | Causal distance | Pure TTT feasibility | Expected Spearman | Implementation cost | Recommendation |
|------|-----------|-----------------|-----------------|----------------------|-------------------|---------------------|----------------|
| 1 | Top-of-book depletion side | Which best queue is more strongly depleted in the suffix | Very near | Medium-high | Medium-high | Medium | Highest-priority pure TTT task |
| 2 | Quote revision side | Whether quoting behavior in the suffix is net upward or downward | Very near | Medium-high | Medium-high | Medium | Strong second candidate |
| 3 | Pressure persistence | Whether buy or sell pressure continues, weakens, or reverses | Near | High | Medium | Low-medium | Replace static `qi` with this |
| 4 | Refill or resilience asymmetry | Which side recovers queue depth faster after depletion | Near | Medium | Medium | Medium-high | Good if top-queue events are noisy |
| 5 | OFI acceleration or turning point | Whether pressure is strengthening, flat, or reversing | Near | High | Medium | Low | Keep as a dynamic continuity term |
| 6 | Spread transition event | Whether spread widens, stays flat, or narrows | Medium | High | Low-medium | Low | Useful only as a small-weight state term |
| 7 | OFI sign bucket | Current OFI-only auxiliary target | Medium | High | Low-medium | Very low | Keep only as continuity, not as primary signal |
| 8 | QI level bucket | Average queue imbalance level in the suffix | Medium-far | High | Low-medium | Very low | De-prioritize |
| 9 | Microprice endpoint delta | Difference between suffix endpoint microprices | Far | High | Low or negative | Very low | Drop or heavily down-weight |

### 3.2 Relaxed, Non-Pure Candidates

These are listed because they are more causally aligned, even though they are
not strict pure TTT objectives.

| Rank | Candidate | Core label idea | Causal distance | Pure TTT feasibility | Expected Spearman | Implementation cost | Recommendation |
|------|-----------|-----------------|-----------------|----------------------|-------------------|---------------------|----------------|
| 1 | Delayed main label | Reuse the true main label after a delay | Very near | Low | High | Medium | Best alignment if delayed supervision is allowed |
| 2 | First-passage event | Which barrier is hit first after the window | Very near | Low | High | Medium-high | Best event-style target |
| 3 | Delayed multi-horizon move | Future move bucket over multiple delays | Near | Low | Medium-high | Medium | Strong relaxed alternative |

---

## 4. Task Specs: Pure TTT Candidates

This section defines the top candidates in an implementation-ready way.

### 4.1 Candidate A: Top-of-Book Depletion Side

**Status:** highest-priority pure TTT replacement candidate

**Why it should align better**

- A future mid-price move usually needs one side of the best quote to become
  fragile first.
- That is closer to the main task than `microprice endpoint delta`, which can
  drift inside the current window without causing a later move.

**Required metadata**

Add the following raw channels to the side metadata array:

- `bid_1_size_raw`
- `ask_1_size_raw`

These should be stored before volume compression.

**Label definition**

Let `P = 80`, `S = 20`, and `suffix = [80:100)`.

For one window:

```text
dep_bid = max(meta[prefix_end, bid_1_size_raw] - min(meta[suffix, bid_1_size_raw]), 0)
dep_ask = max(meta[prefix_end, ask_1_size_raw] - min(meta[suffix, ask_1_size_raw]), 0)
score   = dep_bid - dep_ask
```

**Bucket rule**

- class `0`: `score < -tau_dep`
- class `1`: `|score| <= tau_dep`
- class `2`: `score > tau_dep`

**Threshold fit**

- Fit `tau_dep` on `R0_train` using the `0.33` quantile of `|score|`
- Keep the train-fit threshold fixed for all target regimes

**Implementation notes**

- Add two new metadata channels in preprocessing
- Implement label generation inside a new or revised aux generator
- Use the same masked prefix-only view as the current multi-signal path

**Main risk**

- Pure depletion can be confounded by refill if the queue is repeatedly hit and
  replenished inside the suffix

---

### 4.2 Candidate B: Quote Revision Side

**Status:** strong second candidate

**Why it should align better**

- Actual direction changes often come from quote revisions, not just from
  static state levels.
- This task asks the model to preserve directional quoting behavior, which is
  closer to the future classification target than spread state alone.

**Required metadata**

Add the following raw channels:

- `bid_1_price_raw`
- `ask_1_price_raw`
- `mid_raw`

**Label definition**

Compute the suffix-side quote revision score:

```text
delta_bid = sum(sign(diff(meta[suffix, bid_1_price_raw])))
delta_ask = sum(sign(diff(meta[suffix, ask_1_price_raw])))
score     = delta_bid + delta_ask
```

Interpretation:

- positive score: upward quote revision pressure
- zero score: flat or mixed
- negative score: downward quote revision pressure

**Bucket rule**

- class `0`: `score < -tau_quote`
- class `1`: `|score| <= tau_quote`
- class `2`: `score > tau_quote`

**Threshold fit**

- Fit `tau_quote` on `R0_train` from the empirical `|score|` quantile
- Start with `0.33`, as with OFI

**Implementation notes**

- This can be computed entirely from the current window
- It should be modeled as a 3-class head like the current tasks

**Main risk**

- In very noisy regimes, frequent small revisions may create a high-variance
  target unless the score is smoothed

---

### 4.3 Candidate C: Pressure Persistence

**Status:** recommended replacement for static `qi level`

**Why it should align better**

- The main task depends more on whether pressure persists than on the raw
  average imbalance level.
- This should be less vulnerable than `qi_mean` to regime-dependent class
  collapse such as the one already seen on `r2`.

**Required metadata**

Use either:

- existing `qi`
- or a new `ofi_step_raw`-style per-step pressure signal

The simpler v1 choice is to reuse `qi`.

**Label definition**

Compute persistence as change in average pressure between early and late suffix:

```text
qi_early = mean(meta[80:90, qi])
qi_late  = mean(meta[90:100, qi])
score    = qi_late - qi_early
```

Alternative sign-aware version:

```text
score = mean(meta[80:100, qi]) * sign(mean(meta[70:80, qi]))
```

The first version is easier to reason about and should be the default.

**Bucket rule**

- class `0`: `score < -tau_persist`
- class `1`: `|score| <= tau_persist`
- class `2`: `score > tau_persist`

**Threshold fit**

- Fit on `R0_train` from the `|score|` quantile

**Implementation notes**

- This can reuse the current metadata without new preprocessing
- If `qi` still collapses on `r2`, switch to quantile-based buckets per train
  split instead of fixed absolute thresholds

**Main risk**

- If `qi` remains regime-skewed, even the persistence version may still carry
  too much regime identity and too little decision information

---

### 4.4 Candidate D: Refill or Resilience Asymmetry

**Status:** medium-cost, potentially high-value follow-up

**Why it should align better**

- A side that refills quickly is less likely to lose the next price level.
- This is more causal than static spread or endpoint microprice movement.

**Required metadata**

- `bid_1_size_raw`
- `ask_1_size_raw`

**Label definition**

For each side, measure recovery after drawdown:

```text
draw_bid   = max(prefix_bid_1 - min(suffix_bid_1), 0)
recover_bid = max(last(suffix_bid_1) - min(suffix_bid_1), 0)
draw_ask   = max(prefix_ask_1 - min(suffix_ask_1), 0)
recover_ask = max(last(suffix_ask_1) - min(suffix_ask_1), 0)

res_bid = recover_bid / (draw_bid + eps)
res_ask = recover_ask / (draw_ask + eps)
score   = res_bid - res_ask
```

**Bucket rule**

- class `0`: `score < -tau_res`
- class `1`: `|score| <= tau_res`
- class `2`: `score > tau_res`

**Implementation notes**

- This requires richer top-queue metadata but no future labels
- It is a good v2 pure TTT candidate after depletion side is tested

**Main risk**

- If drawdowns are rare inside the suffix, the label can become noisy or too
  often neutral

---

### 4.5 Candidate E: OFI Acceleration or Turning Point

**Status:** low-cost continuity term

**Why it should align better than plain OFI sign**

- OFI sign only tells whether net pressure is positive or negative.
- The main task often depends on whether pressure is increasing,
  decelerating, or reversing.

**Required inputs**

- Existing feature tensor only

**Label definition**

```text
ofi_early = mean(ofi_steps[80:90])
ofi_late  = mean(ofi_steps[90:100])
score     = ofi_late - ofi_early
```

**Bucket rule**

- class `0`: `score < -tau_ofi_acc`
- class `1`: `|score| <= tau_ofi_acc`
- class `2`: `score > tau_ofi_acc`

**Implementation notes**

- No new metadata needed
- This is the cheapest next experiment
- Use it as a small-weight term, not the main target

**Main risk**

- It is still an order-flow proxy, so it may remain too narrow if used alone

---

## 5. Tasks to De-Prioritize

### 5.1 Static QI Level

The first multi-signal batch already showed that:

- `qi` can become heavily one-sided on target regimes
- high aux accuracy on `qi` does not guarantee high main-task alignment

Recommendation:

- do not keep `qi_mean` as a major term
- if `qi` is retained, switch to a persistence or transition version

### 5.2 Microprice Endpoint Delta

The first batch showed that:

- `microprice` loss is negatively correlated with main-task error on `r2/r3`
- the task is easy to define, but that does not make it useful

Recommendation:

- remove it from the next pure TTT batch
- or reduce it to a very small ablation-only weight

---

## 6. Recommended Next Batch

The next pure TTT batch should not add many new tasks at once.

### 6.1 Recommended v_next Pure TTT Bundle

Use exactly four auxiliary tasks:

1. `top_of_book_depletion_side`
2. `quote_revision_side`
3. `pressure_persistence`
4. `ofi_acceleration`

Keep OFI only as the dynamic continuity term.

### 6.2 Recommended Weighting

Start with:

```text
L_next =
    0.35 * L_depletion
  + 0.30 * L_quote_revision
  + 0.20 * L_pressure_persistence
  + 0.15 * L_ofi_acceleration
```

Do not include endpoint microprice in the first rerun.

### 6.3 Recommended Adaptation Arms

Carry forward only:

- `BN-only`
- `BN + aux heads`

Do not make `BN + Inception + aux heads` the default follow-up arm unless the
goal is explicitly to study high-capacity but unstable adaptation.

---

## 7. If Pure TTT Still Fails

If the next pure TTT batch still produces weak
`spearman(aux_loss, main_error)`, the likely conclusion is:

- current-window self-supervision is still too indirect for this ABM task

At that point the recommended pivot is:

1. delayed main-label adaptation
2. first-passage event adaptation
3. delayed multi-horizon adaptation

These are not as pure, but they are much closer to the real classification
target.

---

## 8. Minimal Implementation Order

To keep the next iteration controlled, implement in this order:

1. Extend the preprocessing side metadata to include:
   `bid_1_price_raw`, `ask_1_price_raw`, `mid_raw`,
   `bid_1_size_raw`, and `ask_1_size_raw`
2. Implement `top_of_book_depletion_side`
3. Run an offline label-balance audit on `r0/r1/r2/r3`
4. Implement `quote_revision_side`
5. Replace `qi_mean` with `pressure_persistence`
6. Replace OFI sign with `ofi_acceleration`
7. Rerun the same locked-batch comparison against the current
   `outputs_abm_multisignal/` baseline

This sequence keeps the next batch comparable while directly targeting the two
main weaknesses observed in the current run:

- poor loss-error alignment
- a microprice term that actively misaligns on `r2/r3`
