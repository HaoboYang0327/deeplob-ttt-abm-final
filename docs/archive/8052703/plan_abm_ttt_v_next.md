# ABM TTT v_next Plan: BN + Inception Attribution Batch

**Date:** 2026-04-05  
**Dataset:** `lob-abm-simulator` (`test_r0` - `test_r3`)  
**Focus:** parameter-target attribution for ABM TTT after the BN-only batch

---

## 1. Objective

The current BN-only ABM batch showed that:

- `BN-only` is safer than `LSTM-only`
- `BN-only` helps on `r2`
- `BN-only` is near-neutral on `r1`
- `BN-only` still fails on `r3`

The next step is therefore not to return to LSTM adaptation. Instead, this
batch asks a narrower question:

```text
Does adding Inception adaptation improve ABM TTT relative to BN-only,
when every arm uses the same baseline checkpoint, the same data split,
the same aux-generator artifacts, and the same detector/gating settings?
```

This batch is exploratory. It is designed to attribute gains or failures to the
adapted parameter group itself, not to mix in auxiliary-label refactors or
detector retuning.

---

## 2. Locked Batch Rules

This batch must be treated as a locked comparison run.

- Train exactly one `R0_baseline` checkpoint with an explicit fixed seed:
  `--seed 1337`
- Use that single checkpoint for every zero-shot and TTT arm in the batch
- Fit regime-specific aux generators:
  - `r0`: cumulative + tail50 fit on `R0` train subset
  - `r1`: cumulative + tail50 fit on `R1` train subset
  - `r2`: cumulative + tail50 fit on `R2` train subset
  - `r3`: cumulative + tail50 fit on `R3` train subset
- Route each evaluation arm to the aux generator fitted on its own regime:
  - `E0` on `rk` uses `rk` cumulative aux
  - TTT on `rk` uses `rk` tail50 aux
- Record the following in the baseline summary:
  - `seed`
  - checkpoint SHA256
  - test-split episode lists
  - `n_windows` for `test_r0`, `test_r1`, `test_r2`, and `test_r3`
- Use a fresh output root:

```bash
OUT=/scratch/project_2017700/deeplob_ttt_outputs/abm_bn_inception_v1
```

Do not overwrite `outputs_abm_bn` or any earlier ABM result root.

---

## 3. TTT Targets

The generic TTT runtime is extended to support:

| `adapt_target` | Meaning |
|---|---|
| `bn_affine` | All BN affine params in the backbone |
| `inception` | All learnable params under `backbone.inception` |
| `bn_inception` | Union of `bn_affine` and `inception` |

No default is changed. The global default remains `TTT_ADAPT_TARGET = "lstm"`.
ABM launchers must pass the new targets explicitly.

---

## 4. Experiment Matrix

### 4.1 Zero-shot control

Run plain inference from the locked `R0_baseline` checkpoint:

| ID | Split | Purpose |
|---|---|---|
| `E0` | `r1` | zero-shot control |
| `E0` | `r2` | zero-shot control |
| `E0` | `r3` | zero-shot control |

### 4.2 TTT attribution arms

All three TTT arms must share the same settings:

- regime-matched `tail50` aux generator
- `--quantile-p 0.99`
- current detector settings
- current LR gating settings
- current pullback and acceptance settings

Only `adapt_target` changes.

| ID | `adapt_target` | Role |
|---|---|---|
| `E12_BN` | `bn_affine` | control arm |
| `E13_INC` | `inception` | isolates Inception-only adaptation |
| `E14_BN_INC` | `bn_inception` | tests whether BN + Inception is better than either alone |

Run all three arms on:

- `test_r1`
- `test_r2`
- `test_r3`

This gives the following same-batch comparison set:

```text
r1: E0, E12_BN, E13_INC, E14_BN_INC
r2: E0, E12_BN, E13_INC, E14_BN_INC
r3: E0, E12_BN, E13_INC, E14_BN_INC
```

### 4.3 What is intentionally excluded

This batch does **not** rerun fine-tune.

Reason:

- fine-tune is already established as the supervised upper bound
- the current question is parameter-target attribution inside TTT
- removing fine-tune saves compute and keeps the batch focused

---

## 5. Puhti Workflow

### 5.1 Environment

```bash
cd /scratch/project_2017700/deeplob_ttt
bash puhti/setup_env.sh project_2017700
```

### 5.2 Preview

```bash
bash puhti/submit_abm_pipeline.sh full --dry-run
```

The preview must show:

- baseline trained with `--seed 1337`
- zero-shot jobs for `r1/r2/r3`
- `E12_BN`, `E13_INC`, and `E14_BN_INC` jobs for each shifted regime
- output root under `abm_bn_inception_v1`

### 5.3 Smoke subset

The smoke path should run:

```text
baseline_r0
aux_cumulative_r1
aux_tail50_r1
zeroshot_r1_e0
ttt_r1_e12_bn
ttt_r1_e13_inc
ttt_r1_e14_bn_inc
summary
```

### 5.4 Full batch

The full path should run:

```text
baseline_r0
aux_cumulative_r0
aux_tail50_r0
aux_cumulative_r1
aux_tail50_r1
aux_cumulative_r2
aux_tail50_r2
aux_cumulative_r3
aux_tail50_r3
zeroshot_r1_e0
zeroshot_r2_e0
zeroshot_r3_e0
ttt_r1_e12_bn
ttt_r1_e13_inc
ttt_r1_e14_bn_inc
ttt_r2_e12_bn
ttt_r2_e13_inc
ttt_r2_e14_bn_inc
ttt_r3_e12_bn
ttt_r3_e13_inc
ttt_r3_e14_bn_inc
summary
```

---

## 6. Required Outputs

The final summary/report for this batch must compare `E12_BN`, `E13_INC`, and
`E14_BN_INC` against `E0` on `r1/r2/r3`.

Required metrics per run:

- `accuracy`
- `macro_f1`
- `spearman(main, aux_label)`
- `spearman(aux_loss, main_error)`
- `detection_rate`
- `adaptation_rate`
- `acceptance_rate`
- `rollback_rate`
- `mean_eta`
- `mean_loss_reduction`
- `mean_kl_post_pre`
- `mean_delta_margin`
- prediction-count drift

Required qualitative callouts:

- whether Inception-only helps beyond BN-only
- whether BN + Inception improves on both single-target arms
- whether any arm causes macro-F1 collapse despite roughly stable accuracy
- whether `r2` remains the only reliable TTT win, or whether adding Inception
  expands gains to `r1` and/or `r3`

---

## 7. Success Interpretation

This batch has no automatic promotion threshold. It is exploratory.

The goal is to produce a clean answer to:

```text
Compared with BN-only, does adding Inception capacity produce a more useful
and more robust ABM TTT behavior across r1/r2/r3?
```

Possible outcomes:

- `BN-only` remains best: keep Inception frozen and revisit aux-label alignment
- `Inception-only` wins: the useful adaptation is structural, not calibration
- `BN + Inception` wins: the next stable direction is combined shallow spatial
  adaptation with LSTM still frozen
- all three fail: do not escalate to LSTM yet; fix the auxiliary-label pipeline
  first
