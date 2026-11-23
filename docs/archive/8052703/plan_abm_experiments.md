# ABM Dataset Experiment Plan

**Date:** 2026-04-03
**Dataset:** lob-abm-simulator (4 regime splits: R0–R3)
**Reference specs:** `docs/plan_abm_dataset.md`, `docs/plan_model_baseline.md`,
`docs/plan_experiments.md`

---

## 1. Motivation

The ABM dataset provides four synthetic LOB regimes that differ in trader
composition while sharing the same price scale and tick size (0.01). This
makes it an ideal controlled testbed for evaluating distribution-shift
robustness:

| Regime | Trader shift vs R0 |
|--------|--------------------|
| R0 | Baseline (noise + market maker + market taker) |
| R1 | 20x market maker activity |
| R2 | + Chartist traders |
| R3 | + Fundamentalist traders |

Each regime has 80 chained episodes split 60 / 10 / 10 into train / val / test
(see `docs/plan_abm_dataset.md` Section 6 for episode-index ranges).

**Research questions:**
1. Does the R0-trained model generalize to R1–R3 out-of-the-box?
2. Can fine-tuning with labeled target-regime data fully recover performance?
3. Can TTT close the generalization gap **without** any target-regime labels?

The expected ordering for each shifted regime (R1, R2, R3):

```
Acc(plain, Rk-test)  <=  Acc(TTT, Rk-test)  <=  Acc(fine-tune, Rk-test)
     (lower bound)            (our method)            (upper bound)
```
```
F1(plain, Rk-test)  <=  F1(TTT, Rk-test)  <=  F1(fine-tune, Rk-test)
     (lower bound)            (our method)            (upper bound)
```
---

## 2. Dataset Split Summary

| Subset | Episodes | File glob |
|--------|----------|-----------|
| Rk-train | episode_001 – episode_060 | `test_rk/episode_0[0-5]*/lob.parquet` |
| Rk-val | episode_061 – episode_070 | `test_rk/episode_06[1-9]/lob.parquet`, `episode_070` |
| Rk-test | episode_071 – episode_079 | `test_rk/episode_07[1-9]/lob.parquet` |

Episode boundaries can be adjusted by passing `episode_names` to `AbmDataset`.

---

## 3. Puhti Paths

```bash
ABM_ROOT=[TBD — confirm after data is staged]
OUT=/scratch/project_2017700/deeplob_ttt_outputs/abm
```

Internal structure used throughout this document:

```
$OUT/
  R0_baseline/
    best_checkpoint.pt
    aux_gen_cumulative.pkl
    aux_gen_tail50.pkl
  R0_zeroshot/        # Exp 1 — plain inference on all test splits
  R1_finetune/        # Exp 2
  R2_finetune/        # Exp 3
  R3_finetune/        # Exp 4
  R1_ttt/             # Exp 5
  R2_ttt/             # Exp 6
  R3_ttt/             # Exp 7
```

---

## 4. Experiment Overview

| ID | Phase | Train data | Adapt | Test split | Goal |
|----|-------|-----------|-------|------------|------|
| Exp 1 | Zero-shot | R0-train | none | R0 / R1 / R2 / R3 test | Baseline + shift drop |
| Exp 2 | Fine-tune | R0-train → R1-train+val | supervised | R1-test | Upper bound R1 |
| Exp 3 | Fine-tune | R0-train → R2-train+val | supervised | R2-test | Upper bound R2 |
| Exp 4 | Fine-tune | R0-train → R3-train+val | supervised | R3-test | Upper bound R3 |
| Exp 5 | TTT | R0-train | OFI self-supervised | R1-test | TTT vs bounds |
| Exp 6 | TTT | R0-train | OFI self-supervised | R2-test | TTT vs bounds |
| Exp 7 | TTT | R0-train | OFI self-supervised | R3-test | TTT vs bounds |

---

## 5. Prerequisite — Train R0 Baseline

Train the DeepLOB + OFI model on R0-train, select best checkpoint on R0-val.
This checkpoint is the starting point for all subsequent experiments.

```bash
python -m src.training.train_baseline \
    --dataset abm \
    --data-root $ABM_ROOT/test_r0 \
    --train-episodes episode_001 ... episode_060 \
    --val-episodes   episode_061 ... episode_070 \
    --volume-scale-k 10.0 \
    --out-dir $OUT/R0_baseline
```

Then prepare the two `AuxLabelGenerator` objects (fitted on R0-train):

```bash
# Cumulative OFI
python -m src.ttt.prepare_aux_gen \
    --dataset abm \
    --data-root $ABM_ROOT/test_r0 \
    --episodes episode_001 ... episode_060 \
    --volume-scale-k 10.0 \
    --ofi-mode cumulative \
    --out-path $OUT/R0_baseline/aux_gen_cumulative.pkl

# Tail-50 OFI
python -m src.ttt.prepare_aux_gen \
    --dataset abm \
    --data-root $ABM_ROOT/test_r0 \
    --episodes episode_001 ... episode_060 \
    --volume-scale-k 10.0 \
    --ofi-mode tail_cumulative \
    --ofi-tail-len 50 \
    --out-path $OUT/R0_baseline/aux_gen_tail50.pkl
```

Shared variables for the sections below:

```bash
CKPT=$OUT/R0_baseline/best_checkpoint.pt
AUX_CUM=$OUT/R0_baseline/aux_gen_cumulative.pkl
AUX_T50=$OUT/R0_baseline/aux_gen_tail50.pkl
```

---

## 6. Exp 1 — Zero-Shot Cross-Regime Evaluation

Run plain inference (no detection, no adaptation) on all four test splits using
the R0 checkpoint. Establishes the baseline accuracy on R0-test and the
performance drop on the shifted regimes R1–R3.

For each target `Rk` in `{r0, r1, r2, r3}`:

```bash
python -m src.ttt.infer_ttt \
    --mode plain \
    --checkpoint $CKPT \
    --aux-gen $AUX_CUM \
    --dataset abm \
    --data-root $ABM_ROOT/test_Rk \
    --episodes episode_071 ... episode_079 \
    --volume-scale-k 10.0 \
    --out-dir $OUT/R0_zeroshot/Rk
```

**Expected output:** Four JSON result files. The R0-test result is the
in-distribution baseline; R1–R3 results show zero-shot generalization.

---

## 7. Exp 2–4 — Fine-Tuning Upper Bound

For each shifted regime Rk ∈ {R1, R2, R3}, resume training from the R0
checkpoint using Rk-train and Rk-val with all labels available. Represents
the maximum achievable accuracy with full target supervision.

```bash
# Example for R1 (repeat analogously for R2, R3)
python -m src.training.train_baseline \
    --dataset abm \
    --data-root $ABM_ROOT/test_r1 \
    --train-episodes episode_001 ... episode_060 \
    --val-episodes   episode_061 ... episode_070 \
    --volume-scale-k 10.0 \
    --resume $CKPT \
    --out-dir $OUT/R1_finetune
```

Then run plain inference on Rk-test with the fine-tuned checkpoint:

```bash
python -m src.ttt.infer_ttt \
    --mode plain \
    --checkpoint $OUT/R1_finetune/best_checkpoint.pt \
    --aux-gen $AUX_CUM \
    --dataset abm \
    --data-root $ABM_ROOT/test_r1 \
    --episodes episode_071 ... episode_079 \
    --volume-scale-k 10.0 \
    --out-dir $OUT/R1_finetune/eval
```

Repeat for R2 (`test_r2`, `$OUT/R2_finetune`) and R3 (`test_r3`, `$OUT/R3_finetune`).

---

## 8. Exp 5–7 — Test-Time Training

Apply TTT (self-supervised OFI adaptation at inference time) to the R0
checkpoint. No Rk labels are used. For each shifted regime Rk ∈ {R1, R2, R3},
run three inference modes that parallel the canonical TTT configurations in
`docs/plan_experiments.md`:

| Mode tag | Flags | Reference |
|----------|-------|-----------|
| E0-abm | `--mode plain` | Zero-shot floor (same as Exp 1, listed here for comparison) |
| E6-abm | `--mode ttt` (all defaults) | Default gated TTT |
| E11-abm | `--mode ttt --quantile-p 0.99` | Canonical OFI config |

```bash
# Example for R1, mode E6 (repeat for R2, R3 and for E11)
python -m src.ttt.infer_ttt \
    --mode ttt \
    --checkpoint $CKPT \
    --aux-gen $AUX_CUM \
    --dataset abm \
    --data-root $ABM_ROOT/test_r1 \
    --episodes episode_071 ... episode_079 \
    --volume-scale-k 10.0 \
    --out-dir $OUT/R1_ttt/E6

# Canonical OFI config (E11)
python -m src.ttt.infer_ttt \
    --mode ttt \
    --quantile-p 0.99 \
    --checkpoint $CKPT \
    --aux-gen $AUX_CUM \
    --dataset abm \
    --data-root $ABM_ROOT/test_r1 \
    --episodes episode_071 ... episode_079 \
    --volume-scale-k 10.0 \
    --out-dir $OUT/R1_ttt/E11
```

For Exp 7 (E12-abm, tail OFI) use `$AUX_T50` instead of `$AUX_CUM` and
set `--out-dir $OUT/R3_ttt/E12`. Full TTT hyperparameter descriptions are
in `docs/plan_experiments.md` Section 3.

---

## 9. Results Matrix

Collect `accuracy` and `macro_f1` from each experiment's `ttt_results_*.json`.

### 9.1 Cross-regime zero-shot (Exp 1)

| Metric | R0-test | R1-test | R2-test | R3-test |
|--------|---------|---------|---------|---------|
| Accuracy | | | | |
| Macro F1 | | | | |

### 9.2 Full comparison per regime

| Regime | Method | Accuracy | Macro F1 |
|--------|--------|----------|----------|
| R1 | Plain (Exp 1) | | |
| R1 | Fine-tune (Exp 2) | | |
| R1 | TTT E6 (Exp 5) | | |
| R1 | TTT E11 (Exp 5) | | |
| R2 | Plain (Exp 1) | | |
| R2 | Fine-tune (Exp 3) | | |
| R2 | TTT E6 (Exp 6) | | |
| R2 | TTT E11 (Exp 6) | | |
| R3 | Plain (Exp 1) | | |
| R3 | Fine-tune (Exp 4) | | |
| R3 | TTT E6 (Exp 7) | | |
| R3 | TTT E11 (Exp 7) | | |

### 9.3 TTT diagnostics (for Exp 5–7, `ttt_stats_*.json`)

| Regime | Mode | trigger_rate | acceptance_rate | mean_loss_reduction |
|--------|------|--------------|-----------------|---------------------|
| R1 | E6 | | | |
| R1 | E11 | | | |
| R2 | E6 | | | |
| R2 | E11 | | | |
| R3 | E6 | | | |
| R3 | E11 | | | |

---

## 10. Notes and Caveats

- **`volume_scale_k = 10.0`** must be passed consistently to all `AbmDataset`
  instantiations, `prepare_aux_gen`, and `infer_ttt` calls. An `AuxLabelGenerator`
  fitted with a different `volume_scale_k` than the inference call produces
  misaligned OFI labels.
- **Episode chaining:** R0–R3 are independent chains. Do not mix episodes across
  different `test_rX` directories in a single dataset instance.
- **AuxLabelGenerator is always fitted on R0-train.** Using the same generator
  for all experiments ensures that the OFI signal distribution is calibrated to
  the baseline regime; shift detection then triggers when R1–R3 deviate from this
  baseline. Re-fitting on Rk-train for Exp 5–7 would leak target-regime
  information and defeat the purpose of TTT.
- **Stylized-facts filtering:** 209 / 320 test episodes pass stylized-facts checks.
  If per-episode quality filtering is applied (via `episode_meta.parquet`
  `validation_passed` field), report the subset size alongside results.
- **Puhti path:** `$ABM_ROOT` is TBD until data is staged. Update this document
  once confirmed; record the final path in `CLAUDE.md` Puhti Paths section.
