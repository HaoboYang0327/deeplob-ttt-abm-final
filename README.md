# DeepLOB with multi-signal test-time training on an agent-based limit order book

Final version of the experimental project behind the MSc thesis *Multi-Signal
Test-Time Training for DeepLOB in Agent-Based Limit Order Book Markets*
(Haobo Yang, Tampere University). It holds the simulator output, the model and test-time
training code, the frozen configuration, and the complete results of the
seed-1337 case that the thesis reports.

A DeepLOB-style network is trained on one simulated market population and then
evaluated on three others. At test time the network adapts to each incoming
window using four self-supervised microstructure tasks, without ever seeing a
target label.

## Headline result

Fifteen evaluations: a frozen model, three test-time training scopes and a
supervised fine-tuning reference, on each of three shifted regimes.

| Regime | Arm | Windows | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|
| r1 | Plain (frozen) | 33,158 | 58.06 | 58.75 |
| r1 | TTT S1_BN | 33,158 | 58.72 | 59.21 |
| r1 | TTT S2_BN_HEADS | 33,158 | 59.47 | 60.31 |
| r1 | TTT S3_BN_INC_HEADS | 33,158 | 59.36 | 60.02 |
| r1 | Fine-tune (reference) | 33,158 | 66.13 | 69.83 |
| r2 | Plain (frozen) | 26,982 | 38.71 | 34.07 |
| r2 | TTT S1_BN | 26,982 | 46.53 | 46.27 |
| r2 | TTT S2_BN_HEADS | 26,982 | 45.42 | 45.09 |
| r2 | TTT S3_BN_INC_HEADS | 26,982 | 44.64 | 42.44 |
| r2 | Fine-tune (reference) | 26,982 | 69.08 | 71.01 |
| r3 | Plain (frozen) | 68,632 | 27.32 | 27.44 |
| r3 | TTT S1_BN | 68,632 | 43.36 | 34.70 |
| r3 | TTT S2_BN_HEADS | 68,632 | 43.25 | 34.39 |
| r3 | TTT S3_BN_INC_HEADS | 68,632 | 49.13 | 42.21 |
| r3 | Fine-tune (reference) | 68,632 | 75.74 | 79.02 |

Every test-time training run beats the frozen model. The best macro-F1 gain is
1.56 points in r1 (S2), 12.20 in r2 (S1) and 14.77 in r3 (S3). Fine-tuning uses
target labels and is a reference, not a competitor. One training seed, 1337;
no cross-seed claim is made.

## What experimental data is in this repository

### The generated market data, `data/results/`

A byte-for-byte copy of the generator output. Four regimes, `test_r0` to
`test_r3`, 80 chained episodes each (`episode_000` … `episode_079`), produced
by `lob_abm`, the Julia agent-based limit order book simulator of Wilinski et
al. (MIT licence, vendored in `vendor/lob_abm/`), with generation rules written
for this project in `vendor/lob_abm/experiments/generate_shifted_dataset.jl`,
using `julia --project=. experiments/generate_shifted_dataset.jl --dataset tests --episodes 80`.

Per episode:

| File | Contents |
|---|---|
| `lob.parquet` | one ten-level book snapshot per event, 45 columns |
| `order_messages.parquet` | every order event: time, type, size, price, direction, agent |
| `episode_meta.parquet` | seed, initial and final mid, agent mix, validation flags |

Rows, one per event: r0 299,607; r1 276,167; r2 748,736; r3 573,451; total
1,897,961. The regimes differ in the mix of noise traders, market makers,
market takers, chartists and fundamentalists; `data/results/dataset_generation_rule.md`
gives every agent parameter. Distance from the source regime, averaged over six
book and return features:

| Regime | Mean KL | Mean JS | Mean KS |
|---|---:|---:|---:|
| r1 | 2.8517 | 0.1338 | 0.2581 |
| r2 | 1.3112 | 0.3175 | 0.3796 |
| r3 | 0.8057 | 0.3032 | 0.4026 |

Model inputs are 100-snapshot windows of 40 features (ten price distances and
ten volumes per side), stride 1, never crossing an episode boundary. The label
is the mean mid-price over the next 50 snapshots against the current mid,
thresholded at 0.232 ticks into down, neutral and up. Episodes 000–059 train,
060–069 validate, 070–079 test: 215,999 training and 35,694 validation windows
on r0, and 35,994 / 33,158 / 26,982 / 68,632 test windows on r0 / r1 / r2 / r3.

### The results, `results/seed_1337/`

All fifteen evaluations, each in its own directory:

| Directory | What it is |
|---|---|
| `R0_baseline_vnext/` | source training run and its summary |
| `R0_zeroshot_vnext/r{1,2,3}/E0/` | the frozen model on each target regime |
| `R{1,2,3}_ttt_vnext/{S1_BN,S2_BN_HEADS,S3_BN_INC_HEADS}/` | the nine test-time training streams |
| `R{1,2,3}_finetune_vnext/E{2,3,4}/` | the supervised reference |
| `summary/` | `abm_results.csv`, `.json` and `.md` across all arms |

Each evaluation carries `metrics.json` (accuracy, macro-F1, per-task auxiliary
accuracies, loss–error correlations), `ttt_stats_ttt.json` in the nine test-time
training evaluations (detections, adaptations, acceptances, rollbacks, mean
learning rate and KL) or `ttt_stats_plain.json` in the six others (window and
prediction counts), and
`ttt_results_*.json.gz`, the **per-window predictions**: 643,860 records in
total, one per evaluated window, with the predicted class, the class
probabilities and the auxiliary loss. Training runs also carry
`train_summary.json` and the fitted auxiliary-label generator
`multisignal_aux_gen.pkl`.

### Provenance and reference records

`provenance/` records what was verified and how: `metrics_reconstruction.json`
rebuilds all 30 headline metrics from the per-window predictions and matches
the archived values bitwise, and includes the confusion matrix of every
evaluation. `reference/` holds verified copies and the dataset manifest with
per-file hashes. `SHA256SUMS` covers the repository.

### Code and design documents

`src/` holds the pipeline: `src/data` (features and labels), `src/models`
(the DeepLOB backbone with one main and four auxiliary heads, 151,951
parameters in all), `src/training` (joint training and the auxiliary-label generators) and
`src/ttt` (shift detection, learning-rate gating and the adaptation loop).
`configs/final_seed1337.json` is the frozen configuration of the reported run.
`docs/plan_abm_ttt_final.md` is the design of record; `docs/archive/8052703/`
keeps the ten earlier design documents the final version was merged from, and
`docs/reproduction_notes.md` records what is known about reproducing the run.
The reproduction notes and the archive index are written in Chinese.

## Method in brief

The backbone is DeepLOB: three convolution blocks, a four-branch Inception
module and a 64-unit LSTM, with five linear heads. Four auxiliary tasks read
the last twenty snapshots of a window that the network sees only in part:
order-flow imbalance, queue depletion, quote revision and pressure
persistence, weighted 0.15, 0.35, 0.30 and 0.20.

At test time a quantile detector on the auxiliary loss decides when to adapt.
A gated step then updates one of three nested parameter sets, S1 the
batch-normalisation affine parameters (576), S2 those plus the auxiliary heads
(1,356), S3 those plus the Inception convolutions (40,588). The step is kept
only if the auxiliary loss falls and the main-head prediction moves less than a
Kullback–Leibler bound; otherwise it is rolled back. The LSTM and the main head
are never updated.

## Repository layout

```text
configs/final_seed1337.json   explicit frozen parameters of the reported run
data/results/                 the ABM dataset snapshot, test_r0 ... test_r3
vendor/lob_abm/               pinned simulator source, upstream README and LICENSE
src/
  config/defaults.py
  data/{abm_dataset,mars_dataset,preprocessing}.py
  models/{deeplob,heads,combined}.py
  training/{multi_signal_aux_label,multi_signal_bundle,losses,trainer,metrics}.py
  ttt/{infer_multisignal,multi_signal_adapter,shift_detection,lr_gating,adapt_lstm}.py
scripts/                      (main entry points; the directory holds more)
  train_abm_multisignal.py        offline training
  infer_abm_multisignal_ttt.py    streamed test-time training and evaluation
  summarize_abm_results.py        collects the fifteen evaluations
  verify_historical_metrics.py    rebuilds labels from data and rechecks the metrics
  final_seed1337.py               the frozen end-to-end protocol
roihu/                        runtime, preflight and Slurm entry points
tests/                        data, model, training and TTT checks
reference/seed_1337/          verified copies of the metrics and training summaries
results/seed_1337/            the fifteen evaluations; raw JSON stored gzipped
provenance/                   integrity and source records
SHA256SUMS                    hash of every delivered file
```

## Getting started

The project uses [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
ABM_SAMPLE_SPLIT_DIR="$PWD/data/results/test_r0" uv run pytest -q
sha256sum -c SHA256SUMS
```

`scripts/verify_historical_metrics.py` rebuilds the labels from the dataset and
rechecks every reported metric against the stored per-window predictions. It
needs no GPU and no model weights.

Re-running the protocol itself is a GPU job matrix: one source training run,
then the three Plain evaluations, the nine test-time training streams and the
three fine-tuning runs with their evaluations, nineteen tasks in all, followed
by a CPU summary. `scripts/final_seed1337.py` expands the frozen configuration
for each task and supports `--dry-run`; `roihu/` holds the Slurm entry points
used on the current cluster. Do not let a script's generic defaults stand in
for `configs/final_seed1337.json`.

## What is not included

The trained model weights are not in this repository. The results here are the
stored outputs of the original runs, and they can be rechecked from the
per-window predictions without the weights. A later re-run of the protocol on
a different cluster did not reproduce the original numbers exactly;
`docs/reproduction_notes.md` records what is known about this.

## Where things are implemented

| Topic | Files |
|---|---|
| Backbone and heads | `src/models/deeplob.py`, `combined.py`, `heads.py` |
| Features, labels, valid windows | `src/data/preprocessing.py`, `mars_dataset.py`, `abm_dataset.py` |
| Auxiliary tasks | `src/training/multi_signal_aux_label.py`, `multi_signal_bundle.py` |
| Joint training | `src/training/trainer.py`, `losses.py`, `scripts/train_abm_multisignal.py` |
| Adaptation, acceptance, rollback | `src/ttt/multi_signal_adapter.py` |
| Detection and learning-rate gate | `src/ttt/shift_detection.py`, `lr_gating.py` |
| Streaming order and evaluation | `src/ttt/infer_multisignal.py`, `scripts/infer_abm_multisignal_ttt.py` |

## Further detail

[`README.zh-CN.md`](README.zh-CN.md) is the earlier Chinese README, kept
unchanged. It goes further into the data schema, the layer-by-layer
architecture, the auxiliary-task definitions, the test-time training
constants and the provenance records.

## Licence and attribution

The simulator in `vendor/lob_abm/` is the work of Mateusz Wiliński and
co-authors, redistributed under its MIT licence; see `vendor/lob_abm/LICENSE`
and `THIRD_PARTY_NOTICES.md`. This project wrote the regime generation rules,
the structural checks and the stylised-fact gates, the anchored noise-trader
limit price and the one-tick floor on limit prices.

If you use the simulator, please cite M. Wiliński, A. Goel, A. Iosifidis and
J. Kanniainen, "Classifying and Clustering Trading Agents", arXiv:2505.21662,
2025.
