"""Hyperparameter constants for baseline training."""

from __future__ import annotations

WINDOW = 100  # Snapshot window length.
HORIZON = 50  # Forecast horizon for primary labels.
N_LEVELS = 10  # Number of LOB levels per side.
N_FEATURES = 40  # Features per snapshot (= 4 * N_LEVELS).
CNN_CHANNELS = 32  # Output channels for Conv2d blocks.
INCEPTION_OUT_CHANNELS = 64  # Per-branch Inception output channels.
LSTM_HIDDEN = 64  # LSTM hidden state size.
LSTM_LAYERS = 1  # Number of stacked LSTM layers.
N_CLASSES_MAIN = 3  # Number of mid-price movement classes.
N_CLASSES_AUX = 3  # Number of OFI sign classes.
BATCH_SIZE = 64  # Training batch size.
LEARNING_RATE = 1e-4  # Adam optimizer learning rate.
WEIGHT_DECAY = 1e-5  # Adam weight decay coefficient.
LAMBDA_AUX = 1.0  # Weight for the auxiliary loss term.
MULTI_SIGNAL_LAMBDA_AUX = (
    0.15,
    0.35,
    0.30,
    0.20,
)  # Weights for (ofi, depletion, quote_revision, pressure_persistence).
MAX_EPOCHS = 20  # Maximum number of training epochs.
EARLY_STOP_PATIENCE = 10  # Epochs without val_main_f1 improvement.
LR_REDUCE_FACTOR = 0.5  # ReduceLROnPlateau factor.
LR_REDUCE_PATIENCE = 5  # ReduceLROnPlateau patience.
GRAD_CLIP_MAX_NORM = 1.0  # Gradient clipping max norm.
OFI_MODE = "cumulative"  # OFI aggregation mode.
OFI_TAIL_LEN = 50  # Tail length for tail_cumulative OFI mode.
OFI_NEUTRAL_QUANTILE = 0.33  # Quantile for the neutral OFI threshold.
VOLUME_SCALE_K = 2000.0  # Exponential volume compression constant.
MULTI_SIGNAL_PREFIX_LEN = 80  # Prefix length used for masked-view inputs.
MULTI_SIGNAL_DEPLETION_NEUTRAL_QUANTILE = 0.33  # Depletion threshold fit.
MULTI_SIGNAL_QUOTE_REVISION_NEUTRAL_QUANTILE = 0.33  # Quote threshold fit.
MULTI_SIGNAL_PRESSURE_PERSISTENCE_THRESHOLD = 0.05  # Neutral band for persistence.
NUM_WORKERS = 0  # DataLoader worker count.
LEAKY_RELU_SLOPE = 0.01  # Negative slope for LeakyReLU layers.

# ---------------------------------------------------------------------------
# TTT — Shift Detection
# ---------------------------------------------------------------------------
TTT_THRESHOLD_MODE = "quantile"  # "zscore" | "quantile" | "mad"
TTT_K_THRESHOLD = 3.0  # k for zscore/mad onset.
TTT_QUANTILE_P = 0.95  # p for quantile onset.
TTT_RELEASE_K = 2.0  # k for zscore/mad release.
TTT_RELEASE_QUANTILE_P = 0.80  # p for quantile release.
TTT_BUFFER_SIZE = 50  # RollingStats deque length.
TTT_WARMUP_STEPS = 10  # Steps before detection activates.
TTT_FREEZE_K = 5  # Buffer freeze steps after trigger.
TTT_CONFIRM_STEPS = 1  # Steps above onset before "shifted".
TTT_RECOVER_STEPS = 1  # Steps below release before "normal".
TTT_CANDIDATE_BUFFER_SIZE = 0  # 0 = re-anchoring disabled.
TTT_REANCHOR_BLEND = 1.0  # Blend ratio for re-anchoring.

# ---------------------------------------------------------------------------
# TTT — LR Gating
# ---------------------------------------------------------------------------
TTT_ETA_BASE = 3e-5  # Base adaptation learning rate.
TTT_ETA_MIN = 1e-6  # Minimum gated learning rate floor.
TTT_LR_GATING_ENABLED = True  # False -> flat eta_base when triggered.

# ---------------------------------------------------------------------------
# TTT — LSTM/BN Adaptation
# ---------------------------------------------------------------------------
TTT_ADAPT_TARGET = (
    "lstm"  # "lstm" | "bn_affine" | "lstm_bn" | "inception" | "bn_inception"
)
TTT_ADAPT_STEPS = 1  # Gradient steps per trigger.
TTT_PULLBACK_LAMBDA = 1e-3  # Pullback regularization weight.
TTT_GRAD_CLIP = 1.0  # LSTM/BN param gradient clip norm.
TTT_OPTIMIZER_TYPE = "adam"  # "adam" | "sgd"

# ---------------------------------------------------------------------------
# TTT — Acceptance Gate
# ---------------------------------------------------------------------------
TTT_EPS_AUX = 0.0  # Min aux-loss decrease required to accept.
TTT_TAU_KL = 0.1  # KL(after||before) upper bound.
TTT_EPS_MARGIN = None  # None = margin criterion disabled.
TTT_GATE_MODE = "legacy"  # "legacy" | "buffered_anticollapse"
TTT_GATE_BUFFER_SIZE = 8  # Trigger-window buffer size for buffered gate.
TTT_HIGH_CONFIDENCE_THRESHOLD = 0.80  # Confidence floor for flip guard.
TTT_HIGH_CONFIDENCE_FLIP_BUDGET = 0  # Max allowed high-confidence flips.
TTT_DOMINANT_SHARE_TOL = 0.02  # Dominant-class share worsening tolerance.
TTT_SECONDARY_TASK_LOSS_TOL = 0.01  # Non-key-task degradation tolerance.

# ---------------------------------------------------------------------------
# TTT — Online Pullback
# ---------------------------------------------------------------------------
TTT_ONLINE_PULLBACK = True  # Update pullback anchor on each accept.
