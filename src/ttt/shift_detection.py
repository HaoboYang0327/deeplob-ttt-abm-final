"""Shift detection via OFI auxiliary loss rolling statistics.

Supports three threshold modes:
  zscore:   z_t = (m_t - mu_t) / (sigma_t + eps); trigger if z_t > k
  quantile: trigger if m_t > Q_p(buffer)
  mad:      trigger if m_t > median + k * 1.4826 * MAD

The detector maintains a hysteretic state machine with four states:
  normal -> shift_confirming -> shifted -> recovering -> normal

Buffer freeze prevents contamination of the rolling baseline
immediately after an onset event.

Optional baseline re-anchoring: once enough candidate post-shift
losses have been accepted as classifier-safe, the rolling buffer
is blended toward the new distribution baseline.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Literal, Optional, Tuple

import numpy as np


@dataclass
class ShiftDetectionResult:
    """Result of shift detection for one inference window.

    Attributes:
        is_shifted: True when state is shifted or recovering.
        aux_loss: OFI CE loss value fed to the detector.
        z_score: Standardized deviation of aux_loss from rolling mean.
        rolling_mean: Current rolling buffer mean.
        rolling_std: Current rolling buffer std (ddof=1).
        onset_threshold: Threshold value for onset trigger.
        release_threshold: Threshold value for release trigger.
        trigger_onset_event: True on the exact step the state
            transitions from normal/confirming to shifted.
        shift_state_active: Alias for is_shifted.
        detector_state: One of "normal", "shift_confirming",
            "shifted", "recovering".
    """

    is_shifted: bool
    aux_loss: float
    z_score: float
    rolling_mean: float
    rolling_std: float
    onset_threshold: float
    release_threshold: float
    trigger_onset_event: bool
    shift_state_active: bool
    detector_state: str


@dataclass
class ShiftOutcomeUpdate:
    """Post-detection state update for candidate baseline re-anchoring.

    Attributes:
        baseline_reanchored: True if a re-anchor was performed this step.
        candidate_admitted: True if a candidate value was added.
        candidate_buffer_size: Current number of values in the
            candidate buffer.
        candidate_accept_rate: Fraction of evaluated candidates
            admitted so far.
    """

    baseline_reanchored: bool = False
    candidate_admitted: bool = False
    candidate_buffer_size: int = 0
    candidate_accept_rate: float = 0.0


ThresholdMode = Literal["zscore", "quantile", "mad"]
DetectorState = Literal[
    "normal", "shift_confirming", "shifted", "recovering"
]


class RollingStats:
    """Rolling statistics buffer with contamination-freeze support.

    Maintains a fixed-length deque of recent OFI CE loss values.
    After an onset trigger, the buffer is frozen for freeze_k calls
    to prevent shifted-distribution values from corrupting the
    pre-shift baseline.

    Args:
        buffer_size: Maximum number of values stored. Default 50.
        warmup_steps: Minimum total observations before detection
            can fire. Default 10.
        epsilon: Small constant for numerical stability. Default 1e-6.
    """

    def __init__(
        self,
        buffer_size: int = 50,
        warmup_steps: int = 10,
        epsilon: float = 1e-6,
    ) -> None:
        self.buffer_size = buffer_size
        self.warmup_steps = warmup_steps
        self.epsilon = epsilon
        self.buffer: Deque[float] = deque(maxlen=buffer_size)
        self.count = 0
        self._freeze_remaining = 0

    def mark_trigger(self, freeze_k: int = 0) -> None:
        """Freezes buffer for freeze_k subsequent maybe_append calls.

        Args:
            freeze_k: Number of steps to freeze. Merged with any
                existing freeze countdown (takes the maximum).
        """
        self._freeze_remaining = max(self._freeze_remaining, freeze_k)

    def append(self, value: float) -> None:
        """Unconditionally appends a value and increments count.

        Args:
            value: Loss value to append.
        """
        self.buffer.append(float(value))
        self.count += 1

    def maybe_append(self, value: float) -> bool:
        """Appends value only if the buffer is not frozen.

        Decrements the freeze counter regardless.

        Args:
            value: Loss value to attempt to append.

        Returns:
            True if the value was appended, False if frozen.
        """
        if self._freeze_remaining > 0:
            self._freeze_remaining -= 1
            return False
        self.append(value)
        return True

    def get_buffer_values(self) -> List[float]:
        """Returns a list copy of the current buffer contents."""
        return list(self.buffer)

    def replace_buffer(self, values: List[float]) -> None:
        """Replaces the entire buffer for baseline re-anchoring.

        Also resets the freeze counter and updates count so that the
        detector is immediately considered warmed-up.

        Args:
            values: New buffer values. Truncated to buffer_size if longer.
        """
        trimmed = [float(v) for v in values[-self.buffer_size :]]
        self.buffer = deque(trimmed, maxlen=self.buffer_size)
        self.count = max(self.count, len(trimmed), self.warmup_steps)
        self._freeze_remaining = 0

    def get_mean(self) -> float:
        """Returns buffer mean, or 0.0 if buffer is empty."""
        if len(self.buffer) == 0:
            return 0.0
        return float(np.mean(list(self.buffer)))

    def get_std(self) -> float:
        """Returns buffer std (ddof=1), or 1.0 if fewer than 2 values."""
        if len(self.buffer) < 2:
            return 1.0
        return float(np.std(list(self.buffer), ddof=1))

    def get_median(self) -> float:
        """Returns buffer median, or 0.0 if buffer is empty."""
        if len(self.buffer) == 0:
            return 0.0
        return float(np.median(list(self.buffer)))

    def get_mad(self) -> float:
        """Returns buffer MAD, or 1.0 if fewer than 2 values."""
        if len(self.buffer) < 2:
            return 1.0
        arr = np.array(list(self.buffer))
        return float(np.median(np.abs(arr - np.median(arr))))

    def get_quantile(self, p: float) -> float:
        """Returns buffer quantile at level p, or inf if fewer than 2."""
        if len(self.buffer) < 2:
            return float("inf")
        return float(np.quantile(list(self.buffer), p))

    def get_stats(self) -> Tuple[float, float]:
        """Returns (mean, std) as a convenience tuple."""
        return self.get_mean(), self.get_std()

    def is_warmed_up(self) -> bool:
        """True once count >= warmup_steps."""
        return self.count >= self.warmup_steps

    def reset(self) -> None:
        """Resets buffer, count, and freeze counter."""
        self.buffer.clear()
        self.count = 0
        self._freeze_remaining = 0


class ShiftDetector:
    """Stateful hysteretic shift detector for online OFI CE loss streams.

    Maintains a four-state machine:
      normal -> shift_confirming -> shifted -> recovering -> normal

    Detection is based on configurable threshold modes against a
    contamination-protected rolling statistics buffer.

    Args:
        threshold_mode: One of "zscore", "quantile", "mad".
            Default "quantile".
        k_threshold: Onset threshold multiplier for zscore/mad modes.
            Default 3.0.
        quantile_p: Onset quantile for quantile mode. Default 0.95.
        buffer_size: Rolling buffer length. Default 50.
        warmup_steps: Minimum observations before detection fires.
            Default 10.
        epsilon: Numerical stability constant. Default 1e-6.
        freeze_k: Buffer freeze steps after onset trigger. Default 5.
        release_k: Release threshold multiplier (zscore/mad). If None,
            uses k_threshold. Default 2.0.
        release_quantile_p: Release quantile. If None, uses quantile_p.
            Default 0.80.
        confirm_steps: Consecutive above-onset steps required before
            entering shifted state. Default 1.
        recover_steps: Consecutive below-release steps required before
            returning to normal. Default 1.
        candidate_buffer_size: Number of candidate post-shift losses to
            accumulate before re-anchoring. 0 disables. Default 0.
        reanchor_blend: Blend ratio in [0, 1] for re-anchoring.
            1.0 = full replacement. Default 1.0.
    """

    def __init__(
        self,
        threshold_mode: ThresholdMode = "quantile",
        k_threshold: float = 3.0,
        quantile_p: float = 0.95,
        buffer_size: int = 50,
        warmup_steps: int = 10,
        epsilon: float = 1e-6,
        freeze_k: int = 5,
        release_k: Optional[float] = None,
        release_quantile_p: Optional[float] = None,
        confirm_steps: int = 1,
        recover_steps: int = 1,
        candidate_buffer_size: int = 0,
        reanchor_blend: float = 1.0,
    ) -> None:
        self.threshold_mode = threshold_mode
        self.k = k_threshold
        self.quantile_p = quantile_p
        self.release_k = release_k if release_k is not None else k_threshold
        self.release_quantile_p = (
            release_quantile_p
            if release_quantile_p is not None
            else quantile_p
        )
        self.epsilon = epsilon
        self.freeze_k = freeze_k
        self.confirm_steps = max(int(confirm_steps), 1)
        self.recover_steps = max(int(recover_steps), 1)
        self.candidate_buffer_size = max(int(candidate_buffer_size), 0)
        self.reanchor_blend = float(np.clip(reanchor_blend, 0.0, 1.0))

        self.rolling_stats = RollingStats(buffer_size, warmup_steps, epsilon)
        self.state: DetectorState = "normal"
        self._confirm_count = 0
        self._recover_count = 0
        self._candidate_buffer: Deque[float] = deque(
            maxlen=max(self.candidate_buffer_size, 1)
        )

        self._detection_history: List[ShiftDetectionResult] = []
        self.n_onset_events = 0
        self.n_recovery_events = 0
        self.n_reanchors = 0
        self.n_candidate_evaluated = 0
        self.n_candidate_admitted = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_zscore(self, m_t: float) -> float:
        mu = self.rolling_stats.get_mean()
        sigma = self.rolling_stats.get_std()
        return (m_t - mu) / (sigma + self.epsilon)

    def _compute_threshold(self, onset: bool) -> float:
        """Computes the threshold value for onset or release."""
        if self.threshold_mode == "zscore":
            mu = self.rolling_stats.get_mean()
            sigma = self.rolling_stats.get_std()
            k = self.k if onset else self.release_k
            return mu + k * sigma
        if self.threshold_mode == "quantile":
            p = self.quantile_p if onset else self.release_quantile_p
            return self.rolling_stats.get_quantile(p)
        if self.threshold_mode == "mad":
            median = self.rolling_stats.get_median()
            mad = self.rolling_stats.get_mad()
            k = self.k if onset else self.release_k
            return median + k * 1.4826 * mad
        raise ValueError(
            f"Unknown threshold_mode: {self.threshold_mode!r}"
        )

    def _is_above_onset(
        self, aux_loss: float, z_score: float, warmed: bool
    ) -> bool:
        if not warmed:
            return False
        if self.threshold_mode == "zscore":
            return z_score > self.k
        return aux_loss > self._compute_threshold(onset=True)

    def _is_below_release(
        self, aux_loss: float, z_score: float, warmed: bool
    ) -> bool:
        if not warmed:
            return False
        if self.threshold_mode == "zscore":
            return z_score <= self.release_k
        return aux_loss <= self._compute_threshold(onset=False)

    def _reanchor_baseline(self) -> bool:
        """Blends candidate buffer into rolling stats. Returns True."""
        if self.candidate_buffer_size <= 0 or len(
            self._candidate_buffer
        ) == 0:
            return False

        candidate_values = list(self._candidate_buffer)
        old_values = self.rolling_stats.get_buffer_values()

        if not old_values or self.reanchor_blend >= 1.0:
            new_values = candidate_values
        elif self.reanchor_blend <= 0.0:
            new_values = old_values
        else:
            buf_size = self.rolling_stats.buffer_size
            n_new = max(1, int(round(buf_size * self.reanchor_blend)))
            n_old = max(0, buf_size - n_new)
            new_values = old_values[-n_old:] + candidate_values[-n_new:]

        self.rolling_stats.replace_buffer(new_values)
        self._candidate_buffer.clear()
        self.n_reanchors += 1
        return True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, aux_loss: float) -> ShiftDetectionResult:
        """Advances the state machine and returns the detection result.

        Args:
            aux_loss: OFI CE loss for the current window.

        Returns:
            ShiftDetectionResult for this step.
        """
        mu = self.rolling_stats.get_mean()
        sigma = self.rolling_stats.get_std()
        z_score = self._compute_zscore(aux_loss)
        warmed = self.rolling_stats.is_warmed_up()

        onset_threshold = self._compute_threshold(onset=True)
        release_threshold = self._compute_threshold(onset=False)
        above_onset = self._is_above_onset(aux_loss, z_score, warmed)
        below_release = self._is_below_release(aux_loss, z_score, warmed)

        trigger_onset_event = False

        if not warmed:
            self.state = "normal"
            self._confirm_count = 0
            self._recover_count = 0
            self.rolling_stats.maybe_append(aux_loss)
        elif self.state == "normal":
            if above_onset:
                if self.confirm_steps <= 1:
                    self.state = "shifted"
                    trigger_onset_event = True
                    self.n_onset_events += 1
                else:
                    self.state = "shift_confirming"
                    self._confirm_count = 1
                self.rolling_stats.mark_trigger(self.freeze_k)
            else:
                self.rolling_stats.maybe_append(aux_loss)
        elif self.state == "shift_confirming":
            if above_onset:
                self._confirm_count += 1
                if self._confirm_count >= self.confirm_steps:
                    self.state = "shifted"
                    self._confirm_count = 0
                    trigger_onset_event = True
                    self.n_onset_events += 1
            else:
                self.state = "normal"
                self._confirm_count = 0
                self.rolling_stats.maybe_append(aux_loss)
        elif self.state == "shifted":
            if below_release:
                if self.recover_steps <= 1:
                    self.state = "normal"
                    self.n_recovery_events += 1
                    self.rolling_stats.maybe_append(aux_loss)
                else:
                    self.state = "recovering"
                    self._recover_count = 1
        elif self.state == "recovering":
            if above_onset:
                self.state = "shifted"
                self._recover_count = 0
            elif below_release:
                self._recover_count += 1
                if self._recover_count >= self.recover_steps:
                    self.state = "normal"
                    self._recover_count = 0
                    self.n_recovery_events += 1
                    self.rolling_stats.maybe_append(aux_loss)
            else:
                self.state = "shifted"
                self._recover_count = 0
        else:
            raise ValueError(f"Unknown detector state: {self.state!r}")

        if self.state == "normal":
            self._candidate_buffer.clear()

        shift_state_active = self.state in ("shifted", "recovering")
        result = ShiftDetectionResult(
            is_shifted=shift_state_active,
            aux_loss=aux_loss,
            z_score=z_score,
            rolling_mean=mu,
            rolling_std=sigma,
            onset_threshold=onset_threshold,
            release_threshold=release_threshold,
            trigger_onset_event=trigger_onset_event,
            shift_state_active=shift_state_active,
            detector_state=self.state,
        )
        self._detection_history.append(result)
        return result

    def observe_outcome(
        self,
        candidate_value: Optional[float],
        classifier_safe: bool,
    ) -> ShiftOutcomeUpdate:
        """Updates the candidate re-anchoring buffer after adaptation.

        Called after each detect() to pass in the adaptation result.
        If re-anchoring is enabled (candidate_buffer_size > 0) and the
        current state is shifted/recovering, a classifier-safe candidate
        value is added to the buffer. When the buffer is full, a
        re-anchor is performed.

        Args:
            candidate_value: Loss value from the adapted model, or None
                if no adaptation was performed.
            classifier_safe: Whether the adaptation passed acceptance
                checks (i.e., AdaptationResult.accepted_update).

        Returns:
            ShiftOutcomeUpdate with re-anchoring diagnostics.
        """
        candidate_admitted = False
        baseline_reanchored = False

        in_shift = self.state in ("shifted", "recovering")
        if (
            in_shift
            and self.candidate_buffer_size > 0
            and candidate_value is not None
        ):
            self.n_candidate_evaluated += 1
            if classifier_safe:
                self._candidate_buffer.append(float(candidate_value))
                self.n_candidate_admitted += 1
                candidate_admitted = True
                if len(self._candidate_buffer) >= self.candidate_buffer_size:
                    baseline_reanchored = self._reanchor_baseline()

        accept_rate = (
            self.n_candidate_admitted / self.n_candidate_evaluated
            if self.n_candidate_evaluated > 0
            else 0.0
        )
        return ShiftOutcomeUpdate(
            baseline_reanchored=baseline_reanchored,
            candidate_admitted=candidate_admitted,
            candidate_buffer_size=len(self._candidate_buffer),
            candidate_accept_rate=accept_rate,
        )

    def get_stats(self) -> dict:
        """Returns a summary dict of detector statistics.

        Returns:
            Dict with keys: current_state, detection_rate,
            n_onset_events, n_recovery_events, n_reanchors,
            candidate_accept_rate, candidate_buffer_size, state_counts.
        """
        history = self._detection_history
        state_counts = {
            "normal": sum(
                1 for r in history if r.detector_state == "normal"
            ),
            "shift_confirming": sum(
                1
                for r in history
                if r.detector_state == "shift_confirming"
            ),
            "shifted": sum(
                1 for r in history if r.detector_state == "shifted"
            ),
            "recovering": sum(
                1 for r in history if r.detector_state == "recovering"
            ),
        }
        detection_rate = (
            sum(1 for r in history if r.is_shifted) / len(history)
            if history
            else 0.0
        )
        return {
            "current_state": self.state,
            "detection_rate": detection_rate,
            "n_onset_events": self.n_onset_events,
            "n_recovery_events": self.n_recovery_events,
            "n_reanchors": self.n_reanchors,
            "candidate_accept_rate": (
                self.n_candidate_admitted / self.n_candidate_evaluated
                if self.n_candidate_evaluated > 0
                else 0.0
            ),
            "candidate_buffer_size": len(self._candidate_buffer),
            "state_counts": state_counts,
        }

    def reset_runtime_state(self) -> None:
        """Resets sequence-local state while preserving cumulative history.

        This is used at known sequence boundaries, such as ABM episode
        boundaries, where rolling baseline statistics and candidate buffers
        should not leak across independent streams. Diagnostic histories and
        cumulative counters are intentionally preserved so whole-run stats stay
        intact.
        """
        self.rolling_stats.reset()
        self.state = "normal"
        self._confirm_count = 0
        self._recover_count = 0
        self._candidate_buffer.clear()

    def reset(self) -> None:
        """Resets all state: buffer, counters, and detection history."""
        self.rolling_stats.reset()
        self.state = "normal"
        self._confirm_count = 0
        self._recover_count = 0
        self._candidate_buffer.clear()
        self._detection_history.clear()
        self.n_onset_events = 0
        self.n_recovery_events = 0
        self.n_reanchors = 0
        self.n_candidate_evaluated = 0
        self.n_candidate_admitted = 0
