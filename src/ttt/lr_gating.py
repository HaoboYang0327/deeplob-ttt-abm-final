"""Learning rate gating for test-time training.

Two modes:
  Gating enabled:   g(z) = clip(z / k, 0, 1)
                    eta_t = max(eta_min, eta_base * g(z_t))
  Gating disabled:  eta_t = eta_base (flat; active whenever triggered)

Where z_t is the z-score from shift detection and k is the onset
threshold. When the detector reports no shift, eta = 0 and
should_adapt = False.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class GatingResult:
    """Result of one learning rate gating computation.

    Attributes:
        eta: Effective adaptation learning rate. 0.0 when no shift.
        z_score: z_t forwarded from ShiftDetectionResult.
        gate_value: g(z) in [0, 1]. 0.0 when no shift.
        should_adapt: False when no shift is detected (eta == 0).
    """

    eta: float
    z_score: float
    gate_value: float
    should_adapt: bool


class LRGating:
    """Scales adaptation learning rate by shift severity.

    When gating is enabled:
        g(z) = clip(z / k, 0, 1)
        eta_t = max(eta_min, eta_base * g(z_t))

    When gating is disabled:
        eta_t = eta_base (flat; only used when is_shifted=True)

    Args:
        eta_base: Base adaptation learning rate. Default 3e-5.
        eta_min: Floor for the gated rate. Default 1e-6.
        k_threshold: Divisor k matching ShiftDetector.k. Default 3.0.
        enabled: If False, use flat eta_base. Default True.
    """

    def __init__(
        self,
        eta_base: float = 3e-5,
        eta_min: float = 1e-6,
        k_threshold: float = 3.0,
        enabled: bool = True,
    ) -> None:
        self.eta_base = eta_base
        self.eta_min = eta_min
        self.k_threshold = k_threshold
        self.enabled = enabled
        self._history: List[GatingResult] = []

    def compute(self, z_score: float, is_shifted: bool) -> GatingResult:
        """Computes the gated learning rate for one window.

        Args:
            z_score: Standardized loss deviation from ShiftDetectionResult.
            is_shifted: Whether the detector is in a shifted state.

        Returns:
            GatingResult with eta=0 and should_adapt=False when not shifted.
        """
        if not is_shifted:
            result = GatingResult(
                eta=0.0,
                z_score=z_score,
                gate_value=0.0,
                should_adapt=False,
            )
            self._history.append(result)
            return result

        if self.enabled:
            gate_value = float(
                np.clip(z_score / self.k_threshold, 0.0, 1.0)
            )
            eta = max(self.eta_min, self.eta_base * gate_value)
        else:
            gate_value = 1.0
            eta = self.eta_base

        result = GatingResult(
            eta=eta,
            z_score=z_score,
            gate_value=gate_value,
            should_adapt=True,
        )
        self._history.append(result)
        return result

    def get_stats(self) -> dict:
        """Returns a summary dict of gating history.

        Returns:
            Dict with keys: mean_eta, max_eta, adaptation_rate,
            n_adaptations, n_total. Empty dict if no history.
        """
        if not self._history:
            return {}
        etas = [r.eta for r in self._history]
        n_adapted = sum(1 for r in self._history if r.should_adapt)
        return {
            "mean_eta": float(np.mean(etas)),
            "max_eta": float(np.max(etas)),
            "adaptation_rate": n_adapted / len(self._history),
            "n_adaptations": n_adapted,
            "n_total": len(self._history),
        }

    def reset(self) -> None:
        """Clears gating history."""
        self._history.clear()
