"""Tests for shift detection re-anchoring and runtime resets."""

from __future__ import annotations

from src.ttt.shift_detection import ShiftDetector


def test_shift_detector_reanchors_and_runtime_reset_preserves_history() -> None:
    """Re-anchoring should fire, and sequence resets should keep run stats."""
    detector = ShiftDetector(
        threshold_mode="quantile",
        quantile_p=0.5,
        release_quantile_p=0.5,
        buffer_size=4,
        warmup_steps=2,
        freeze_k=0,
        confirm_steps=1,
        recover_steps=2,
        candidate_buffer_size=2,
        reanchor_blend=1.0,
    )

    detector.detect(1.0)
    detector.detect(1.1)

    onset = detector.detect(10.0)
    assert onset.is_shifted
    first_update = detector.observe_outcome(9.0, True)
    assert first_update.candidate_admitted is True
    assert first_update.baseline_reanchored is False

    detector.detect(10.0)
    second_update = detector.observe_outcome(8.5, True)
    assert second_update.baseline_reanchored is True
    assert detector.n_reanchors == 1

    stats_before_reset = detector.get_stats()
    assert stats_before_reset["state_counts"]["shifted"] >= 2

    detector.reset_runtime_state()

    stats_after_reset = detector.get_stats()
    assert detector.state == "normal"
    assert detector.rolling_stats.count == 0
    assert stats_after_reset["state_counts"] == stats_before_reset["state_counts"]
    assert detector.n_reanchors == 1
