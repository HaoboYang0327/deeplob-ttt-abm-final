"""Acceptance must never pass an incomplete, mismatched or nonfinite run."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from scripts import compare_final_seed1337 as comparison


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _update(path: Path, **updates) -> None:
    payload = json.loads(path.read_text())
    payload.update(updates)
    _write(path, payload)


@pytest.fixture
def runs(tmp_path: Path) -> tuple[Path, Path]:
    reference, candidate = tmp_path / "reference", tmp_path / "candidate"
    for regime, method in comparison.EXPECTED_MATRIX:
        mode = "ttt" if method in comparison.TTT_METHODS else "plain"
        parent = reference / regime / method
        value = 0.5 if method == "E0" else 0.6
        _write(parent / "metrics.json", {
            "regime": regime, "experiment_id": method, "mode": mode,
            "adapt_target": "bn_affine", "model_variant": "deeplob_multi_aux",
            "n_windows": 100, "episodes": ["episode_070"],
            "accuracy": value, "macro_f1": value,
            "aux_accuracy_ofi": 0.42,
            # Deliberately inaccessible historical location: use sibling file.
            "stats_path": f"/old/remote/{regime}/{method}/ttt_stats_{mode}.json",
        })
        _write(parent / f"ttt_stats_{mode}.json", {
            "n_samples": 100, "prediction_counts": {"0": 50, "1": 25, "2": 25},
            "n_adaptations": 20, "n_accepted": 19, "n_rolled_back": 1,
            "acceptance_rate": 0.95,
        })
    for directory in comparison.TRAINING_DIRS:
        payload = {key: {} for key in comparison.PROTOCOL_FIELDS}
        payload.update({
            "seed": 1337, "model_variant": "deeplob_multi_aux",
            "volume_scale_k": 10.0, "train_episodes": ["episode_000"],
            "val_episodes": ["episode_060"], "lambda_aux": [0.15, 0.35, 0.30, 0.20],
            "aux_gen_config": {"ofi_threshold": 0.625, "pressure_persistence_threshold": 0.03},
            "train_label_audit": {"n_samples": 215999, "ofi": {"counts": [1, 2, 3]}},
            "val_label_audit": {"n_samples": 35694},
            "locked_test_splits": {"test_r0": {"episodes": ["episode_070"], "n_windows": 100}},
            "split_dir": "/old/data/test_r0", "resume": None,
            "best_val_main_f1": 0.61,
        })
        _write(reference / directory / "train_summary.json", payload)
    shutil.copytree(reference, candidate)
    return reference, candidate


def test_equal_complete_runs_pass_both_verdicts(runs) -> None:
    report = comparison.compare_runs(*runs)
    assert report["strict_match"] and report["accepted"]
    assert len(report["rows"]) == 15
    assert len(report["directions"]) == 18
    assert len(report["training_protocol"]) == 4
    json.dumps(report, allow_nan=False)


def test_small_metric_difference_passes_acceptance_but_fails_strict(runs, capsys) -> None:
    reference, candidate = runs
    _update(candidate / "r1/S1_BN/metrics.json", accuracy=0.601)
    report = comparison.compare_runs(*runs)
    assert report["accepted"] and not report["strict_match"]
    assert report["direction_agreement"] and report["numerically_close"]
    assert comparison.main(["--reference-root", str(reference), "--candidate-root", str(candidate),
                            "--require", "strict"]) == 1
    capsys.readouterr()


def test_difference_exceeding_fixed_tolerance_fails(runs) -> None:
    _update(runs[1] / "r1/S1_BN/metrics.json", macro_f1=0.611)
    report = comparison.compare_runs(*runs)
    assert report["direction_agreement"]
    assert not report["numerically_close"] and not report["accepted"]


def test_direction_reversal_fails_even_with_small_metric_delta(runs) -> None:
    for root in runs:
        _update(root / "r1/S1_BN/metrics.json", accuracy=0.501)
    _update(runs[1] / "r1/S1_BN/metrics.json", accuracy=0.499)
    report = comparison.compare_runs(*runs)
    assert report["numerically_close"]
    assert not report["direction_agreement"] and not report["accepted"]


@pytest.mark.parametrize("missing", ["metrics", "stats", "training"])
def test_incomplete_artifacts_fail(runs, missing) -> None:
    candidate = runs[1]
    target = {
        "metrics": candidate / "r1/S1_BN/metrics.json",
        "stats": candidate / "r1/S1_BN/ttt_stats_ttt.json",
        "training": candidate / "R0_baseline_vnext/train_summary.json",
    }[missing]
    target.unlink()
    report = comparison.compare_runs(*runs)
    assert not report["complete"]
    assert not report["accepted"] and not report["strict_match"]


def test_empty_directories_cannot_pass(tmp_path) -> None:
    report = comparison.compare_runs(tmp_path, tmp_path)
    assert not report["complete"] and not report["accepted"]


def test_protocol_threshold_and_label_counts_are_hard_requirements(runs) -> None:
    path = runs[1] / "R0_baseline_vnext/train_summary.json"
    _update(path, aux_gen_config={"ofi_threshold": 0.626, "pressure_persistence_threshold": 0.03})
    report = comparison.compare_runs(*runs)
    assert report["numerically_close"] and report["direction_agreement"]
    assert not report["protocol_match"] and not report["accepted"]
    fingerprints = report["training_protocol"][0]
    assert fingerprints["reference_fingerprint"] != fingerprints["candidate_fingerprint_on_reference_fields"]


def test_episode_order_is_part_of_semantics(runs) -> None:
    _update(runs[1] / "r1/S1_BN/metrics.json", episodes=["episode_071"])
    report = comparison.compare_runs(*runs)
    assert not report["semantic_match"] and not report["accepted"]


def test_nonfinite_values_never_compare_equal(runs) -> None:
    for root in runs:
        _update(root / "r1/S1_BN/metrics.json", accuracy=float("nan"))
    report = comparison.compare_runs(*runs)
    assert not report["strict_match"] and not report["accepted"]
    json.dumps(report, allow_nan=False)


def test_stats_counts_are_reported_and_prevent_strict_match(runs) -> None:
    _update(runs[1] / "r1/S1_BN/ttt_stats_ttt.json", n_accepted=18)
    report = comparison.compare_runs(*runs)
    assert report["accepted"] and not report["strict_match"]
    row = next(row for row in report["rows"] if row["regime"] == "r1" and row["experiment_id"] == "S1_BN")
    check = next(check for check in row["stats_comparisons"] if check["field"] == "n_accepted")
    assert check["delta"] == -1 and not check["equal"]


def test_tolerance_can_only_be_tightened(runs) -> None:
    with pytest.raises(ValueError, match="only tightening"):
        comparison.compare_runs(*runs, max_absolute_delta=0.02)


def test_duplicate_matrix_row_cannot_pass(runs) -> None:
    source = runs[1] / "r1/E0"
    shutil.copytree(source, runs[1] / "duplicate")
    report = comparison.compare_runs(*runs)
    assert not report["complete"] and not report["accepted"]


def test_missing_auxiliary_float_field_is_incomplete(runs) -> None:
    path = runs[1] / "r1/S1_BN/metrics.json"
    payload = json.loads(path.read_text())
    del payload["aux_accuracy_ofi"]
    _write(path, payload)
    report = comparison.compare_runs(*runs)
    assert not report["complete"] and not report["accepted"]


def test_stats_wrong_value_type_is_incomplete(runs) -> None:
    _update(runs[1] / "r1/S1_BN/ttt_stats_ttt.json", n_accepted="19")
    report = comparison.compare_runs(*runs)
    assert not report["complete"] and not report["accepted"]
