"""Saved raw predictions must agree with metadata before integrity passes."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pytest

from scripts import audit_abm_raw_outputs as audit


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def run(tmp_path):
    for regime, method in audit.EXPECTED_MATRIX:
        mode = "ttt" if method in audit.TTT_METHODS else "plain"
        parent = tmp_path / regime / method
        write(parent / "metrics.json", {
            "regime": regime, "experiment_id": method, "mode": mode,
            "model_variant": "deeplob_multi_aux", "adapt_target": "bn_affine",
            "accuracy": 1.0, "macro_f1": 1.0, "n_windows": 3,
            "episodes": ["episode_070"],
            "results_path": f"/old/remote/ttt_results_{mode}.json",
            "stats_path": f"/old/remote/ttt_stats_{mode}.json",
        })
        write(parent / f"ttt_stats_{mode}.json", {
            "n_samples": 3, "prediction_counts": {"0": 1, "1": 1, "2": 1}})
        write(parent / f"ttt_results_{mode}.json", [
            {"sample_idx": i, "prediction": i} for i in range(3)])
    for directory in audit.TRAINING_DIRS:
        write(tmp_path / directory / "train_summary.json", {"seed": 3407})
    return tmp_path


def test_complete_run_passes_counts_hashes_and_explicitly_does_not_verify_metrics(run):
    report = audit.audit_run(run)
    assert report["passed"] and report["complete_matrix"] and report["seed"] == 3407
    assert report["prediction_records"] == 45 and report["evaluations"] == 15
    assert report["metric_reconstruction_verified_evaluations"] == 0
    for file in report["files"]:
        raw = (run / file["path"]).read_bytes()
        assert file["bytes"] == len(raw) and file["sha256"] == hashlib.sha256(raw).hexdigest()
        assert file["metric_reconstruction"]["status"] == "unavailable_gold_labels_absent"


def test_broken_json_is_rejected_but_hash_covers_whole_file(run):
    path = run / "r1/E0/ttt_results_plain.json"
    path.write_bytes(b'[{"prediction":0},] trailing bytes')
    report = audit.audit_run(run)
    assert not report["passed"]
    row = next(f for f in report["files"] if f["path"] == str(path.relative_to(run)))
    assert not row["json_valid"] and row["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_record_count_mismatch_fails(run):
    write(run / "r1/E0/ttt_results_plain.json", [{"prediction": 0}, {"prediction": 1}])
    report = audit.audit_run(run)
    assert not report["passed"]
    assert any("record count" in issue for file in report["files"] for issue in file["issues"])


def test_raw_prediction_counts_must_match_stats_even_when_lengths_agree(run):
    write(run / "r1/E0/ttt_results_plain.json", [{"prediction": 0}] * 3)
    report = audit.audit_run(run)
    assert not report["passed"]
    assert any("Prediction counts" in issue for file in report["files"] for issue in file["issues"])


@pytest.mark.parametrize("prediction", [3, -1, True, 1.0, "1", None])
def test_prediction_classes_are_strict_integers(run, prediction):
    write(run / "r1/E0/ttt_results_plain.json", [
        {"prediction": prediction}, {"prediction": 1}, {"prediction": 2}])
    report = audit.audit_run(run)
    assert not report["passed"]
    assert any("invalid prediction" in issue for file in report["files"] for issue in file["issues"])


@pytest.mark.parametrize("missing", ["r1/E0/ttt_results_plain.json", "r1/E0/metrics.json",
                                     "r1/E0/ttt_stats_plain.json",
                                     "R3_finetune_vnext/train_summary.json"])
def test_incomplete_matrix_never_passes(run, missing):
    (run / missing).unlink()
    report = audit.audit_run(run)
    assert report["status"] == "incomplete" and not report["passed"]


def test_real_seed_must_match_all_four_training_summaries(run):
    write(run / "R2_finetune_vnext/train_summary.json", {"seed": 2026})
    report = audit.audit_run(run)
    assert report["seed"] is None and not report["passed"]


def test_explicit_gold_labels_allow_independent_metric_reconstruction(run):
    write(run / "r1/E0/ttt_results_plain.json", [
        {"prediction": i, "y_true": i} for i in range(3)])
    report = audit.audit_run(run)
    assert report["passed"] and report["metric_reconstruction_verified_evaluations"] == 1
    metadata = json.loads((run / "r1/E0/metrics.json").read_text())
    metadata["accuracy"] = 0.9
    write(run / "r1/E0/metrics.json", metadata)
    assert not audit.audit_run(run)["passed"]


def test_partial_gold_labels_are_not_silently_dropped(run):
    write(run / "r1/E0/ttt_results_plain.json", [
        {"prediction": 0, "y_true": 0}, {"prediction": 1}, {"prediction": 2}])
    assert not audit.audit_run(run)["passed"]


def test_macro_f1_uses_observed_label_union_like_inference(run):
    parent = run / "r1/E0"
    write(parent / "ttt_results_plain.json", [{"prediction": 0, "y_main": 0}] * 3)
    write(parent / "ttt_stats_plain.json", {"n_samples": 3, "prediction_counts": {"0": 3}})
    report = audit.audit_run(run)
    assert report["passed"]
    row = next(file for file in report["files"] if file["regime"] == "r1" and file["experiment_id"] == "E0")
    assert row["metric_reconstruction"]["comparisons"]["macro_f1"]["raw_value"] == 1.0


def test_nonfinite_json_constants_are_rejected(run):
    (run / "r1/E0/ttt_results_plain.json").write_text('[{"prediction": 0, "aux_loss": NaN}]')
    assert not audit.audit_run(run)["passed"]


def test_stream_parser_handles_unicode_chunk_boundaries_and_rejects_trailing_content():
    raw = json.dumps([{"prediction": 0, "note": "订单"}], ensure_ascii=False).encode()
    reader = audit._ArrayReader(io.BytesIO(raw), chunk_bytes=2)
    assert list(reader.records()) == [{"prediction": 0, "note": "订单"}]
    assert reader.bytes == len(raw) and reader.digest.hexdigest() == hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError, match="Trailing content"):
        list(audit._ArrayReader(io.BytesIO(raw + b' {}'), chunk_bytes=2).records())


def test_cli_writes_only_requested_report(run, tmp_path, capsys):
    output = tmp_path / "evidence/integrity.json"
    assert audit.main(["--run-root", str(run), "--output", str(output)]) == 0
    assert json.loads(output.read_text())["seed"] == 3407
    capsys.readouterr()


def test_cli_cannot_overwrite_a_saved_raw_input(run):
    path = run / "r1/E0/ttt_results_plain.json"
    original = path.read_bytes()
    with pytest.raises(SystemExit):
        audit.main(["--run-root", str(run), "--output", str(path)])
    assert path.read_bytes() == original
