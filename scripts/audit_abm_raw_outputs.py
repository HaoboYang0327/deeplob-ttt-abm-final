"""Audit saved ABM predictions without loading a model or rerunning inference.

The current MultiSignalTTTSampleResult schema has predictions but no main-task
gold labels. Count/hash integrity can pass while Accuracy/F1 reconstruction is
explicitly unavailable. This tool issues no scientific acceptance or ranking.
"""

from __future__ import annotations

import argparse
import codecs
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import BinaryIO, Sequence

from scripts.compare_final_seed1337 import (
    EXPECTED_MATRIX, MAIN_METRICS, TRAINING_DIRS, TTT_METHODS,
    _finite_number, _load, _read_matrix, _safe,
)

SCHEMA_VERSION = "abm-raw-output-integrity/v1"
GOLD_FIELDS = ("y_true", "y_main", "gold_label", "label_main")
ROUNDING_TOLERANCE = 1e-12


def _reject_constant(value: str):
    raise ValueError(f"Nonstandard JSON numeric constant: {value}")


class _ArrayReader:
    """Read a JSON array incrementally and hash its original bytes in one pass."""

    def __init__(self, handle: BinaryIO, chunk_bytes: int = 65536):
        self.handle, self.chunk_bytes = handle, chunk_bytes
        self.buffer, self.pos, self.eof = "", 0, False
        self.decoder = json.JSONDecoder(parse_constant=_reject_constant)
        self.utf8 = codecs.getincrementaldecoder("utf-8")()
        self.digest, self.bytes = hashlib.sha256(), 0

    def _more(self):
        raw = self.handle.read(self.chunk_bytes)
        self.digest.update(raw)
        self.bytes += len(raw)
        self.eof = not raw
        self.buffer = self.buffer[self.pos:] + self.utf8.decode(raw, final=self.eof)
        self.pos = 0

    def _peek(self):
        while True:
            while self.pos < len(self.buffer) and self.buffer[self.pos] in " \t\r\n":
                self.pos += 1
            if self.pos < len(self.buffer):
                return self.buffer[self.pos]
            if self.eof:
                return ""
            self._more()

    def records(self):
        if self._peek() != "[":
            raise ValueError("Raw output must be a JSON array")
        self.pos += 1
        if self._peek() == "]":
            self.pos += 1
        else:
            while True:
                if not self._peek() or self._peek() == "]":
                    raise ValueError("Truncated array or trailing comma")
                while True:
                    try:
                        record, end = self.decoder.raw_decode(self.buffer, self.pos)
                        self.pos = end
                        break
                    except json.JSONDecodeError:
                        if self.eof:
                            raise
                        self._more()
                yield record
                delimiter = self._peek()
                if delimiter == "]":
                    self.pos += 1
                    break
                if delimiter != ",":
                    raise ValueError("Expected comma or closing array bracket")
                self.pos += 1
        if self._peek():
            raise ValueError("Trailing content after raw JSON array")

    def finish_hash(self):
        """Even a malformed file gets a full-file hash, not a prefix hash."""
        for raw in iter(lambda: self.handle.read(self.chunk_bytes), b""):
            self.digest.update(raw)
            self.bytes += len(raw)


def _file_info(path: Path, root: Path) -> dict:
    raw = path.read_bytes()
    return {"path": str(path.relative_to(root)), "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest()}


def _reconstructed_metrics(confusion: list[list[int]]) -> dict:
    total = sum(sum(row) for row in confusion)
    # Match sklearn f1_score(average='macro', labels=None) in inference:
    # average over the union of labels observed in gold or predictions.
    active = [c for c in range(3)
              if sum(confusion[c]) + sum(row[c] for row in confusion) > 0]
    f1 = []
    for c in active:
        tp = confusion[c][c]
        denominator = sum(confusion[c]) + sum(row[c] for row in confusion)
        f1.append(2 * tp / denominator)
    return {"accuracy": sum(confusion[c][c] for c in range(3)) / total,
            "macro_f1": sum(f1) / len(f1)}


def _audit_file(path: Path, root: Path, metrics: dict, stats: dict | None) -> dict:
    result = {"path": str(path.relative_to(root)), "exists": path.is_file(),
              "records": 0, "prediction_counts": {str(c): 0 for c in range(3)},
              "json_valid": False, "gold_labels_present_records": 0,
              "gold_fields_seen": [], "metric_reconstruction": {
                  "status": "unavailable_gold_labels_absent", "verified": False},
              "issues": []}
    if not result["exists"]:
        result["issues"].append("Missing raw predictions file")
        result["passed"] = False
        return result
    counts, gold_fields, confusion = Counter(), set(), [[0] * 3 for _ in range(3)]
    valid_gold = 0
    problems = 0

    def problem(message):
        nonlocal problems
        problems += 1
        if len(result["issues"]) < 20:
            result["issues"].append(message)

    with path.open("rb") as handle:
        reader = _ArrayReader(handle)
        try:
            for index, row in enumerate(reader.records()):
                result["records"] += 1
                if not isinstance(row, dict):
                    problem(f"Record {index} is not a JSON object")
                    continue
                prediction = row.get("prediction")
                prediction_valid = type(prediction) is int and prediction in (0, 1, 2)
                if prediction_valid:
                    counts[prediction] += 1
                else:
                    problem(f"Record {index} has an invalid prediction class")
                available = [field for field in GOLD_FIELDS if field in row]
                gold_fields.update(available)
                if available:
                    result["gold_labels_present_records"] += 1
                    labels = [row[field] for field in available]
                    if (all(type(label) is int and label in (0, 1, 2) for label in labels)
                            and len(set(labels)) == 1 and prediction_valid):
                        valid_gold += 1
                        confusion[labels[0]][prediction] += 1
                    else:
                        problem(f"Record {index} has invalid or conflicting main gold labels")
            result["json_valid"] = True
        except (ValueError, UnicodeError) as exc:
            problem(f"Raw JSON parse failed: {type(exc).__name__}: {exc}")
        finally:
            reader.finish_hash()
            result.update(bytes=reader.bytes, sha256=reader.digest.hexdigest())
    result["prediction_counts"] = {str(c): counts[c] for c in range(3)}
    result["gold_fields_seen"] = sorted(gold_fields)
    result["n_windows"] = metrics.get("n_windows")
    result["stats_n_samples"] = stats.get("n_samples") if isinstance(stats, dict) else None
    if not (result["records"] == result["n_windows"] == result["stats_n_samples"]):
        problem("Raw record count, metrics.n_windows and stats.n_samples do not agree")
    declared = stats.get("prediction_counts") if isinstance(stats, dict) else None
    if (not isinstance(declared, dict) or set(declared) - {"0", "1", "2"}
            or any(type(v) is not int or v < 0 for v in declared.values())
            or any(declared.get(str(c), 0) != counts[c] for c in range(3))):
        problem("Prediction counts reconstructed from raw records do not match stats")
    if result["gold_labels_present_records"]:
        if valid_gold == result["records"] and valid_gold > 0 and result["json_valid"]:
            calculated = _reconstructed_metrics(confusion)
            checks = {metric: {
                "raw_value": calculated[metric], "metrics_value": metrics.get(metric),
                "equal_with_roundoff": _finite_number(metrics.get(metric)) and math.isclose(
                    calculated[metric], metrics[metric], rel_tol=ROUNDING_TOLERANCE,
                    abs_tol=ROUNDING_TOLERANCE)} for metric in MAIN_METRICS}
            verified = all(check["equal_with_roundoff"] for check in checks.values())
            result["metric_reconstruction"] = {
                "status": "verified" if verified else "mismatch", "verified": verified,
                "confusion_matrix_gold_rows_prediction_columns": confusion,
                "comparisons": checks}
            if not verified:
                problem("Raw gold/prediction Accuracy or Macro F1 does not match metrics")
        else:
            result["metric_reconstruction"] = {"status": "incomplete_or_invalid_gold_labels",
                                                "verified": False}
            problem("Some raw records lack valid main gold labels; metrics cannot be reconstructed")
    result["issue_count"] = problems
    result["passed"] = problems == 0
    return result


def audit_run(run_root: Path) -> dict:
    """Audit all saved files in the fixed 15-row ABM matrix, with a true seed."""
    run_root = Path(run_root)
    rows, issues = _read_matrix(run_root)
    seeds, training = [], []
    for directory in TRAINING_DIRS:
        path = run_root / directory / "train_summary.json"
        summary = _load(path, issues)
        if summary is None:
            continue
        seed = summary.get("seed")
        if type(seed) is not int or seed < 0:
            issues.append(f"{path}: seed must be a nonnegative integer")
        else:
            seeds.append(seed)
        training.append({**_file_info(path, run_root), "seed": seed})
    seed_consistent = len(seeds) == 4 and len(set(seeds)) == 1
    if not seed_consistent:
        issues.append("Four training summaries must contain one consistent real seed")
    files = []
    for key in EXPECTED_MATRIX:
        if key not in rows:
            continue
        row = rows[key]
        parent = Path(row["path"]).parent
        mode = "ttt" if key[1] in TTT_METHODS else "plain"
        path = parent / f"ttt_results_{mode}.json"
        try:
            result = _audit_file(path, run_root, row["metrics"], row["stats"])
            result.update(regime=key[0], experiment_id=key[1],
                          metrics_file=_file_info(Path(row["path"]), run_root))
            stats_path = parent / (Path(str(row["metrics"].get("stats_path", ""))).name
                                   or f"ttt_stats_{mode}.json")
            if stats_path.is_file():
                result["stats_file"] = _file_info(stats_path, run_root)
            files.append(result)
        except OSError as exc:
            issues.append(f"{path}: {type(exc).__name__}: {exc}")
    complete = (len(rows) == len(files) == 15 and len(training) == 4 and seed_consistent
                and all(row["stats"] is not None for row in rows.values())
                and all(file["exists"] for file in files))
    passed = complete and not issues and all(file["passed"] for file in files)
    return _safe({
        "schema_version": SCHEMA_VERSION, "verified_utc": datetime.now(timezone.utc).isoformat(),
        "owner": "agent_2", "run_root": str(run_root),
        "status": "passed" if passed else "failed" if complete else "incomplete",
        "passed": passed, "complete_matrix": complete, "seed": seeds[0] if seed_consistent else None,
        "expected_evaluations": 15, "evaluations": len(files),
        "prediction_records": sum(file["records"] for file in files),
        "metric_reconstruction_verified_evaluations": sum(
            file["metric_reconstruction"]["verified"] for file in files),
        "policy": {
            "checks": ["complete_15_row_matrix_and_four_consistent_training_seeds",
                       "streamed_strict_JSON_array_parse", "prediction_classes_are_integer_0_1_2",
                       "raw_records_equal_metrics_n_windows_equal_stats_n_samples",
                       "raw_prediction_counts_equal_stats", "full_file_SHA256_and_bytes"],
            "recognized_main_gold_fields": list(GOLD_FIELDS),
            "metric_roundoff_absolute_and_relative_tolerance": ROUNDING_TOLERANCE,
            "metric_roundoff_is_not_experiment_acceptance_tolerance": True,
            "macro_f1_definition": "Match inference sklearn macro F1 over the gold/prediction label union.",
            "limit": "Current raw schema has no main gold labels. In their absence, Accuracy/Macro F1 are not independently reconstructable and are explicitly not verified by this audit.",
            "purpose": "Saved-output integrity only; no model loading, inference, scientific acceptance or ranking.",
        },
        "issues": issues, "training_summaries": training, "files": files,
    })


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = audit_run(args.run_root)
    if args.output:
        inputs = {args.run_root / item["path"] for item in report["training_summaries"]}
        for item in report["files"]:
            inputs.add(args.run_root / item["path"])
            for field in ("metrics_file", "stats_file"):
                if field in item:
                    inputs.add(args.run_root / item[field]["path"])
        if args.output.resolve() in {path.resolve() for path in inputs}:
            parser.error("Output must not overwrite an experiment input artifact")
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
