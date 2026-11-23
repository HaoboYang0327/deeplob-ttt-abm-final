"""Read-only comparison of the complete, locked ABM seed-1337 matrix.

Prints a JSON report to stdout. It never modifies either input directory.
Acceptance is deliberately distinct from exact reproduction; see ``policy`` in
the report. The tolerance may be tightened, never loosened, from the CLI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

SCHEMA_VERSION = "abm-seed1337-comparison/v1"
MAX_ABSOLUTE_DELTA = 0.01
MAIN_METRICS = ("accuracy", "macro_f1")
TTT_METHODS = ("S1_BN", "S2_BN_HEADS", "S3_BN_INC_HEADS")
EXPECTED_MATRIX = tuple(
    (f"r{index}", method)
    for index in (1, 2, 3)
    for method in ("E0", *TTT_METHODS, f"E{index + 1}")
)
TRAINING_DIRS = ("R0_baseline_vnext",) + tuple(
    f"R{index}_finetune_vnext" for index in (1, 2, 3)
)
PATH_FIELDS = {
    "checkpoint_path", "aux_gen_path", "split_dir", "results_path",
    "stats_path", "training_summary_path",
}
PROTOCOL_FIELDS = (
    "model_variant", "seed", "volume_scale_k", "train_episodes",
    "val_episodes", "aux_gen_config", "lambda_aux", "train_label_audit",
    "val_label_audit", "cross_regime_label_audit",
    "cross_regime_label_audit_checks", "locked_test_splits",
    "train_validation_passed_episode_count", "train_total_episode_count",
    "val_validation_passed_episode_count", "val_total_episode_count",
)
REQUIRED_METRICS = (
    "regime", "experiment_id", "mode", "adapt_target", "model_variant",
    "n_windows", "episodes", *MAIN_METRICS,
)
_MISSING = object()


def _finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _safe(value: Any) -> Any:
    """Keep reports valid JSON even when an input contains nonstandard NaN."""
    if value is _MISSING:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_safe(item) for item in value]
    return value


def _leaves(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict) and value:
        result = {}
        for key, item in value.items():
            result.update(_leaves(item, f"{prefix}.{key}" if prefix else key))
        return result
    # Lists stay ordered: episode order and class-count order are meaningful.
    return {prefix: value}


def _valid_value(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_valid_value(item) for item in value.values())
    if isinstance(value, list):
        return all(_valid_value(item) for item in value)
    return True


def _compare(reference: dict, candidate: dict) -> list[dict[str, Any]]:
    candidate_leaves = _leaves(candidate)
    comparisons = []
    for key, old in _leaves(reference).items():
        new = candidate_leaves.get(key, _MISSING)
        # Do not treat True as equal to 1, or a missing value as null.
        numeric = _finite_number(old) and _finite_number(new)
        valid = (new is not _MISSING and _valid_value(old) and _valid_value(new)
                 and (numeric or type(old) is type(new)))
        equal = valid and (numeric or type(old) is type(new)) and old == new
        delta = float(new - old) if numeric else None
        if delta is not None and not math.isfinite(delta):
            delta = None
        comparisons.append({
            "field": key,
            "reference": _safe(old),
            "candidate": _safe(new),
            "candidate_present": new is not _MISSING,
            "valid": valid,
            "equal": bool(equal),
            "delta": delta,
            "absolute_delta": abs(delta) if delta is not None else None,
        })
    return comparisons


def _load(path: Path, issues: list[str]) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value
    except (OSError, ValueError) as exc:
        issues.append(f"{path}: {type(exc).__name__}: {exc}")
        return None


def _read_matrix(root: Path) -> tuple[dict, list[str]]:
    rows: dict[tuple[str, str], dict] = {}
    issues: list[str] = []
    if not root.is_dir():
        return rows, [f"Input directory does not exist: {root}"]
    for path in sorted(root.rglob("metrics.json")):
        metrics = _load(path, issues)
        if metrics is None:
            continue
        key = (metrics.get("regime"), metrics.get("experiment_id"))
        if not all(isinstance(item, str) for item in key):
            issues.append(f"{path}: missing or invalid matrix identity")
            continue
        if key not in EXPECTED_MATRIX:
            issues.append(f"{path}: unexpected matrix identity {key}")
            continue
        if key in rows:
            issues.append(f"{path}: duplicate matrix identity {key}")
            continue
        for field in REQUIRED_METRICS:
            if field not in metrics:
                issues.append(f"{path}: missing required field {field}")
        for field in MAIN_METRICS:
            value = metrics.get(field)
            if not _finite_number(value) or not 0 <= value <= 1:
                issues.append(f"{path}: {field} must be finite and in [0,1]")
        n_windows = metrics.get("n_windows")
        if type(n_windows) is not int or n_windows <= 0:
            issues.append(f"{path}: n_windows must be a positive integer")
        episodes = metrics.get("episodes")
        if (not isinstance(episodes, list) or not episodes
                or not all(isinstance(name, str) for name in episodes)
                or len(set(episodes)) != len(episodes)):
            issues.append(f"{path}: episodes must be a nonempty unique string list")
        mode = "ttt" if key[1] in TTT_METHODS else "plain"
        if metrics.get("mode") != mode:
            issues.append(f"{path}: mode is inconsistent with experiment identity")
        # Resolve beside this metrics file, never follow a historical absolute
        # path into another run and accidentally compare it to itself.
        stats_name = Path(str(metrics.get("stats_path", ""))).name
        stats_path = path.parent / (stats_name or f"ttt_stats_{mode}.json")
        stats = _load(stats_path, issues)
        if stats is not None:
            if stats.get("n_samples") != n_windows:
                issues.append(f"{stats_path}: n_samples does not match n_windows")
            counts = stats.get("prediction_counts")
            if (not isinstance(counts, dict)
                    or not all(type(count) is int and count >= 0 for count in counts.values())
                    or sum(counts.values()) != n_windows):
                issues.append(f"{stats_path}: invalid prediction_counts")
        rows[key] = {"path": str(path), "metrics": metrics, "stats": stats}
    missing = sorted(set(EXPECTED_MATRIX) - set(rows))
    issues.extend(f"Missing matrix row {regime}/{method}" for regime, method in missing)
    return rows, issues


def _protocol_payload(summary: dict) -> dict:
    payload = {key: summary[key] for key in PROTOCOL_FIELDS if key in summary}
    if "split_dir" in summary:
        payload["split_name"] = Path(summary["split_dir"]).name
    if "resume" in summary:
        resume = summary["resume"]
        payload["resume_present"] = resume is not None
        if isinstance(resume, dict):
            payload["resume_metadata"] = {
                key: value for key, value in resume.items()
                if not key.endswith("path")
            }
    return payload


def _fingerprint(payload: dict) -> str:
    encoded = json.dumps(_safe(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _compare_protocol(reference_root: Path, candidate_root: Path) -> tuple[list, list]:
    reports, issues = [], []
    for directory in TRAINING_DIRS:
        old = _load(reference_root / directory / "train_summary.json", issues)
        new = _load(candidate_root / directory / "train_summary.json", issues)
        if old is None or new is None:
            continue
        for side, summary in (("reference", old), ("candidate", new)):
            for required in PROTOCOL_FIELDS:
                if required not in summary:
                    issues.append(f"{side}/{directory}: missing protocol field {required}")
            if summary.get("seed") != 1337:
                issues.append(f"{side}/{directory}: seed is not 1337")
        old_payload = _protocol_payload(old)
        new_payload = _protocol_payload(new)
        checks = _compare(old_payload, new_payload)
        # Hash the common historical fields, retaining new-only metadata in the
        # input without pretending the historical run recorded it.
        new_leaves = _leaves(new_payload)
        common_candidate = {
            key: new_leaves.get(key, None) for key in _leaves(old_payload)
        }
        reports.append({
            "training_run": directory,
            "reference_fingerprint": _fingerprint(_leaves(old_payload)),
            "candidate_fingerprint_on_reference_fields": _fingerprint(common_candidate),
            "exact": bool(checks) and all(item["equal"] for item in checks),
            "comparisons": checks,
        })
    return reports, issues


def compare_runs(reference_root: Path, candidate_root: Path,
                 max_absolute_delta: float = MAX_ABSOLUTE_DELTA) -> dict:
    """Return explicit exact, numerical, direction, and protocol verdicts."""
    if not math.isfinite(max_absolute_delta) or not 0 <= max_absolute_delta <= MAX_ABSOLUTE_DELTA:
        raise ValueError("max_absolute_delta must be in [0, 0.01]; only tightening is supported")
    reference, reference_issues = _read_matrix(reference_root)
    candidate, candidate_issues = _read_matrix(candidate_root)
    protocol, protocol_issues = _compare_protocol(reference_root, candidate_root)
    rows = []
    for key in EXPECTED_MATRIX:
        if key not in reference or key not in candidate:
            continue
        old, new = reference[key], candidate[key]
        old_metrics = {k: v for k, v in old["metrics"].items() if k not in PATH_FIELDS}
        new_metrics = {k: v for k, v in new["metrics"].items() if k not in PATH_FIELDS}
        checks = _compare(old_metrics, new_metrics)
        semantic = [item for item in checks
                    if not _finite_number(_leaves(old_metrics)[item["field"]])
                    or type(_leaves(old_metrics)[item["field"]]) is int]
        main = [item for item in checks if item["field"] in MAIN_METRICS]
        stats = (_compare(old["stats"], new["stats"])
                 if old["stats"] is not None and new["stats"] is not None else [])
        rows.append({
            "regime": key[0], "experiment_id": key[1],
            "reference_path": old["path"], "candidate_path": new["path"],
            "semantic_match": all(item["equal"] for item in semantic),
            "metrics_complete": all(item["valid"] for item in checks),
            "metrics_exact": all(item["equal"] for item in checks),
            "main_metrics_exact": len(main) == 2 and all(item["equal"] for item in main),
            "numerically_close": len(main) == 2 and all(
                item["absolute_delta"] is not None and item["absolute_delta"] <= max_absolute_delta
                for item in main),
            "stats_complete": bool(stats) and all(item["valid"] for item in stats),
            "stats_exact": bool(stats) and all(item["equal"] for item in stats),
            "metric_comparisons": checks, "stats_comparisons": stats,
        })
    directions = []
    for regime, method in EXPECTED_MATRIX:
        if method not in TTT_METHODS:
            continue
        for metric in MAIN_METRICS:
            values = [matrix.get(key, {}).get("metrics", {}).get(metric)
                      for matrix in (reference, candidate)
                      for key in ((regime, method), (regime, "E0"))]
            valid = all(_finite_number(value) and 0 <= value <= 1 for value in values)
            old_delta = values[0] - values[1] if valid else None
            new_delta = values[2] - values[3] if valid else None
            old_direction = (old_delta > 0) - (old_delta < 0) if valid else None
            new_direction = (new_delta > 0) - (new_delta < 0) if valid else None
            directions.append({
                "regime": regime, "experiment_id": method, "metric": metric,
                "reference_improvement_over_plain": old_delta,
                "candidate_improvement_over_plain": new_delta,
                "reference_direction": old_direction, "candidate_direction": new_direction,
                "agreement": valid and old_direction == new_direction,
            })
    complete = (len(rows) == 15 and len(protocol) == 4
                and not reference_issues and not candidate_issues and not protocol_issues
                and all(row["metrics_complete"] and row["stats_complete"] for row in rows))
    semantic_match = complete and all(row["semantic_match"] for row in rows)
    protocol_match = complete and all(run["exact"] for run in protocol)
    numerically_close = complete and all(row["numerically_close"] for row in rows)
    direction_agreement = complete and len(directions) == 18 and all(
        item["agreement"] for item in directions)
    strict_match = (complete and semantic_match and protocol_match
                    and all(row["metrics_exact"] and row["stats_exact"] for row in rows))
    return {
        "schema_version": SCHEMA_VERSION,
        "reference_root": str(reference_root), "candidate_root": str(candidate_root),
        "policy": {
            "expected_rows": 15, "expected_training_summaries": 4,
            "expected_ttt_direction_comparisons": 18,
            "main_metrics": list(MAIN_METRICS),
            "maximum_absolute_delta": max_absolute_delta,
            "registered_maximum_absolute_delta": MAX_ABSOLUTE_DELTA,
            "direction_definition": "sign(TTT metric - same-regime Plain metric), including ties",
            "protocol_definition": "exact historical common-field training/data/auxiliary fingerprint",
            "strict_definition": "complete matrix, exact protocol, all historical nonpath metrics and stats equal",
            "accepted_definition": "complete matrix, semantic/protocol match, all 30 main metrics close, all 18 TTT directions agree",
            "limitations": "This report does not prove byte-identical checkpoints, prediction payloads, or raw data; dataset hashes require a separate source manifest.",
        },
        "complete": complete, "semantic_match": semantic_match,
        "protocol_match": protocol_match, "strict_match": strict_match,
        "numerically_close": numerically_close,
        "direction_agreement": direction_agreement,
        "accepted": bool(semantic_match and protocol_match and numerically_close and direction_agreement),
        "issues": {"reference": reference_issues, "candidate": candidate_issues,
                   "protocol": protocol_issues},
        "rows": rows, "directions": directions, "training_protocol": protocol,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--max-absolute-delta", type=float, default=MAX_ABSOLUTE_DELTA)
    parser.add_argument("--require", choices=("strict", "accepted"), default="accepted")
    parser.add_argument("--output", type=Path, help="Optional path for the comparison report.")
    args = parser.parse_args(argv)
    try:
        report = compare_runs(args.reference_root, args.candidate_root, args.max_absolute_delta)
    except ValueError as exc:
        parser.error(str(exc))
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0 if report["strict_match" if args.require == "strict" else "accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
