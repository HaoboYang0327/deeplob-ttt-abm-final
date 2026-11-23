"""Aggregate ABM experiment metrics into summary artifacts."""

from __future__ import annotations

import argparse
import csv
from datetime import UTC, datetime
import json
from pathlib import Path
from typing import Any, Sequence

from scripts.abm_common import DEFAULT_ABM_OUT_ROOT
from scripts.abm_common import collect_validation_stats
from src.training.multi_signal_bundle import KNOWN_TASK_NAMES
from src.training.multi_signal_bundle import sort_task_names


def build_arg_parser() -> argparse.ArgumentParser:
    """Builds the CLI parser for ABM result summarization."""
    parser = argparse.ArgumentParser(
        description="Summarize ABM experiment outputs into CSV/JSON/Markdown.",
    )
    parser.add_argument(
        "--out-root",
        default=DEFAULT_ABM_OUT_ROOT,
        help="ABM output root directory to scan.",
    )
    parser.add_argument(
        "--summary-dir",
        default=None,
        help="Optional explicit summary directory. Defaults to OUT/summary.",
    )
    return parser


def _load_json(path: Path) -> dict[str, Any]:
    """Loads one JSON file into a dictionary."""
    return json.loads(path.read_text(encoding="utf-8"))


def _split_seed_prefix(relative_metrics_path: Path) -> tuple[str | None, Path]:
    """Separates an optional `seed_<value>` prefix from one metrics path."""
    parts = relative_metrics_path.parts
    if not parts:
        return None, relative_metrics_path

    top_level = parts[0]
    if top_level.startswith("seed_") and len(parts) > 1:
        return top_level.removeprefix("seed_"), Path(*parts[1:])
    return None, relative_metrics_path


def _resolve_local_artifact_path(
    reference_path_value: Any,
    metrics_path: Path,
) -> Path | None:
    """Resolves one sidecar artifact path from metrics metadata."""
    if not isinstance(reference_path_value, str) or not reference_path_value:
        return None

    reference_path = Path(reference_path_value)
    if reference_path.is_file():
        return reference_path

    sibling_path = metrics_path.parent / reference_path.name
    if sibling_path.is_file():
        return sibling_path
    return None


def _derive_phase(relative_metrics_path: Path) -> str:
    """Maps a metrics path to a stable experiment phase label."""
    _, phase_path = _split_seed_prefix(relative_metrics_path)
    if not phase_path.parts:
        return "other"

    top_level = phase_path.parts[0].lower()
    if top_level.startswith("r0_zeroshot"):
        return "zero_shot"
    if top_level.endswith("_finetune") or top_level.endswith("_finetune_vnext"):
        return "finetune"
    if top_level.endswith("_ttt") or top_level.endswith("_ttt_vnext"):
        return "ttt"
    return "other"


def _derive_method_label(phase: str, experiment_id: str) -> str:
    """Maps one row to the human-facing method name."""
    if phase == "zero_shot":
        return "Plain"
    if phase == "finetune":
        return "Fine-tune"
    if phase == "ttt":
        return f"TTT {experiment_id}"
    return experiment_id


def _float_string(value: Any) -> str:
    """Formats floats for Markdown tables."""
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        return f"{float(value):.4f}"
    return str(value)


def _task_metric_key(
    prefix: str,
    task_name: str,
) -> str:
    """Builds one flat metric key for a task name."""
    return f"{prefix}_{task_name}"


def _task_display_name(task_name: str) -> str:
    """Maps task ids to compact display labels."""
    display_names = {
        "ofi": "OFI",
        "depletion": "Depletion",
        "quote_revision": "Quote Rev",
        "pressure_persistence": "Persist",
        "ofi_acceleration": "OFI Accel",
    }
    return display_names.get(task_name, task_name)


def _legacy_task_metrics(metrics: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Builds nested task metrics from legacy flat metrics payloads."""
    task_metrics: dict[str, dict[str, Any]] = {}
    for task_name in KNOWN_TASK_NAMES:
        spearman_value = metrics.get(
            _task_metric_key("spearman", f"{task_name}_loss_main_error")
        )
        accuracy_value = metrics.get(_task_metric_key("aux_accuracy", task_name))
        if spearman_value is None and accuracy_value is None:
            continue
        task_metrics[task_name] = {
            "spearman_loss_main_error": spearman_value,
            "aux_accuracy": accuracy_value,
        }
    return task_metrics


def _derive_active_task_names(metrics: dict[str, Any]) -> list[str]:
    """Returns active task names from nested or flat metrics."""
    active_task_names = metrics.get("active_task_names")
    if isinstance(active_task_names, list) and all(
        isinstance(task_name, str) for task_name in active_task_names
    ):
        return sort_task_names(active_task_names)
    return sort_task_names(list(_legacy_task_metrics(metrics)))


def _task_accuracy(row: dict[str, Any], task_name: str) -> Any:
    """Returns one task accuracy value from a summary row."""
    task_metrics = row.get("task_metrics", {})
    if isinstance(task_metrics, dict) and task_name in task_metrics:
        return task_metrics[task_name].get("aux_accuracy")
    return row.get(_task_metric_key("aux_accuracy", task_name))


def _task_spearman(row: dict[str, Any], task_name: str) -> Any:
    """Returns one task-loss/main-error Spearman from a summary row."""
    task_metrics = row.get("task_metrics", {})
    if isinstance(task_metrics, dict) and task_name in task_metrics:
        return task_metrics[task_name].get("spearman_loss_main_error")
    return row.get(_task_metric_key("spearman", f"{task_name}_loss_main_error"))


def _union_task_names(rows: list[dict[str, Any]]) -> list[str]:
    """Returns the stable union of task names present across rows."""
    task_names = set()
    for row in rows:
        for task_name in row.get("active_task_names", []):
            task_names.add(task_name)
        task_metrics = row.get("task_metrics", {})
        if isinstance(task_metrics, dict):
            task_names.update(task_metrics)
    return sort_task_names(list(task_names))


def _seed_sort_key(seed: str | None) -> tuple[int, int | str]:
    """Builds a stable sort key for an optional seed."""
    if seed is None:
        return (0, "")
    if seed.isdigit():
        return (1, int(seed))
    return (2, seed)


def _row_sort_key(row: dict[str, Any]) -> tuple[object, ...]:
    """Returns a stable row ordering for emitted artifacts."""
    phase_order = {
        "zero_shot": 0,
        "finetune": 1,
        "ttt": 2,
        "other": 3,
    }
    return (
        _seed_sort_key(row.get("seed")),
        str(row.get("regime", "")),
        phase_order.get(str(row.get("phase", "")), 99),
        str(row.get("method", "")),
        str(row.get("experiment_id", "")),
    )


def _seed_prefix(row: dict[str, Any], include_seed: bool) -> str:
    """Formats the optional seed column prefix for one markdown row."""
    if not include_seed:
        return ""
    return f"{row.get('seed', '')} | "


def load_summary_rows(out_root: Path) -> list[dict[str, Any]]:
    """Loads all metrics rows available under the ABM output root."""
    rows: list[dict[str, Any]] = []
    for metrics_path in sorted(out_root.rglob("metrics.json")):
        metrics = _load_json(metrics_path)
        relative_metrics_path = metrics_path.relative_to(out_root)
        seed, _ = _split_seed_prefix(relative_metrics_path)
        phase = _derive_phase(relative_metrics_path)

        stats_path_value = metrics.get("stats_path")
        stats: dict[str, Any] = {}
        resolved_stats_path = _resolve_local_artifact_path(
            stats_path_value,
            metrics_path,
        )
        if resolved_stats_path is not None:
            stats = _load_json(resolved_stats_path)

        split_dir_value = metrics.get("split_dir")
        episodes = metrics.get("episodes", [])
        validation_stats = {
            "validation_passed_episode_count": metrics.get(
                "validation_passed_episode_count",
                0,
            ),
            "total_episode_count": metrics.get("total_episode_count", 0),
        }
        if isinstance(split_dir_value, str) and Path(split_dir_value).is_dir():
            validation_stats = collect_validation_stats(
                split_dir_value,
                episodes,
            )

        task_metrics = metrics.get("task_metrics")
        if not isinstance(task_metrics, dict):
            task_metrics = _legacy_task_metrics(metrics)
        active_task_names = _derive_active_task_names(metrics)

        row = {
            "seed": seed,
            "regime": metrics.get("regime", ""),
            "phase": phase,
            "method": _derive_method_label(
                phase,
                str(metrics.get("experiment_id", "")),
            ),
            "experiment_id": metrics.get("experiment_id", ""),
            "mode": metrics.get("mode", ""),
            "accuracy": metrics.get("accuracy"),
            "macro_f1": metrics.get("macro_f1"),
            "spearman_main_aux_label": metrics.get("spearman_main_aux_label"),
            "spearman_ofi_loss_main_error": metrics.get(
                "spearman_ofi_loss_main_error"
            ),
            "spearman_ofi_acceleration_loss_main_error": metrics.get(
                "spearman_ofi_acceleration_loss_main_error"
            ),
            "spearman_depletion_loss_main_error": metrics.get(
                "spearman_depletion_loss_main_error"
            ),
            "spearman_quote_revision_loss_main_error": metrics.get(
                "spearman_quote_revision_loss_main_error"
            ),
            "spearman_pressure_persistence_loss_main_error": metrics.get(
                "spearman_pressure_persistence_loss_main_error"
            ),
            "spearman_multisignal_loss_main_error": metrics.get(
                "spearman_multisignal_loss_main_error"
            ),
            "spearman_aux_loss_main_error": metrics.get(
                "spearman_aux_loss_main_error"
            ),
            "aux_accuracy_ofi": metrics.get("aux_accuracy_ofi"),
            "aux_accuracy_ofi_acceleration": metrics.get(
                "aux_accuracy_ofi_acceleration"
            ),
            "aux_accuracy_depletion": metrics.get("aux_accuracy_depletion"),
            "aux_accuracy_quote_revision": metrics.get(
                "aux_accuracy_quote_revision"
            ),
            "aux_accuracy_pressure_persistence": metrics.get(
                "aux_accuracy_pressure_persistence"
            ),
            "task_bundle_id": metrics.get("task_bundle_id"),
            "active_task_names": active_task_names,
            "task_metrics": task_metrics,
            "gate_mode": metrics.get("gate_mode"),
            "n_windows": metrics.get("n_windows"),
            "validation_passed_episode_count": validation_stats[
                "validation_passed_episode_count"
            ],
            "total_episode_count": validation_stats["total_episode_count"],
            "trigger_rate": stats.get(
                "trigger_rate",
                stats.get("detection_rate"),
            ),
            "acceptance_rate": stats.get(
                "acceptance_rate",
                stats.get("candidate_accept_rate"),
            ),
            "mean_loss_reduction": stats.get("mean_loss_reduction"),
            "metrics_path": str(metrics_path),
            "stats_path": str(
                resolved_stats_path
                if resolved_stats_path is not None
                else metrics.get("stats_path", "")
            ),
        }
        rows.append(row)
    return sorted(rows, key=_row_sort_key)


def _build_markdown(rows: list[dict[str, Any]]) -> str:
    """Builds a compact Markdown report from summary rows."""
    include_seed = any(row.get("seed") is not None for row in rows)
    task_names = _union_task_names(rows)
    aux_acc_headers = " | ".join(
        f"Aux Acc {_task_display_name(task_name)}" for task_name in task_names
    )
    aux_acc_dividers = "|".join(
        "--------------------" for _ in task_names
    )
    spearman_headers = " | ".join(
        f"Spearman({_task_display_name(task_name)} loss, main_error)"
        for task_name in task_names
    )
    spearman_dividers = "|".join(
        "----------------------------------------" for _ in task_names
    )
    lines = [
        "# ABM Results Summary",
        "",
        f"Generated at {datetime.now(UTC).isoformat()}",
        "",
        "## Cross-Regime Zero-Shot",
        "",
        (
            "| Seed | Regime | Accuracy | Macro F1 | Validation Episodes |"
            if include_seed
            else "| Regime | Accuracy | Macro F1 | Validation Episodes |"
        ),
        (
            "|------|--------|----------|----------|---------------------|"
            if include_seed
            else "|--------|----------|----------|---------------------|"
        ),
    ]
    zero_shot_rows = [row for row in rows if row["phase"] == "zero_shot"]
    for row in zero_shot_rows:
        lines.append(
            "| "
            f"{_seed_prefix(row, include_seed)}"
            f"{row['regime']} | {_float_string(row['accuracy'])} | "
            f"{_float_string(row['macro_f1'])} | "
            f"{row['validation_passed_episode_count']}/"
            f"{row['total_episode_count']} |"
        )

    lines.extend(
        [
            "",
            "## Per-Regime Comparison",
            "",
            (
                "| Seed | Regime | Method | Accuracy | Macro F1 | "
                "Spearman(main, aux_label) | Spearman(aux_loss, main_error) | "
                f"{aux_acc_headers} | Experiment |"
                if include_seed
                else "| Regime | Method | Accuracy | Macro F1 | "
                "Spearman(main, aux_label) | Spearman(aux_loss, main_error) | "
                f"{aux_acc_headers} | Experiment |"
            ),
            (
                "|------|--------|--------|----------|----------|"
                "---------------------------|--------------------------------|"
                f"{aux_acc_dividers}|------------|"
                if include_seed
                else "|--------|--------|----------|----------|"
                "---------------------------|--------------------------------|"
                f"{aux_acc_dividers}|------------|"
            ),
        ]
    )
    comparison_rows = [
        row for row in rows if row["phase"] in {"zero_shot", "finetune", "ttt"}
    ]
    for row in comparison_rows:
        lines.append(
            "| "
            f"{_seed_prefix(row, include_seed)}"
            f"{row['regime']} | {row['method']} | "
            f"{_float_string(row['accuracy'])} | "
            f"{_float_string(row['macro_f1'])} | "
            f"{_float_string(row['spearman_main_aux_label'])} | "
            f"{_float_string(row['spearman_aux_loss_main_error'])} | "
            + " | ".join(
                _float_string(_task_accuracy(row, task_name))
                for task_name in task_names
            )
            + f" | {row['experiment_id']} |"
        )

    lines.extend(
        [
            "",
            "## Combined vs OFI Correlation",
            "",
            (
                "| Seed | Regime | Method | Spearman(L_ms, main_error) | "
                f"{spearman_headers} |"
                if include_seed
                else "| Regime | Method | Spearman(L_ms, main_error) | "
                f"{spearman_headers} |"
            ),
            (
                "|------|--------|--------|----------------------------|"
                f"{spearman_dividers}|"
                if include_seed
                else "|--------|--------|----------------------------|"
                f"{spearman_dividers}|"
            ),
        ]
    )
    for row in comparison_rows:
        lines.append(
            "| "
            f"{_seed_prefix(row, include_seed)}"
            f"{row['regime']} | {row['method']} | "
            f"{_float_string(row['spearman_multisignal_loss_main_error'])} | "
            + " | ".join(
                _float_string(_task_spearman(row, task_name))
                for task_name in task_names
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## TTT Diagnostics",
            "",
            (
                "| Seed | Regime | Experiment | trigger_rate | "
                "acceptance_rate | mean_loss_reduction |"
                if include_seed
                else "| Regime | Experiment | trigger_rate | acceptance_rate | "
                "mean_loss_reduction |"
            ),
            (
                "|------|--------|------------|--------------|-----------------|"
                "---------------------|"
                if include_seed
                else "|--------|------------|--------------|-----------------|"
                "---------------------|"
            ),
        ]
    )
    ttt_rows = [row for row in rows if row["phase"] == "ttt"]
    for row in ttt_rows:
        lines.append(
            "| "
            f"{_seed_prefix(row, include_seed)}"
            f"{row['regime']} | {row['experiment_id']} | "
            f"{_float_string(row['trigger_rate'])} | "
            f"{_float_string(row['acceptance_rate'])} | "
            f"{_float_string(row['mean_loss_reduction'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def _build_multiseed_markdown(rows: list[dict[str, Any]]) -> str:
    """Builds an extra seed-by-seed report when the root contains seeds."""
    comparison_rows = [
        row
        for row in rows
        if row.get("seed") is not None
        and row["phase"] in {"zero_shot", "finetune", "ttt"}
    ]
    lines = [
        "# ABM Multi-Seed Results",
        "",
        f"Generated at {datetime.now(UTC).isoformat()}",
        "",
        "## Seed-by-Seed Comparison",
        "",
        "| Seed | Regime | Method | Accuracy | Macro F1 | Experiment |",
        "|------|--------|--------|----------|----------|------------|",
    ]
    for row in comparison_rows:
        lines.append(
            "| "
            f"{row['seed']} | {row['regime']} | {row['method']} | "
            f"{_float_string(row['accuracy'])} | "
            f"{_float_string(row['macro_f1'])} | "
            f"{row['experiment_id']} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_summary_artifacts(
    rows: list[dict[str, Any]],
    summary_dir: Path,
) -> None:
    """Writes CSV, JSON, and Markdown summary files."""
    summary_dir.mkdir(parents=True, exist_ok=True)
    csv_path = summary_dir / "abm_results.csv"
    json_path = summary_dir / "abm_results.json"
    markdown_path = summary_dir / "abm_results.md"
    multiseed_markdown_path = summary_dir / "abm_results_by_seed.md"

    fieldnames = [
        "seed",
        "regime",
        "phase",
        "method",
        "experiment_id",
        "mode",
        "accuracy",
        "macro_f1",
        "spearman_main_aux_label",
        "spearman_ofi_loss_main_error",
        "spearman_ofi_acceleration_loss_main_error",
        "spearman_depletion_loss_main_error",
        "spearman_quote_revision_loss_main_error",
        "spearman_pressure_persistence_loss_main_error",
        "spearman_multisignal_loss_main_error",
        "spearman_aux_loss_main_error",
        "aux_accuracy_ofi",
        "aux_accuracy_ofi_acceleration",
        "aux_accuracy_depletion",
        "aux_accuracy_quote_revision",
        "aux_accuracy_pressure_persistence",
        "task_bundle_id",
        "active_task_names",
        "task_metrics",
        "gate_mode",
        "n_windows",
        "validation_passed_episode_count",
        "total_episode_count",
        "trigger_rate",
        "acceptance_rate",
        "mean_loss_reduction",
        "metrics_path",
        "stats_path",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    json_path.write_text(
        json.dumps(rows, indent=2),
        encoding="utf-8",
    )
    markdown_path.write_text(
        _build_markdown(rows),
        encoding="utf-8",
    )
    if any(row.get("seed") is not None for row in rows):
        multiseed_markdown_path.write_text(
            _build_multiseed_markdown(rows),
            encoding="utf-8",
        )
    elif multiseed_markdown_path.exists():
        multiseed_markdown_path.unlink()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = build_arg_parser().parse_args(argv)
    out_root = Path(args.out_root)
    summary_dir = (
        Path(args.summary_dir)
        if args.summary_dir is not None
        else out_root / "summary"
    )
    rows = load_summary_rows(out_root)
    write_summary_artifacts(rows, summary_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
