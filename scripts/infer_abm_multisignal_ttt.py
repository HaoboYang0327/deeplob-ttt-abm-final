"""Run plain or TTT inference on one ABM split with multi-signal labels."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import logging
import math
from pathlib import Path
from typing import Sequence

import torch

from scripts.abm_common import DEFAULT_ABM_ROOT
from scripts.abm_common import DEFAULT_VOLUME_SCALE_K
from scripts.abm_common import build_abm_loader
from scripts.abm_common import collect_validation_stats
from scripts.abm_common import dump_json
from scripts.abm_common import infer_experiment_id
from scripts.abm_common import infer_regime_name
from scripts.abm_common import resolve_episode_names
from scripts.abm_common import resolve_split_dir
from src.config import defaults as D
from src.training.metrics import compute_accuracy
from src.training.metrics import compute_macro_f1
from src.training.metrics import compute_spearman_correlation
from src.training.multi_signal_bundle import KNOWN_TASK_NAMES
from src.training.multi_signal_bundle import build_task_metric_template
from src.ttt.infer_multisignal import MultiSignalTTTInference
from src.ttt.infer_multisignal import load_multisignal_aux_gen
from src.ttt.infer_multisignal import load_multisignal_checkpoint_metadata
from src.ttt.infer_multisignal import load_multisignal_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
_logger = logging.getLogger(__name__)

DEFAULT_ABM_TTT_CANDIDATE_BUFFER_SIZE = 10


def _collect_episode_boundary_starts(
    loader: torch.utils.data.DataLoader,
) -> set[int]:
    """Returns global sample indices where a new episode begins."""
    dataset = getattr(loader, "dataset", None)
    cumulative = getattr(dataset, "_cumulative_samples", None)
    if cumulative is None:
        return set()
    return {int(value) for value in cumulative[:-1]}


def _serialize_metric(value: float) -> float | None:
    """Converts NaN metrics to JSON-friendly null values."""
    return None if math.isnan(value) else float(value)


def _safe_accuracy(
    y_true: list[int],
    y_pred: list[int],
) -> float | None:
    """Returns accuracy for non-empty label collections."""
    if not y_true:
        return None
    return float(compute_accuracy(y_true, y_pred))


def _compute_sha256(path: Path) -> str:
    """Computes the SHA256 hash of one file."""
    import hashlib

    hasher = hashlib.sha256()
    with open(path, "rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _validate_training_summary(
    checkpoint_path: str,
    aux_gen_path: str,
) -> str | None:
    """Validates the provided artifacts against an adjacent train_summary."""
    summary_path = Path(checkpoint_path).resolve().parents[1] / "train_summary.json"
    if not summary_path.is_file():
        return None

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("model_variant") != "deeplob_multi_aux":
        raise ValueError(
            f"Training summary {summary_path} is not for deeplob_multi_aux."
        )

    expected_checkpoint = summary.get("checkpoint_path")
    if expected_checkpoint is not None:
        if (summary_path.parent / expected_checkpoint).resolve() != Path(checkpoint_path).resolve():
            raise ValueError("checkpoint_path does not match train_summary.json.")

    expected_aux_gen = summary.get("aux_gen_path")
    if expected_aux_gen is not None:
        if (summary_path.parent / expected_aux_gen).resolve() != Path(aux_gen_path).resolve():
            raise ValueError("aux_gen_path does not match train_summary.json.")

    expected_sha = summary.get("checkpoint_sha256")
    if expected_sha is not None:
        actual_sha = _compute_sha256(Path(checkpoint_path))
        if actual_sha != expected_sha:
            raise ValueError("Checkpoint SHA256 does not match train_summary.json.")

    return str(summary_path)


def build_arg_parser() -> argparse.ArgumentParser:
    """Builds the CLI parser for ABM multi-signal TTT inference."""
    parser = argparse.ArgumentParser(
        description=(
            "Run plain or TTT inference on one ABM split with multi-signal "
            "microstructure pseudo-labels."
        )
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["plain", "detect_only", "ttt"],
        help="Inference mode.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to best_checkpoint.pt from train_abm_multisignal.py.",
    )
    parser.add_argument(
        "--aux-gen",
        required=True,
        help="Path to pickled MultiSignalAuxLabelGenerator (.pkl).",
    )
    parser.add_argument(
        "--abm-root",
        default=DEFAULT_ABM_ROOT,
        help="ABM dataset root directory.",
    )
    parser.add_argument(
        "--split-dir",
        required=True,
        help="ABM split directory name or absolute path.",
    )
    parser.add_argument(
        "--episodes",
        nargs="*",
        default=None,
        help="Explicit test episode names. Defaults to the test subset.",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Directory for output files.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=D.WINDOW,
        help="LOB window length.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=D.HORIZON,
        help="Forecast horizon.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Inference batch size. Must stay at 1 for streaming TTT.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=D.NUM_WORKERS,
        help="DataLoader worker count.",
    )
    parser.add_argument(
        "--volume-scale-k",
        type=float,
        default=DEFAULT_VOLUME_SCALE_K,
        help="Exponential volume compression constant.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--threshold-mode",
        default=D.TTT_THRESHOLD_MODE,
    )
    parser.add_argument(
        "--k-threshold",
        type=float,
        default=D.TTT_K_THRESHOLD,
    )
    parser.add_argument(
        "--quantile-p",
        type=float,
        default=D.TTT_QUANTILE_P,
    )
    parser.add_argument(
        "--release-k",
        type=float,
        default=D.TTT_RELEASE_K,
    )
    parser.add_argument(
        "--release-quantile-p",
        type=float,
        default=D.TTT_RELEASE_QUANTILE_P,
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=D.TTT_BUFFER_SIZE,
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=D.TTT_WARMUP_STEPS,
    )
    parser.add_argument(
        "--freeze-k",
        type=int,
        default=D.TTT_FREEZE_K,
    )
    parser.add_argument(
        "--confirm-steps",
        type=int,
        default=D.TTT_CONFIRM_STEPS,
    )
    parser.add_argument(
        "--recover-steps",
        type=int,
        default=D.TTT_RECOVER_STEPS,
    )
    parser.add_argument(
        "--candidate-buffer-size",
        type=int,
        default=DEFAULT_ABM_TTT_CANDIDATE_BUFFER_SIZE,
    )
    parser.add_argument(
        "--reanchor-blend",
        type=float,
        default=D.TTT_REANCHOR_BLEND,
    )
    parser.add_argument(
        "--reset-on-episode-boundary",
        action="store_true",
        help=(
            "Reset detector and adapter runtime state at ABM episode "
            "boundaries."
        ),
    )
    parser.add_argument(
        "--no-lr-gating",
        action="store_true",
        help="Disable z-score LR gating (use flat eta_base).",
    )
    parser.add_argument(
        "--eta-base",
        type=float,
        default=D.TTT_ETA_BASE,
    )
    parser.add_argument(
        "--eta-min",
        type=float,
        default=D.TTT_ETA_MIN,
    )
    parser.add_argument(
        "--task-bundle",
        default=None,
        choices=["legacy_vnext"],
        help=(
            "Optional task bundle override. Defaults to the serialized "
            "aux generator/checkpoint bundle."
        ),
    )
    parser.add_argument(
        "--adapt-target",
        default="bn_affine",
        choices=[
            "bn_affine",
            "bn_inception",
            "bn_aux_heads",
            "bn_inception_aux_heads",
        ],
    )
    parser.add_argument(
        "--adapt-steps",
        type=int,
        default=D.TTT_ADAPT_STEPS,
    )
    parser.add_argument(
        "--pullback-lambda",
        type=float,
        default=D.TTT_PULLBACK_LAMBDA,
    )
    parser.add_argument(
        "--optimizer-type",
        default=D.TTT_OPTIMIZER_TYPE,
        choices=["adam", "sgd"],
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=D.TTT_GRAD_CLIP,
    )
    parser.add_argument(
        "--eps-aux",
        type=float,
        default=D.TTT_EPS_AUX,
    )
    parser.add_argument(
        "--tau-kl",
        type=float,
        default=D.TTT_TAU_KL,
    )
    parser.add_argument(
        "--eps-margin",
        type=float,
        default=None,
        help="Margin tolerance (None = disabled).",
    )
    parser.add_argument(
        "--no-online-pullback",
        action="store_true",
        help="Disable online pullback anchor updates.",
    )
    parser.add_argument(
        "--gate-mode",
        default=D.TTT_GATE_MODE,
        choices=["legacy", "buffered_anticollapse"],
        help="Acceptance gate mode.",
    )
    parser.add_argument(
        "--gate-buffer-size",
        type=int,
        default=D.TTT_GATE_BUFFER_SIZE,
        help="Triggered-window buffer size for the buffered gate.",
    )
    parser.add_argument(
        "--high-confidence-threshold",
        type=float,
        default=D.TTT_HIGH_CONFIDENCE_THRESHOLD,
        help="Confidence threshold for argmax-preservation checks.",
    )
    parser.add_argument(
        "--dominant-share-tol",
        type=float,
        default=D.TTT_DOMINANT_SHARE_TOL,
        help="Allowed dominant-class share worsening.",
    )
    parser.add_argument(
        "--secondary-task-loss-tol",
        type=float,
        default=D.TTT_SECONDARY_TASK_LOSS_TOL,
        help="Allowed degradation for non-key bundle tasks.",
    )
    return parser


def run_inference(args: argparse.Namespace) -> dict[str, object]:
    """Runs one ABM inference job and writes result artifacts."""
    if args.batch_size != 1:
        raise ValueError(
            "infer_abm_multisignal_ttt requires --batch-size 1 for "
            "sequential TTT."
        )

    training_summary_path = _validate_training_summary(
        args.checkpoint,
        args.aux_gen,
    )

    split_dir = resolve_split_dir(args.abm_root, args.split_dir)
    episode_names = resolve_episode_names(
        split_dir=split_dir,
        subset="test",
        explicit_episode_names=args.episodes,
    )
    loader = build_abm_loader(
        split_dir=split_dir,
        episode_names=episode_names,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        window=args.window,
        horizon=args.horizon,
        volume_scale_k=args.volume_scale_k,
        return_micro_meta=True,
    )

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_metadata = load_multisignal_checkpoint_metadata(
        args.checkpoint,
        device,
    )
    _logger.info("Loading model from %s", args.checkpoint)
    model = load_multisignal_model(args.checkpoint, args.window, device)
    _logger.info("Loading MultiSignalAuxLabelGenerator from %s", args.aux_gen)
    aux_gen = load_multisignal_aux_gen(args.aux_gen)
    if args.task_bundle is not None and args.task_bundle != aux_gen.task_bundle_id:
        raise ValueError(
            "--task-bundle does not match the serialized aux generator."
        )
    if tuple(aux_gen.active_task_names) != tuple(
        checkpoint_metadata["active_task_names"]
    ):
        raise ValueError(
            "Checkpoint active_task_names do not match the aux generator."
        )
    active_task_names = aux_gen.active_task_names

    ttt = MultiSignalTTTInference(
        model=model,
        aux_gen=aux_gen,
        mode=args.mode,
        threshold_mode=args.threshold_mode,
        k_threshold=args.k_threshold,
        quantile_p=args.quantile_p,
        release_k=args.release_k,
        release_quantile_p=args.release_quantile_p,
        buffer_size=args.buffer_size,
        warmup_steps=args.warmup_steps,
        freeze_k=args.freeze_k,
        confirm_steps=args.confirm_steps,
        recover_steps=args.recover_steps,
        candidate_buffer_size=args.candidate_buffer_size,
        reanchor_blend=args.reanchor_blend,
        lr_gating_enabled=not args.no_lr_gating,
        eta_base=args.eta_base,
        eta_min=args.eta_min,
        adapt_target=args.adapt_target,
        adapt_steps=args.adapt_steps,
        pullback_lambda=args.pullback_lambda,
        optimizer_type=args.optimizer_type,
        grad_clip=args.grad_clip,
        eps_aux=args.eps_aux,
        tau_kl=args.tau_kl,
        eps_margin=args.eps_margin,
        online_pullback=not args.no_online_pullback,
        gate_mode=args.gate_mode,
        gate_buffer_size=args.gate_buffer_size,
        high_confidence_threshold=args.high_confidence_threshold,
        dominant_share_tol=args.dominant_share_tol,
        secondary_task_loss_tol=args.secondary_task_loss_tol,
        device=args.device,
    )

    results = []
    y_true: list[int] = []
    y_pred: list[int] = []
    main_errors: list[int] = []
    y_aux_true = {task_name: [] for task_name in active_task_names}
    y_aux_pred = {task_name: [] for task_name in active_task_names}
    per_task_losses = {task_name: [] for task_name in active_task_names}
    combined_losses: list[float] = []

    boundary_starts = _collect_episode_boundary_starts(loader)
    reset_on_episode_boundary = args.reset_on_episode_boundary
    for sample_index, (x, y_main, meta) in enumerate(loader):
        if (
            reset_on_episode_boundary
            and args.mode != "plain"
            and sample_index in boundary_starts
        ):
            ttt.reset_sequence_state()

        x_device = x.to(device)
        meta_device = meta.to(device)
        y_aux_tuple = aux_gen.generate(x, meta)
        with torch.no_grad():
            x_masked = aux_gen.generate_masked_input(x_device)
            logits_aux_list = model.forward_aux_only(x_masked)
        for task_name, labels, logits_aux in zip(
            active_task_names,
            y_aux_tuple,
            logits_aux_list,
        ):
            y_aux_true[task_name].append(int(labels.item()))
            y_aux_pred[task_name].append(int(logits_aux.argmax(dim=1).item()))

        result = ttt.process_window(x_device, meta_device)
        results.append(result)
        y_true.append(int(y_main.item()))
        y_pred.append(result.prediction)
        main_errors.append(int(result.prediction != int(y_main.item())))
        combined_losses.append(result.aux_loss)
        for task_name, task_loss in result.task_losses.items():
            per_task_losses[task_name].append(task_loss)

    if not y_true:
        raise ValueError("ABM inference loader yielded no samples.")

    results_path = out_dir / f"ttt_results_{args.mode}.json"
    results_path.write_text(
        json.dumps([asdict(result) for result in results], indent=2),
        encoding="utf-8",
    )

    stats = ttt.get_stats()
    stats_path = out_dir / f"ttt_stats_{args.mode}.json"
    stats_path.write_text(
        json.dumps(stats, indent=2),
        encoding="utf-8",
    )

    validation_stats = collect_validation_stats(split_dir, episode_names)
    task_metrics = build_task_metric_template(active_task_names)
    for task_name in active_task_names:
        task_metrics[task_name]["spearman_loss_main_error"] = _serialize_metric(
            compute_spearman_correlation(per_task_losses[task_name], main_errors)
        )
        task_metrics[task_name]["aux_accuracy"] = _safe_accuracy(
            y_aux_true[task_name],
            y_aux_pred[task_name],
        )

    flat_task_metrics: dict[str, float | None] = {}
    for task_name in KNOWN_TASK_NAMES:
        task_metric = task_metrics.get(task_name)
        flat_task_metrics[f"spearman_{task_name}_loss_main_error"] = (
            None
            if task_metric is None
            else task_metric["spearman_loss_main_error"]
        )
        flat_task_metrics[f"aux_accuracy_{task_name}"] = (
            None if task_metric is None else task_metric["aux_accuracy"]
        )

    metrics = {
        "model_variant": "deeplob_multi_aux",
        "accuracy": compute_accuracy(y_true, y_pred),
        "macro_f1": compute_macro_f1(y_true, y_pred),
        "spearman_main_aux_label": _serialize_metric(
            compute_spearman_correlation(y_true, y_aux_true["ofi"])
            if "ofi" in y_aux_true
            else float("nan")
        ),
        "spearman_multisignal_loss_main_error": _serialize_metric(
            compute_spearman_correlation(combined_losses, main_errors)
        ),
        "spearman_aux_loss_main_error": _serialize_metric(
            compute_spearman_correlation(combined_losses, main_errors)
        ),
        "task_bundle_id": aux_gen.task_bundle_id,
        "active_task_names": list(active_task_names),
        "n_aux_tasks": aux_gen.n_aux_tasks,
        "task_metrics": task_metrics,
        "n_windows": len(results),
        "episodes": episode_names,
        "split_dir": str(split_dir),
        "regime": infer_regime_name(split_dir),
        "experiment_id": infer_experiment_id(out_dir),
        "checkpoint_path": args.checkpoint,
        "aux_gen_path": args.aux_gen,
        "mode": args.mode,
        "adapt_target": args.adapt_target,
        "gate_mode": args.gate_mode,
        "reset_on_episode_boundary": reset_on_episode_boundary,
        "n_sequence_resets": stats.get("n_sequence_resets", 0),
        "results_path": str(results_path),
        "stats_path": str(stats_path),
        "training_summary_path": training_summary_path,
        **flat_task_metrics,
        **validation_stats,
    }
    dump_json(out_dir / "metrics.json", metrics)
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = build_arg_parser().parse_args(argv)
    run_inference(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
