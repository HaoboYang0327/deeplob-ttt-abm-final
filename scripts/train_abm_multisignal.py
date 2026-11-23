"""Train the ABM multi-signal DeepLOB baseline."""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path
import pickle
import random
from typing import Sequence

import numpy as np
import torch

from scripts.abm_common import DEFAULT_ABM_ROOT
from scripts.abm_common import DEFAULT_VOLUME_SCALE_K
from scripts.abm_common import build_abm_loader
from scripts.abm_common import collect_validation_stats
from scripts.abm_common import dump_json
from scripts.abm_common import list_episode_names
from scripts.abm_common import resolve_episode_names
from scripts.abm_common import resolve_split_dir
from src.config import defaults as D
from src.models.combined import DeepLobWithMultiAux
from src.training.multi_signal_bundle import DEFAULT_TASK_BUNDLE_ID
from src.training.multi_signal_bundle import LEGACY_TASK_NAMES
from src.training.multi_signal_bundle import get_task_bundle
from src.training.multi_signal_aux_label import MultiSignalAuxLabelGenerator
from src.training.trainer import MultiSignalTrainer


DEFAULT_OUTPUT_ROOT = (
    str(Path(__file__).resolve().parents[1] / "new_results/seed_1337")
)


def build_arg_parser() -> argparse.ArgumentParser:
    """Builds the CLI parser for ABM multi-signal training."""
    parser = argparse.ArgumentParser(
        description="Train the ABM multi-signal DeepLOB baseline.",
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
        "--train-episodes",
        nargs="*",
        default=None,
        help="Explicit train episode names. Defaults to the train subset.",
    )
    parser.add_argument(
        "--val-episodes",
        nargs="*",
        default=None,
        help="Explicit val episode names. Defaults to the val subset.",
    )
    parser.add_argument(
        "--out-dir",
        default=DEFAULT_OUTPUT_ROOT,
        help="Output directory for checkpoints and metadata.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=D.BATCH_SIZE,
        help="Training batch size.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=D.LEARNING_RATE,
        help="Adam learning rate.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=D.WEIGHT_DECAY,
        help="Adam weight decay.",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=D.MAX_EPOCHS,
        help="Maximum number of training epochs.",
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=D.EARLY_STOP_PATIENCE,
        help="Early stopping patience.",
    )
    parser.add_argument(
        "--lr-reduce-factor",
        type=float,
        default=D.LR_REDUCE_FACTOR,
        help="ReduceLROnPlateau factor.",
    )
    parser.add_argument(
        "--lr-reduce-patience",
        type=int,
        default=D.LR_REDUCE_PATIENCE,
        help="ReduceLROnPlateau patience.",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=D.GRAD_CLIP_MAX_NORM,
        help="Gradient clip norm.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=D.WINDOW,
        help="Input window length.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=D.HORIZON,
        help="Primary label horizon.",
    )
    parser.add_argument(
        "--prefix-len",
        type=int,
        default=D.MULTI_SIGNAL_PREFIX_LEN,
        help="Prefix length retained in the masked auxiliary view.",
    )
    parser.add_argument(
        "--ofi-mode",
        default=D.OFI_MODE,
        choices=["cumulative", "tail_cumulative"],
        help="OFI aggregation mode for the suffix-only pseudo-label.",
    )
    parser.add_argument(
        "--ofi-tail-len",
        type=int,
        default=D.OFI_TAIL_LEN,
        help="Tail length when --ofi-mode tail_cumulative is used.",
    )
    parser.add_argument(
        "--ofi-neutral-quantile",
        type=float,
        default=D.OFI_NEUTRAL_QUANTILE,
        help="Quantile used to fit the OFI neutral threshold.",
    )
    parser.add_argument(
        "--volume-scale-k",
        type=float,
        default=DEFAULT_VOLUME_SCALE_K,
        help="Exponential volume compression constant.",
    )
    parser.add_argument(
        "--depletion-neutral-quantile",
        type=float,
        default=D.MULTI_SIGNAL_DEPLETION_NEUTRAL_QUANTILE,
        help="Quantile used to fit the depletion neutral threshold.",
    )
    parser.add_argument(
        "--quote-revision-neutral-quantile",
        type=float,
        default=D.MULTI_SIGNAL_QUOTE_REVISION_NEUTRAL_QUANTILE,
        help="Quantile used to fit the quote-revision neutral threshold.",
    )
    parser.add_argument(
        "--pressure-persistence-threshold",
        type=float,
        default=D.MULTI_SIGNAL_PRESSURE_PERSISTENCE_THRESHOLD,
        help="Neutral band for pressure persistence.",
    )
    parser.add_argument(
        "--task-bundle",
        default=DEFAULT_TASK_BUNDLE_ID,
        choices=["legacy_vnext"],
        help="Auxiliary-task bundle to train and serialize.",
    )
    parser.add_argument(
        "--lambda-aux",
        nargs="*",
        type=float,
        default=None,
        metavar="WEIGHT",
        help=(
            "Optional per-task loss weights in active task order. "
            "Defaults to the selected bundle weights."
        ),
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=D.NUM_WORKERS,
        help="DataLoader worker count.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help='Device string such as "cpu" or "cuda:0".',
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Optional checkpoint used to initialize model weights.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="Fixed random seed used for the locked batch.",
    )
    return parser


def _set_global_seed(seed: int) -> None:
    """Sets Python, NumPy, and PyTorch RNG seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _compute_sha256(path: Path) -> str:
    """Computes the SHA256 hash of one file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _build_model(
    window: int,
    n_aux_tasks: int,
) -> DeepLobWithMultiAux:
    """Builds the multi-signal DeepLOB model."""
    return DeepLobWithMultiAux(
        window=window,
        n_features=D.N_FEATURES,
        cnn_channels=D.CNN_CHANNELS,
        inception_out_channels=D.INCEPTION_OUT_CHANNELS,
        lstm_hidden=D.LSTM_HIDDEN,
        lstm_layers=D.LSTM_LAYERS,
        leaky_slope=D.LEAKY_RELU_SLOPE,
        n_classes_main=D.N_CLASSES_MAIN,
        n_classes_aux=D.N_CLASSES_AUX,
        n_aux_tasks=n_aux_tasks,
    )


def _infer_checkpoint_task_names(checkpoint: dict[str, object]) -> tuple[str, ...]:
    """Infers active task names from checkpoint metadata or aux-head count."""
    active_task_names = checkpoint.get("active_task_names")
    if isinstance(active_task_names, list) and all(
        isinstance(task_name, str) for task_name in active_task_names
    ):
        return tuple(active_task_names)

    state_dict = checkpoint.get("model_state_dict", checkpoint)
    if not isinstance(state_dict, dict):
        return LEGACY_TASK_NAMES

    aux_indices = set()
    for key in state_dict:
        if not isinstance(key, str):
            continue
        if not key.startswith("aux_heads."):
            continue
        parts = key.split(".")
        if len(parts) < 2 or not parts[1].isdigit():
            continue
        aux_indices.add(int(parts[1]))

    if aux_indices:
        n_aux_tasks = max(aux_indices) + 1
        return LEGACY_TASK_NAMES[:n_aux_tasks]
    return LEGACY_TASK_NAMES


def _load_resume_weights(
    model: DeepLobWithMultiAux,
    resume_path: str,
    device: str,
    target_task_names: tuple[str, ...],
) -> dict[str, object]:
    """Loads compatible weights from a single- or multi-aux checkpoint."""
    checkpoint = torch.load(resume_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    source_task_names = _infer_checkpoint_task_names(checkpoint)

    model_state = model.state_dict()
    loaded_keys: list[str] = []
    for key, value in state_dict.items():
        if key in model_state and model_state[key].shape == value.shape:
            model_state[key] = value
            loaded_keys.append(key)
            continue
        if key.startswith("aux_head."):
            suffix = key.removeprefix("aux_head.")
            target_key = f"aux_heads.0.{suffix}"
            if (
                target_key in model_state
                and model_state[target_key].shape == value.shape
            ):
                model_state[target_key] = value
                loaded_keys.append(target_key)
            continue
        if key.startswith("aux_heads."):
            parts = key.split(".")
            if len(parts) < 3 or not parts[1].isdigit():
                continue
            source_index = int(parts[1])
            if source_index >= len(source_task_names):
                continue
            source_task_name = source_task_names[source_index]
            if source_task_name not in target_task_names:
                continue
            target_index = target_task_names.index(source_task_name)
            target_key = ".".join(
                ["aux_heads", str(target_index), *parts[2:]]
            )
            if (
                target_key in model_state
                and model_state[target_key].shape == value.shape
            ):
                model_state[target_key] = value
                loaded_keys.append(target_key)

    if not loaded_keys:
        raise ValueError(
            f"No compatible weights could be loaded from {resume_path}."
        )

    model.load_state_dict(model_state)
    return {
        "resume_path": resume_path,
        "loaded_key_count": len(loaded_keys),
        "loaded_keys_preview": loaded_keys[:10],
        "source_active_task_names": list(source_task_names),
        "target_active_task_names": list(target_task_names),
    }


def _collect_locked_split_metadata(
    abm_root: str,
    window: int,
    horizon: int,
    volume_scale_k: float,
    num_workers: int,
) -> dict[str, dict[str, object]]:
    """Collects episode lists and window counts for ABM test splits."""
    split_metadata: dict[str, dict[str, object]] = {}
    for split_name in ("test_r0", "test_r1", "test_r2", "test_r3"):
        try:
            split_dir = resolve_split_dir(abm_root, split_name)
        except FileNotFoundError:
            continue
        try:
            episodes = resolve_episode_names(
                split_dir=split_dir,
                subset="test",
                explicit_episode_names=None,
            )
        except ValueError:
            episodes = list_episode_names(split_dir)
        loader = build_abm_loader(
            split_dir=split_dir,
            episode_names=episodes,
            batch_size=1,
            shuffle=False,
            num_workers=num_workers,
            window=window,
            horizon=horizon,
            volume_scale_k=volume_scale_k,
        )
        split_metadata[split_name] = {
            "episodes": episodes,
            "n_windows": len(loader.dataset),
        }
    return split_metadata


def _collect_cross_regime_audit(
    abm_root: str,
    aux_gen: MultiSignalAuxLabelGenerator,
    batch_size: int,
    num_workers: int,
    window: int,
    horizon: int,
    volume_scale_k: float,
) -> dict[str, object]:
    """Audits label balance on every available ABM regime split."""
    audit: dict[str, object] = {}
    for split_name in ("test_r0", "test_r1", "test_r2", "test_r3"):
        try:
            split_dir = resolve_split_dir(abm_root, split_name)
            episodes = resolve_episode_names(
                split_dir=split_dir,
                subset="test",
                explicit_episode_names=None,
            )
        except (FileNotFoundError, ValueError):
            continue

        loader = build_abm_loader(
            split_dir=split_dir,
            episode_names=episodes,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            window=window,
            horizon=horizon,
            volume_scale_k=volume_scale_k,
            return_micro_meta=True,
        )
        audit[split_name] = aux_gen.audit_loader(loader)
    return audit


def _evaluate_cross_regime_audit(
    audit: dict[str, object],
) -> dict[str, object]:
    """Returns hard and soft audit findings for the fitted aux tasks."""
    hard_errors: list[str] = []
    soft_warnings: list[str] = []
    fractions_by_task: dict[str, list[np.ndarray]] = {}

    for split_name, split_summary in audit.items():
        if not isinstance(split_summary, dict):
            continue
        for task_name, task_summary in split_summary.items():
            if task_name == "n_samples" or not isinstance(task_summary, dict):
                continue
            fractions = np.asarray(
                task_summary.get("fractions", [0.0, 0.0, 0.0]),
                dtype=np.float64,
            )
            fractions_by_task.setdefault(task_name, []).append(fractions)
            for class_index, fraction in enumerate(fractions.tolist()):
                if fraction < 0.10:
                    hard_errors.append(
                        f"{split_name}/{task_name}: class {class_index} "
                        f"fraction {fraction:.4f} is below 0.10."
                    )
            if fractions[1] > 0.60:
                soft_warnings.append(
                    f"{split_name}/{task_name}: neutral fraction "
                    f"{fractions[1]:.4f} exceeds 0.60."
                )

    for task_name, fractions_list in fractions_by_task.items():
        if len(fractions_list) < 2:
            continue
        first = fractions_list[0]
        if all(np.allclose(first, current) for current in fractions_list[1:]):
            soft_warnings.append(
                f"{task_name}: class fractions are identical across the "
                "available audit regimes."
            )

    return {
        "passed": not hard_errors,
        "hard_errors": hard_errors,
        "soft_warnings": soft_warnings,
    }


def run_training(args: argparse.Namespace) -> dict[str, float]:
    """Runs ABM multi-signal training and writes metadata artifacts."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    _set_global_seed(args.seed)
    task_bundle = get_task_bundle(args.task_bundle)
    lambda_aux = (
        tuple(float(value) for value in args.lambda_aux)
        if args.lambda_aux is not None
        else task_bundle.loss_weights
    )
    if len(lambda_aux) != task_bundle.n_aux_tasks:
        raise ValueError(
            "lambda_aux length must match the selected task bundle."
        )

    split_dir = resolve_split_dir(args.abm_root, args.split_dir)
    train_episodes = resolve_episode_names(
        split_dir=split_dir,
        subset="train",
        explicit_episode_names=args.train_episodes,
    )
    val_episodes = resolve_episode_names(
        split_dir=split_dir,
        subset="val",
        explicit_episode_names=args.val_episodes,
    )

    logging.getLogger(__name__).info(
        "Resolved ABM split %s with %d train and %d val episodes.",
        split_dir,
        len(train_episodes),
        len(val_episodes),
    )

    train_loader = build_abm_loader(
        split_dir=split_dir,
        episode_names=train_episodes,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        window=args.window,
        horizon=args.horizon,
        volume_scale_k=args.volume_scale_k,
        return_micro_meta=True,
    )
    val_loader = build_abm_loader(
        split_dir=split_dir,
        episode_names=val_episodes,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        window=args.window,
        horizon=args.horizon,
        volume_scale_k=args.volume_scale_k,
        return_micro_meta=True,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    aux_gen = MultiSignalAuxLabelGenerator(
        prefix_len=args.prefix_len,
        ofi_mode=args.ofi_mode,
        ofi_tail_len=args.ofi_tail_len,
        ofi_neutral_quantile=args.ofi_neutral_quantile,
        volume_scale_k=args.volume_scale_k,
        depletion_neutral_quantile=args.depletion_neutral_quantile,
        quote_revision_neutral_quantile=args.quote_revision_neutral_quantile,
        pressure_persistence_threshold=args.pressure_persistence_threshold,
        task_bundle_id=task_bundle.bundle_id,
    )
    aux_gen.fit(train_loader)
    train_label_audit = aux_gen.audit_loader(train_loader)
    val_label_audit = aux_gen.audit_loader(val_loader)
    train_validation = collect_validation_stats(split_dir, train_episodes)
    val_validation = collect_validation_stats(split_dir, val_episodes)
    locked_test_splits = _collect_locked_split_metadata(
        abm_root=args.abm_root,
        window=args.window,
        horizon=args.horizon,
        volume_scale_k=args.volume_scale_k,
        num_workers=args.num_workers,
    )
    cross_regime_audit = _collect_cross_regime_audit(
        abm_root=args.abm_root,
        aux_gen=aux_gen,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        window=args.window,
        horizon=args.horizon,
        volume_scale_k=args.volume_scale_k,
    )
    audit_checks = _evaluate_cross_regime_audit(cross_regime_audit)

    summary_payload: dict[str, object] = {
        "model_variant": "deeplob_multi_aux",
        "split_dir": str(split_dir),
        "train_episodes": train_episodes,
        "val_episodes": val_episodes,
        "seed": args.seed,
        "resume": {"resume_path": args.resume} if args.resume else None,
        "volume_scale_k": args.volume_scale_k,
        "aux_gen_config": aux_gen.get_config(),
        "task_bundle_id": task_bundle.bundle_id,
        "active_task_names": list(aux_gen.active_task_names),
        "key_task_names": list(aux_gen.key_task_names),
        "n_aux_tasks": aux_gen.n_aux_tasks,
        "lambda_aux": [float(value) for value in lambda_aux],
        "train_label_audit": train_label_audit,
        "val_label_audit": val_label_audit,
        "cross_regime_label_audit": cross_regime_audit,
        "cross_regime_label_audit_checks": audit_checks,
        "locked_test_splits": locked_test_splits,
        "train_validation_passed_episode_count": train_validation[
            "validation_passed_episode_count"
        ],
        "train_total_episode_count": train_validation[
            "total_episode_count"
        ],
        "val_validation_passed_episode_count": val_validation[
            "validation_passed_episode_count"
        ],
        "val_total_episode_count": val_validation[
            "total_episode_count"
        ],
    }

    logger = logging.getLogger(__name__)
    for warning_message in audit_checks["soft_warnings"]:
        logger.warning("Aux audit warning: %s", warning_message)

    if not audit_checks["passed"]:
        dump_json(out_dir / "train_summary.json", summary_payload)
        raise ValueError(
            "Cross-regime label audit failed: "
            + "; ".join(audit_checks["hard_errors"])
        )

    model = _build_model(
        args.window,
        n_aux_tasks=task_bundle.n_aux_tasks,
    ).to(torch.device(args.device))
    resume_metadata: dict[str, object] | None = None
    if args.resume is not None:
        resume_metadata = _load_resume_weights(
            model,
            args.resume,
            args.device,
            target_task_names=aux_gen.active_task_names,
        )
        logger.info(
            "Loaded %d compatible tensors from %s",
            resume_metadata["loaded_key_count"],
            args.resume,
        )
        summary_payload["resume"] = resume_metadata

    trainer = MultiSignalTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        aux_gen=aux_gen,
        checkpoint_dir=str(out_dir / "checkpoints"),
        lr=args.lr,
        weight_decay=args.weight_decay,
        lambda_aux=lambda_aux,
        max_epochs=args.max_epochs,
        early_stop_patience=args.early_stop_patience,
        lr_reduce_factor=args.lr_reduce_factor,
        lr_reduce_patience=args.lr_reduce_patience,
        grad_clip_max_norm=args.grad_clip,
        device=args.device,
    )
    results = trainer.run()

    checkpoint_path = out_dir / "checkpoints" / "best_checkpoint.pt"
    checkpoint_sha256 = _compute_sha256(checkpoint_path)
    aux_gen_path = out_dir / "multisignal_aux_gen.pkl"
    with open(aux_gen_path, "wb") as file_handle:
        pickle.dump(aux_gen, file_handle)

    dump_json(
        out_dir / "train_summary.json",
        {
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha256,
            "aux_gen_path": str(aux_gen_path),
            **summary_payload,
            **results,
        },
    )
    return results


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = build_arg_parser().parse_args(argv)
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
