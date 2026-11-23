"""Multi-signal test-time training inference for ABM experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
import pickle
from typing import Literal, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import defaults as D
from src.models.combined import DeepLobWithMultiAux
from src.training.multi_signal_bundle import DEFAULT_TASK_BUNDLE_ID
from src.training.multi_signal_bundle import LEGACY_TASK_NAMES
from src.training.multi_signal_bundle import find_task_bundle_id
from src.training.multi_signal_aux_label import MultiSignalAuxLabelGenerator
from src.ttt.lr_gating import GatingResult, LRGating
from src.ttt.multi_signal_adapter import MultiSignalAdaptationResult
from src.ttt.multi_signal_adapter import MultiSignalAdapter
from src.ttt.multi_signal_adapter import compute_multisignal_losses
from src.ttt.shift_detection import (
    ShiftDetectionResult,
    ShiftDetector,
    ShiftOutcomeUpdate,
)


InferenceMode = Literal["plain", "detect_only", "ttt"]


@dataclass
class MultiSignalTTTSampleResult:
    """Per-window result from the multi-signal TTT inference pipeline."""

    sample_idx: int
    prediction: int
    probabilities: list[float]
    aux_loss: float
    task_bundle_id: str
    active_task_names: list[str]
    task_losses: dict[str, float] = field(default_factory=dict)
    aux_loss_ofi: float | None = None
    aux_loss_depletion: float | None = None
    aux_loss_quote_revision: float | None = None
    aux_loss_pressure_persistence: float | None = None
    aux_loss_ofi_acceleration: float | None = None
    z_score: float = 0.0
    rolling_mean: float = 0.0
    rolling_std: float = 0.0
    is_shifted: bool = False
    trigger_onset_event: bool = False
    detector_state: str = "normal"
    eta_t: float = 0.0
    adapted: bool = False
    accepted_update: bool = False
    rolled_back: bool = False
    loss_before: float = 0.0
    loss_after: float = 0.0
    loss_reduction: float = 0.0
    kl_post_pre: float = 0.0
    margin_before: float = 0.0
    margin_after: float = 0.0
    delta_margin: float = 0.0
    accept_aux: bool = False
    accept_kl: bool = False
    accept_margin: bool = False
    accept_high_confidence: bool = False
    accept_prediction_balance: bool = False
    accept_secondary_tasks: bool = False
    gate_mode: str = "legacy"
    buffered_task_losses_before: dict[str, float] = field(default_factory=dict)
    buffered_task_losses_after: dict[str, float] = field(default_factory=dict)
    key_task_loss_before: float = 0.0
    key_task_loss_after: float = 0.0
    dominant_class_before: int = -1
    dominant_class_after: int = -1
    dominant_share_before: float = 0.0
    dominant_share_after: float = 0.0
    dominant_share_delta: float = 0.0
    high_confidence_count: int = 0
    high_confidence_flip_count: int = 0
    prediction_histogram_before: dict[str, int] = field(default_factory=dict)
    prediction_histogram_after: dict[str, int] = field(default_factory=dict)
    prediction_histogram_l1_drift: float = 0.0
    rejected_criteria: list[str] = field(default_factory=list)
    baseline_reanchored: bool = False
    candidate_admitted: bool = False


def _infer_checkpoint_metadata(
    checkpoint: dict[str, object],
) -> dict[str, object]:
    """Infers task metadata from a checkpoint payload."""
    active_task_names = checkpoint.get("active_task_names")
    if isinstance(active_task_names, list) and all(
        isinstance(task_name, str) for task_name in active_task_names
    ):
        stable_task_names = tuple(active_task_names)
    else:
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        if not isinstance(state_dict, dict):
            stable_task_names = LEGACY_TASK_NAMES
        else:
            aux_indices = set()
            for key in state_dict:
                if not isinstance(key, str) or not key.startswith("aux_heads."):
                    continue
                parts = key.split(".")
                if len(parts) < 2 or not parts[1].isdigit():
                    continue
                aux_indices.add(int(parts[1]))
            if aux_indices:
                stable_task_names = LEGACY_TASK_NAMES[: max(aux_indices) + 1]
            else:
                stable_task_names = LEGACY_TASK_NAMES

    task_bundle_id = checkpoint.get("task_bundle_id")
    if not isinstance(task_bundle_id, str):
        task_bundle_id = (
            find_task_bundle_id(stable_task_names) or DEFAULT_TASK_BUNDLE_ID
        )

    n_aux_tasks = checkpoint.get("n_aux_tasks")
    if not isinstance(n_aux_tasks, int):
        n_aux_tasks = len(stable_task_names)

    return {
        "task_bundle_id": task_bundle_id,
        "active_task_names": stable_task_names,
        "n_aux_tasks": n_aux_tasks,
    }


def load_multisignal_checkpoint_metadata(
    checkpoint_path: str,
    device: torch.device,
) -> dict[str, object]:
    """Loads task metadata from a multi-signal checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    metadata = _infer_checkpoint_metadata(checkpoint)
    metadata["checkpoint"] = checkpoint
    return metadata


class MultiSignalTTTInference:
    """Orchestrates multi-signal TTT inference over a stream of windows."""

    def __init__(
        self,
        model: DeepLobWithMultiAux,
        aux_gen: MultiSignalAuxLabelGenerator,
        mode: InferenceMode = "ttt",
        threshold_mode: str = D.TTT_THRESHOLD_MODE,
        k_threshold: float = D.TTT_K_THRESHOLD,
        quantile_p: float = D.TTT_QUANTILE_P,
        release_k: float = D.TTT_RELEASE_K,
        release_quantile_p: float = D.TTT_RELEASE_QUANTILE_P,
        buffer_size: int = D.TTT_BUFFER_SIZE,
        warmup_steps: int = D.TTT_WARMUP_STEPS,
        freeze_k: int = D.TTT_FREEZE_K,
        confirm_steps: int = D.TTT_CONFIRM_STEPS,
        recover_steps: int = D.TTT_RECOVER_STEPS,
        candidate_buffer_size: int = D.TTT_CANDIDATE_BUFFER_SIZE,
        reanchor_blend: float = D.TTT_REANCHOR_BLEND,
        lr_gating_enabled: bool = D.TTT_LR_GATING_ENABLED,
        eta_base: float = D.TTT_ETA_BASE,
        eta_min: float = D.TTT_ETA_MIN,
        adapt_target: str = "bn_affine",
        adapt_steps: int = D.TTT_ADAPT_STEPS,
        pullback_lambda: float = D.TTT_PULLBACK_LAMBDA,
        optimizer_type: str = D.TTT_OPTIMIZER_TYPE,
        grad_clip: Optional[float] = D.TTT_GRAD_CLIP,
        eps_aux: float = D.TTT_EPS_AUX,
        tau_kl: Optional[float] = D.TTT_TAU_KL,
        eps_margin: Optional[float] = D.TTT_EPS_MARGIN,
        online_pullback: bool = D.TTT_ONLINE_PULLBACK,
        aux_weights: tuple[float, ...] | None = None,
        gate_mode: str = D.TTT_GATE_MODE,
        gate_buffer_size: int = D.TTT_GATE_BUFFER_SIZE,
        high_confidence_threshold: float = D.TTT_HIGH_CONFIDENCE_THRESHOLD,
        dominant_share_tol: float = D.TTT_DOMINANT_SHARE_TOL,
        secondary_task_loss_tol: float = D.TTT_SECONDARY_TASK_LOSS_TOL,
        device: str = "cpu",
    ) -> None:
        self._device = torch.device(device)
        self._model = model.to(self._device)
        self._model.eval()
        for parameter in self._model.parameters():
            parameter.requires_grad_(False)

        self._aux_gen = aux_gen
        self._mode = mode
        self._ce = torch.nn.CrossEntropyLoss()
        self._task_names = self._aux_gen.active_task_names
        self._task_bundle_id = self._aux_gen.task_bundle_id
        self._aux_weights = aux_weights or self._aux_gen.default_loss_weights
        self._gate_mode = gate_mode

        self._shift_detector = ShiftDetector(
            threshold_mode=threshold_mode,  # type: ignore[arg-type]
            k_threshold=k_threshold,
            quantile_p=quantile_p,
            buffer_size=buffer_size,
            warmup_steps=warmup_steps,
            epsilon=1e-6,
            freeze_k=freeze_k,
            release_k=release_k,
            release_quantile_p=release_quantile_p,
            confirm_steps=confirm_steps,
            recover_steps=recover_steps,
            candidate_buffer_size=candidate_buffer_size,
            reanchor_blend=reanchor_blend,
        )
        self._lr_gating = LRGating(
            eta_base=eta_base,
            eta_min=eta_min,
            k_threshold=k_threshold,
            enabled=lr_gating_enabled,
        )
        self._adapter: Optional[MultiSignalAdapter] = None
        if mode == "ttt":
            self._adapter = MultiSignalAdapter(
                model=self._model,
                aux_gen=aux_gen,
                adapt_target=adapt_target,
                adapt_steps=adapt_steps,
                pullback_lambda=pullback_lambda,
                optimizer_type=optimizer_type,  # type: ignore[arg-type]
                grad_clip=grad_clip,
                eps_aux=eps_aux,
                tau_kl=tau_kl,
                eps_margin=eps_margin,
                online_pullback=online_pullback,
                aux_weights=self._aux_weights,
                gate_mode=gate_mode,  # type: ignore[arg-type]
                gate_buffer_size=gate_buffer_size,
                high_confidence_threshold=high_confidence_threshold,
                dominant_share_tol=dominant_share_tol,
                secondary_task_loss_tol=secondary_task_loss_tol,
                device=device,
            )

        self._results: list[MultiSignalTTTSampleResult] = []
        self._sample_idx = 0
        self._n_sequence_resets = 0

    def _build_flat_task_losses(
        self,
        task_losses: dict[str, float],
    ) -> dict[str, float | None]:
        """Builds backward-compatible flat task-loss fields."""
        return {
            "aux_loss_ofi": task_losses.get("ofi"),
            "aux_loss_depletion": task_losses.get("depletion"),
            "aux_loss_quote_revision": task_losses.get("quote_revision"),
            "aux_loss_pressure_persistence": task_losses.get(
                "pressure_persistence"
            ),
            "aux_loss_ofi_acceleration": task_losses.get("ofi_acceleration"),
        }

    def _compute_multisignal_aux_loss(
        self,
        x: torch.Tensor,
        meta: torch.Tensor,
    ) -> tuple[float, dict[str, float]]:
        """Returns the combined and per-task auxiliary losses."""
        y_aux_tuple = tuple(
            label.to(self._device)
            for label in self._aux_gen.generate(x, meta)
        )
        x_masked = self._aux_gen.generate_masked_input(x)
        with torch.no_grad():
            logits_aux_list = self._model.forward_aux_only(x_masked)
            total_loss, per_task_losses = compute_multisignal_losses(
                self._ce,
                logits_aux_list,
                y_aux_tuple,
                self._aux_weights,
            )
        task_losses = {
            task_name: float(loss.item())
            for task_name, loss in zip(self._task_names, per_task_losses)
        }
        return float(total_loss.item()), task_losses

    def _forward_main(self, x: torch.Tensor) -> tuple[int, list[float]]:
        """Runs the main-head forward pass and returns prediction + probs."""
        with torch.no_grad():
            logits_main, _ = self._model(x)
        probabilities = F.softmax(logits_main, dim=-1)
        prediction = int(probabilities.argmax(dim=-1)[0].item())
        return prediction, probabilities[0].cpu().tolist()

    def _plain_result(
        self,
        pred: int,
        probs: list[float],
        aux_loss: float,
        task_losses: dict[str, float],
    ) -> MultiSignalTTTSampleResult:
        """Builds a result entry for plain mode."""
        idx = self._sample_idx
        self._sample_idx += 1
        return MultiSignalTTTSampleResult(
            sample_idx=idx,
            prediction=pred,
            probabilities=probs,
            aux_loss=aux_loss,
            task_bundle_id=self._task_bundle_id,
            active_task_names=list(self._task_names),
            task_losses=task_losses,
            gate_mode=self._gate_mode,
            **self._build_flat_task_losses(task_losses),
        )

    def _build_result(
        self,
        pred: int,
        probs: list[float],
        aux_loss: float,
        task_losses: dict[str, float],
        det: ShiftDetectionResult,
        gate: GatingResult,
        ar: Optional[MultiSignalAdaptationResult],
        su: ShiftOutcomeUpdate,
    ) -> MultiSignalTTTSampleResult:
        """Assembles a full per-window result."""
        idx = self._sample_idx
        self._sample_idx += 1
        return MultiSignalTTTSampleResult(
            sample_idx=idx,
            prediction=pred,
            probabilities=probs,
            aux_loss=aux_loss,
            task_bundle_id=self._task_bundle_id,
            active_task_names=list(self._task_names),
            task_losses=task_losses,
            z_score=det.z_score,
            rolling_mean=det.rolling_mean,
            rolling_std=det.rolling_std,
            is_shifted=det.is_shifted,
            trigger_onset_event=det.trigger_onset_event,
            detector_state=det.detector_state,
            eta_t=gate.eta,
            adapted=ar is not None and ar.n_steps > 0,
            accepted_update=ar.accepted_update if ar else False,
            rolled_back=ar.rolled_back if ar else False,
            loss_before=ar.loss_before if ar else 0.0,
            loss_after=ar.loss_after if ar else 0.0,
            loss_reduction=ar.loss_reduction if ar else 0.0,
            kl_post_pre=ar.kl_post_pre if ar else 0.0,
            margin_before=ar.margin_before if ar else 0.0,
            margin_after=ar.margin_after if ar else 0.0,
            delta_margin=ar.delta_margin if ar else 0.0,
            accept_aux=ar.accept_aux if ar else False,
            accept_kl=ar.accept_kl if ar else False,
            accept_margin=ar.accept_margin if ar else False,
            accept_high_confidence=(
                ar.accept_high_confidence if ar else False
            ),
            accept_prediction_balance=(
                ar.accept_prediction_balance if ar else False
            ),
            accept_secondary_tasks=(
                ar.accept_secondary_tasks if ar else False
            ),
            gate_mode=ar.gate_mode if ar else self._gate_mode,
            buffered_task_losses_before=(
                ar.buffered_task_losses_before if ar else {}
            ),
            buffered_task_losses_after=(
                ar.buffered_task_losses_after if ar else {}
            ),
            key_task_loss_before=ar.key_task_loss_before if ar else 0.0,
            key_task_loss_after=ar.key_task_loss_after if ar else 0.0,
            dominant_class_before=ar.dominant_class_before if ar else -1,
            dominant_class_after=ar.dominant_class_after if ar else -1,
            dominant_share_before=ar.dominant_share_before if ar else 0.0,
            dominant_share_after=ar.dominant_share_after if ar else 0.0,
            dominant_share_delta=ar.dominant_share_delta if ar else 0.0,
            high_confidence_count=ar.high_confidence_count if ar else 0,
            high_confidence_flip_count=(
                ar.high_confidence_flip_count if ar else 0
            ),
            prediction_histogram_before=(
                ar.prediction_histogram_before if ar else {}
            ),
            prediction_histogram_after=(
                ar.prediction_histogram_after if ar else {}
            ),
            prediction_histogram_l1_drift=(
                ar.prediction_histogram_l1_drift if ar else 0.0
            ),
            rejected_criteria=ar.rejected_criteria if ar else [],
            baseline_reanchored=su.baseline_reanchored,
            candidate_admitted=su.candidate_admitted,
            **self._build_flat_task_losses(task_losses),
        )

    def process_window(
        self,
        x: torch.Tensor,
        meta: torch.Tensor,
    ) -> MultiSignalTTTSampleResult:
        """Processes one window through the configured multi-signal pipeline."""
        x = x.to(self._device)
        meta = meta.to(self._device)
        aux_loss, task_losses = self._compute_multisignal_aux_loss(x, meta)

        if self._mode == "plain":
            pred, probs = self._forward_main(x)
            result = self._plain_result(pred, probs, aux_loss, task_losses)
            self._results.append(result)
            return result

        det = self._shift_detector.detect(aux_loss)
        if self._mode == "detect_only":
            su = self._shift_detector.observe_outcome(None, False)
            gate = GatingResult(
                eta=0.0,
                z_score=det.z_score,
                gate_value=0.0,
                should_adapt=False,
            )
            pred, probs = self._forward_main(x)
            result = self._build_result(
                pred,
                probs,
                aux_loss,
                task_losses,
                det,
                gate,
                None,
                su,
            )
            self._results.append(result)
            return result

        gate = self._lr_gating.compute(det.z_score, det.is_shifted)
        adaptation_result: Optional[MultiSignalAdaptationResult] = None
        if gate.should_adapt and self._adapter is not None:
            adaptation_result = self._adapter.adapt(x, meta, gate.eta)
            candidate_value = (
                adaptation_result.loss_after
                if adaptation_result.accepted_update
                else aux_loss
            )
            su = self._shift_detector.observe_outcome(
                candidate_value,
                adaptation_result.candidate_safe,
            )
        else:
            su = self._shift_detector.observe_outcome(None, False)

        pred, probs = self._forward_main(x)
        result = self._build_result(
            pred,
            probs,
            aux_loss,
            task_losses,
            det,
            gate,
            adaptation_result,
            su,
        )
        self._results.append(result)
        return result

    def run_loader(self, loader: DataLoader) -> list[MultiSignalTTTSampleResult]:
        """Processes all windows from a DataLoader sequentially."""
        results: list[MultiSignalTTTSampleResult] = []
        for batch in loader:
            if len(batch) < 3:
                raise ValueError(
                    "MultiSignalTTTInference expects (x, y_main, meta) batches."
                )
            results.append(self.process_window(batch[0], batch[2]))
        return results

    def get_stats(self) -> dict:
        """Returns summary statistics over processed windows."""
        if not self._results:
            return {"n_samples": 0}

        n_samples = len(self._results)
        predictions = [result.prediction for result in self._results]
        stats: dict[str, object] = {
            "n_samples": n_samples,
            "task_bundle_id": self._task_bundle_id,
            "active_task_names": list(self._task_names),
            "gate_mode": self._gate_mode,
            "prediction_counts": {
                class_index: predictions.count(class_index)
                for class_index in range(3)
            },
        }
        if self._mode != "plain":
            stats.update(self._shift_detector.get_stats())
            stats.update(self._lr_gating.get_stats())
        if self._mode == "ttt" and self._adapter is not None:
            stats.update(self._adapter.get_stats())
        stats["n_sequence_resets"] = self._n_sequence_resets
        return stats

    def reset_sequence_state(self) -> None:
        """Resets detector and adapter runtime state at a sequence boundary."""
        self._shift_detector.reset_runtime_state()
        if self._adapter is not None:
            self._adapter.reset_to_init()
        self._n_sequence_resets += 1

    def reset(self) -> None:
        """Resets detector, gating, adapter, and stored results."""
        self._shift_detector.reset()
        self._lr_gating.reset()
        if self._adapter is not None:
            self._adapter.reset_to_init()
        self._results.clear()
        self._sample_idx = 0
        self._n_sequence_resets = 0


def load_multisignal_model(
    checkpoint_path: str,
    window: int,
    device: torch.device,
) -> DeepLobWithMultiAux:
    """Loads a DeepLobWithMultiAux from a trainer checkpoint."""
    metadata = load_multisignal_checkpoint_metadata(checkpoint_path, device)
    model = DeepLobWithMultiAux(
        window=window,
        n_features=D.N_FEATURES,
        cnn_channels=D.CNN_CHANNELS,
        inception_out_channels=D.INCEPTION_OUT_CHANNELS,
        lstm_hidden=D.LSTM_HIDDEN,
        lstm_layers=D.LSTM_LAYERS,
        leaky_slope=D.LEAKY_RELU_SLOPE,
        n_classes_main=D.N_CLASSES_MAIN,
        n_classes_aux=D.N_CLASSES_AUX,
        n_aux_tasks=int(metadata["n_aux_tasks"]),
    )
    checkpoint = metadata["checkpoint"]
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint payload must be a dictionary.")
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def load_multisignal_aux_gen(
    aux_gen_path: str,
) -> MultiSignalAuxLabelGenerator:
    """Loads a pickled MultiSignalAuxLabelGenerator."""
    with open(aux_gen_path, "rb") as file_handle:
        aux_gen = pickle.load(file_handle)
    if not isinstance(aux_gen, MultiSignalAuxLabelGenerator):
        raise TypeError(
            "Loaded aux generator is not a MultiSignalAuxLabelGenerator."
        )
    return aux_gen


__all__ = [
    "InferenceMode",
    "MultiSignalTTTInference",
    "MultiSignalTTTSampleResult",
    "load_multisignal_aux_gen",
    "load_multisignal_checkpoint_metadata",
    "load_multisignal_model",
]
