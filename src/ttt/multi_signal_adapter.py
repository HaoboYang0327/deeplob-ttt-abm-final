"""Multi-signal test-time adaptation for DeepLOB ABM experiments."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import defaults as D
from src.models.combined import DeepLobWithMultiAux
from src.training.multi_signal_aux_label import MultiSignalAuxLabelGenerator
from src.ttt.adapt_lstm import _dedupe_named_params
from src.ttt.adapt_lstm import _get_bn_named_params
from src.ttt.adapt_lstm import _get_inception_named_params
from src.ttt.adapt_lstm import _mean_margin
from src.ttt.adapt_lstm import _restore_target_state


DEFAULT_MULTI_SIGNAL_WEIGHTS = (0.15, 0.35, 0.30, 0.20)


@dataclass
class MultiSignalAdaptationResult:
    """Result of one multi-signal adaptation attempt."""

    loss_before: float
    loss_after: float
    loss_reduction: float
    n_steps: int
    learning_rate: float
    rolled_back: bool
    accepted_update: bool
    kl_post_pre: float
    margin_before: float
    margin_after: float
    delta_margin: float
    accept_aux: bool
    accept_kl: bool
    accept_margin: bool
    accept_high_confidence: bool
    accept_prediction_balance: bool
    accept_secondary_tasks: bool
    candidate_safe: bool
    gate_mode: str
    task_losses_before: dict[str, float] = field(default_factory=dict)
    task_losses_after: dict[str, float] = field(default_factory=dict)
    buffered_task_losses_before: dict[str, float] = field(
        default_factory=dict
    )
    buffered_task_losses_after: dict[str, float] = field(
        default_factory=dict
    )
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


def _get_aux_heads_named_params(
    model: DeepLobWithMultiAux,
) -> List[Tuple[str, nn.Parameter]]:
    """Returns all learnable parameters under aux_heads."""
    return [
        (name, param)
        for name, param in model.named_parameters()
        if name.startswith("aux_heads.")
    ]


def _get_target_named_params(
    model: DeepLobWithMultiAux,
    adapt_target: str,
) -> List[Tuple[str, nn.Parameter]]:
    """Returns the named parameter list for one multi-signal target."""
    if adapt_target == "bn_affine":
        return _get_bn_named_params(model)
    if adapt_target == "bn_inception":
        return _dedupe_named_params(
            _get_bn_named_params(model) + _get_inception_named_params(model)
        )
    if adapt_target == "bn_aux_heads":
        return _dedupe_named_params(
            _get_bn_named_params(model) + _get_aux_heads_named_params(model)
        )
    if adapt_target == "bn_inception_aux_heads":
        return _dedupe_named_params(
            _get_bn_named_params(model)
            + _get_inception_named_params(model)
            + _get_aux_heads_named_params(model)
        )
    raise ValueError(
        "adapt_target must be 'bn_affine', 'bn_inception', "
        "'bn_aux_heads', or 'bn_inception_aux_heads'."
    )


def _get_target_params(
    model: DeepLobWithMultiAux,
    adapt_target: str,
) -> List[nn.Parameter]:
    """Returns the parameter list for one multi-signal target."""
    return [param for _, param in _get_target_named_params(model, adapt_target)]


def _get_target_state(
    model: DeepLobWithMultiAux,
    adapt_target: str,
) -> Dict[str, torch.Tensor]:
    """Returns a deep copy of the current target parameter values."""
    return {
        name: param.detach().clone()
        for name, param in _get_target_named_params(model, adapt_target)
    }


def _compute_pullback_loss(
    model: DeepLobWithMultiAux,
    adapt_target: str,
    reference_state: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Computes pullback regularization on the selected target params."""
    device = next(model.parameters()).device
    live = dict(_get_target_named_params(model, adapt_target))
    loss = torch.zeros(1, device=device)
    for key, ref in reference_state.items():
        if key in live:
            diff = live[key] - ref.to(device)
            loss = loss + torch.sum(diff * diff)
    return loss


def compute_multisignal_losses(
    criterion: nn.CrossEntropyLoss,
    logits_aux_list: list[torch.Tensor],
    y_aux_tuple: tuple[torch.Tensor, ...],
    weights: tuple[float, ...] = DEFAULT_MULTI_SIGNAL_WEIGHTS,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Computes weighted and per-task auxiliary losses."""
    if len(logits_aux_list) != len(weights):
        raise ValueError("logits_aux_list length must match weights length.")
    if len(y_aux_tuple) != len(weights):
        raise ValueError("y_aux_tuple length must match weights length.")

    total_loss = logits_aux_list[0].new_zeros(())
    per_task_losses: list[torch.Tensor] = []
    for weight, logits_aux, y_aux in zip(weights, logits_aux_list, y_aux_tuple):
        loss_aux = criterion(logits_aux, y_aux)
        total_loss = total_loss + weight * loss_aux
        per_task_losses.append(loss_aux)
    return total_loss, per_task_losses


class MultiSignalAdapter:
    """Classifier-aware adapter for multi-signal ABM test-time training."""

    def __init__(
        self,
        model: DeepLobWithMultiAux,
        aux_gen: MultiSignalAuxLabelGenerator,
        adapt_target: str = "bn_affine",
        adapt_steps: int = 1,
        pullback_lambda: float = 1e-3,
        optimizer_type: Literal["adam", "sgd"] = "adam",
        grad_clip: Optional[float] = 1.0,
        eps_aux: float = 0.0,
        tau_kl: Optional[float] = 0.1,
        eps_margin: Optional[float] = None,
        online_pullback: bool = True,
        aux_weights: tuple[float, ...] | None = None,
        gate_mode: Literal["legacy", "buffered_anticollapse"] = D.TTT_GATE_MODE,
        gate_buffer_size: int = D.TTT_GATE_BUFFER_SIZE,
        high_confidence_threshold: float = D.TTT_HIGH_CONFIDENCE_THRESHOLD,
        high_confidence_flip_budget: int = D.TTT_HIGH_CONFIDENCE_FLIP_BUDGET,
        dominant_share_tol: float = D.TTT_DOMINANT_SHARE_TOL,
        secondary_task_loss_tol: float = D.TTT_SECONDARY_TASK_LOSS_TOL,
        device: str = "cpu",
    ) -> None:
        if adapt_target not in (
            "bn_affine",
            "bn_inception",
            "bn_aux_heads",
            "bn_inception_aux_heads",
        ):
            raise ValueError(
                "Unsupported multi-signal adapt_target "
                f"{adapt_target!r}."
            )
        if optimizer_type not in ("adam", "sgd"):
            raise ValueError(
                f"optimizer_type must be 'adam' or 'sgd', got {optimizer_type!r}."
            )
        if gate_mode not in ("legacy", "buffered_anticollapse"):
            raise ValueError(f"Unsupported gate_mode {gate_mode!r}.")

        self._model = model
        self._aux_gen = aux_gen
        self._adapt_target = adapt_target
        self._adapt_steps = adapt_steps
        self._pullback_lambda = pullback_lambda
        self._optimizer_type = optimizer_type
        self._grad_clip = grad_clip
        self._eps_aux = eps_aux
        self._tau_kl = tau_kl
        self._eps_margin = eps_margin
        self._online_pullback = online_pullback
        self._task_names = self._aux_gen.active_task_names
        self._key_task_names = tuple(
            task_name
            for task_name in self._aux_gen.key_task_names
            if task_name in self._task_names
        )
        self._aux_weights = aux_weights or self._aux_gen.default_loss_weights
        self._gate_mode = gate_mode
        self._gate_buffer_size = gate_buffer_size
        self._high_confidence_threshold = high_confidence_threshold
        self._high_confidence_flip_budget = high_confidence_flip_budget
        self._dominant_share_tol = dominant_share_tol
        self._secondary_task_loss_tol = secondary_task_loss_tol
        self._device = torch.device(device)

        if len(self._aux_weights) != len(self._task_names):
            raise ValueError(
                "aux_weights length must match aux_gen.active_task_names."
            )

        self._base_state = _get_target_state(model, adapt_target)
        self._pullback_state = {
            key: value.clone() for key, value in self._base_state.items()
        }
        self._history: List[MultiSignalAdaptationResult] = []
        self._ce = nn.CrossEntropyLoss()
        self._gate_windows: Deque[tuple[torch.Tensor, torch.Tensor]] = deque(
            maxlen=max(gate_buffer_size, 1)
        )

    def _build_task_loss_dict(
        self,
        per_task_losses: list[torch.Tensor] | list[float],
    ) -> dict[str, float]:
        """Converts ordered per-task losses to a task-name mapping."""
        return {
            task_name: float(loss_value)
            for task_name, loss_value in zip(self._task_names, per_task_losses)
        }

    def _evaluate_windows(
        self,
        windows: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> dict[str, object]:
        """Evaluates losses and main-head geometry on a window batch."""
        x_batch = torch.cat(
            [x_window.to(self._device) for x_window, _ in windows],
            dim=0,
        )
        meta_batch = torch.cat(
            [meta_window.to(self._device) for _, meta_window in windows],
            dim=0,
        )
        y_aux_tuple = tuple(
            label.to(self._device)
            for label in self._aux_gen.generate(x_batch, meta_batch)
        )
        x_masked = self._aux_gen.generate_masked_input(x_batch)
        with torch.no_grad():
            logits_main, _ = self._model(x_batch)
            logits_aux_list = self._model.forward_aux_only(x_masked)
            total_loss, per_task_losses = compute_multisignal_losses(
                self._ce,
                logits_aux_list,
                y_aux_tuple,
                self._aux_weights,
            )
        probs = F.softmax(logits_main.detach(), dim=-1)
        predictions = probs.argmax(dim=-1)
        prediction_counts = {
            str(class_index): int((predictions == class_index).sum().item())
            for class_index in range(probs.shape[-1])
        }
        dominant_class = int(predictions.mode().values.item())
        dominant_share = float(
            prediction_counts[str(dominant_class)] / max(len(windows), 1)
        )
        return {
            "loss_total": float(total_loss.item()),
            "task_losses": self._build_task_loss_dict(per_task_losses),
            "probs": probs,
            "prediction_counts": prediction_counts,
            "dominant_class": dominant_class,
            "dominant_share": dominant_share,
            "margin": _mean_margin(probs),
        }

    def _build_gate_windows(
        self,
        x: torch.Tensor,
        meta: torch.Tensor,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Returns buffered trigger windows plus the current trigger."""
        windows = list(self._gate_windows)
        windows.append((x.detach().cpu().clone(), meta.detach().cpu().clone()))
        return windows

    def _compute_prediction_histogram_l1_drift(
        self,
        counts_before: dict[str, int],
        counts_after: dict[str, int],
    ) -> float:
        """Computes normalized histogram drift between two count maps."""
        total_before = max(sum(counts_before.values()), 1)
        total_after = max(sum(counts_after.values()), 1)
        drift = 0.0
        keys = sorted(set(counts_before) | set(counts_after))
        for key in keys:
            prob_before = counts_before.get(key, 0) / total_before
            prob_after = counts_after.get(key, 0) / total_after
            drift += abs(prob_after - prob_before)
        return float(0.5 * drift)

    def _compute_high_confidence_flip_count(
        self,
        probs_before: torch.Tensor,
        probs_after: torch.Tensor,
    ) -> tuple[int, int]:
        """Counts flips among windows with high pre-update confidence."""
        confidences_before, argmax_before = probs_before.max(dim=-1)
        argmax_after = probs_after.argmax(dim=-1)
        mask = confidences_before >= self._high_confidence_threshold
        if not mask.any():
            return 0, 0
        high_confidence_count = int(mask.sum().item())
        flip_count = int((argmax_before[mask] != argmax_after[mask]).sum().item())
        return high_confidence_count, flip_count

    def adapt(
        self,
        x: torch.Tensor,
        meta: torch.Tensor,
        learning_rate: float,
    ) -> MultiSignalAdaptationResult:
        """Performs one multi-signal adaptation attempt on a window batch."""
        snapshot = _get_target_state(self._model, self._adapt_target)
        current_windows = [(x.detach().cpu().clone(), meta.detach().cpu().clone())]
        gate_windows = self._build_gate_windows(x, meta)
        current_before = self._evaluate_windows(current_windows)
        buffered_before = self._evaluate_windows(gate_windows)
        y_aux_tuple = tuple(
            label.to(self._device)
            for label in self._aux_gen.generate(x, meta)
        )
        x_masked = self._aux_gen.generate_masked_input(x)

        for parameter in self._model.parameters():
            parameter.requires_grad_(False)
        target_params = _get_target_params(self._model, self._adapt_target)
        for parameter in target_params:
            parameter.requires_grad_(True)

        if self._optimizer_type == "adam":
            optimizer = torch.optim.Adam(target_params, lr=learning_rate)
        else:
            optimizer = torch.optim.SGD(target_params, lr=learning_rate)

        self._model.eval()
        with torch.backends.cudnn.flags(enabled=False):
            for _ in range(self._adapt_steps):
                optimizer.zero_grad()
                logits_aux_step = self._model.forward_aux_only(x_masked)
                aux_loss, _ = compute_multisignal_losses(
                    self._ce,
                    logits_aux_step,
                    y_aux_tuple,
                    self._aux_weights,
                )
                if self._pullback_lambda > 0.0:
                    pullback_loss = _compute_pullback_loss(
                        self._model,
                        self._adapt_target,
                        self._pullback_state,
                    )
                    total_loss = aux_loss + self._pullback_lambda * pullback_loss
                else:
                    total_loss = aux_loss
                total_loss.backward()
                if self._grad_clip is not None:
                    nn.utils.clip_grad_norm_(target_params, self._grad_clip)
                optimizer.step()

        current_after = self._evaluate_windows(current_windows)
        buffered_after = self._evaluate_windows(gate_windows)
        loss_before = float(current_before["loss_total"])
        loss_after = float(current_after["loss_total"])
        loss_reduction = loss_before - loss_after
        current_probs_before = current_before["probs"]
        current_probs_after = current_after["probs"]
        buffered_probs_before = buffered_before["probs"]
        buffered_probs_after = buffered_after["probs"]
        current_margin_before = float(current_before["margin"])
        current_margin_after = float(current_after["margin"])
        current_delta_margin = current_margin_after - current_margin_before
        current_kl = float(
            F.kl_div(
                current_probs_before.clamp_min(1e-8).log(),
                current_probs_after.clamp_min(1e-8),
                reduction="batchmean",
            ).item()
        )
        buffered_margin_before = float(buffered_before["margin"])
        buffered_margin_after = float(buffered_after["margin"])
        buffered_delta_margin = buffered_margin_after - buffered_margin_before
        buffered_kl = float(
            F.kl_div(
                buffered_probs_before.clamp_min(1e-8).log(),
                buffered_probs_after.clamp_min(1e-8),
                reduction="batchmean",
            ).item()
        )
        high_confidence_count, high_confidence_flip_count = (
            self._compute_high_confidence_flip_count(
                buffered_probs_before,
                buffered_probs_after,
            )
        )
        dominant_share_before = float(buffered_before["dominant_share"])
        dominant_share_after = float(buffered_after["dominant_share"])
        dominant_share_delta = dominant_share_after - dominant_share_before
        key_task_loss_before = float(
            sum(
                float(buffered_before["task_losses"][task_name])
                for task_name in self._key_task_names
            )
            / max(len(self._key_task_names), 1)
        )
        key_task_loss_after = float(
            sum(
                float(buffered_after["task_losses"][task_name])
                for task_name in self._key_task_names
            )
            / max(len(self._key_task_names), 1)
        )
        secondary_tasks = [
            task_name
            for task_name in self._task_names
            if task_name not in self._key_task_names
        ]

        if self._gate_mode == "legacy":
            accept_aux = loss_reduction > self._eps_aux
            accept_kl = (
                True if self._tau_kl is None else current_kl < self._tau_kl
            )
            accept_margin = (
                True
                if self._eps_margin is None
                else current_delta_margin >= -self._eps_margin
            )
            accept_high_confidence = True
            accept_prediction_balance = True
            accept_secondary_tasks = True
            kl_post_pre = current_kl
            margin_before = current_margin_before
            margin_after = current_margin_after
            delta_margin = current_delta_margin
        else:
            accept_aux = (
                key_task_loss_before - key_task_loss_after
            ) > self._eps_aux
            accept_kl = (
                True if self._tau_kl is None else buffered_kl < self._tau_kl
            )
            accept_margin = (
                True
                if self._eps_margin is None
                else buffered_delta_margin >= -self._eps_margin
            )
            accept_high_confidence = (
                high_confidence_flip_count <= self._high_confidence_flip_budget
            )
            accept_prediction_balance = (
                dominant_share_after
                <= dominant_share_before + self._dominant_share_tol
            )
            accept_secondary_tasks = all(
                float(buffered_after["task_losses"][task_name])
                <= float(buffered_before["task_losses"][task_name])
                + self._secondary_task_loss_tol
                for task_name in secondary_tasks
            )
            kl_post_pre = buffered_kl
            margin_before = buffered_margin_before
            margin_after = buffered_margin_after
            delta_margin = buffered_delta_margin

        criteria = {
            "aux": accept_aux,
            "kl": accept_kl,
            "margin": accept_margin,
            "high_confidence": accept_high_confidence,
            "prediction_balance": accept_prediction_balance,
            "secondary_tasks": accept_secondary_tasks,
        }
        accepted_update = all(criteria.values())
        rejected_criteria = [
            criterion_name
            for criterion_name, passed in criteria.items()
            if not passed
        ]

        rolled_back = False
        if not accepted_update:
            _restore_target_state(self._model, snapshot)
            rolled_back = True
        elif self._online_pullback:
            self._pullback_state = _get_target_state(
                self._model,
                self._adapt_target,
            )

        for parameter in self._model.parameters():
            parameter.requires_grad_(False)

        self._gate_windows.append((x.detach().cpu().clone(), meta.detach().cpu().clone()))

        result = MultiSignalAdaptationResult(
            loss_before=loss_before,
            loss_after=loss_after,
            loss_reduction=loss_reduction,
            n_steps=self._adapt_steps,
            learning_rate=learning_rate,
            rolled_back=rolled_back,
            accepted_update=accepted_update,
            kl_post_pre=kl_post_pre,
            margin_before=margin_before,
            margin_after=margin_after,
            delta_margin=delta_margin,
            accept_aux=accept_aux,
            accept_kl=accept_kl,
            accept_margin=accept_margin,
            accept_high_confidence=accept_high_confidence,
            accept_prediction_balance=accept_prediction_balance,
            accept_secondary_tasks=accept_secondary_tasks,
            candidate_safe=accepted_update,
            gate_mode=self._gate_mode,
            task_losses_before=current_before["task_losses"],
            task_losses_after=current_after["task_losses"],
            buffered_task_losses_before=buffered_before["task_losses"],
            buffered_task_losses_after=buffered_after["task_losses"],
            key_task_loss_before=key_task_loss_before,
            key_task_loss_after=key_task_loss_after,
            dominant_class_before=int(buffered_before["dominant_class"]),
            dominant_class_after=int(buffered_after["dominant_class"]),
            dominant_share_before=dominant_share_before,
            dominant_share_after=dominant_share_after,
            dominant_share_delta=dominant_share_delta,
            high_confidence_count=high_confidence_count,
            high_confidence_flip_count=high_confidence_flip_count,
            prediction_histogram_before=buffered_before["prediction_counts"],
            prediction_histogram_after=buffered_after["prediction_counts"],
            prediction_histogram_l1_drift=self._compute_prediction_histogram_l1_drift(
                buffered_before["prediction_counts"],
                buffered_after["prediction_counts"],
            ),
            rejected_criteria=rejected_criteria,
        )
        self._history.append(result)
        return result

    def reset_to_init(self) -> None:
        """Restores target parameters to their checkpoint state."""
        _restore_target_state(self._model, self._base_state)
        self._pullback_state = {
            key: value.clone() for key, value in self._base_state.items()
        }
        self._gate_windows.clear()

    def get_stats(self) -> dict:
        """Returns a summary dict over all adaptation attempts."""
        if not self._history:
            return {
                "adapt_target": self._adapt_target,
                "gate_mode": self._gate_mode,
                "active_task_names": list(self._task_names),
            }

        adapted = [result for result in self._history if result.n_steps > 0]
        accepted = [result for result in adapted if result.accepted_update]
        rolled_back = [result for result in adapted if result.rolled_back]

        def _mean(values: List[float]) -> float:
            return float(sum(values) / len(values)) if values else 0.0

        stats = {
            "adapt_target": self._adapt_target,
            "gate_mode": self._gate_mode,
            "task_bundle_id": self._aux_gen.task_bundle_id,
            "active_task_names": list(self._task_names),
            "n_adaptations": len(adapted),
            "n_accepted": len(accepted),
            "n_rolled_back": len(rolled_back),
            "acceptance_rate": (
                len(accepted) / len(adapted) if adapted else 0.0
            ),
            "rollback_rate": (
                len(rolled_back) / len(adapted) if adapted else 0.0
            ),
            "mean_loss_reduction": _mean(
                [result.loss_reduction for result in adapted]
            ),
            "mean_kl_post_pre": _mean(
                [result.kl_post_pre for result in adapted]
            ),
            "mean_delta_margin": _mean(
                [result.delta_margin for result in adapted]
            ),
            "accept_aux_rate": _mean(
                [float(result.accept_aux) for result in adapted]
            ),
            "accept_kl_rate": _mean(
                [float(result.accept_kl) for result in adapted]
            ),
            "accept_margin_rate": _mean(
                [float(result.accept_margin) for result in adapted]
            ),
            "accept_high_confidence_rate": _mean(
                [float(result.accept_high_confidence) for result in adapted]
            ),
            "accept_prediction_balance_rate": _mean(
                [
                    float(result.accept_prediction_balance)
                    for result in adapted
                ]
            ),
            "accept_secondary_tasks_rate": _mean(
                [float(result.accept_secondary_tasks) for result in adapted]
            ),
            "mean_key_task_loss_before": _mean(
                [result.key_task_loss_before for result in adapted]
            ),
            "mean_key_task_loss_after": _mean(
                [result.key_task_loss_after for result in adapted]
            ),
            "mean_dominant_share_before": _mean(
                [result.dominant_share_before for result in adapted]
            ),
            "mean_dominant_share_after": _mean(
                [result.dominant_share_after for result in adapted]
            ),
            "mean_high_confidence_flip_count": _mean(
                [float(result.high_confidence_flip_count) for result in adapted]
            ),
            "mean_prediction_histogram_l1_drift": _mean(
                [result.prediction_histogram_l1_drift for result in adapted]
            ),
            "reject_count_aux": sum(
                "aux" in result.rejected_criteria for result in adapted
            ),
            "reject_count_kl": sum(
                "kl" in result.rejected_criteria for result in adapted
            ),
            "reject_count_margin": sum(
                "margin" in result.rejected_criteria for result in adapted
            ),
            "reject_count_high_confidence": sum(
                "high_confidence" in result.rejected_criteria
                for result in adapted
            ),
            "reject_count_prediction_balance": sum(
                "prediction_balance" in result.rejected_criteria
                for result in adapted
            ),
            "reject_count_secondary_tasks": sum(
                "secondary_tasks" in result.rejected_criteria
                for result in adapted
            ),
        }
        for task_name in self._task_names:
            stats[f"mean_loss_before_{task_name}"] = _mean(
                [
                    result.task_losses_before.get(task_name, 0.0)
                    for result in adapted
                ]
            )
            stats[f"mean_loss_after_{task_name}"] = _mean(
                [
                    result.task_losses_after.get(task_name, 0.0)
                    for result in adapted
                ]
            )
            stats[f"mean_buffered_loss_before_{task_name}"] = _mean(
                [
                    result.buffered_task_losses_before.get(task_name, 0.0)
                    for result in adapted
                ]
            )
            stats[f"mean_buffered_loss_after_{task_name}"] = _mean(
                [
                    result.buffered_task_losses_after.get(task_name, 0.0)
                    for result in adapted
                ]
            )
        return stats


__all__ = [
    "DEFAULT_MULTI_SIGNAL_WEIGHTS",
    "MultiSignalAdaptationResult",
    "MultiSignalAdapter",
    "compute_multisignal_losses",
]
