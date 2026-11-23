"""Baseline supervised trainer for DeepLOB with auxiliary task."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from src.models.combined import DeepLobWithMultiAux
from src.training.losses import MultiSignalCombinedLoss
from src.training.metrics import compute_accuracy
from src.training.metrics import compute_confusion_matrix
from src.training.metrics import compute_macro_f1
from src.training.multi_signal_aux_label import MultiSignalAuxLabelGenerator




class MultiSignalTrainer:
    """Supervised trainer for DeepLOB with bundle-specific aux tasks."""

    def __init__(
        self,
        model: DeepLobWithMultiAux,
        train_loader: DataLoader,
        val_loader: DataLoader,
        aux_gen: MultiSignalAuxLabelGenerator,
        checkpoint_dir: str,
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
        lambda_aux: tuple[float, ...] | None = None,
        max_epochs: int = 50,
        early_stop_patience: int = 10,
        lr_reduce_factor: float = 0.5,
        lr_reduce_patience: int = 5,
        grad_clip_max_norm: float = 1.0,
        device: str = "cpu",
    ) -> None:
        self._device = torch.device(device)
        self._model = model.to(self._device)
        self._train_loader = train_loader
        self._val_loader = val_loader
        self._aux_gen = aux_gen
        self._ckpt_dir = Path(checkpoint_dir)
        self._ckpt_dir.mkdir(parents=True, exist_ok=True)
        self._max_epochs = max_epochs
        self._early_stop_patience = early_stop_patience
        self._grad_clip_max_norm = grad_clip_max_norm
        self._optimizer = Adam(
            self._model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
        self._scheduler = ReduceLROnPlateau(
            self._optimizer,
            mode="max",
            factor=lr_reduce_factor,
            patience=lr_reduce_patience,
        )
        stable_lambda_aux = lambda_aux or self._aux_gen.default_loss_weights
        self._criterion = MultiSignalCombinedLoss(lambda_aux=stable_lambda_aux)
        self._logger = logging.getLogger(__name__)
        self._task_names = self._aux_gen.active_task_names
        self._task_bundle_id = self._aux_gen.task_bundle_id
        self._n_aux_tasks = self._aux_gen.n_aux_tasks

        if not self._aux_gen.is_fitted:
            raise ValueError("aux_gen must be fitted before trainer init.")
        if len(stable_lambda_aux) != len(self._task_names):
            raise ValueError(
                "lambda_aux must match aux_gen.active_task_names length."
            )

    def run(self) -> dict[str, float]:
        """Runs the full training loop and returns best validation metrics."""
        best_val_f1 = float("-inf")
        no_improve = 0
        best_metrics: dict[str, float] = {}

        for epoch in range(1, self._max_epochs + 1):
            train_metrics = self._run_epoch(self._train_loader, training=True)
            val_metrics = self._run_epoch(self._val_loader, training=False)
            self._scheduler.step(val_metrics["f1_main"])

            current_lr = self._optimizer.param_groups[0]["lr"]
            self._logger.info(
                "Epoch %03d/%d | train loss=%.4f acc_main=%.4f",
                epoch,
                self._max_epochs,
                train_metrics["loss_total"],
                train_metrics["acc_main"],
            )
            self._logger.info(
                "Epoch %03d/%d | val f1_main=%.4f acc_main=%.4f lr=%.2e",
                epoch,
                self._max_epochs,
                val_metrics["f1_main"],
                val_metrics["acc_main"],
                current_lr,
            )

            if val_metrics["f1_main"] > best_val_f1:
                best_val_f1 = val_metrics["f1_main"]
                no_improve = 0
                self._save_checkpoint(epoch, best_val_f1)
                best_metrics = {
                    "best_epoch": epoch,
                    "best_val_main_f1": val_metrics["f1_main"],
                    "best_val_main_acc": val_metrics["acc_main"],
                }
                for task_name in self._task_names:
                    best_metrics[f"best_val_acc_{task_name}"] = val_metrics[
                        f"acc_aux_{task_name}"
                    ]
            else:
                no_improve += 1
                if no_improve >= self._early_stop_patience:
                    self._logger.info("Early stopping at epoch %d.", epoch)
                    break

        return best_metrics

    def _run_epoch(
        self,
        loader: DataLoader,
        training: bool,
    ) -> dict[str, float]:
        """Runs one train or evaluation epoch over a loader."""
        if training:
            self._model.train()
        else:
            self._model.eval()

        total_samples = 0
        total_loss = 0.0
        total_main_loss = 0.0
        total_aux_loss = {task_name: 0.0 for task_name in self._task_names}
        y_true_main: list[int] = []
        y_pred_main: list[int] = []
        y_true_aux = {task_name: [] for task_name in self._task_names}
        y_pred_aux = {task_name: [] for task_name in self._task_names}

        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for batch in loader:
                if len(batch) != 3:
                    raise ValueError(
                        "MultiSignalTrainer expects (x, y_main, meta) batches."
                    )
                x, y_main, meta = batch
                x = x.to(self._device)
                y_main = y_main.to(self._device)
                meta = meta.to(self._device)
                y_aux_tuple = tuple(
                    label.to(self._device)
                    for label in self._aux_gen.generate(x, meta)
                )

                if training:
                    self._optimizer.zero_grad()

                logits_main, _ = self._model(x)
                x_masked = self._aux_gen.generate_masked_input(x)
                logits_aux_list = self._model.forward_aux_only(x_masked)
                loss_total, loss_main, loss_aux_list = self._criterion(
                    logits_main,
                    logits_aux_list,
                    y_main,
                    y_aux_tuple,
                )

                if training:
                    loss_total.backward()
                    nn.utils.clip_grad_norm_(
                        self._model.parameters(),
                        self._grad_clip_max_norm,
                    )
                    self._optimizer.step()

                batch_size = x.size(0)
                total_samples += batch_size
                total_loss += float(loss_total.item()) * batch_size
                total_main_loss += float(loss_main.item()) * batch_size

                pred_main = logits_main.argmax(dim=1)
                y_true_main.extend(y_main.detach().cpu().tolist())
                y_pred_main.extend(pred_main.detach().cpu().tolist())

                for task_name, logits_aux, y_aux, loss_aux in zip(
                    self._task_names,
                    logits_aux_list,
                    y_aux_tuple,
                    loss_aux_list,
                ):
                    total_aux_loss[task_name] += float(loss_aux.item()) * batch_size
                    pred_aux = logits_aux.argmax(dim=1)
                    y_true_aux[task_name].extend(y_aux.detach().cpu().tolist())
                    y_pred_aux[task_name].extend(
                        pred_aux.detach().cpu().tolist()
                    )

        if total_samples == 0:
            raise ValueError("loader yielded no samples.")

        metrics: dict[str, float] = {
            "loss_total": total_loss / total_samples,
            "loss_main": total_main_loss / total_samples,
            "acc_main": compute_accuracy(y_true_main, y_pred_main),
        }
        if not training:
            confusion_main = compute_confusion_matrix(y_true_main, y_pred_main)
            self._logger.debug(
                "Validation main confusion matrix:\n%s",
                confusion_main,
            )
            metrics["f1_main"] = compute_macro_f1(y_true_main, y_pred_main)

        for task_name in self._task_names:
            metrics[f"loss_aux_{task_name}"] = (
                total_aux_loss[task_name] / total_samples
            )
            metrics[f"acc_aux_{task_name}"] = compute_accuracy(
                y_true_aux[task_name],
                y_pred_aux[task_name],
            )
        return metrics

    def _save_checkpoint(self, epoch: int, val_f1: float) -> None:
        """Saves model state as best_checkpoint.pt."""
        ckpt_path = self._ckpt_dir / "best_checkpoint.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self._model.state_dict(),
                "val_f1": val_f1,
                "task_bundle_id": self._task_bundle_id,
                "active_task_names": list(self._task_names),
                "n_aux_tasks": self._n_aux_tasks,
            },
            ckpt_path,
        )
        self._logger.info("Checkpoint saved: %s", ckpt_path)
