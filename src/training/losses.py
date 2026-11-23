"""Combined multi-task loss for DeepLOB baseline training."""

from __future__ import annotations

import torch.nn as nn
import torch




class MultiSignalCombinedLoss(nn.Module):
    """Weighted sum of main CE and active auxiliary CE losses."""

    def __init__(
        self,
        lambda_aux: tuple[float, ...] = (0.15, 0.35, 0.30, 0.20),
    ) -> None:
        super().__init__()
        if not lambda_aux:
            raise ValueError(
                "lambda_aux must contain at least one auxiliary weight."
            )
        self.lambda_aux = tuple(float(weight) for weight in lambda_aux)
        self._ce = nn.CrossEntropyLoss()

    def forward(
        self,
        logits_main: torch.Tensor,
        logits_aux_list: list[torch.Tensor],
        y_main: torch.Tensor,
        y_aux_tuple: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Computes combined and detached component losses."""
        if len(logits_aux_list) != len(self.lambda_aux):
            raise ValueError(
                "logits_aux_list length must match lambda_aux length."
            )
        if len(y_aux_tuple) != len(self.lambda_aux):
            raise ValueError(
                "y_aux_tuple length must match lambda_aux length."
            )

        loss_main = self._ce(logits_main, y_main)
        loss_total = loss_main.clone()
        aux_losses: list[torch.Tensor] = []
        for weight, logits_aux, y_aux in zip(
            self.lambda_aux,
            logits_aux_list,
            y_aux_tuple,
        ):
            loss_aux = self._ce(logits_aux, y_aux)
            loss_total = loss_total + weight * loss_aux
            aux_losses.append(loss_aux.detach())
        return loss_total, loss_main.detach(), aux_losses
