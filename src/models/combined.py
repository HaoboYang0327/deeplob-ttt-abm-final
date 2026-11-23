"""Combined DeepLOB model with main and auxiliary heads."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.deeplob import DeepLobBackbone
from src.models.heads import ClassificationHead




class DeepLobWithMultiAux(nn.Module):
    """DeepLOB backbone with one main head and four auxiliary heads."""

    def __init__(
        self,
        window: int = 100,
        n_features: int = 40,
        cnn_channels: int = 32,
        inception_out_channels: int = 64,
        lstm_hidden: int = 64,
        lstm_layers: int = 1,
        leaky_slope: float = 0.01,
        n_classes_main: int = 3,
        n_classes_aux: int = 3,
        n_aux_tasks: int = 4,
    ) -> None:
        super().__init__()
        if n_aux_tasks < 1:
            raise ValueError(
                f"n_aux_tasks must be >= 1, got {n_aux_tasks}."
            )

        self.backbone = DeepLobBackbone(
            window=window,
            n_features=n_features,
            cnn_channels=cnn_channels,
            inception_out_channels=inception_out_channels,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            leaky_slope=leaky_slope,
        )
        self.main_head = ClassificationHead(lstm_hidden, n_classes_main)
        self.aux_heads = nn.ModuleList(
            [
                ClassificationHead(lstm_hidden, n_classes_aux)
                for _ in range(n_aux_tasks)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Runs the main head and all auxiliary heads on one input batch."""
        embedding = self.backbone(x)
        return self.main_head(embedding), [
            head(embedding) for head in self.aux_heads
        ]

    def forward_aux_only(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Runs only the auxiliary heads on one masked input batch."""
        embedding = self.backbone(x)
        return [head(embedding) for head in self.aux_heads]
