"""Classification head for multi-task DeepLOB."""

from __future__ import annotations

import torch
import torch.nn as nn


class ClassificationHead(nn.Module):
    """Single linear classification head.

    Args:
        in_features: Dimension of the input embedding.
        num_classes: Number of output classes.
    """

    def __init__(
        self,
        in_features: int,
        num_classes: int,
    ) -> None:
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Projects embedding to class logits.

        Args:
            x: Embedding tensor of shape (B, in_features).

        Returns:
            Logit tensor of shape (B, num_classes). No softmax applied.
        """
        return self.fc(x)
