"""DeepLOB convolutional backbone with Inception and LSTM."""

from __future__ import annotations

import torch
import torch.nn as nn


class _InceptionModule(nn.Module):
    """Four-branch Inception module on (B, C, T', 1) tensors.

    Concatenates a max-pool branch and three convolution branches
    along the channel dimension. All branches preserve T'.

    Args:
        in_channels: Number of input channels C.
        out_channels_per_branch: Output channels for each of the three
            conv branches. The max-pool branch preserves in_channels.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels_per_branch: int,
    ) -> None:
        super().__init__()
        self._in_channels = in_channels
        self._out_channels_per_branch = out_channels_per_branch

        self._pool_branch = nn.MaxPool2d(
            kernel_size=(3, 1),
            stride=(1, 1),
            padding=(1, 0),
        )
        self._branch_1x1 = nn.Conv2d(
            in_channels,
            out_channels_per_branch,
            kernel_size=(1, 1),
        )
        self._branch_3x1 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels_per_branch,
                kernel_size=(1, 1),
            ),
            nn.Conv2d(
                out_channels_per_branch,
                out_channels_per_branch,
                kernel_size=(3, 1),
                padding=(1, 0),
            ),
        )
        self._branch_5x1 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels_per_branch,
                kernel_size=(1, 1),
            ),
            nn.Conv2d(
                out_channels_per_branch,
                out_channels_per_branch,
                kernel_size=(5, 1),
                padding=(2, 0),
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Runs four branches and concatenates along dim=1.

        Args:
            x: Input tensor of shape (B, in_channels, T', 1).

        Returns:
            Tensor of shape
            (B, in_channels + 3 * out_channels_per_branch, T', 1).
        """
        branches = [
            self._pool_branch(x),
            self._branch_1x1(x),
            self._branch_3x1(x),
            self._branch_5x1(x),
        ]
        return torch.cat(branches, dim=1)

    @property
    def out_channels(self) -> int:
        """Total output channels after concatenation."""
        return self._in_channels + 3 * self._out_channels_per_branch


def _make_conv_block(
    in_channels: int,
    first_kernel: tuple[int, int],
    first_stride: tuple[int, int],
    cnn_channels: int,
    leaky_slope: float,
) -> nn.Sequential:
    """Builds one DeepLOB convolutional block."""
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            cnn_channels,
            kernel_size=first_kernel,
            stride=first_stride,
            bias=False,
        ),
        nn.BatchNorm2d(cnn_channels),
        nn.LeakyReLU(negative_slope=leaky_slope),
        nn.Conv2d(
            cnn_channels,
            cnn_channels,
            kernel_size=(4, 1),
            bias=False,
        ),
        nn.BatchNorm2d(cnn_channels),
        nn.LeakyReLU(negative_slope=leaky_slope),
        nn.Conv2d(
            cnn_channels,
            cnn_channels,
            kernel_size=(4, 1),
            bias=False,
        ),
        nn.BatchNorm2d(cnn_channels),
        nn.LeakyReLU(negative_slope=leaky_slope),
    )


class DeepLobBackbone(nn.Module):
    """CNN + Inception + LSTM encoder for LOB feature sequences.

    Processes input tensors of shape (B, 1, W, 40) through three
    convolutional blocks, one Inception module, and one LSTM layer,
    producing a fixed-size embedding of shape (B, lstm_hidden).

    Args:
        window: Number of snapshots per sample W. Must be >= 19.
        n_features: LOB features per snapshot. Default 40.
        cnn_channels: Output channels for all Conv2d layers. Default 32.
        inception_out_channels: Per-branch output channels for Inception
            branches 1-3. Default 64.
        lstm_hidden: LSTM hidden state size. Default 64.
        lstm_layers: Number of stacked LSTM layers. Default 1.
        leaky_slope: Negative slope for all LeakyReLU. Default 0.01.

    Raises:
        ValueError: If window < 19.
    """

    def __init__(
        self,
        window: int = 100,
        n_features: int = 40,
        cnn_channels: int = 32,
        inception_out_channels: int = 64,
        lstm_hidden: int = 64,
        lstm_layers: int = 1,
        leaky_slope: float = 0.01,
    ) -> None:
        super().__init__()
        if window < 19:
            raise ValueError(f"window must be >= 19, got {window}.")

        collapsed_width = n_features // 4

        self._embedding_dim = lstm_hidden
        self.conv_block1 = _make_conv_block(
            in_channels=1,
            first_kernel=(1, 2),
            first_stride=(1, 2),
            cnn_channels=cnn_channels,
            leaky_slope=leaky_slope,
        )
        self.conv_block2 = _make_conv_block(
            in_channels=cnn_channels,
            first_kernel=(1, 2),
            first_stride=(1, 2),
            cnn_channels=cnn_channels,
            leaky_slope=leaky_slope,
        )
        self.conv_block3 = _make_conv_block(
            in_channels=cnn_channels,
            first_kernel=(1, collapsed_width),
            first_stride=(1, 1),
            cnn_channels=cnn_channels,
            leaky_slope=leaky_slope,
        )
        self.inception = _InceptionModule(
            in_channels=cnn_channels,
            out_channels_per_branch=inception_out_channels,
        )
        self.lstm = nn.LSTM(
            input_size=self.inception.out_channels,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encodes a batch of LOB windows into embeddings.

        Args:
            x: Input tensor of shape (B, 1, W, 40).

        Returns:
            Embedding tensor of shape (B, lstm_hidden).
        """
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.inception(x)
        x = x.squeeze(-1)
        x = x.permute(0, 2, 1)
        _, (h_n, _) = self.lstm(x)
        return h_n[-1]

    @property
    def embedding_dim(self) -> int:
        """Output embedding dimension (equals lstm_hidden)."""
        return self._embedding_dim
