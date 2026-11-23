"""Tests for the DeepLOB backbone implementation."""

from __future__ import annotations

import pytest
import torch

from src.models.deeplob import _InceptionModule
from src.models.deeplob import DeepLobBackbone


def test_backbone_output_shape_standard_window() -> None:
    """Backbone should return one embedding per sample."""
    backbone = DeepLobBackbone(window=100)
    output = backbone(torch.randn(2, 1, 100, 40))
    assert output.shape == (2, 64)


def test_backbone_output_shape_minimal_window() -> None:
    """The documented minimal supported window should work."""
    backbone = DeepLobBackbone(window=19)
    output = backbone(torch.randn(2, 1, 19, 40))
    assert output.shape == (2, 64)


def test_backbone_rejects_small_window() -> None:
    """Windows smaller than 19 should be rejected."""
    with pytest.raises(ValueError, match="window must be >= 19"):
        DeepLobBackbone(window=18)


def test_inception_branch_shapes() -> None:
    """Inception should preserve time length and expand channels."""
    module = _InceptionModule(in_channels=32, out_channels_per_branch=64)
    output = module(torch.randn(2, 32, 82, 1))
    assert output.shape == (2, 224, 82, 1)
    assert module.out_channels == 224


def test_conv_block1_output_shape() -> None:
    """Conv block 1 should reduce the feature width to 20."""
    backbone = DeepLobBackbone(window=100)
    output = backbone.conv_block1(torch.randn(2, 1, 100, 40))
    assert output.shape == (2, 32, 94, 20)


def test_conv_block2_output_shape() -> None:
    """Conv block 2 should reduce the feature width to 10."""
    backbone = DeepLobBackbone(window=100)
    output = backbone.conv_block2(torch.randn(2, 32, 94, 20))
    assert output.shape == (2, 32, 88, 10)


def test_conv_block3_output_shape() -> None:
    """Conv block 3 should collapse the feature width to 1."""
    backbone = DeepLobBackbone(window=100)
    output = backbone.conv_block3(torch.randn(2, 32, 88, 10))
    assert output.shape == (2, 32, 82, 1)
