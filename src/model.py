"""A small CNN for binary chest X-ray classification.

Design choices (short version for the report):
* 3 conv blocks (Conv -> BatchNorm -> ReLU -> MaxPool), channels 32 -> 64 -> 128.
  This is enough capacity for 28x28 images while staying around 100k parameters,
  which keeps CPU training fast and makes the FL messages small.
* Global average pooling before the classifier, so the same network works for
  any input size (28, 64, 128, ...) without changing the code.
* GroupNorm (default) instead of BatchNorm. BatchNorm keeps running statistics
  of each hospital's data, which (a) are a known problem when hospitals' data
  differ (non-IID; Hsieh et al., 2020), and (b) break differential privacy,
  because noise added to a running *variance* can make it negative. GroupNorm
  normalises within each image, so the model is just its weights. BatchNorm is
  still available via ``model.norm: batch`` for comparison.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def _norm_layer(kind: str, channels: int, groups: int) -> nn.Module:
    """Normalisation layer: 'batch' (BatchNorm) or 'group' (GroupNorm)."""
    if kind == "batch":
        return nn.BatchNorm2d(channels)
    if kind == "group":
        return nn.GroupNorm(num_groups=min(groups, channels), num_channels=channels)
    raise ValueError(f"Unknown norm: {kind!r} (expected 'batch' or 'group')")


def _conv_block(in_ch: int, out_ch: int, norm: str = "group", groups: int = 8) -> nn.Sequential:
    """Conv(3x3) -> Norm -> ReLU -> MaxPool(2). Halves the spatial size."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        _norm_layer(norm, out_ch, groups),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """Size-agnostic 3-block CNN that outputs class logits."""

    def __init__(self, in_channels: int = 1, num_classes: int = 2, base_channels: int = 32, dropout: float = 0.3,
                 norm: str = "group", norm_groups: int = 8) -> None:
        """
        Args:
            in_channels: Input image channels (1 for grayscale X-rays).
            num_classes: Number of output classes.
            base_channels: Channels in the first block; doubled in each later block.
            dropout: Dropout probability before the final linear layer.
            norm: 'group' (GroupNorm, default) or 'batch' (BatchNorm).
            norm_groups: Number of groups for GroupNorm.
        """
        super().__init__()
        c = base_channels
        self.features = nn.Sequential(
            _conv_block(in_channels, c, norm, norm_groups),
            _conv_block(c, c * 2, norm, norm_groups),
            _conv_block(c * 2, c * 4, norm, norm_groups),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)  # (B, C, H, W) -> (B, C, 1, 1) for any H, W
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a batch of images (B, C, H, W) to logits (B, num_classes)."""
        return self.classifier(self.pool(self.features(x)))


def build_model(cfg: dict[str, Any]) -> nn.Module:
    """Construct the model described in ``cfg['model']``."""
    mcfg = cfg["model"]
    if mcfg["name"] != "small_cnn":
        raise ValueError(f"Unknown model name: {mcfg['name']}")
    return SmallCNN(
        in_channels=mcfg["in_channels"],
        num_classes=mcfg["num_classes"],
        base_channels=mcfg["base_channels"],
        dropout=mcfg["dropout"],
        norm=mcfg["norm"],
        norm_groups=mcfg["norm_groups"],
    )


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
