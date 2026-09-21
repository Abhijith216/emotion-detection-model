"""CNN architecture for 48x48 grayscale emotion classification."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from .constants import NUM_CLASSES


class ConvBlock(nn.Module):
    """(Conv3x3 -> BN -> ReLU) x2 -> MaxPool -> Dropout2d."""

    def __init__(self, in_ch: int, out_ch: int, drop: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class EmotionCNN(nn.Module):
    """VGG-style network with BatchNorm and global average pooling (~4.7M params).

    Global average pooling (instead of a huge flatten + dense layer) keeps the model
    small, less prone to overfitting, and independent of the exact input resolution.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        in_channels: int = 1,
        widths: Sequence[int] = (64, 128, 256, 512),
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        blocks = []
        prev = in_channels
        for i, w in enumerate(widths):
            # light spatial dropout early, heavier later
            blocks.append(ConvBlock(prev, w, drop=0.1 + 0.05 * i))
            prev = w
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(prev, num_classes))
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
