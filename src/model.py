"""EfficientNet-B3 baseline and EfficientNet-B3 + Parallel CBAM models."""

from __future__ import annotations

import timm
import torch
from torch import nn

from .attention import ParallelCBAM


class DRClassifier(nn.Module):
    """Five-class DR classifier with an optional attention module."""

    def __init__(
        self,
        model_name: str = "efficientnet_b3",
        num_classes: int = 5,
        dropout: float = 0.30,
        use_cbam: bool = False,
        pretrained: bool = True,
    ):
        super().__init__()
        self.model_name = model_name
        self.use_cbam = use_cbam
        self.backbone = timm.create_model(
            model_name, pretrained=pretrained, num_classes=0, global_pool=""
        )
        channels = self.backbone.num_features
        self.attention = ParallelCBAM(channels) if use_cbam else nn.Identity()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(channels, num_classes))

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        features = self.backbone.forward_features(images)
        return self.attention(features)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(images)
        pooled = self.pool(features).flatten(1)
        return self.classifier(pooled)


def build_model(model_variant: str, dropout: float = 0.30, pretrained: bool = True) -> DRClassifier:
    """Construct the chosen architecture from a stable command-line name."""
    if model_variant not in {"baseline", "cbam"}:
        raise ValueError("model_variant must be 'baseline' or 'cbam'.")
    return DRClassifier(dropout=dropout, use_cbam=model_variant == "cbam", pretrained=pretrained)
