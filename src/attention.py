"""Parallel channel and spatial attention (CBAM) for retinal features."""

from __future__ import annotations

import torch
from torch import nn


class ChannelAttention(nn.Module):
    """Highlights feature channels that carry useful lesion information."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.average_pool = nn.AdaptiveAvgPool2d(1)
        self.maximum_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.gate = nn.Sigmoid()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        weights = self.mlp(self.average_pool(features)) + self.mlp(self.maximum_pool(features))
        return self.gate(weights)


class SpatialAttention(nn.Module):
    """Highlights locations in the retinal image that influence the decision."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.convolution = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.gate = nn.Sigmoid()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        average = torch.mean(features, dim=1, keepdim=True)
        maximum, _ = torch.max(features, dim=1, keepdim=True)
        return self.gate(self.convolution(torch.cat([average, maximum], dim=1)))


class ParallelCBAM(nn.Module):
    """Run channel and spatial attention in parallel and combine both refinements."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        channel_refined = features * self.channel_attention(features)
        spatial_refined = features * self.spatial_attention(features)
        # Residual combination preserves original backbone features.
        return features + channel_refined + spatial_refined
