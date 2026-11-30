"""Shared compact terrain-network blocks; original research implementations.

Conv weights use Kaiming-normal with ReLU gain as an explicit approximation for
SiLU. Linear weights use Xavier-uniform. Special zero heads/modulations are reset
after this generic initializer. No BatchNorm or pretrained weights are used.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def group_norm(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels, eps=1e-5)


def initialize(module: nn.Module) -> None:
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.GroupNorm, nn.LayerNorm)):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def zero_module(module: nn.Module) -> nn.Module:
    for parameter in module.parameters():
        nn.init.zeros_(parameter)
    return module


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dimension: int, max_period: float = 10_000.0):
        super().__init__()
        if dimension < 2:
            raise ValueError("Time embedding dimension must be >= 2")
        self.dimension = dimension
        self.max_period = max_period

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        if timesteps.ndim != 1:
            raise ValueError("timesteps must have shape [batch]")
        half = self.dimension // 2
        frequencies = torch.exp(
            -math.log(self.max_period) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / half
        )
        angles = timesteps.float()[:, None] * frequencies[None]
        embeddings = torch.cat((angles.cos(), angles.sin()), dim=-1)
        return F.pad(embeddings, (0, self.dimension % 2))


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int | None = None, dropout: float = 0.0):
        super().__init__()
        self.norm1 = group_norm(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = group_norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)
        self.dropout = nn.Dropout(dropout)
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, 2 * out_channels)) if time_dim else None

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.norm2(h)
        if self.time_projection is not None:
            if time_embedding is None:
                raise ValueError("A timestep embedding is required for this residual block")
            scale, shift = self.time_projection(time_embedding).to(h.dtype).chunk(2, dim=1)
            h = h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        return self.skip(x) + self.conv2(self.dropout(F.silu(h)))


def validate_condition(x: torch.Tensor, cond: torch.Tensor, cond_channels: int) -> None:
    if x.ndim != 4 or cond.ndim != 4:
        raise ValueError("Input and condition must be BCHW tensors")
    if cond.shape[0] != x.shape[0] or cond.shape[1] != cond_channels or cond.shape[-2:] != x.shape[-2:]:
        raise ValueError("Condition must match batch/spatial dimensions and the configured channel count")
    if cond.device != x.device:
        raise ValueError("Input and condition must be on the same device")
