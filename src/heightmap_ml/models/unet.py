"""Deterministic and epsilon-predicting conditional residual U-Nets."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import ResidualBlock, SinusoidalTimeEmbedding, group_norm, initialize, validate_condition, zero_module


class _UNetCore(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, base_channels: int,
                 channel_mults: tuple[int, ...], num_res_blocks: int, time_dim: int | None,
                 dropout: float):
        super().__init__()
        if base_channels < 4 or not channel_mults or any(int(m) != m or m <= 0 for m in channel_mults):
            raise ValueError("base_channels >= 4 and positive integer channel multipliers are required")
        if num_res_blocks < 1 or not 0 <= dropout < 1:
            raise ValueError("num_res_blocks >= 1 and 0 <= dropout < 1 are required")
        channels = [base_channels * int(m) for m in channel_mults]
        self.required_multiple = 2 ** (len(channels) - 1)
        self.stem = nn.Conv2d(input_channels, channels[0], 3, padding=1)
        self.encoder = nn.ModuleList()
        self.downsample = nn.ModuleList()
        current = channels[0]
        for level, width in enumerate(channels):
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(ResidualBlock(current, width, time_dim, dropout))
                current = width
            self.encoder.append(blocks)
            if level < len(channels) - 1:
                self.downsample.append(nn.Conv2d(current, current, 3, stride=2, padding=1))
        self.middle = nn.ModuleList([ResidualBlock(current, current, time_dim, dropout) for _ in range(2)])
        self.upsample = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for width in reversed(channels[:-1]):
            self.upsample.append(nn.Conv2d(current, width, 3, padding=1))
            blocks = nn.ModuleList([ResidualBlock(2 * width, width, time_dim, dropout)])
            blocks.extend(ResidualBlock(width, width, time_dim, dropout) for _ in range(num_res_blocks - 1))
            self.decoder.append(blocks)
            current = width
        self.final_norm = group_norm(current)
        self.head = nn.Conv2d(current, output_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 4 or any(size % self.required_multiple for size in x.shape[-2:]):
            raise ValueError(f"Spatial dimensions must be divisible by {self.required_multiple}")
        h = self.stem(x)
        skips = []
        for level, blocks in enumerate(self.encoder):
            for block in blocks:
                h = block(h, time_embedding)
            if level < len(self.downsample):
                skips.append(h)
                h = self.downsample[level](h)
        for block in self.middle:
            h = block(h, time_embedding)
        for upsample, blocks in zip(self.upsample, self.decoder):
            skip = skips.pop()
            h = upsample(F.interpolate(h, size=skip.shape[-2:], mode="nearest"))
            h = torch.cat((h, skip), dim=1)
            for block in blocks:
                h = block(h, time_embedding)
        return self.head(F.silu(self.final_norm(h)))


class UNetRegressor(nn.Module):
    """Predict terrain correction to coarse*presence; output remains unbounded.

    Set residual_output=False for plain regression. In either case the final
    correction head starts at zero, giving a transparent coarse/zero baseline.
    """

    def __init__(self, cond_channels: int = 4, base_channels: int = 32,
                 channel_mults: tuple[int, ...] = (1, 2, 4), num_res_blocks: int = 2,
                 dropout: float = 0.0, residual_output: bool = True):
        super().__init__()
        if cond_channels < 1 or (residual_output and cond_channels < 2):
            raise ValueError("Residual output requires coarse height and presence channels")
        self.cond_channels = cond_channels
        self.residual_output = residual_output
        self.core = _UNetCore(cond_channels, 1, base_channels, channel_mults, num_res_blocks, None, dropout)
        self.apply(initialize)
        zero_module(self.core.head)

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        if cond.ndim != 4 or cond.shape[1] != self.cond_channels:
            raise ValueError(f"Expected condition [B,{self.cond_channels},H,W]")
        correction = self.core(cond)
        return correction + cond[:, :1] * cond[:, 1:2] if self.residual_output else correction


class ConditionalUNet(nn.Module):
    """Epsilon denoiser for either height pixels or separately scaled VAE latents."""

    def __init__(self, in_channels: int = 1, cond_channels: int = 4, base_channels: int = 32,
                 channel_mults: tuple[int, ...] = (1, 2, 4), num_res_blocks: int = 2,
                 dropout: float = 0.0):
        super().__init__()
        if in_channels < 1 or cond_channels < 1:
            raise ValueError("Input/condition channel counts must be positive")
        self.in_channels = in_channels
        self.cond_channels = cond_channels
        time_dim = base_channels * 4
        self.time_embedding = nn.Sequential(SinusoidalTimeEmbedding(base_channels),
                                            nn.Linear(base_channels, time_dim), nn.SiLU(),
                                            nn.Linear(time_dim, time_dim))
        self.core = _UNetCore(in_channels + cond_channels, in_channels, base_channels,
                              channel_mults, num_res_blocks, time_dim, dropout)
        self.apply(initialize)
        zero_module(self.core.head)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        validate_condition(x, cond, self.cond_channels)
        if x.shape[1] != self.in_channels or t.ndim != 1 or t.shape[0] != x.shape[0]:
            raise ValueError("Incorrect noisy input channels or timestep shape")
        return self.core(torch.cat((x, cond.to(x.dtype)), dim=1), self.time_embedding(t))
