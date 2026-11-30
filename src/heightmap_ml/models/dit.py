"""Compact spatially conditioned DiT using adaLN-Zero and fixed 2D positions.

The architectural pattern follows Peebles & Xie (arXiv:2212.09748), but this is
an original, smaller terrain implementation; it is not their ImageNet model.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import SinusoidalTimeEmbedding, initialize, validate_condition, zero_module


def positional_embedding_2d(height: int, width: int, dimension: int, device, dtype) -> torch.Tensor:
    if dimension % 4:
        raise ValueError("2D sinusoidal embedding dimension must be divisible by four")
    y, x = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    frequencies = torch.exp(-math.log(10_000.0) * torch.arange(dimension // 4, device=device).float() / (dimension // 4))
    y_angles = y.reshape(-1, 1).float() * frequencies[None]
    x_angles = x.reshape(-1, 1).float() * frequencies[None]
    return torch.cat((y_angles.sin(), y_angles.cos(), x_angles.sin(), x_angles.cos()), dim=-1).to(dtype)[None]


class _Attention(nn.Module):
    def __init__(self, dimension: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(dimension, 3 * dimension)
        self.projection = nn.Linear(dimension, dimension)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, dimension = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.heads, dimension // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        h = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.projection(h.transpose(1, 2).reshape(batch, tokens, dimension))


class DiTBlock(nn.Module):
    def __init__(self, dimension: int, num_heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dimension, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dimension, elementwise_affine=False, eps=1e-6)
        self.attention = _Attention(dimension, num_heads, dropout)
        hidden = int(dimension * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dimension, hidden), nn.GELU(approximate="tanh"),
                                 nn.Dropout(dropout), nn.Linear(hidden, dimension))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dimension, 6 * dimension))

    def forward(self, x: torch.Tensor, t_embedding: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(t_embedding).to(x.dtype).chunk(6, dim=1)
        h = self.norm1(x) * (1 + scale1[:, None]) + shift1[:, None]
        x = x + gate1[:, None] * self.attention(h)
        h = self.norm2(x) * (1 + scale2[:, None]) + shift2[:, None]
        return x + gate2[:, None] * self.mlp(h)


class DiT(nn.Module):
    def __init__(self, in_channels: int = 1, cond_channels: int = 4, hidden_size: int = 256,
                 depth: int = 6, num_heads: int = 4, patch_size: int = 8,
                 mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        if hidden_size < 4 or hidden_size % 4 or num_heads < 1 or hidden_size % num_heads:
            raise ValueError("hidden_size must be divisible by both four and num_heads")
        if min(in_channels, cond_channels, depth, patch_size) < 1 or mlp_ratio <= 0 or not 0 <= dropout < 1:
            raise ValueError("Invalid channels/depth/patch_size/MLP/dropout configuration")
        self.in_channels, self.cond_channels = in_channels, cond_channels
        self.patch_size, self.hidden_size = patch_size, hidden_size
        self.patch_embedding = nn.Conv2d(in_channels + cond_channels, hidden_size, patch_size, stride=patch_size)
        self.time_embedding = nn.Sequential(SinusoidalTimeEmbedding(hidden_size),
                                            nn.Linear(hidden_size, 4 * hidden_size), nn.SiLU(),
                                            nn.Linear(4 * hidden_size, hidden_size))
        self.blocks = nn.ModuleList([DiTBlock(hidden_size, num_heads, mlp_ratio, dropout) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))
        self.head = nn.Linear(hidden_size, patch_size * patch_size * in_channels)
        self.apply(initialize)
        # Patchification behaves as a linear projection of each flattened patch.
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for block in self.blocks:
            zero_module(block.modulation[-1])
        zero_module(self.final_modulation[-1])
        zero_module(self.head)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        validate_condition(x, cond, self.cond_channels)
        if x.shape[1] != self.in_channels or t.ndim != 1 or t.shape[0] != x.shape[0]:
            raise ValueError("Incorrect noisy input channels or timestep shape")
        if any(s % self.patch_size for s in x.shape[-2:]):
            raise ValueError("DiT spatial dimensions must be divisible by patch_size")
        h = self.patch_embedding(torch.cat((x, cond.to(x.dtype)), dim=1))
        batch, _, grid_h, grid_w = h.shape
        h = h.flatten(2).transpose(1, 2)
        h = h + positional_embedding_2d(grid_h, grid_w, self.hidden_size, h.device, h.dtype)
        time = self.time_embedding(t)
        for block in self.blocks:
            h = block(h, time)
        shift, scale = self.final_modulation(time).to(h.dtype).chunk(2, dim=1)
        h = self.head(self.final_norm(h) * (1 + scale[:, None]) + shift[:, None])
        p = self.patch_size
        return h.reshape(batch, grid_h, grid_w, p, p, self.in_channels).permute(0, 5, 1, 3, 2, 4).reshape(
            batch, self.in_channels, grid_h * p, grid_w * p
        )
