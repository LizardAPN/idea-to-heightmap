"""Small factor-four KL autoencoder for normalized scalar terrain maps.

This is a train-from-scratch terrain VAE, not Stable Diffusion's pretrained VAE.
No spatial skip connections bypass its bottleneck and no tanh clips the height.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import ResidualBlock, group_norm, initialize


class TerrainVAE(nn.Module):
    downsample_factor = 4

    def __init__(self, in_channels: int = 1, latent_channels: int = 4, base_channels: int = 32):
        super().__init__()
        if min(in_channels, latent_channels) < 1 or base_channels < 4:
            raise ValueError("Positive channel counts and base_channels >= 4 are required")
        self.in_channels, self.latent_channels = in_channels, latent_channels
        b = base_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, b, 3, padding=1), ResidualBlock(b, b),
            nn.Conv2d(b, 2 * b, 3, stride=2, padding=1), ResidualBlock(2 * b, 2 * b),
            ResidualBlock(2 * b, 2 * b), nn.Conv2d(2 * b, 4 * b, 3, stride=2, padding=1),
            ResidualBlock(4 * b, 4 * b), group_norm(4 * b), nn.SiLU(),
            nn.Conv2d(4 * b, 2 * latent_channels, 1),
        )
        self.decoder_input = nn.Sequential(nn.Conv2d(latent_channels, 4 * b, 3, padding=1),
                                           ResidualBlock(4 * b, 4 * b))
        self.decoder_up1 = nn.Sequential(nn.Conv2d(4 * b, 2 * b, 3, padding=1),
                                         ResidualBlock(2 * b, 2 * b), ResidualBlock(2 * b, 2 * b))
        self.decoder_up2 = nn.Sequential(nn.Conv2d(2 * b, b, 3, padding=1), ResidualBlock(b, b),
                                         group_norm(b), nn.SiLU(), nn.Conv2d(b, in_channels, 3, padding=1))
        self.apply(initialize)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != self.in_channels or any(s % 4 for s in x.shape[-2:]):
            raise ValueError("VAE expects BCHW input with spatial sizes divisible by four")
        mu, logvar = self.encoder(x).chunk(2, dim=1)
        return mu, logvar.clamp(-20.0, 10.0)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor,
                       generator: torch.Generator | None = None) -> torch.Tensor:
        if mu.shape != logvar.shape:
            raise ValueError("mu and logvar must have identical shapes")
        # Float32 exponentiation protects KL/sampling against fp16 overflow.
        std = torch.exp(0.5 * logvar.float().clamp(-20.0, 10.0))
        noise = torch.randn(mu.shape, device=mu.device, dtype=torch.float32, generator=generator)
        return (mu.float() + std * noise).to(mu.dtype)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim != 4 or z.shape[1] != self.latent_channels:
            raise ValueError("Incorrect latent tensor shape")
        h = self.decoder_input(z)
        h = self.decoder_up1(F.interpolate(h, scale_factor=2, mode="nearest"))
        return self.decoder_up2(F.interpolate(h, scale_factor=2, mode="nearest"))

    def forward(self, x: torch.Tensor, generator: torch.Generator | None = None,
                sample_posterior: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        latent = self.reparameterize(mu, logvar, generator) if sample_posterior else mu
        return self.decode(latent), mu, logvar
