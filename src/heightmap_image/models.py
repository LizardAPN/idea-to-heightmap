"""Image-conditioned terrain regression, pixel DDPM, latent U-Net and latent DiT.

Image tokens and terrain cells are distinct coordinate systems. Cross-attention
learns their correspondence; perspective RGB is never concatenated as if it were
an aligned top-down raster. The optional two-channel geometry condition contains
only an independently estimated/user-supplied height and its presence mask.

All four families accept RGB and physical extent at inference. Ground-truth
camera poses, coarse targets and hidden elevation anchors are not model inputs.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from heightmap_ml.models.blocks import ResidualBlock, SinusoidalTimeEmbedding, group_norm, initialize, zero_module
from heightmap_ml.models.dit import positional_embedding_2d
from heightmap_ml.models.vae import TerrainVAE

from .encoders import SpatialImageEncoder


Condition = dict[str, torch.Tensor | None]


def unconditional_condition(condition: Condition) -> Condition:
    """Remove image AND geometric evidence; retain the requested physical extent."""
    return {
        "tokens": torch.zeros_like(condition["tokens"]),
        "extent": condition["extent"],
        "geometry": None if condition.get("geometry") is None else torch.zeros_like(condition["geometry"]),
    }


def _extent_tensor(extent_m, batch: int, device) -> torch.Tensor:
    extent = torch.as_tensor(extent_m, device=device, dtype=torch.float32)
    if extent.ndim == 0:
        extent = extent.expand(batch)
    elif extent.numel() == batch:
        extent = extent.reshape(batch)
    else:
        raise ValueError("extent_m must be a scalar or one physical width per batch item")
    if not torch.isfinite(extent).all() or torch.any(extent <= 0):
        raise ValueError("All physical extents must be finite and positive")
    return extent


def resize_geometry(geometry: torch.Tensor | None, reference: torch.Tensor) -> torch.Tensor:
    """Pool values by known mass, preserving sparse observations at latent scale.

    Channel 0 is normalized height; channel 1 is a presence/confidence mask.
    Unknown heights may be NaN, but every observed height must be finite. Output
    contains zero in unknown locations. Downsampling is mask-weighted; upsampling
    uses nearest-neighbor replication to avoid inventing observed support.
    """
    batch, _, height, width = reference.shape
    if geometry is None:
        return reference.new_zeros((batch, 2, height, width))
    if geometry.ndim != 4 or geometry.shape[:2] != (batch, 2):
        raise ValueError("Geometry must have shape [B,2,H,W]: normalized height and presence")
    if geometry.device != reference.device:
        raise ValueError("Geometry and noisy height must be on the same device")
    value, mask = geometry[:, :1].float(), geometry[:, 1:2].float()
    if not torch.isfinite(mask).all() or torch.any(mask < 0) or torch.any(mask > 1):
        raise ValueError("Geometry presence must be finite in [0,1]")
    observed = mask > 0
    if torch.any(observed & ~torch.isfinite(value)):
        raise ValueError("Geometry has a nonfinite observed height")
    value = torch.where(observed, value, torch.zeros_like(value))
    if tuple(value.shape[-2:]) != (height, width):
        if height <= value.shape[-2] and width <= value.shape[-1]:
            mass = F.adaptive_avg_pool2d(mask, (height, width))
            total = F.adaptive_avg_pool2d(value * mask, (height, width))
            value = torch.where(mass > 0, total / mass.clamp_min(1e-8), 0.)
            # Preserve fractional support instead of inflating one anchor into
            # a fully certain latent cell.
            mask = mass
        else:
            value = F.interpolate(value, size=(height, width), mode="nearest")
            mask = F.interpolate(mask, size=(height, width), mode="nearest")
    return torch.cat((value, mask), dim=1).to(reference.dtype)


def _coordinates(reference: torch.Tensor) -> torch.Tensor:
    """Map row zero is far/north (+Z); columns increase east/right (+X)."""
    h, w = reference.shape[-2:]
    z, x = torch.meshgrid(
        torch.linspace(1., -1., h, device=reference.device, dtype=reference.dtype),
        torch.linspace(-1., 1., w, device=reference.device, dtype=reference.dtype), indexing="ij"
    )
    return torch.stack((x, z), dim=0).unsqueeze(0).expand(reference.shape[0], -1, -1, -1)


class CrossAttention(nn.Module):
    """Map queries attend to spatial image keys/values using memory-efficient SDPA."""

    def __init__(self, dimension: int, context_dim: int, heads: int = 4, dropout: float = 0.):
        super().__init__()
        if dimension < 4 or dimension % 4 or heads < 1 or dimension % heads:
            raise ValueError("Attention dimension must be divisible by four and the number of heads")
        self.dimension, self.heads, self.dropout = dimension, heads, float(dropout)
        self.query_norm = nn.LayerNorm(dimension)
        self.context_norm = nn.LayerNorm(context_dim)
        self.query = nn.Linear(dimension, dimension)
        self.key_value = nn.Linear(context_dim, 2 * dimension)
        self.projection = nn.Linear(dimension, dimension)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        batch, count, dimension = query.shape
        if context.ndim != 3 or context.shape[0] != batch:
            raise ValueError("Image context must have shape [B,N,D]")
        q = self.query(self.query_norm(query)).reshape(batch, count, self.heads, dimension // self.heads)
        kv = self.key_value(self.context_norm(context)).reshape(
            batch, context.shape[1], 2, self.heads, dimension // self.heads
        )
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
        result = F.scaled_dot_product_attention(
            q.transpose(1, 2), k, v, dropout_p=self.dropout if self.training else 0.
        )
        return self.projection(result.transpose(1, 2).reshape(batch, count, dimension))


class SpatialCrossAttention(nn.Module):
    def __init__(self, channels: int, context_dim: int, heads: int, dropout: float):
        super().__init__()
        self.attention = CrossAttention(channels, context_dim, heads, dropout)

    def forward(self, feature: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feature.shape
        query = feature.flatten(2).transpose(1, 2)
        positions = positional_embedding_2d(h, w, c, feature.device, feature.dtype)
        attended = self.attention(query + positions, tokens)
        return feature + attended.transpose(1, 2).reshape(b, c, h, w)


class ImageUNet(nn.Module):
    """Time/extent FiLM residual U-Net with cross-attention at selected levels."""

    def __init__(self, in_channels: int = 1, context_dim: int = 128, base_channels: int = 32,
                 channel_mults=(1, 2, 4), num_res_blocks: int = 1, attention_heads: int = 4,
                 attention_levels=None, dropout: float = 0.):
        super().__init__()
        if base_channels < 4 or base_channels % 4 or not channel_mults:
            raise ValueError("base_channels must be a multiple of four and channel_mults must be nonempty")
        if num_res_blocks < 1 or not 0 <= dropout < 1 or in_channels < 1:
            raise ValueError("Invalid residual block count, channels or dropout")
        if any(not isinstance(m, int) or isinstance(m, bool) or m < 1 for m in channel_mults):
            raise ValueError("channel_mults must contain positive integers")
        channels = [base_channels * m for m in channel_mults]
        levels = set(attention_levels if attention_levels is not None else [len(channels) - 1])
        if any(not isinstance(level, int) or level < 0 or level >= len(channels) for level in levels):
            raise ValueError("attention_levels contains an invalid encoder level")
        self.in_channels = in_channels
        self.required_multiple = 2 ** (len(channels) - 1)
        embed_dim = base_channels * 4
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(base_channels), nn.Linear(base_channels, embed_dim),
            nn.SiLU(), nn.Linear(embed_dim, embed_dim)
        )
        self.extent_embedding = nn.Sequential(nn.Linear(1, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim))
        # Geometry always has two channels, even for an image-only experiment.
        self.stem = nn.Conv2d(in_channels + 2 + 2, channels[0], 3, padding=1)
        self.encoder = nn.ModuleList()
        self.encoder_attention = nn.ModuleList()
        self.downsample = nn.ModuleList()
        current = channels[0]
        for level, width in enumerate(channels):
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(ResidualBlock(current, width, embed_dim, dropout))
                current = width
            self.encoder.append(blocks)
            self.encoder_attention.append(
                SpatialCrossAttention(width, context_dim, attention_heads, dropout) if level in levels else nn.Identity()
            )
            if level < len(channels) - 1:
                self.downsample.append(nn.Conv2d(current, current, 3, stride=2, padding=1))
        self.middle = nn.ModuleList((ResidualBlock(current, current, embed_dim, dropout),
                                    ResidualBlock(current, current, embed_dim, dropout)))
        self.middle_attention = SpatialCrossAttention(current, context_dim, attention_heads, dropout)
        self.upsample = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for width in reversed(channels[:-1]):
            self.upsample.append(nn.Conv2d(current, width, 3, padding=1))
            blocks = nn.ModuleList([ResidualBlock(width * 2, width, embed_dim, dropout)])
            blocks.extend(ResidualBlock(width, width, embed_dim, dropout) for _ in range(num_res_blocks - 1))
            self.decoder.append(blocks)
            current = width
        self.final_norm = group_norm(current)
        self.head = nn.Conv2d(current, in_channels, 3, padding=1)
        self.apply(initialize)
        zero_module(self.head)

    def forward(self, x: torch.Tensor, t: torch.Tensor, condition: Condition) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError("Noisy input must be BCHW with the configured channel count")
        if any(size % self.required_multiple for size in x.shape[-2:]):
            raise ValueError(f"U-Net spatial dimensions must be divisible by {self.required_multiple}")
        if t.ndim != 1 or t.shape[0] != x.shape[0]:
            raise ValueError("Timesteps must have shape [batch]")
        tokens = condition["tokens"]
        if tokens.device != x.device:
            raise ValueError("Image condition and noisy height must be on the same device")
        extent = _extent_tensor(condition["extent"], x.shape[0], x.device)
        embed = self.time_embedding(t) + self.extent_embedding(torch.log2(extent[:, None] / 1024.))
        h = self.stem(torch.cat((x, resize_geometry(condition.get("geometry"), x), _coordinates(x)), dim=1))
        skips = []
        for level, (blocks, attention) in enumerate(zip(self.encoder, self.encoder_attention)):
            for block in blocks:
                h = block(h, embed)
            if not isinstance(attention, nn.Identity):
                h = attention(h, tokens)
            if level < len(self.downsample):
                skips.append(h)
                h = self.downsample[level](h)
        h = self.middle[0](h, embed)
        h = self.middle_attention(h, tokens)
        h = self.middle[1](h, embed)
        for upsample, blocks in zip(self.upsample, self.decoder):
            skip = skips.pop()
            h = upsample(F.interpolate(h, size=skip.shape[-2:], mode="nearest"))
            h = torch.cat((h, skip), dim=1)
            for block in blocks:
                h = block(h, embed)
        return self.head(F.silu(self.final_norm(h)))


class ImageDiTBlock(nn.Module):
    """adaLN-Zero self-attention/MLP plus spatial image cross-attention."""

    def __init__(self, dimension: int, context_dim: int, heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        self.norm_self = nn.LayerNorm(dimension, elementwise_affine=False, eps=1e-6)
        self.norm_mlp = nn.LayerNorm(dimension, elementwise_affine=False, eps=1e-6)
        self.self_attention = nn.MultiheadAttention(dimension, heads, dropout=dropout, batch_first=True)
        self.cross_attention = CrossAttention(dimension, context_dim, heads, dropout)
        self.mlp = nn.Sequential(nn.Linear(dimension, int(dimension * mlp_ratio)), nn.GELU(approximate="tanh"),
                                 nn.Dropout(dropout), nn.Linear(int(dimension * mlp_ratio), dimension))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dimension, 9 * dimension))

    def forward(self, x: torch.Tensor, embedding: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2, shift3, scale3, gate3 = self.modulation(embedding).to(x.dtype).chunk(9, -1)
        h = self.norm_self(x) * (1 + scale1[:, None]) + shift1[:, None]
        x = x + gate1[:, None] * self.self_attention(h, h, h, need_weights=False)[0]
        h = x * (1 + scale2[:, None]) + shift2[:, None]
        x = x + gate2[:, None] * self.cross_attention(h, tokens)
        h = self.norm_mlp(x) * (1 + scale3[:, None]) + shift3[:, None]
        return x + gate3[:, None] * self.mlp(h)


class ImageDiT(nn.Module):
    """Compact latent DiT; the terrain VAE is shared with the LDM experiment."""

    def __init__(self, in_channels: int = 4, context_dim: int = 128, hidden_size: int = 192,
                 depth: int = 4, num_heads: int = 4, patch_size: int = 2,
                 mlp_ratio: float = 4., dropout: float = 0.):
        super().__init__()
        if hidden_size < 4 or hidden_size % 4 or num_heads < 1 or hidden_size % num_heads:
            raise ValueError("DiT hidden_size must be divisible by four and num_heads")
        if min(in_channels, depth, patch_size) < 1 or mlp_ratio <= 0 or not 0 <= dropout < 1:
            raise ValueError("Invalid DiT dimensions/dropout")
        self.in_channels, self.patch_size, self.hidden_size = in_channels, patch_size, hidden_size
        self.patch_embedding = nn.Conv2d(in_channels + 4, hidden_size, patch_size, stride=patch_size)
        self.time_embedding = nn.Sequential(SinusoidalTimeEmbedding(hidden_size),
                                            nn.Linear(hidden_size, hidden_size * 4), nn.SiLU(),
                                            nn.Linear(hidden_size * 4, hidden_size))
        self.extent_embedding = nn.Sequential(nn.Linear(1, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))
        self.blocks = nn.ModuleList(
            ImageDiTBlock(hidden_size, context_dim, num_heads, mlp_ratio, dropout) for _ in range(depth)
        )
        self.final_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))
        self.head = nn.Linear(hidden_size, patch_size * patch_size * in_channels)
        self.apply(initialize)
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for block in self.blocks:
            zero_module(block.modulation[-1])
        zero_module(self.final_modulation[-1])
        zero_module(self.head)

    def forward(self, x: torch.Tensor, t: torch.Tensor, condition: Condition) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError("Noisy latent input must be BCHW with the configured channels")
        if any(size % self.patch_size for size in x.shape[-2:]):
            raise ValueError("DiT latent dimensions must be divisible by patch_size")
        if t.ndim != 1 or t.shape[0] != x.shape[0]:
            raise ValueError("Timesteps must have shape [batch]")
        tokens = condition["tokens"]
        extent = _extent_tensor(condition["extent"], x.shape[0], x.device)
        embed = self.time_embedding(t) + self.extent_embedding(torch.log2(extent[:, None] / 1024.))
        h = self.patch_embedding(torch.cat((x, resize_geometry(condition.get("geometry"), x), _coordinates(x)), dim=1))
        b, _, gh, gw = h.shape
        h = h.flatten(2).transpose(1, 2)
        h = h + positional_embedding_2d(gh, gw, self.hidden_size, h.device, h.dtype)
        for block in self.blocks:
            h = block(h, embed, tokens)
        shift, scale = self.final_modulation(embed).to(h.dtype).chunk(2, -1)
        h = self.head(self.final_norm(h) * (1 + scale[:, None]) + shift[:, None])
        p = self.patch_size
        return h.reshape(b, gh, gw, p, p, self.in_channels).permute(0, 5, 1, 3, 2, 4).reshape(
            b, self.in_channels, gh * p, gw * p
        )


class ImageTerrainSystem(nn.Module):
    """Small shared facade for training, EMA, checkpointing and inference."""

    def __init__(self, config: dict[str, Any], *, initialize_pretrained: bool = True):
        super().__init__()
        self.family = str(config.get("family", "ddpm"))
        if self.family not in ("unet", "ddpm", "ldm", "dit"):
            raise ValueError("family must be unet, ddpm, ldm or dit")
        self.encoder = SpatialImageEncoder(config.get("encoder"), initialize_pretrained=initialize_pretrained)
        self.uses_latent = self.family in ("ldm", "dit")
        options = dict(config.get("model", {}))
        unet_keys = {"base_channels", "channel_mults", "num_res_blocks", "attention_heads", "attention_levels", "dropout"}
        dit_keys = {"hidden_size", "depth", "num_heads", "patch_size", "mlp_ratio", "dropout"}
        if set(options) - (unet_keys | dit_keys):
            raise ValueError(f"Unknown model options: {sorted(set(options) - (unet_keys | dit_keys))}")
        vae_options = config.get("vae", {})
        self.latent_channels = int(vae_options.get("latent_channels", 4)) if self.uses_latent else 1
        self.vae = TerrainVAE(latent_channels=self.latent_channels, base_channels=int(vae_options.get("base_channels", 32))) if self.uses_latent else None
        if self.family == "dit":
            self.denoiser = ImageDiT(in_channels=self.latent_channels, context_dim=self.encoder.token_dim,
                                     **{key: value for key, value in options.items() if key in dit_keys})
        else:
            self.denoiser = ImageUNet(in_channels=self.latent_channels, context_dim=self.encoder.token_dim,
                                      **{key: value for key, value in options.items() if key in unet_keys})

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        return self.encoder(image)

    def encode_condition(self, image: torch.Tensor, extent_m, drop_probability: float = 0.,
                         geometry: torch.Tensor | None = None, generator: torch.Generator | None = None) -> Condition:
        if not math.isfinite(drop_probability) or not 0 <= drop_probability <= 1:
            raise ValueError("drop_probability must lie in [0,1]")
        tokens = self.encode_image(image)
        extent = _extent_tensor(extent_m, image.shape[0], image.device)
        if geometry is not None:
            if geometry.ndim != 4 or geometry.shape[1] != 2:
                raise ValueError("Geometry must have shape [B,2,H,W]")
            if geometry.device != image.device:
                raise ValueError("Geometry and image must be on the same device")
            # Validate/sanitize without changing its original map resolution.
            geometry = resize_geometry(geometry, geometry[:, :1])
            if geometry.shape[0] != image.shape[0]:
                raise ValueError("Geometry and image batch sizes differ")
        if drop_probability:
            keep = torch.rand((image.shape[0],), device=image.device, generator=generator) >= drop_probability
            tokens = tokens * keep[:, None, None].to(tokens.dtype)
            if geometry is not None:
                geometry = geometry * keep[:, None, None, None].to(geometry.dtype)
        return {"tokens": tokens, "extent": extent, "geometry": geometry}

    def predict(self, x: torch.Tensor, t: torch.Tensor, condition: Condition) -> torch.Tensor:
        return self.denoiser(x, t, condition)

    def forward(self, x: torch.Tensor, t: torch.Tensor, condition: Condition) -> torch.Tensor:
        return self.predict(x, t, condition)

    def regress(self, condition: Condition, height_size: int | tuple[int, int]) -> torch.Tensor:
        if self.family != "unet":
            raise ValueError("regress is only available for family=unet")
        h, w = (height_size, height_size) if isinstance(height_size, int) else tuple(height_size)
        tokens = condition["tokens"]
        query = tokens.new_zeros((tokens.shape[0], 1, h, w))
        t = torch.zeros(tokens.shape[0], device=tokens.device, dtype=torch.long)
        return self.predict(query, t, condition)

    def noise_shape(self, batch_size: int, height_size: int | tuple[int, int]) -> tuple[int, int, int, int]:
        h, w = (height_size, height_size) if isinstance(height_size, int) else tuple(height_size)
        divisor = 4 if self.uses_latent else 1
        if h % divisor or w % divisor:
            raise ValueError("Latent models require height dimensions divisible by four")
        return batch_size, self.latent_channels, h // divisor, w // divisor


def build_system(config: dict, *, initialize_pretrained: bool = True) -> ImageTerrainSystem:
    return ImageTerrainSystem(config, initialize_pretrained=initialize_pretrained)
