"""Spatial image encoders with explicit, reproducible pretrained-weight access.

``tiny`` is a trainable CNN for pipeline checks, not a replacement for DINOv2.
The DINOv2 source is pinned to a verified upstream commit. No model is silently
substituted when its code or weights are unavailable. Checkpoint reconstruction
uses ``initialize_pretrained=False`` and never needs a network connection after
the pinned source has been cached (or supplied through ``local_repo``).

Upstream source: https://github.com/facebookresearch/dinov2/tree/
7764ea0f912e53c92e82eb78a2a1631e92725fc8 (ordinary DINOv2: Apache-2.0).
"""

from __future__ import annotations

import contextlib
import math
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from heightmap_ml.models.blocks import group_norm, initialize
from heightmap_ml.models.dit import positional_embedding_2d


DEFAULT_DINO_REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"
DINO_FEATURE_BLOCKS = (2, 5, 8, 11)
DINO_DIMENSIONS = {"dinov2_vits14": 384, "dinov2_vitb14": 768}


def _cached_repo(repo: str) -> Path:
    """Match Torch Hub's public cache-directory convention without network IO."""
    match = re.fullmatch(r"facebookresearch/dinov2:([0-9a-f]{40})", repo)
    if match is None:
        raise ValueError("encoder.repo must pin facebookresearch/dinov2 to a full 40-character commit SHA")
    return Path(torch.hub.get_dir()) / f"facebookresearch_dinov2_{match.group(1)}"


def _dinov2(name: str, options: dict, initialize_pretrained: bool) -> nn.Module:
    repo = str(options.get("repo", DEFAULT_DINO_REPO))
    cache = _cached_repo(repo)
    local = options.get("local_repo")
    allowed = bool(options.get("allow_download", False)) and initialize_pretrained
    if local:
        source = Path(local).expanduser().resolve()
        if not (source / "hubconf.py").is_file():
            raise FileNotFoundError(f"DINOv2 local_repo has no hubconf.py: {source}")
    elif (cache / "hubconf.py").is_file():
        source = cache
    else:
        source = None
    if source is None and not allowed:
        raise FileNotFoundError(
            "Pinned DINOv2 source is not cached. Run the notebook's explicit model-download cell "
            "with encoder.allow_download=True, or set encoder.local_repo to the pinned checkout. "
            "The tiny encoder must be selected explicitly for an offline smoke experiment."
        )
    # Always construct with pretrained=False: model-weight IO is handled below,
    # separately from executing the explicitly selected upstream Hub source.
    if source is None:
        backbone = torch.hub.load(repo, name, pretrained=False, trust_repo=True, skip_validation=True)
    else:
        backbone = torch.hub.load(str(source), name, source="local", pretrained=False)
    if initialize_pretrained and bool(options.get("pretrained", True)):
        filename = f"{name}_pretrain.pth"
        weight_path = Path(torch.hub.get_dir()) / "checkpoints" / filename
        explicit_weights = options.get("weights_path")
        if explicit_weights:
            weight_path = Path(explicit_weights).expanduser().resolve()
            if not weight_path.is_file():
                raise FileNotFoundError(f"DINOv2 weights_path does not exist: {weight_path}")
        if weight_path.is_file():
            state = torch.load(weight_path, map_location="cpu", weights_only=True)
        elif allowed:
            url = f"https://dl.fbaipublicfiles.com/dinov2/{name}/{filename}"
            state = torch.hub.load_state_dict_from_url(url, map_location="cpu", weights_only=True, progress=True)
        else:
            raise FileNotFoundError(
                f"DINOv2 weights are not cached at {weight_path}. Enable the notebook's explicit "
                "download step, or supply encoder.weights_path. No random substitute was loaded."
            )
        backbone.load_state_dict(state, strict=True)
    return backbone


class SpatialImageEncoder(nn.Module):
    """RGB [0,1] -> spatial tokens, with ImageNet normalization owned here.

    The projection always remains trainable; ``freeze`` controls the backbone.
    A frozen backbone stays in eval mode even when its parent enters train mode.
    ``token_grid`` caps attention cost while retaining a two-dimensional layout.
    """

    def __init__(self, options: dict | None = None, *, initialize_pretrained: bool = True):
        super().__init__()
        options = dict(options or {})
        self.name = str(options.get("name", "tiny"))
        self.token_dim = int(options.get("token_dim", 128))
        self.token_grid = int(options.get("token_grid", 8))
        self.feature_fusion = options.get("feature_fusion", "last")
        if self.feature_fusion not in ("last", "multilevel"):
            raise ValueError("Unknown encoder.feature_fusion")
        self.freeze_backbone = bool(options.get("freeze", self.name != "tiny"))
        if self.token_dim < 4 or self.token_dim % 4:
            raise ValueError("encoder.token_dim must be a positive multiple of four")
        if not 1 <= self.token_grid <= 32:
            raise ValueError("encoder.token_grid must be in [1,32]")
        if self.name == "tiny":
            feature_dim = 96
            layers = []
            previous = 3
            for width in (24, 48, feature_dim):
                layers.extend((nn.Conv2d(previous, width, 3, stride=2, padding=1), group_norm(width), nn.SiLU()))
                previous = width
            self.backbone = nn.Sequential(*layers)
            self.backbone.apply(initialize)
        elif self.name in DINO_DIMENSIONS:
            feature_dim = DINO_DIMENSIONS[self.name]
            self.backbone = _dinov2(self.name, options, initialize_pretrained)
        else:
            raise ValueError(f"Unknown encoder {self.name!r}; choose tiny, dinov2_vits14 or dinov2_vitb14")
        self.projection = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, self.token_dim))
        self.projection.apply(initialize)
        # Zero residuals preserve the previous feature path and leave the RNG
        # unchanged for decoder initialization in the matched-seed comparison.
        self.side_projections = nn.ParameterList()
        if self.feature_fusion == "multilevel":
            widths = (24, 48) if self.name == "tiny" else (feature_dim,) * 3
            for width in widths:
                self.side_projections.append(nn.Parameter(torch.zeros(self.token_dim, width)))
        self.register_buffer("rgb_mean", torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))
        if self.freeze_backbone:
            self.backbone.requires_grad_(False).eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def _multilevel_features(self, image):
        if self.name != "tiny":
            return self.backbone.get_intermediate_layers(image, n=DINO_FEATURE_BLOCKS,
                                                         reshape=True, norm=True)
        levels = []
        for layer in self.backbone:
            image = layer(image)
            if isinstance(layer, nn.SiLU):
                levels.append(image)
        return levels

    def _tokens(self, features):
        return F.adaptive_avg_pool2d(features, (self.token_grid, self.token_grid)).flatten(2).transpose(1, 2)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != 3 or min(image.shape[-2:]) < 8:
            raise ValueError("Image encoder expects RGB [B,3,H,W] with H,W >= 8")
        if not image.is_floating_point() or not torch.isfinite(image).all():
            raise ValueError("Image encoder input must contain finite floating RGB intensities in [0,1]")
        if torch.any(image < 0) or torch.any(image > 1):
            raise ValueError("Pass RGB in [0,1]; ImageNet normalization is applied inside the encoder")
        if self.name != "tiny" and any(n % 14 for n in image.shape[-2:]):
            raise ValueError("DINOv2 image dimensions must be divisible by 14 (for example 224 or 448)")
        normalized = (image - self.rgb_mean.to(image.dtype)) / self.rgb_std.to(image.dtype)
        context = torch.no_grad() if self.freeze_backbone else contextlib.nullcontext()
        earlier = ()
        with context:
            if self.feature_fusion == "multilevel":
                *earlier, features = self._multilevel_features(normalized)
            elif self.name == "tiny":
                features = self.backbone(normalized)
            else:
                output = self.backbone.forward_features(normalized)
                if not isinstance(output, dict) or "x_norm_patchtokens" not in output:
                    raise RuntimeError("Pinned DINOv2 did not return x_norm_patchtokens")
                tokens = output["x_norm_patchtokens"]
                gh, gw = image.shape[-2] // 14, image.shape[-1] // 14
                if tokens.shape[1] != gh * gw:
                    raise RuntimeError("DINOv2 patch-token count does not match the image grid")
                features = tokens.transpose(1, 2).reshape(image.shape[0], -1, gh, gw)
        tokens = self.projection(self._tokens(features))
        for source, weight in zip(earlier, self.side_projections, strict=True):
            side = self._tokens(source)
            tokens = tokens + F.linear(F.layer_norm(side, (side.shape[-1],)), weight)
        positions = positional_embedding_2d(
            self.token_grid, self.token_grid, self.token_dim, tokens.device, tokens.dtype
        )
        return tokens + positions


def encoder_parameter_count(encoder: nn.Module) -> dict[str, int]:
    return {
        "total": sum(p.numel() for p in encoder.parameters()),
        "trainable": sum(p.numel() for p in encoder.parameters() if p.requires_grad),
    }
