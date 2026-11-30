"""Mask-aware terrain losses; all-invalid support yields differentiable zero.

Invalid pixels are replaced *before* subtraction/powers. Multiplying a NaN loss
by zero afterwards would still produce NaN values/gradients.
"""

from __future__ import annotations

import math

import torch


def _safe_pair(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target must have identical shapes")
    try:
        valid = torch.broadcast_to(mask.to(device=prediction.device, dtype=torch.bool), prediction.shape)
    except RuntimeError as exc:
        raise ValueError("Mask must broadcast to prediction shape") from exc
    prediction = torch.where(valid, prediction.float(), 0.0)
    target = torch.where(valid, target.to(device=prediction.device, dtype=torch.float32), 0.0)
    return prediction, target, valid


def masked_l1(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    prediction, target, valid = _safe_pair(prediction, target, mask)
    return (prediction - target).abs().sum() / valid.sum().clamp_min(1)


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    prediction, target, valid = _safe_pair(prediction, target, mask)
    return (prediction - target).square().sum() / valid.sum().clamp_min(1)


def masked_gradient_l1(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                       spacing: float | tuple[float, float] = 1.0,
                       height_scale: float = 1.0) -> torch.Tensor:
    """Mean L1 derivative error over valid adjacent pairs in both directions.

    For physical units, set height_scale=train_height_std_m and spacing to grid
    resolution in metres (or (row_spacing_m, col_spacing_m)). The result compares
    dimensionless dH/dX, not angles in degrees. Default measures normalized
    height difference per pixel. Each pair requires both endpoints valid.
    """
    if prediction.ndim < 2:
        raise ValueError("Gradient loss requires at least two spatial dimensions")
    row_spacing, col_spacing = (float(spacing), float(spacing)) if isinstance(spacing, (int, float)) else spacing
    if any(not math.isfinite(v) or v <= 0 for v in (row_spacing, col_spacing, height_scale)):
        raise ValueError("spacing and height_scale must be finite and positive")
    prediction, target, valid = _safe_pair(prediction, target, mask)
    dx_valid = valid[..., 1:] & valid[..., :-1]
    dy_valid = valid[..., 1:, :] & valid[..., :-1, :]
    error = prediction - target
    dx = (error[..., 1:] - error[..., :-1]) * (height_scale / col_spacing)
    dy = (error[..., 1:, :] - error[..., :-1, :]) * (height_scale / row_spacing)
    total = torch.where(dx_valid, dx.abs(), 0.0).sum() + torch.where(dy_valid, dy.abs(), 0.0).sum()
    return total / (dx_valid.sum() + dy_valid.sum()).clamp_min(1)


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL[N(mu,diag(exp(logvar))) || N(0,I)], mean over B,C,H,W.

    This is not a sum across the latent dimensions. Interpret/tune beta using
    this reduction. Float32 and bounded log variance keep exponentiation finite.
    """
    if mu.shape != logvar.shape:
        raise ValueError("mu and logvar must have identical shapes")
    logvar = logvar.float().clamp(-20.0, 10.0)
    return 0.5 * (mu.float().square() + logvar.exp() - 1.0 - logvar).mean()
