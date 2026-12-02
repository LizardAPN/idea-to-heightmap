"""Optional supervised detail losses for deterministic RGB-to-height UNet.

No target-derived value enters the image condition. These terms compare the
prediction to labels only. Pooling compares local means at specified scales;
it does not add an unconditional smoothness or image-texture penalty.
"""

from __future__ import annotations

import math
import torch
from torch.nn import functional as F


def _observed(prediction, target, valid):
    if prediction.ndim != 4 or target.shape != prediction.shape or min(prediction.shape[-2:]) < 2:
        raise ValueError("Detail losses require matching BCHW tensors with at least two spatial nodes")
    if prediction.device != target.device or prediction.device != valid.device:
        raise ValueError("Prediction, target and validity must share a device")
    mask = torch.broadcast_to(valid.bool(), prediction.shape)
    prediction, target = prediction.float(), target.float()
    if not torch.isfinite(prediction[mask]).all() or not torch.isfinite(target[mask]).all():
        raise ValueError("Observed prediction and target values must be finite")
    return torch.where(mask, prediction, 0.), torch.where(mask, target, 0.), mask


def masked_multiscale_l1(prediction, target, valid, factors=(2, 4)):
    """Mean normalized-height L1 across masked block averages.

    Each pooled value divides the sum of observed heights by its observed
    count. Pooled errors are weighted by that count, so empty/partial blocks
    never create artificial zero-height observations. Odd edges use their
    actual node count. Missing values may be NaN; their gradients stay zero.
    """
    prediction, target, mask = _observed(prediction, target, valid)
    if not isinstance(factors, (tuple, list)):
        raise ValueError("multiscale factors must be a list or tuple of integers")
    factors = tuple(factors)
    if (not factors or any(type(factor) is not int or factor < 2 or factor > min(prediction.shape[-2:])
                           for factor in factors) or len(set(factors)) != len(factors)):
        raise ValueError("multiscale factors must be distinct integers from two through the smallest map dimension")
    losses = []
    for factor in factors:
        options = dict(kernel_size=factor, stride=factor, ceil_mode=True, divisor_override=1)
        count = F.avg_pool2d(mask.float(), **options)
        predicted_mean = F.avg_pool2d(prediction, **options) / count.clamp_min(1)
        target_mean = F.avg_pool2d(target, **options) / count.clamp_min(1)
        losses.append(((predicted_mean - target_mean).abs() * count).sum() / count.sum().clamp_min(1))
    return torch.stack(losses).mean()


def physical_normal_loss(prediction, target, valid, extent_m, std_m):
    """Mean 1-cosine distance between normals of valid forward grid cells.

    Normalized heights are converted to physical slopes with train std_m and
    node spacing extent/(size-1). The additive normalization mean cancels.
    Only triples whose three nodes are observed contribute.
    """
    prediction, target, mask = _observed(prediction, target, valid)
    if isinstance(std_m, bool) or not math.isfinite(std_m) or std_m <= 0:
        raise ValueError("std_m must be finite and positive")
    extent = torch.as_tensor(extent_m, dtype=torch.float32, device=prediction.device).reshape(-1, 1, 1, 1)
    if extent.numel() not in (1, prediction.shape[0]) or not torch.isfinite(extent).all() or torch.any(extent <= 0):
        raise ValueError("extent_m must contain one positive finite value or one per batch sample")
    cell_mask = mask[..., :-1, :-1] & mask[..., :-1, 1:] & mask[..., 1:, :-1]
    normals = []
    for height in (prediction, target):
        gx = (height[..., :-1, 1:] - height[..., :-1, :-1]) * (float(std_m) * (height.shape[-1] - 1) / extent)
        gz = (height[..., 1:, :-1] - height[..., :-1, :-1]) * (float(std_m) * (height.shape[-2] - 1) / extent)
        normal = torch.stack((-gx, torch.ones_like(gx), gz), dim=-1)
        normals.append(normal / torch.linalg.vector_norm(normal, dim=-1, keepdim=True))
    cosine = (normals[0] * normals[1]).sum(dim=-1).clamp(-1, 1)
    return torch.where(cell_mask, 1 - cosine, 0.).sum() / cell_mask.sum().clamp_min(1)
