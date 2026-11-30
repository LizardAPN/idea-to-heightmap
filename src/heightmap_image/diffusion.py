"""Deterministic DDIM for image-token conditions and optional partial geometry.

DDPM noise scheduling is shared with the earlier terrain-only experiments.
Classifier-free guidance removes the whole observed condition, retaining only
the user-requested physical extent. The final step returns clean x0, without
clipping z-scored heights to an image-intensity interval.
"""

from __future__ import annotations

import math

import torch

from heightmap_ml.diffusion import DiffusionSchedule
from .models import Condition, unconditional_condition


@torch.no_grad()
def image_ddim_sample(system, schedule: DiffusionSchedule, condition: Condition,
                      shape: tuple[int, int, int, int], steps: int = 50,
                      guidance_scale: float = 1., generator: torch.Generator | None = None,
                      initial_noise: torch.Tensor | None = None,
                      clip_x0: tuple[float, float] | None = None) -> torch.Tensor:
    """Return normalized height (DDPM) or scaled terrain latent (LDM/DiT).

    The caller decodes latents with the separately trained VAE and its measured
    training latent scale. ``generator`` must match the condition's device.
    Encoded tokens can be reused across seeds; all model submodule train/eval
    states are restored exactly after sampling, including after an exception.
    """
    shape = tuple(shape)
    if len(shape) != 4 or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in shape):
        raise ValueError("Sampling shape must be a positive integer BCHW tuple")
    tokens = condition.get("tokens")
    if not isinstance(tokens, torch.Tensor) or tokens.ndim != 3 or tokens.shape[0] != shape[0]:
        raise ValueError("Image condition requires tokens [B,N,D] matching the sampling batch")
    if not torch.isfinite(tokens).all():
        raise ValueError("Nonfinite image tokens cannot be sampled")
    if not math.isfinite(guidance_scale) or guidance_scale < 0:
        raise ValueError("guidance_scale must be finite and nonnegative")
    if clip_x0 is not None:
        if len(clip_x0) != 2 or not all(math.isfinite(v) for v in clip_x0) or clip_x0[0] >= clip_x0[1]:
            raise ValueError("clip_x0 must be a finite ordered (min,max) pair")
    times = schedule.ddim_timesteps(steps, device=tokens.device).tolist()
    if initial_noise is None:
        x = torch.randn(shape, device=tokens.device, dtype=torch.float32, generator=generator)
    else:
        if tuple(initial_noise.shape) != shape or initial_noise.device != tokens.device:
            raise ValueError("initial_noise shape/device must match sampling shape and image tokens")
        if not torch.isfinite(initial_noise).all():
            raise ValueError("initial_noise must be finite")
        x = initial_noise.float().clone()
    unconditional = unconditional_condition(condition) if guidance_scale != 1. else None
    modes = [(module, module.training) for module in system.modules()]
    system.eval()
    try:
        for index, timestep in enumerate(times):
            t = torch.full((shape[0],), timestep, device=x.device, dtype=torch.long)
            epsilon = system.predict(x, t, condition).float()
            if epsilon.shape != x.shape or not torch.isfinite(epsilon).all():
                raise RuntimeError("Denoiser returned invalid epsilon shape or nonfinite values")
            if unconditional is not None:
                epsilon_null = system.predict(x, t, unconditional).float()
                if epsilon_null.shape != x.shape or not torch.isfinite(epsilon_null).all():
                    raise RuntimeError("Unconditional denoiser returned invalid epsilon")
                epsilon = epsilon_null + guidance_scale * (epsilon - epsilon_null)
            x0 = schedule.predict_x0(x, t, epsilon)
            if clip_x0 is not None:
                x0 = x0.clamp(*clip_x0)
                alpha = schedule._extract(schedule.alphas_cumprod, t, x)
                epsilon = (x - alpha.sqrt() * x0) / (1 - alpha).sqrt()
            previous = times[index + 1] if index + 1 < len(times) else -1
            if previous < 0:
                x = x0
            else:
                previous_t = torch.full_like(t, previous)
                alpha_previous = schedule._extract(schedule.alphas_cumprod, previous_t, x)
                x = alpha_previous.sqrt() * x0 + (1 - alpha_previous).sqrt() * epsilon
            if not torch.isfinite(x).all():
                raise FloatingPointError("Nonfinite DDIM state; inspect the checkpoint, latent scale and precision")
        return x
    finally:
        for module, was_training in modes:
            module.training = was_training


__all__ = ["DiffusionSchedule", "image_ddim_sample"]
