"""Epsilon DDPM training schedule and deterministic DDIM sampling (eta = 0).

References: Ho et al. (2020), Song et al. (2020), Nichol & Dhariwal (2021).
Height/latent tensors are z-scored, not image intensities: x0 clipping is OFF.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class DiffusionSchedule(nn.Module):
    def __init__(self, timesteps: int = 1000, schedule: str = "cosine", beta_start: float = 1e-4,
                 beta_end: float = 0.02, cosine_s: float = 0.008):
        super().__init__()
        if not isinstance(timesteps, int) or timesteps < 2:
            raise ValueError("timesteps must be an integer >= 2")
        self.timesteps = self.num_steps = timesteps
        self.schedule = schedule
        if schedule == "cosine":
            if not math.isfinite(cosine_s) or cosine_s < 0:
                raise ValueError("cosine_s must be finite and nonnegative")
            positions = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
            alpha_bar = torch.cos((positions + cosine_s) / (1 + cosine_s) * math.pi / 2).square()
            alpha_bar = alpha_bar / alpha_bar[0]
            betas = (1 - alpha_bar[1:] / alpha_bar[:-1]).clamp(min=1e-8, max=0.999)
        elif schedule == "linear":
            if not 0 < beta_start <= beta_end < 1:
                raise ValueError("Require 0 < beta_start <= beta_end < 1")
            betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)
        else:
            raise ValueError("schedule must be 'cosine' or 'linear'")
        alphas = 1 - betas
        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas", alphas.float())
        self.register_buffer("alphas_cumprod", torch.cumprod(alphas, dim=0).float())

    def _extract(self, values: torch.Tensor, t: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if t.ndim != 1 or t.shape[0] != reference.shape[0] or t.dtype not in (torch.int32, torch.int64):
            raise ValueError("Timesteps must be an integer tensor of shape [batch]")
        if torch.any(t < 0) or torch.any(t >= self.timesteps):
            raise ValueError("Timestep outside the configured noise schedule")
        coefficients = values.to(device=reference.device, dtype=torch.float32)[t.to(device=reference.device, dtype=torch.long)]
        return coefficients.reshape(-1, *([1] * (reference.ndim - 1)))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None,
                 generator: torch.Generator | None = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=generator)
        if noise.shape != x0.shape or noise.device != x0.device:
            raise ValueError("Noise must match x0 shape/device")
        alpha = self._extract(self.alphas_cumprod, t, x0)
        return alpha.sqrt() * x0.float() + (1 - alpha).sqrt() * noise.float()

    def predict_x0(self, xt: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        if eps.shape != xt.shape or eps.device != xt.device:
            raise ValueError("Predicted epsilon must match noisy input shape/device")
        alpha = self._extract(self.alphas_cumprod, t, xt)
        return (xt.float() - (1 - alpha).sqrt() * eps.float()) / alpha.sqrt()

    def ddim_timesteps(self, steps: int, device=None) -> torch.Tensor:
        if not isinstance(steps, int) or not 1 <= steps <= self.timesteps:
            raise ValueError("DDIM steps must lie between 1 and timesteps")
        if steps == 1:
            return torch.tensor([self.timesteps - 1], device=device, dtype=torch.long)
        return torch.linspace(0, self.timesteps - 1, steps, device=device).round().long().flip(0)

    def sample(self, model: nn.Module, cond: torch.Tensor, shape: tuple[int, ...], steps: int = 50,
               guidance_scale: float = 1.0, generator: torch.Generator | None = None,
               clip_x0: float | tuple[float, float] | None = None,
               initial_noise: torch.Tensor | None = None) -> torch.Tensor:
        return ddim_sample(self, model, cond, shape, steps, guidance_scale, generator, clip_x0, initial_noise)


@torch.no_grad()
def ddim_sample(schedule: DiffusionSchedule, model: nn.Module, cond: torch.Tensor,
                shape: tuple[int, ...], steps: int = 50, guidance_scale: float = 1.0,
                generator: torch.Generator | None = None,
                clip_x0: float | tuple[float, float] | None = None,
                initial_noise: torch.Tensor | None = None) -> torch.Tensor:
    """Sample epsilon model; CFG uses zero condition, including presence masks.

    Guidance >1 is meaningful only if the model was trained with whole-condition
    dropout. An initial_noise argument is exposed for reproducibility/math tests.
    The last transition uses alpha_prev=1 (clean data), not schedule index zero.
    The module's previous training/eval flag is restored even after an exception.
    """
    shape = tuple(shape)
    if len(shape) != 4 or any(not isinstance(size, int) or size <= 0 for size in shape):
        raise ValueError("Sampling shape must be a positive BCHW tuple")
    if cond.ndim != 4 or cond.shape[0] != shape[0] or cond.shape[-2:] != shape[-2:]:
        raise ValueError("Condition batch/spatial dimensions must match sampling shape")
    if not cond.is_floating_point() or not math.isfinite(guidance_scale) or guidance_scale < 0:
        raise ValueError("Floating conditions and a nonnegative finite guidance scale are required")
    clip_bounds = None
    if clip_x0 is not None:
        clip_bounds = (-float(clip_x0), float(clip_x0)) if isinstance(clip_x0, (int, float)) else tuple(clip_x0)
        if len(clip_bounds) != 2 or not all(math.isfinite(v) for v in clip_bounds) or clip_bounds[0] >= clip_bounds[1]:
            raise ValueError("clip_x0 must be a positive magnitude or finite (min, max)")
    times = schedule.ddim_timesteps(steps, device=cond.device).tolist()
    if initial_noise is None:
        x = torch.randn(shape, device=cond.device, dtype=torch.float32, generator=generator)
    else:
        if tuple(initial_noise.shape) != shape or initial_noise.device != cond.device:
            raise ValueError("initial_noise must match shape/device")
        x = initial_noise.float().clone()
    condition = cond.to(dtype=torch.float32)
    unconditional = torch.zeros_like(condition) if guidance_scale != 1 else None
    was_training = model.training
    model.eval()
    try:
        for position, timestep in enumerate(times):
            t = torch.full((shape[0],), timestep, device=x.device, dtype=torch.long)
            eps = model(x, t, condition).float()
            if tuple(eps.shape) != shape:
                raise ValueError("Denoiser output shape must match its noisy input")
            if unconditional is not None:
                eps_unconditional = model(x, t, unconditional).float()
                eps = eps_unconditional + guidance_scale * (eps - eps_unconditional)
            x0 = schedule.predict_x0(x, t, eps)
            if clip_bounds is not None:
                x0 = x0.clamp(*clip_bounds)
                alpha = schedule._extract(schedule.alphas_cumprod, t, x)
                eps = (x - alpha.sqrt() * x0) / (1 - alpha).sqrt()
            previous = times[position + 1] if position + 1 < len(times) else -1
            if previous < 0:
                x = x0
            else:
                previous_t = torch.full_like(t, previous)
                alpha_previous = schedule._extract(schedule.alphas_cumprod, previous_t, x)
                x = alpha_previous.sqrt() * x0 + (1 - alpha_previous).sqrt() * eps
        return x
    finally:
        model.train(was_training)
