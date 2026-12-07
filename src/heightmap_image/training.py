"""RGB-only training with safe epoch resume, train-only VAE scale and EMA.

No target-derived coarse map, anchors, ground-truth depth or camera enters the
image condition. Validation noise is fixed across epochs. Validation objectives
from different families are not comparable; use the common sampling evaluation.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import copy
import json
import math
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from heightmap_ml.diffusion import DiffusionSchedule
from heightmap_ml.losses import masked_l1, masked_mse, kl_divergence
from heightmap_ml.system import rng_state, restore_rng, save_checkpoint
from . import CHECKPOINT_SCHEMA
from .config import config_fingerprint, load_config, save_config, validate_config
from .data import ImageTerrainDataset, dataset_fingerprint, sha256_file
from .detail_losses import masked_multiscale_l1, physical_normal_loss
from .models import build_system
from .island_water import DEFAULT_WATER_TEMPERATURE_M, water_region_loss


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def choose_device(requested="auto"):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Run notebook 00, select its kernel, or use training.device='cpu'.")
    return device


class ParameterEMA:
    """EMA of trainable parameters only; does not duplicate a frozen DINO."""
    def __init__(self, model, decay):
        self.decay = float(decay)
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].lerp_(param.detach(), 1 - self.decay)

    def load_state_dict(self, state, model):
        if set(state) != set(self.shadow):
            raise ValueError("EMA parameter names differ from the resumed model")
        params = dict(model.named_parameters())
        self.shadow = {n: t.to(params[n].device).clone() for n, t in state.items()}

    @contextmanager
    def apply(self, model):
        params = dict(model.named_parameters())
        saved = {n: params[n].detach().clone() for n in self.shadow}
        with torch.no_grad():
            for n, value in self.shadow.items():
                params[n].copy_(value)
        try:
            yield
        finally:
            with torch.no_grad():
                for n, value in saved.items():
                    params[n].copy_(value)


@torch.no_grad()
def apply_checkpoint_ema(system, values):
    """Apply saved inference weights to trainable parameters, preserving frozen buffers."""
    parameters = {name: p for name, p in system.named_parameters() if p.requires_grad}
    if not isinstance(values, dict) or set(parameters) != set(values):
        raise ValueError("Checkpoint EMA is incomplete or contains unexpected parameter names")
    for name, parameter in parameters.items():
        if parameter.shape != values[name].shape:
            raise ValueError(f"Checkpoint contains an incompatible EMA parameter: {name}")
        parameter.copy_(values[name])


def load_checkpoint(path):
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if state.get("schema") != CHECKPOINT_SCHEMA or state.get("phase") not in ("vae", "train"):
        raise ValueError("Not a supported RGB-conditioned terrain checkpoint")
    state["config"] = validate_config(state["config"])
    if state["config_fingerprint"] != config_fingerprint(state["config"]):
        raise ValueError("Checkpoint configuration fingerprint is invalid")
    return state


def _loader(dataset, options, device, seed, epoch=0, shuffle=False):
    if hasattr(dataset, "set_epoch"):
        dataset.set_epoch(epoch)
    return DataLoader(dataset, batch_size=options["batch_size"], shuffle=shuffle,
                      num_workers=options["num_workers"], persistent_workers=False,
                      pin_memory=device.type == "cuda", drop_last=False,
                      generator=torch.Generator().manual_seed(seed + epoch))


def physical_gradient_loss(prediction, target, valid, extent_m, std_m):
    """Mean derivative error; only pairs with two valid endpoints contribute."""
    valid = torch.broadcast_to(valid.bool(), prediction.shape)
    error = torch.where(valid, prediction.float() - target.float(), 0.)
    extents = torch.as_tensor(extent_m, device=prediction.device, dtype=torch.float32).reshape(-1, 1, 1, 1)
    if extents.numel() == 1:
        extents = extents.expand(prediction.shape[0], -1, -1, -1)
    if torch.any(extents <= 0) or not torch.isfinite(extents).all():
        raise ValueError("Physical extents must be finite and positive")
    dx_mask = valid[..., 1:] & valid[..., :-1]
    dz_mask = valid[..., 1:, :] & valid[..., :-1, :]
    dx = (error[..., 1:] - error[..., :-1]) * (float(std_m) * (prediction.shape[-1] - 1) / extents)
    dz = (error[..., 1:, :] - error[..., :-1, :]) * (float(std_m) * (prediction.shape[-2] - 1) / extents)
    numerator = torch.where(dx_mask, dx.abs(), 0.).sum() + torch.where(dz_mask, dz.abs(), 0.).sum()
    return numerator / (dx_mask.sum() + dz_mask.sum()).clamp_min(1)


def _image_conditions(system, batch, config, device, training, generator=None):
    """Encode a paired style with the SAME whole-condition dropout decision."""
    image = batch["image"].to(device, non_blocking=True)
    extent = batch["extent_m"].to(device, dtype=torch.float32)
    drop = config["diffusion"]["cond_dropout"] if training and config["family"] != "unet" else 0.
    style_weight = config["training"].get("style_consistency_weight", 0.)
    if not style_weight:
        return system.encode_condition(image, extent, drop_probability=drop, generator=generator), None, None
    if "paired_image" not in batch or "has_style_pair" not in batch:
        raise ValueError("Style consistency requires the dataset's same-terrain, same-camera paired images")
    first = system.encode_condition(image, extent, drop_probability=0.)
    paired = system.encode_condition(batch["paired_image"].to(device, non_blocking=True), extent, drop_probability=0.)
    eligible = batch["has_style_pair"].to(device, dtype=torch.bool).reshape(-1)
    if drop:
        keep = torch.rand((image.shape[0],), device=device, generator=generator) >= drop
        for condition in (first, paired):
            condition["tokens"] = condition["tokens"] * keep[:, None, None].to(condition["tokens"].dtype)
            if condition.get("geometry") is not None:
                condition["geometry"] = condition["geometry"] * keep[:, None, None, None].to(condition["geometry"].dtype)
        eligible = eligible & keep
    return first, paired, eligible


def _style_consistency(prediction, paired_prediction, eligible):
    """Masked pair MSE divided by full batch size, preserving accumulation weights.

    Missing/dropped pairs contribute zero. The effective weight therefore scales
    with the fraction of eligible pairs, not with arbitrary minibatch grouping.
    """
    per_sample = (prediction.float() - paired_prediction.float()).square().flatten(1).mean(1)
    present = eligible.to(per_sample.dtype)
    return (per_sample * present).mean()


def _supervise_unet(prediction, height, valid, extent, batch, config, normalization):
    loss = (masked_l1(prediction, height, valid)
            + config["training"]["gradient_weight"] * physical_gradient_loss(
                prediction, height, valid, extent, normalization["std_m"]))
    water_weight = config["training"].get("water_weight", 0.)
    if water_weight:
        loss = loss + water_weight * water_region_loss(
            prediction, batch["height_m"], batch["water_regions"], batch["water_level_m"],
            normalization, temperature_m=config["training"].get("water_temperature_m", DEFAULT_WATER_TEMPERATURE_M))
    if config["training"].get("multiscale_weight", 0.):
        loss = loss + config["training"]["multiscale_weight"] * masked_multiscale_l1(
            prediction, height, valid, factors=config["training"].get("multiscale_factors", (2, 4)))
    if config["training"].get("normal_weight", 0.):
        loss = loss + config["training"]["normal_weight"] * physical_normal_loss(
            prediction, height, valid, extent, normalization["std_m"])
    return loss


def _paired_view_loss(system, batch, config, normalization, device):
    """Both arms process identical RGBs and supervise both predictions.

    One forward uses two RGBs per pair, keeping the effective image batch the
    same as the original joint model. Only normalized-height consistency varies.
    """
    images = torch.cat((batch["image"], batch["far_image"])).to(device, non_blocking=True)
    extent = batch["extent_m"].to(device, dtype=torch.float32)
    height = batch["height"].to(device, non_blocking=True)
    valid = batch["valid_mask"].to(device, non_blocking=True).bool()
    if not valid.all():
        raise ValueError("Paired-view study requires fully valid target heights")
    condition = system.encode_condition(images, torch.cat((extent, extent)))
    near, far = system.regress(condition, tuple(height.shape[-2:])).chunk(2)
    near_loss = _supervise_unet(near, height, valid, extent, batch, config, normalization)
    far_loss = _supervise_unet(far, height, valid, extent, batch, config, normalization)
    return (near_loss + far_loss) * .5 + config["training"]["view_consistency_weight"] * masked_l1(near, far, valid)


def _loss(system, schedule, batch, config, normalization, device, phase, training,
          latent_scale, generator=None):
    if "view_consistency_weight" in config["training"]:
        return _paired_view_loss(system, batch, config, normalization, device)
    height = batch["height"].to(device, non_blocking=True)
    valid = batch["valid_mask"].to(device, non_blocking=True).bool()
    extent = batch["extent_m"].to(device, dtype=torch.float32)
    if not valid.all():
        raise ValueError("The image diffusion benchmark requires fully valid target heightfields")
    if phase == "vae":
        prediction, mu, logvar = system.vae(height, generator=generator, sample_posterior=training)
        return (masked_l1(prediction, height, valid)
                + config["vae"]["gradient_weight"] * physical_gradient_loss(
                    prediction, height, valid, extent, normalization["std_m"])
                + config["vae"]["kl_weight"] * kl_divergence(mu, logvar))
    condition, paired_condition, paired_eligible = _image_conditions(system, batch, config, device, training, generator)
    style_weight = config["training"].get("style_consistency_weight", 0.)
    if config["family"] == "unet":
        prediction = system.regress(condition, tuple(height.shape[-2:]))
        loss = _supervise_unet(prediction, height, valid, extent, batch, config, normalization)
        if paired_condition is not None:
            paired_prediction = system.regress(paired_condition, tuple(height.shape[-2:]))
            loss = loss + style_weight * _style_consistency(prediction, paired_prediction, paired_eligible)
        return loss
    if system.uses_latent:
        with torch.no_grad():
            mu, logvar = system.vae.encode(height)
            height = system.vae.reparameterize(mu, logvar, generator=generator).float() * latent_scale
        valid = torch.ones_like(height, dtype=torch.bool)
    t = torch.randint(schedule.timesteps, (height.shape[0],), device=device, generator=generator)
    noise = torch.randn(height.shape, device=device, dtype=torch.float32, generator=generator)
    noisy = schedule.q_sample(height.float(), t, noise=noise)
    prediction = system.predict(noisy, t, condition).float()
    if prediction.shape != noise.shape:
        raise ValueError("Denoiser returned an incorrect tensor shape")
    per_sample = (prediction - noise).square().flatten(1).mean(1)
    gamma = config["diffusion"]["min_snr_gamma"]
    if gamma is not None:
        alpha = schedule.alphas_cumprod[t].float()
        snr = alpha / (1 - alpha).clamp_min(1e-8)
        per_sample = per_sample * (snr.clamp(max=gamma) / snr.clamp_min(1e-8))
    loss = per_sample.mean()
    if paired_condition is not None:
        # The noisy target, sampled VAE latent, epsilon and timestep are shared.
        # Independent noising would penalize desired generative variability.
        paired_prediction = system.predict(noisy, t, paired_condition).float()
        loss = loss + style_weight * _style_consistency(prediction, paired_prediction, paired_eligible)
    return loss


@torch.no_grad()
def _latent_scale(system, dataset, config, device):
    loader = _loader(dataset, config["training"], device, config["seed"])
    generator = torch.Generator(device=device).manual_seed(config["seed"] + 200_000)
    count, mean, m2 = 0, 0., 0.
    system.vae.eval()
    for batch in loader:
        mu, logvar = system.vae.encode(batch["height"].to(device))
        values = system.vae.reparameterize(mu, logvar, generator=generator).double()
        n, local_mean = values.numel(), float(values.mean())
        local_m2 = float((values - local_mean).square().sum())
        delta, total = local_mean - mean, count + n
        m2 += local_m2 + delta * delta * count * n / total
        mean += delta * n / total
        count = total
    std = math.sqrt(m2 / max(count, 1))
    if not math.isfinite(std) or std < 1e-8:
        raise ValueError("Degenerate VAE latent distribution")
    return 1 / std


def train_experiment(config, *, resume=False, stop_after_epochs=None, restart_before_first_epoch=False,
                     initial_checkpoint=None):
    """Train or resume a preset, retaining original planned epoch schedules.

    ``stop_after_epochs`` limits work in this call (both phases combined), useful
    for interruption/resume tests. It does not change the immutable experiment.
    Output directories are never silently overwritten. ``resume=True`` can be
    rerun after completion, in which case the saved report is returned.
    With restart_before_first_epoch, a run containing only its matching config
    and optional environment receipt can restart before any checkpoint exists.
    """
    config = validate_config(config)
    if stop_after_epochs is not None and (isinstance(stop_after_epochs, bool) or
                                         not isinstance(stop_after_epochs, int) or stop_after_epochs < 1):
        raise ValueError("stop_after_epochs must be a positive integer")
    device = choose_device(config["training"]["device"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
    output = Path(config["output_dir"]).resolve()
    last = output / "checkpoints" / "last.pt"
    state = None
    if resume:
        if not last.exists():
            raise FileNotFoundError(f"No epoch checkpoint to resume: {last}")
        state = load_checkpoint(last)
        if state["config_fingerprint"] != config_fingerprint(config):
            raise ValueError("Resume configuration changed. Use a new run directory for a new experiment.")
    elif output.exists() and any(output.iterdir()):
        entries = list(output.iterdir())
        saved = output / "config.yaml"
        if not (restart_before_first_epoch and saved.is_file()
                and all(p.name in {"config.yaml", "environment.json"} and p.is_file() and not p.is_symlink() for p in entries)
                and config_fingerprint(load_config(saved)) == config_fingerprint(config)):
            raise FileExistsError(f"Run already exists: {output}. Set resume=True or choose a new run name.")
    style_pairs = config["training"].get("style_consistency_weight", 0.) > 0
    water_regions = config["training"].get("water_weight", 0.) > 0
    train = ImageTerrainDataset(config["data"]["root"], "train", image_size=config["data"]["image_size"],
                                augment=config["data"]["augment"], seed=config["seed"], return_style_pair=style_pairs,
                                appearance_policy=config["data"].get("appearance_policy", "legacy"), return_water_regions=water_regions)
    val = ImageTerrainDataset(config["data"]["root"], "val", image_size=config["data"]["image_size"],
                              augment=False, seed=config["seed"], return_style_pair=style_pairs,
                              appearance_policy=config["data"].get("appearance_policy", "legacy"), return_water_regions=water_regions)
    paired_views = "view_consistency_weight" in config["training"]
    if paired_views:
        from .paired_views import PairedViewDataset
        train, val = PairedViewDataset(train), PairedViewDataset(val)
    if paired_views and state is None and initial_checkpoint is None:
        raise ValueError("A new paired-view run requires its parent checkpoint")
    if initial_checkpoint is not None and not paired_views:
        raise ValueError("initial_checkpoint is defined only for paired-view fine-tuning")
    if not len(train) or not len(val):
        raise ValueError("Both training and validation splits must be nonempty")
    expected = (config["data"]["height_size"],) * 2
    if tuple(train.shape) != expected or tuple(val.shape) != expected:
        raise ValueError(f"Prepared heights have {train.shape}; this config expects {expected}")
    fingerprint = dataset_fingerprint(config["data"]["root"])
    if state is not None and state["data_fingerprint"] != fingerprint:
        raise ValueError("Dataset changed since checkpoint; refusing resume")
    system = build_system(config, initialize_pretrained=state is None and initial_checkpoint is None).to(device)
    if state is None and initial_checkpoint is not None:
        # Use the exact stage-09 inference weights and fresh optimizer/EMA in
        # both arms. Keep the full parent optimizer out of device memory.
        if sha256_file(initial_checkpoint) != config["training"]["parent_checkpoint_sha256"]:
            raise ValueError("Parent checkpoint changed before initialization")
        parent = load_checkpoint(initial_checkpoint)
        if sha256_file(initial_checkpoint) != config["training"]["parent_checkpoint_sha256"]:
            raise ValueError("Parent checkpoint changed while loading")
        if (not parent.get("completed") or parent["phase"] != "train" or parent["config"]["family"] != "unet"
                or parent["normalization"] != train.normalization or parent["data_fingerprint"] != fingerprint
                or parent["ema"] is None):
            raise ValueError("Expected a completed joint checkpoint on the same normalized data")
        system.load_state_dict(parent["model"], strict=True)
        apply_checkpoint_ema(system, parent["ema"])
        del parent
    if state is not None:
        system.load_state_dict(state["model"])
        if state.get("completed"):
            report = dict(state["report"])
            report.update(output_dir=str(output), best_checkpoint=str(output / "checkpoints" / "best.pt"),
                          last_checkpoint=str(last))
            if not Path(report["best_checkpoint"]).exists():
                raise FileNotFoundError("Completed run is missing its best checkpoint")
            return report
    output.mkdir(parents=True, exist_ok=True)
    save_config(config, output / "config.yaml")
    write_json(output / "environment.json", {"python": platform.python_version(), "torch": str(torch.__version__),
              "numpy": np.__version__, "device": str(device), "cuda": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "profile": config["profile"], "quality_benchmark": config["profile"] != "smoke",
              "telemetry": {"schema_version": 1,
                            "epoch_seconds_scope": "training and validation, synchronized on CUDA, before checkpoint writes",
                            "cuda_memory_scope": "per-epoch PyTorch allocated/reserved peaks, includes current model state; not total device use"}})
    schedule = DiffusionSchedule(config["diffusion"]["timesteps"], config["diffusion"]["schedule"]).to(device)
    options = config["training"]
    amp = options["amp"] and device.type == "cuda"
    dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    phases = ["vae", "train"] if system.uses_latent else ["train"]
    history = list(state.get("history", [])) if state else []
    latent_scale = float(state["latent_scale"]) if state else 1.
    completed_this_call = 0
    total_steps = int(state.get("global_step", 0)) if state else 0
    for phase in phases:
        if state is not None and phases.index(phase) < phases.index(state["phase"]):
            continue
        if phase == "train" and system.uses_latent:
            if state is None or state["phase"] == "vae":
                best_vae = load_checkpoint(output / "checkpoints" / "vae_best.pt")
                if (best_vae["phase"] != "vae" or best_vae["data_fingerprint"] != fingerprint
                        or best_vae["config_fingerprint"] != config_fingerprint(config)):
                    raise ValueError("Best VAE checkpoint belongs to a different dataset or experiment")
                system.load_state_dict(best_vae["model"])
                latent_scale = _latent_scale(system, train, config, device)
            system.vae.requires_grad_(False).eval()
        active = system.vae if phase == "vae" else system
        parameters = [p for p in active.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=options["learning_rate"], weight_decay=options["weight_decay"])
        epochs = config["vae"]["epochs"] if phase == "vae" else options["epochs"]
        warmup = min(options["warmup_epochs"], max(0, epochs - 1))
        def lr_multiplier(epoch):
            if epoch < warmup:
                return (epoch + 1) / max(1, warmup)
            progress = min(1., max(0., (epoch - warmup) / max(1, epochs - warmup)))
            return .1 + .45 * (1 + math.cos(math.pi * progress))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
        scaler = torch.amp.GradScaler("cuda", enabled=amp and dtype == torch.float16)
        ema = ParameterEMA(system, options["ema_decay"]) if phase == "train" else None
        start, best, bad = 0, math.inf, 0
        if state is not None and state["phase"] == phase:
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            if scaler.is_enabled() and state["scaler"]:
                scaler.load_state_dict(state["scaler"])
            if ema is not None:
                ema.load_state_dict(state["ema"], system)
            start, best, bad = state["epoch"], state["best_val"], state["bad_epochs"]
            restore_rng(state["rng"])
            if state.get("phase_done"):
                # Early stopping may finish a VAE phase before its configured
                # epoch ceiling. Resume must proceed to diffusion, not restart
                # optimization from that earlier epoch number.
                start = epochs
        best_path = output / "checkpoints" / ("vae_best.pt" if phase == "vae" else "best.pt")
        if start and not best_path.exists():
            raise FileNotFoundError("Resume needs the complete run directory, including its best checkpoint")
        for epoch in range(start, epochs):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            steps_at_start = total_steps
            active.train()
            if phase == "train" and system.vae is not None:
                system.vae.eval()
            loader = _loader(train, options, device, config["seed"], epoch, True)
            batch_count = min(len(loader), options["limit_train_batches"] or len(loader))
            sample_count = min(len(train), batch_count * options["batch_size"])
            optimizer.zero_grad(set_to_none=True)
            total, count = 0., 0
            for index, batch in enumerate(loader):
                if index >= batch_count:
                    break
                size = batch["height"].shape[0]
                first = index // options["grad_accumulation"] * options["grad_accumulation"]
                end = min(first + options["grad_accumulation"], batch_count)
                group_samples = min(sample_count, end * options["batch_size"]) - first * options["batch_size"]
                with torch.autocast("cuda", dtype=dtype) if amp else nullcontext():
                    loss = _loss(system, schedule, batch, config, train.normalization, device,
                                 phase, True, latent_scale)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite {phase} loss at epoch {epoch+1}, batch {index}")
                scaler.scale(loss * size / group_samples).backward()
                if index + 1 == end:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(parameters, options["max_grad_norm"], error_if_nonfinite=not scaler.is_enabled())
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= old_scale:
                        total_steps += 1
                        if ema is not None:
                            ema.update(system)
                    optimizer.zero_grad(set_to_none=True)
                total += float(loss.detach()) * size
                count += size
            if not count:
                raise ValueError("No training samples")
            system.eval()
            validation = _loader(val, options, device, config["seed"])
            val_limit = min(len(validation), options["limit_val_batches"] or len(validation))
            generator = torch.Generator(device=device).manual_seed(config["seed"] + 100_000)
            val_total, val_count = 0., 0
            with torch.no_grad(), (ema.apply(system) if ema is not None else nullcontext()):
                for index, batch in enumerate(validation):
                    if index >= val_limit:
                        break
                    with torch.autocast("cuda", dtype=dtype) if amp else nullcontext():
                        loss = _loss(system, schedule, batch, config, train.normalization, device,
                                     phase, False, latent_scale, generator)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite validation loss")
                    size = batch["height"].shape[0]
                    val_total += float(loss) * size
                    val_count += size
            validation_loss = val_total / val_count
            improved = validation_loss < best
            best, bad = (validation_loss, 0) if improved else (best, bad + 1)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            row = {"phase": phase, "epoch": epoch + 1, "global_step": total_steps,
                   "train_loss": total / count, "val_loss": validation_loss,
                   "lr": optimizer.param_groups[0]["lr"], "seconds": time.perf_counter() - started,
                   "train_samples": count, "val_samples": val_count,
                   "optimizer_steps": total_steps - steps_at_start,
                   "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
                   "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None}
            if paired_views:
                row.update(train_pairs=count, val_pairs=val_count, train_samples=2*count, val_samples=2*val_count)
            history.append(row)
            scheduler.step()
            phase_done = epoch + 1 == epochs or bad >= options["early_stopping_patience"]
            completed = phase == "train" and phase_done
            report = {"schema": CHECKPOINT_SCHEMA, "family": config["family"], "profile": config["profile"],
                      "output_dir": str(output), "best_checkpoint": str(output / "checkpoints" / "best.pt"),
                      "last_checkpoint": str(last), "phase": phase, "epoch": epoch+1, "completed": completed,
                      "global_step": total_steps, "data_fingerprint": fingerprint,
                      "config_fingerprint": config_fingerprint(config), "best_phase_val_loss": best,
                      "resources": {"logged_epoch_seconds": sum(float(h["seconds"]) for h in history),
                                    "cuda_epochs_measured": sum(h.get("cuda_peak_allocated_bytes") is not None for h in history),
                                    "cuda_peak_allocated_bytes": max((h["cuda_peak_allocated_bytes"] for h in history
                                                                        if h.get("cuda_peak_allocated_bytes") is not None), default=None),
                                    "cuda_peak_reserved_bytes": max((h["cuda_peak_reserved_bytes"] for h in history
                                                                       if h.get("cuda_peak_reserved_bytes") is not None), default=None),
                                    "scope": "recorded training/validation epochs; excludes initialization/checkpoint writes; CUDA process allocator only"},
                      "note": "Smoke checks wiring only; compare families by evaluation.json, never training loss."}
            new_state = {"schema": CHECKPOINT_SCHEMA, "config": config, "config_fingerprint": config_fingerprint(config),
                         "data_fingerprint": fingerprint, "normalization": train.normalization,
                         "phase": phase, "epoch": epoch+1, "global_step": total_steps,
                         "best_val": best, "bad_epochs": bad, "latent_scale": latent_scale,
                         "model": system.state_dict(), "ema": ema.shadow if ema is not None else None,
                         "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                         "scaler": scaler.state_dict(), "rng": rng_state(), "history": history,
                         "completed": completed, "phase_done": phase_done, "report": report}
            if improved:
                save_checkpoint(best_path, new_state)
            save_checkpoint(last, new_state)
            write_json(output / "history.json", history)
            write_json(output / "result.json", report)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            completed_this_call += 1
            if stop_after_epochs is not None and completed_this_call >= stop_after_epochs:
                return report
            if phase_done:
                break
        # A checkpoint saved after early stopping must not restart that phase.
        if phase == "vae":
            state = None
    if not last.exists():
        raise RuntimeError("Training produced no checkpoint")
    return load_checkpoint(last)["report"]
