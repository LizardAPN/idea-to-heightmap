"""Training from local metric height patches, with resumable epoch checkpoints.

The four models share data/conditions, not their validation objectives. Noise
MSE, reconstruction L1, and a VAE objective must never be ranked as one metric.
"""

from __future__ import annotations

from contextlib import nullcontext
import csv
import json
import math
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .conditioning import CONDITION_SCHEMA
from .config import config_fingerprint, resolve, validate_experiment
from .data import TerrainDataset, dataset_fingerprint, resize_condition
from .diffusion import DiffusionSchedule
from .losses import kl_divergence, masked_gradient_l1, masked_l1, masked_mse
from .system import EMA, build_models, check_shape, choose_device, load_checkpoint, restore_rng, rng_state, save_checkpoint


def _json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _loader(dataset, config, device, *, training, epoch=0):
    dataset.set_epoch(epoch)
    generator = torch.Generator().manual_seed(config["seed"] + epoch)
    return DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=training,
                      num_workers=config["training"]["num_workers"], generator=generator,
                      pin_memory=device.type == "cuda", persistent_workers=False, drop_last=False)


def _batch_loss(model, vae, schedule, batch, config, dataset, device, *, phase, training, latent_scale, generator=None):
    height = batch["height"].to(device, non_blocking=True)
    valid = batch["valid_mask"].to(device, non_blocking=True)
    condition = batch["condition"].to(device, non_blocking=True)
    if phase == "vae":
        reconstruction, mu, logvar = vae(height, generator=generator, sample_posterior=training)
        return (masked_l1(reconstruction.float(), height, valid)
                + config["vae"]["gradient_weight"] * masked_gradient_l1(reconstruction.float(), height, valid,
                    spacing=dataset.resolution_m, height_scale=dataset.normalization["std_m"])
                + config["vae"]["kl_weight"] * kl_divergence(mu.float(), logvar.float()))
    if config["family"] == "unet":
        prediction = model(condition)
        return (masked_l1(prediction.float(), height, valid)
                + config["training"]["gradient_weight"] * masked_gradient_l1(prediction.float(), height, valid,
                    spacing=dataset.resolution_m, height_scale=dataset.normalization["std_m"]))
    if vae is not None:
        with torch.no_grad():
            mu, logvar = vae.encode(height)
            height = vae.reparameterize(mu.float(), logvar.float(), generator=generator) * latent_scale
        condition = resize_condition(condition, tuple(height.shape[-2:]))
        valid = torch.ones_like(height, dtype=torch.bool)
    if training:
        drop = torch.rand(height.shape[0], device=device) < config["diffusion"]["cond_dropout"]
        condition = torch.where(drop[:, None, None, None], 0, condition)
    times = torch.randint(schedule.timesteps, (height.shape[0],), device=device, generator=generator)
    noise = torch.randn(height.shape, device=device, dtype=torch.float32, generator=generator)
    noisy = schedule.q_sample(height.float(), times, noise=noise)
    prediction = model(noisy, times, condition)
    return masked_mse(prediction.float(), noise, valid)


def _append_history(path, row):
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _check_history_resume(path, resume):
    if not path.exists() or resume is None:
        return
    phases = {"vae": 0, "train": 1}
    with path.open(encoding="utf-8") as handle:
        later = [row for row in csv.DictReader(handle)
                 if (phases[row["phase"]], int(row["epoch"])) > (phases[resume["phase"]], resume["epoch"])]
    if later:
        raise ValueError("Run history is newer than this checkpoint. Resume checkpoints/last.pt or choose a new output_dir")


def _run_phase(context, phase, resume=None):
    config, model, vae, schedule = (context[key] for key in ("config", "model", "vae", "schedule"))
    train_data, val_data, device = (context[key] for key in ("train", "val", "device"))
    options = config["training"]
    active = vae if phase == "vae" else model
    epochs = config["vae"]["epochs"] if phase == "vae" else options["epochs"]
    optimizer = torch.optim.AdamW(active.parameters(), lr=options["learning_rate"], weight_decay=options["weight_decay"], betas=(.9, .999))
    warmup = min(options["warmup_epochs"], max(0, epochs - 1))

    def multiplier(epoch):
        if epoch < warmup:
            return (epoch + 1) / max(warmup, 1)
        progress = min(1, max(0, (epoch - warmup) / max(1, epochs - warmup)))
        return .1 + .9 * .5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    amp = bool(options["amp"] and device.type == "cuda")
    amp_dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp and amp_dtype == torch.float16)
    ema = EMA(model, options["ema_decay"]) if phase == "train" else None
    start, global_step, best, bad_epochs = 0, 0, math.inf, 0
    if resume is not None:
        if resume["phase"] != phase:
            raise ValueError("Checkpoint phase mismatch")
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        if scaler.is_enabled() and resume["scaler"]:
            scaler.load_state_dict(resume["scaler"])
        elif scaler.is_enabled():
            print("GradScaler initialized for FP16 resume from a CPU/BF16 checkpoint.", flush=True)
        if ema is not None:
            ema.model.load_state_dict(resume["ema"])
        start, global_step, best, bad_epochs = (resume[key] for key in ("epoch", "global_step", "best_val", "bad_epochs"))
        restore_rng(resume["rng"])
    best_path = context["output"] / "checkpoints" / ("vae_best.pt" if phase == "vae" else "best.pt")
    last_path = context["output"] / "checkpoints" / "last.pt"
    if resume is not None:
        if not best_path.exists() or not last_path.exists():
            raise FileNotFoundError("Resume requires the matching best checkpoint. Move/copy the whole run directory, not only last.pt")
        prior_best = load_checkpoint(best_path)
        if (prior_best["phase"] != phase or prior_best["best_val"] != best
                or prior_best["epoch"] > start or prior_best["data_fingerprint"] != context["data_fingerprint"]
                or prior_best["config_fingerprint"] != context["config_fingerprint"]):
            raise ValueError("Historical best checkpoint does not match the resumed run")
    final_epoch = start
    for epoch in range(start, epochs):
        started = time.perf_counter()
        active.train()
        if phase == "train" and vae is not None:
            vae.eval()
        loader = _loader(train_data, config, device, training=True, epoch=epoch)
        batches = min(len(loader), options["limit_train_batches"] or len(loader))
        samples = min(len(train_data), batches * options["batch_size"])
        total, count = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for index, batch in enumerate(loader):
            if index >= batches:
                break
            size = batch["height"].shape[0]
            group_begin = index // options["grad_accumulation"] * options["grad_accumulation"]
            group_end = min(group_begin + options["grad_accumulation"], batches)
            group_samples = min(samples, group_end * options["batch_size"]) - group_begin * options["batch_size"]
            with torch.autocast("cuda", dtype=amp_dtype) if amp else nullcontext():
                loss = _batch_loss(model, vae, schedule, batch, config, train_data, device,
                    phase=phase, training=True, latent_scale=context["latent_scale"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {phase} loss at epoch {epoch + 1}, batch {index}")
            scaler.scale(loss * size / group_samples).backward()
            if index + 1 == group_end:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(active.parameters(), options["max_grad_norm"], error_if_nonfinite=not scaler.is_enabled())
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_scale:
                    global_step += 1
                    if ema is not None:
                        ema.update(model)
                optimizer.zero_grad(set_to_none=True)
            total += float(loss.detach()) * size
            count += size
        if not count:
            raise ValueError("No training batches")
        active.eval()
        validation_model = ema.model if ema is not None else model
        validation = _loader(val_data, config, device, training=False)
        val_batches = min(len(validation), options["limit_val_batches"] or len(validation))
        generator = torch.Generator(device=device).manual_seed(config["seed"] + 100_000)
        val_total, val_count = 0.0, 0
        with torch.no_grad():
            for index, batch in enumerate(validation):
                if index >= val_batches:
                    break
                with torch.autocast("cuda", dtype=amp_dtype) if amp else nullcontext():
                    loss = _batch_loss(validation_model, vae, schedule, batch, config, val_data, device,
                        phase=phase, training=False, latent_scale=context["latent_scale"], generator=generator)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite validation loss")
                size = batch["height"].shape[0]
                val_total += float(loss) * size
                val_count += size
        validation_loss = val_total / val_count
        improved = validation_loss < best
        best, bad_epochs = (validation_loss, 0) if improved else (best, bad_epochs + 1)
        learning_rate = optimizer.param_groups[0]["lr"]
        scheduler.step()
        final_epoch = epoch + 1
        state = {
            "schema_version": 1, "condition_schema": CONDITION_SCHEMA, "phase": phase,
            "epoch": final_epoch, "global_step": global_step, "best_val": best, "bad_epochs": bad_epochs,
            "config": config, "config_fingerprint": context["config_fingerprint"],
            "data_fingerprint": context["data_fingerprint"], "data": context["data_metadata"],
            "normalization": train_data.normalization, "latent_scale": context["latent_scale"],
            "model": model.state_dict(), "vae": vae.state_dict() if vae is not None else None,
            "ema": ema.model.state_dict() if ema is not None else None,
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "rng": rng_state(),
        }
        if improved:
            save_checkpoint(best_path, state)
        save_checkpoint(last_path, state)
        row = {"phase": phase, "epoch": final_epoch, "global_step": global_step, "train_loss": total / count,
               "val_loss": validation_loss, "lr": learning_rate, "seconds": time.perf_counter() - started}
        _append_history(context["output"] / "history.csv", row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if bad_epochs >= options["early_stopping_patience"]:
            break
    return {"best_checkpoint": str(best_path), "last_checkpoint": str(last_path), "epochs_completed": final_epoch,
            "best_val_loss": best, "global_step": global_step}


@torch.no_grad()
def _fit_latent_scale(vae, dataset, config, device):
    """One global inverse std, fitted on *all training posterior samples*."""
    loader = _loader(dataset, config, device, training=False)
    generator = torch.Generator(device=device).manual_seed(config["seed"] + 200_000)
    count, mean, m2 = 0, 0.0, 0.0
    vae.eval()
    for batch in loader:
        mu, logvar = vae.encode(batch["height"].to(device))
        values = vae.reparameterize(mu, logvar, generator=generator).double()
        n = values.numel()
        local_mean = float(values.mean())
        local_m2 = float(((values - local_mean) ** 2).sum())
        delta, total = local_mean - mean, count + n
        m2 += local_m2 + delta * delta * count * n / total
        mean += delta * n / total
        count = total
    std = math.sqrt(m2 / count)
    if not math.isfinite(std) or std < 1e-6:
        raise ValueError("Degenerate latent distribution; inspect VAE training")
    return 1.0 / std, {"split": "train", "elements": count, "std": std, "mean_not_subtracted": mean}


def train(config: dict, root: Path, resume: Path | None = None) -> dict:
    config, root = validate_experiment(config), Path(root).resolve()
    data_dir, output = resolve(root, config["data"]["processed"]), resolve(root, config["output_dir"])
    if not (data_dir / "manifest.jsonl").is_file():
        raise FileNotFoundError(f"No prepared data at {data_dir}. Put DTM GeoTIFFs under data/raw/kartverket and run scripts/prepare_local_data.py")
    if (output / "checkpoints").exists() and resume is None:
        raise FileExistsError(f"A run already exists at {output}. Use --resume checkpoints/last.pt or a new output_dir")
    random.seed(config["seed"])
    np.random.seed(config["seed"] % 2**32)
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cudnn.benchmark = False
    device = choose_device(config["training"]["device"])
    train_data = TerrainDataset(data_dir, "train", config["conditioning"], config["data"]["augment"], config["seed"])
    val_data = TerrainDataset(data_dir, "val", config["conditioning"], False, config["seed"])
    check_shape(config, train_data.shape)
    signature, data_signature = config_fingerprint(config), dataset_fingerprint(data_dir)
    checkpoint = load_checkpoint(resolve(root, resume)) if resume is not None else None
    if checkpoint is not None:
        if checkpoint["config_fingerprint"] != signature or checkpoint["data_fingerprint"] != data_signature:
            raise ValueError("Resume requires identical experiment semantics and prepared dataset")
        last_path = output / "checkpoints" / "last.pt"
        if not last_path.is_file():
            raise FileNotFoundError("Resume requires the whole run directory, including checkpoints/last.pt and the matching best checkpoint")
        latest = load_checkpoint(last_path)
        progress_fields = ("phase", "epoch", "global_step", "config_fingerprint", "data_fingerprint")
        if any(checkpoint[key] != latest[key] for key in progress_fields):
            raise ValueError("Resume must match the latest checkpoints/last.pt in this run; an older phase/epoch cannot overwrite it")
        _check_history_resume(output / "history.csv", checkpoint)
    model, vae = build_models(config, device)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        if vae is not None:
            vae.load_state_dict(checkpoint["vae"])
    schedule = DiffusionSchedule(config["diffusion"]["timesteps"], config["diffusion"]["schedule"]).to(device)
    output.mkdir(parents=True, exist_ok=True)
    _json(output / "config.json", config)
    _json(output / "environment.json", {"python": platform.python_version(), "torch": str(torch.__version__),
          "numpy": np.__version__, "device": str(device), "cuda": torch.version.cuda,
          "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
          "note": "Seeds do not guarantee bitwise equivalence across devices, versions or kernels."})
    context = {"config": config, "config_fingerprint": signature, "data_fingerprint": data_signature,
               "train": train_data, "val": val_data, "model": model, "vae": vae, "schedule": schedule,
               "device": device, "output": output, "latent_scale": 1.0,
               "data_metadata": {"shape": list(train_data.shape), "resolution_m": train_data.resolution_m,
                    "vertical_datum": train_data.vertical_datum, "train_patches": len(train_data), "val_patches": len(val_data)}}
    vae_result = None
    if vae is not None:
        if checkpoint is None or checkpoint["phase"] == "vae":
            vae_result = _run_phase(context, "vae", checkpoint)
            vae.load_state_dict(load_checkpoint(vae_result["best_checkpoint"])["vae"])
            vae.eval().requires_grad_(False)
            context["latent_scale"], latent_stats = _fit_latent_scale(vae, train_data, config, device)
            _json(output / "latent_normalization.json", {"scale": context["latent_scale"], **latent_stats})
            checkpoint = None
        else:
            context["latent_scale"] = float(checkpoint["latent_scale"])
            if not math.isfinite(context["latent_scale"]) or context["latent_scale"] <= 0:
                raise ValueError("Invalid training-derived latent scale in checkpoint")
            vae.eval().requires_grad_(False)
    result = _run_phase(context, "train", checkpoint)
    result.update({"family": config["family"], "output_dir": str(output), "data_fingerprint": data_signature,
                   "vae": vae_result, "scope": "Training run; compare families only using separately generated physical metrics."})
    _json(output / "result.json", result)
    return result
