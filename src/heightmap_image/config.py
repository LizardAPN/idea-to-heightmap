"""Notebook-friendly, explicit experiment presets; no model imports/downloads."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import re

import yaml

from .appearance import validate_appearance_policy

DINO_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
FAMILIES = ("unet", "ddpm", "ldm", "dit")
PROFILES = ("smoke", "pilot", "full")


def experiment_config(family="ddpm", profile="smoke", *, dataset_dir="data/processed/image_smoke",
                      output_dir=None, seed=42):
    """Return a new config. ``smoke`` is a wiring test, never a quality benchmark."""
    if family not in FAMILIES or profile not in PROFILES:
        raise ValueError(f"family must be {FAMILIES}; profile must be {PROFILES}")
    smoke, full = profile == "smoke", profile == "full"
    config = {
        "schema_version": 1, "family": family, "profile": profile, "seed": int(seed),
        "output_dir": str(output_dir or f"runs/image_{profile}/{family}_seed{seed}"),
        "data": {"root": str(dataset_dir), "image_size": 64 if smoke else (448 if full else 224),
                 "height_size": 32 if smoke else (256 if full else 64), "augment": False},
        "encoder": {"name": "tiny" if smoke else ("dinov2_vitb14" if full else "dinov2_vits14"),
                    "token_dim": 32 if smoke else (256 if full else 128),
                    "token_grid": 4 if smoke else (16 if full else 8),
                    "freeze": not smoke, "pretrained": True, "allow_download": False,
                    "local_repo": None, "repo": f"facebookresearch/dinov2:{DINO_REVISION}"},
        "model": {"base_channels": 8 if smoke else 32,
                  "channel_mults": [1, 2] if smoke else ([1, 2, 4, 4] if full else [1, 2, 4]),
                  "num_res_blocks": 1, "attention_heads": 2 if smoke else 4,
                  "attention_levels": [1] if smoke else ([2, 3] if full else [2]),
                  "dropout": 0., "hidden_size": 32 if smoke else (256 if full else 128),
                  "depth": 2 if smoke else (6 if full else 4),
                  "num_heads": 2 if smoke else (8 if full else 4),
                  "patch_size": 2, "mlp_ratio": 2. if smoke else 4.},
        "vae": {"latent_channels": 2 if smoke else 4, "base_channels": 8 if smoke else 32,
                "epochs": 1 if smoke else (30 if full else 10), "kl_weight": 1e-5,
                "gradient_weight": .05},
        "diffusion": {"timesteps": 32 if smoke else (1000 if full else 200), "schedule": "cosine",
                      "cond_dropout": .1, "min_snr_gamma": 5.,
                      "sampling_steps": 4 if smoke else (50 if full else 20), "guidance_scale": 1.},
        "training": {"device": "auto", "epochs": 1 if smoke else (100 if full else 15),
                     "batch_size": 2, "grad_accumulation": 1 if smoke else 4,
                     "num_workers": 0, "learning_rate": 1e-3 if smoke else 2e-4,
                     "weight_decay": .01, "warmup_epochs": 0 if smoke else 2,
                     "ema_decay": .99 if smoke else .999, "amp": True,
                     "max_grad_norm": 1., "gradient_weight": .05,
                     "style_consistency_weight": 0.,
                     "early_stopping_patience": 4 if smoke else 15,
                     "limit_train_batches": 2 if smoke else None,
                     "limit_val_batches": 1 if smoke else None},
    }
    return validate_config(config)


def _positive(value, name, *, integer=False, zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < 0 or (not zero and value == 0) or (integer and not isinstance(value, int)):
        raise ValueError(f"Invalid {name}: {value}")


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("Experiment configuration must be a mapping")
    c = copy.deepcopy(config)
    if type(c.get("schema_version")) is not int or c["schema_version"] != 1 or c.get("family") not in FAMILIES or c.get("profile") not in PROFILES:
        raise ValueError("Unknown image experiment schema, family, or profile")
    for key in ("data", "encoder", "model", "vae", "diffusion", "training"):
        if not isinstance(c.get(key), dict):
            raise ValueError(f"Missing {key} configuration")
    _positive(c["seed"], "seed", integer=True, zero=True)
    for key in ("image_size", "height_size"):
        _positive(c["data"][key], f"data.{key}", integer=True)
    if c["data"]["image_size"] < 8:
        raise ValueError("image_size must be at least eight")
    if c["data"]["height_size"] < 16:
        raise ValueError("height_size must be at least 16")
    if any(not isinstance(value, str) or not value.strip() for value in (c["data"]["root"], c["output_dir"])):
        raise ValueError("Dataset and output paths must be nonempty strings")
    e, m, d, t, v = (c[k] for k in ("encoder", "model", "diffusion", "training", "vae"))
    t.setdefault("style_consistency_weight", 0.)
    if e["name"] not in ("tiny", "dinov2_vits14", "dinov2_vitb14"):
        raise ValueError("Unknown image encoder; explicit tiny or supported DINOv2 required")
    if e.get("feature_fusion", "last") not in ("last", "multilevel"):
        raise ValueError("encoder.feature_fusion must be last or multilevel")
    for k in ("token_dim", "token_grid"):
        _positive(e[k], f"encoder.{k}", integer=True)
    if e["token_dim"] % 4 or not 1 <= e["token_grid"] <= 32:
        raise ValueError("encoder.token_dim must be divisible by four; token_grid must lie in [1,32]")
    for k in ("freeze", "pretrained", "allow_download"):
        if not isinstance(e[k], bool):
            raise ValueError(f"encoder.{k} must be a boolean")
    for k in ("local_repo", "weights_path"):
        if e.get(k) is not None and (not isinstance(e[k], str) or not e[k].strip()):
            raise ValueError(f"encoder.{k} must be None or a nonempty path string")
    if e["name"] != "tiny":
        if c["data"]["image_size"] % 14:
            raise ValueError("DINOv2 requires image_size divisible by 14, for example 224 or 448")
        if not isinstance(e.get("repo"), str) or re.fullmatch(r"facebookresearch/dinov2:[0-9a-f]{40}", e["repo"]) is None:
            raise ValueError("DINOv2 source must be pinned to a complete upstream commit SHA")
    if e["name"] == "tiny" and e["freeze"]:
        raise ValueError("A randomly initialized tiny encoder must be trainable")
    if e["name"] != "tiny" and not e["freeze"]:
        raise ValueError("These presets deliberately support frozen DINO only; use the trainable projection")
    for k in ("base_channels", "num_res_blocks", "attention_heads", "hidden_size", "depth", "num_heads", "patch_size"):
        _positive(m[k], f"model.{k}", integer=True)
    _positive(m["mlp_ratio"], "model.mlp_ratio")
    if m["base_channels"] < 4 or m["base_channels"] % 4:
        raise ValueError("UNet base_channels must be a positive multiple of four")
    for k in ("epochs", "batch_size", "grad_accumulation", "early_stopping_patience"):
        _positive(t[k], f"training.{k}", integer=True)
    for k in ("num_workers", "warmup_epochs"):
        _positive(t[k], f"training.{k}", integer=True, zero=True)
    for k in ("learning_rate", "max_grad_norm"):
        _positive(t[k], f"training.{k}")
    for k in ("weight_decay", "gradient_weight", "style_consistency_weight"):
        _positive(t[k], f"training.{k}", zero=True)
    # Optional supervised UNet terms: absent keys must stay absent so old
    # checkpoint fingerprints remain usable after installing this revision.
    if "view_consistency_weight" in t or "parent_checkpoint_sha256" in t:
        _positive(t.get("view_consistency_weight"), "training.view_consistency_weight", zero=True)
        if c["family"] != "unet" or t["style_consistency_weight"] != 0:
            raise ValueError("Paired-view fine-tuning requires a supervised UNet without style-pair loss")
        if not re.fullmatch(r"[0-9a-f]{64}", str(t.get("parent_checkpoint_sha256", ""))):
            raise ValueError("Paired-view fine-tuning requires the parent checkpoint SHA256")
    if "water_temperature_m" in t:
        _positive(t["water_temperature_m"], "training.water_temperature_m")
    for k in ("multiscale_weight", "normal_weight", "water_weight"):
        if k in t:
            _positive(t[k], f"training.{k}", zero=True)
            if t[k] and c["family"] != "unet":
                raise ValueError(f"training.{k} is supported only for UNet regression")
    factors = t.get("multiscale_factors", [2, 4])
    if (not isinstance(factors, (list, tuple)) or not factors or
            any(type(factor) is not int or not 2 <= factor <= c["data"]["height_size"] for factor in factors)
            or len(set(factors)) != len(factors)):
        raise ValueError("training.multiscale_factors must be distinct integers from two through height_size")
    if not isinstance(t["amp"], bool) or not isinstance(c["data"]["augment"], bool):
        raise ValueError("training.amp and data.augment must be booleans")
    # Do not insert a default key into historical configs: their checkpoint
    # fingerprints must remain valid after this optional augmentation is added.
    validate_appearance_policy(c["data"].get("appearance_policy", "legacy"))
    for k in ("limit_train_batches", "limit_val_batches"):
        if t[k] is not None:
            _positive(t[k], f"training.{k}", integer=True)
    for name, value in (("training.ema_decay", t["ema_decay"]), ("diffusion.cond_dropout", d["cond_dropout"]),
                        ("model.dropout", m["dropout"])):
        _positive(value, name, zero=True)
    if not 0 <= t["ema_decay"] < 1 or not 0 <= d["cond_dropout"] < 1:
        raise ValueError("EMA decay and condition dropout must lie in [0,1)")
    if not 0 <= m["dropout"] < 1:
        raise ValueError("Model dropout must lie in [0,1)")
    if t["device"] != "auto" and t["device"] != "cpu" and not str(t["device"]).startswith("cuda"):
        raise ValueError("device must be auto, cpu, or cuda[:index]")
    for k in ("epochs", "latent_channels", "base_channels"):
        _positive(v[k], f"vae.{k}", integer=True)
    if v["base_channels"] < 4:
        raise ValueError("VAE base_channels must be at least four")
    for k in ("kl_weight", "gradient_weight"):
        _positive(v[k], f"vae.{k}", zero=True)
    for k in ("timesteps", "sampling_steps"):
        _positive(d[k], f"diffusion.{k}", integer=True)
    if not 2 <= d["timesteps"] or not d["sampling_steps"] <= d["timesteps"]:
        raise ValueError("Require 1 <= sampling_steps <= timesteps, timesteps >= 2")
    if d["schedule"] not in ("linear", "cosine"):
        raise ValueError("Unknown noise schedule")
    _positive(d["guidance_scale"], "guidance_scale", zero=True)
    if d["guidance_scale"] != 1 and d["cond_dropout"] == 0:
        raise ValueError("CFG needs whole-condition dropout during training")
    if d["min_snr_gamma"] is not None:
        _positive(d["min_snr_gamma"], "min_snr_gamma")
    mults = m["channel_mults"]
    if not isinstance(mults, (list, tuple)) or not mults or any(type(x) is not int or x < 1 for x in mults):
        raise ValueError("channel_mults must be a sequence of positive integers")
    if not isinstance(m["attention_levels"], (list, tuple)) or any(type(x) is not int or x < 0 or x >= len(mults) for x in m["attention_levels"]):
        raise ValueError("attention_levels index the UNet resolutions")
    for level in set(m["attention_levels"]) | {len(mults) - 1}:
        if m["base_channels"] * mults[level] % m["attention_heads"]:
            raise ValueError("Each attended UNet channel width must be divisible by attention_heads")
    latent_factor = 4 if c["family"] in ("ldm", "dit") else 1
    divisor = latent_factor * (m["patch_size"] if c["family"] == "dit" else 2 ** (len(mults) - 1))
    if c["data"]["height_size"] % divisor:
        raise ValueError(f"height_size must be divisible by {divisor} for {c['family']}")
    if m["hidden_size"] < 4 or m["hidden_size"] % 4 or m["hidden_size"] % m["num_heads"]:
        raise ValueError("DiT hidden_size must be divisible by four and num_heads")
    return c


def load_config(path):
    with Path(path).open(encoding="utf-8") as handle:
        return validate_config(yaml.safe_load(handle))


def save_config(config, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(validate_config(config), sort_keys=False, allow_unicode=True), encoding="utf-8")


def config_fingerprint(config):
    c = validate_config(config)
    # Relocation and download permission do not change model/training semantics.
    c.pop("output_dir")
    c["data"].pop("root")
    c["training"].pop("device")
    c["encoder"].pop("local_repo", None)
    c["encoder"].pop("allow_download", None)
    c["encoder"].pop("weights_path", None)
    if c["encoder"].get("feature_fusion", "last") == "last":
        c["encoder"].pop("feature_fusion", None)
    if not c["training"].get("water_weight", 0.):
        c["training"].pop("water_weight", None)
        c["training"].pop("water_temperature_m", None)
    else:
        c["training"].setdefault("water_temperature_m", 8.)
    if c["data"].get("appearance_policy", "legacy") == "legacy":
        c["data"].pop("appearance_policy", None)
    # Explicit zero weights describe the same historical objective. Factors
    # matter only when the multiscale term is active; default and explicit
    # [2,4] then share one semantic fingerprint.
    if not c["training"].get("multiscale_weight", 0.):
        c["training"].pop("multiscale_weight", None)
        c["training"].pop("multiscale_factors", None)
    else:
        c["training"].setdefault("multiscale_factors", [2, 4])
    if not c["training"].get("normal_weight", 0.):
        c["training"].pop("normal_weight", None)
    return hashlib.sha256(json.dumps(c, sort_keys=True, allow_nan=False).encode()).hexdigest()


def apply_overrides(config, overrides=None):
    """Validated notebook edits; reject typos and changes to workflow identities.

    Family, seed, data location and run directory are selected by the notebook
    workflow itself. All architectural and optimization settings remain editable.
    """
    result = copy.deepcopy(config)
    if overrides is None:
        return validate_config(result)
    if not isinstance(overrides, dict):
        raise ValueError("CONFIG_OVERRIDES must be a nested dictionary")
    allowed = {"encoder", "model", "vae", "diffusion", "training", "data"}
    for section, values in overrides.items():
        if section not in allowed or not isinstance(values, dict):
            raise ValueError(f"Unknown or invalid override section: {section}")
        for key, value in values.items():
            optional = {("encoder", "weights_path"), ("data", "appearance_policy"),
                        ("training", "multiscale_weight"), ("training", "multiscale_factors"),
                        ("training", "normal_weight"), ("training", "water_weight"),
                        ("training", "water_temperature_m"), ("encoder", "feature_fusion")}
            if key not in result[section] and (section, key) not in optional:
                raise ValueError(f"Unknown experiment setting: {section}.{key}")
            if (section, key) == ("data", "root"):
                raise ValueError("Select the corpus plan in 00_environment and build it in 02_build_dataset")
            result[section][key] = copy.deepcopy(value)
    return validate_config(result)
