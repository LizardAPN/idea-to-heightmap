"""Deterministic RGB-only augmentation for image-conditioned terrain learning.

``appearance_v1`` changes illumination, palette and image formation without
moving pixels, changing the camera, or reading terrain/depth/visibility labels.
It is an augmentation recipe, not a simulation of an arbitrary artistic domain.
Its settings and RNG namespace are versioned: change the policy name whenever
the recipe changes so resumed experiments cannot silently change their inputs.

Twenty percent of draws preserve the input exactly. Other draws use brightness
[.8,1.2], contrast [.75,1.25], saturation [.4,1.4], channel gains [.9,1.1], and
gamma [.85,1.15]. Additional independent probabilities are grayscale .12,
posterize .10 (3--6 bits), haze .15 (peak opacity .05--.25), and blur .10
(Gaussian radius .25--.8 px). These are starting hyperparameters, not measured
optimal settings for external references.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

APPEARANCE_POLICIES = ("legacy", "appearance_v1", "illustration_v1")


def validate_appearance_policy(policy):
    if not isinstance(policy, str) or policy not in APPEARANCE_POLICIES:
        raise ValueError(f"appearance_policy must be one of {APPEARANCE_POLICIES}")
    return policy


def _check_image(image):
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[0] != 3 or min(array.shape[1:]) < 2:
        raise ValueError("Appearance augmentation expects CHW RGB with shape [3,H,W]")
    if not np.issubdtype(array.dtype, np.floating) or not np.isfinite(array).all():
        raise ValueError("Appearance augmentation expects finite floating RGB in [0,1]")
    if np.any(array < 0) or np.any(array > 1):
        raise ValueError("Appearance augmentation expects RGB in [0,1]")
    return array


def _pil(image):
    return Image.fromarray(np.rint(image.transpose(1, 2, 0) * 255).astype(np.uint8))


def _chw(image):
    return np.ascontiguousarray(np.asarray(image).transpose(2, 0, 1) / 255., dtype=np.float32)


def augment_appearance(image, *, seed, epoch, sample_id, role="primary", policy="appearance_v1"):
    """Return a new CHW float32 RGB array; no process-global RNG is consumed.

    Training-only activation belongs to ``ImageTerrainDataset``. Calling this
    pure function directly applies the requested policy. ``role`` separates
    primary/paired streams for the same image without making results depend on
    DataLoader worker assignment, minibatch order or restart position.

    The legacy path intentionally retains the historical seed and two PIL
    operations byte for byte. Its RNG does not use ``role``; paired images were
    not augmented by that policy in the original dataset adapter.
    """
    validate_appearance_policy(policy)
    array = _check_image(image)
    for name, value in (("seed", seed), ("epoch", epoch)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError("sample_id must be a nonempty string")
    if role not in ("primary", "paired"):
        raise ValueError("role must be primary or paired")
    if policy == "legacy":
        digest = hashlib.sha256(f"{seed}:{epoch}:{sample_id}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        rgb = ImageEnhance.Brightness(_pil(array)).enhance(float(rng.uniform(.85, 1.15)))
        rgb = ImageEnhance.Color(rgb).enhance(float(rng.uniform(.8, 1.2)))
        return _chw(rgb)

    if policy == "illustration_v1":
        base = augment_appearance(array, seed=seed, epoch=epoch, sample_id=sample_id,
                                  role=role, policy="appearance_v1")
        key = json.dumps([policy, int(seed), int(epoch), sample_id, role]).encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
        if rng.random() >= .35:
            return base
        smooth = _pil(base).filter(ImageFilter.MedianFilter(3))
        painted = _chw(ImageOps.posterize(smooth, bits=int(rng.integers(3, 6))))
        luminance = np.asarray(smooth.convert("L"), dtype=np.float32) / 255.
        dy, dx = np.gradient(luminance)
        ink = 1. - np.clip(np.hypot(dx, dy) * rng.uniform(1., 2.5), 0., .4)
        blend = float(rng.uniform(.35, .75))
        return np.ascontiguousarray((1. - blend) * base + blend * painted * ink[None], dtype=np.float32)

    key = {"policy": policy, "seed": int(seed), "epoch": int(epoch), "sample_id": sample_id, "role": role}
    digest = hashlib.sha256(json.dumps(key, sort_keys=True, separators=(",", ":")).encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    if rng.random() < .20:
        return np.array(array, dtype=np.float32, order="C", copy=True)
    rgb = ImageEnhance.Brightness(_pil(array)).enhance(float(rng.uniform(.8, 1.2)))
    rgb = ImageEnhance.Contrast(rgb).enhance(float(rng.uniform(.75, 1.25)))
    rgb = ImageEnhance.Color(rgb).enhance(float(rng.uniform(.4, 1.4)))
    values = np.asarray(rgb, dtype=np.float32) / 255.
    values = np.clip(values * rng.uniform(.9, 1.1, size=(1, 1, 3)), 0., 1.)
    values = np.power(values, float(rng.uniform(.85, 1.15)))
    rgb = Image.fromarray(np.rint(values * 255).astype(np.uint8))
    if rng.random() < .12:
        rgb = ImageOps.grayscale(rgb).convert("RGB")
    if rng.random() < .10:
        rgb = ImageOps.posterize(rgb, bits=int(rng.integers(3, 7)))
    if rng.random() < .15:
        # A mild image-space veil. It does not consume a ground-truth depth map.
        values = np.asarray(rgb, dtype=np.float32) / 255.
        peak = float(rng.uniform(.05, .25))
        opacity = peak * np.linspace(1., .35, values.shape[0], dtype=np.float32)[:, None, None]
        veil = np.array([.76, .81, .85], dtype=np.float32)
        values = np.clip(values * (1. - opacity) + veil * opacity, 0., 1.)
        rgb = Image.fromarray(np.rint(values * 255).astype(np.uint8))
    if rng.random() < .10:
        rgb = rgb.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(.25, .8))))
    return _chw(rgb)
