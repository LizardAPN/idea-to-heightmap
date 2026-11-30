"""PyTorch data adapter with geographically prepared, traceable targets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from heightmap_data.analysis import audit_splits, load_manifest
from heightmap_data.dataset import HeightmapDataset
from heightmap_data.download import sha256_file
from .conditioning import build_condition


class TerrainDataset(Dataset):
    def __init__(self, processed_dir, split="train", conditioning=None, augment=True, seed=42, require_full_valid=True):
        self.directory = Path(processed_dir).resolve()
        self.base = HeightmapDataset(self.directory, split=split, verify=True)
        self.normalization = self.base.normalization
        self.split, self.seed, self.epoch = split, int(seed), 0
        self.augment = bool(augment and split == "train")
        self.conditioning = dict(conditioning or {"coarse_factor": 32, "anchor_count": 32, "coarse_dropout": .15, "anchor_dropout": .1})
        rows = load_manifest(self.directory)
        audit = audit_splits(rows)
        if not audit["source_separation_passed"] or not audit["geographic_separation_verified"]:
            raise ValueError("Dataset geographic separation audit failed")
        self.shape = (int(rows[0]["height"]), int(rows[0]["width"]))
        self.resolution_m = float(rows[0]["resolution_m"])
        self.vertical_datum = rows[0].get("vertical_datum", "unknown")
        for row in rows:
            if (int(row["height"]), int(row["width"])) != self.shape or float(row["resolution_m"]) != self.resolution_m:
                raise ValueError("One experiment requires a fixed shape and physical resolution")
            if row.get("vertical_datum", "unknown") != self.vertical_datum:
                raise ValueError("Do not mix vertical datums in one training dataset")
            if require_full_valid and float(row["valid_fraction"]) != 1.0:
                raise ValueError("This diffusion benchmark requires fully valid patches; prepare with min_valid_fraction=1")
        if self.shape[0] != self.shape[1]:
            raise ValueError("This benchmark expects square patches")
        factor = self.conditioning["coarse_factor"]
        if any(size % factor for size in self.shape):
            raise ValueError("coarse_factor must divide prepared patch dimensions")
        # One complete integrity pass before optimization. Later file changes
        # remain caught by HeightmapDataset's per-read checksum verification.
        for row in self.base.rows:
            path = (self.directory / row["path"]).resolve()
            if not path.is_relative_to(self.directory) or sha256_file(path) != row["sha256"]:
                raise ValueError(f"Dataset integrity failed: {row['patch_id']}")

    def __len__(self):
        return len(self.base)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __getitem__(self, index):
        sample = self.base[index]
        patch_id = self.base.rows[index]["patch_id"]
        epoch = self.epoch if self.split == "train" else 0
        digest = hashlib.sha256(f"{self.seed}:{epoch}:{patch_id}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        height, valid, metres = (sample[key].copy() for key in ("height", "valid_mask", "height_m"))
        if not valid.all():
            raise ValueError("Training currently requires fully valid height patches")
        if self.augment:
            rotation = int(rng.integers(4))
            height, valid, metres = (np.rot90(a, rotation, axes=(-2, -1)) for a in (height, valid, metres))
            if rng.random() < .5:
                height, valid, metres = (a[..., ::-1] for a in (height, valid, metres))
        condition = build_condition(height, valid, self.conditioning, rng, self.split == "train")
        return {
            "height": torch.from_numpy(np.ascontiguousarray(height)),
            "height_m": torch.from_numpy(np.ascontiguousarray(metres)),
            "valid_mask": torch.from_numpy(np.ascontiguousarray(valid)),
            "condition": torch.from_numpy(np.ascontiguousarray(condition)),
            "patch_id": patch_id,
        }


def dataset_fingerprint(processed_dir) -> str:
    root = Path(processed_dir)
    return hashlib.sha256((sha256_file(root / "manifest.jsonl") + sha256_file(root / "normalization.json")).encode()).hexdigest()


def resize_condition(condition: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """Pool known values, avoiding attenuation/loss of isolated anchors."""
    import torch.nn.functional as F
    if tuple(condition.shape[-2:]) == tuple(shape):
        return condition
    channels = []
    for value_channel, mask_channel in ((0, 1), (2, 3)):
        mask = condition[:, mask_channel:mask_channel + 1]
        mass = F.adaptive_avg_pool2d(mask, shape)
        total = F.adaptive_avg_pool2d(condition[:, value_channel:value_channel + 1] * mask, shape)
        present = mass > 0
        channels.extend([torch.where(present, total / mass.clamp_min(1e-8), 0), present.to(condition.dtype)])
    return torch.cat(channels, dim=1)
