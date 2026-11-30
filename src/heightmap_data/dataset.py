"""Numpy dataset contract, ready to wrap in a torch.utils.data.Dataset later."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .download import sha256_file


class HeightmapDataset:
    """Load heights in metres and normalize with *training* statistics only.

    Invalid input cells become zero in ``height`` only; ``valid_mask`` must be
    used by every future loss. The original ``height_m`` preserves its NaNs.
    ``land_proxy`` is a weak elevation threshold, NOT ground-truth water labels.
    No target-derived control tensor is passed to a future model automatically.
    """

    def __init__(self, directory: str | Path, split: str = "train", verify: bool = True):
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val or test")
        self.directory = Path(directory).resolve()
        all_rows = [json.loads(row) for row in (self.directory / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if row.strip()]
        self.rows = [row for row in all_rows if row["split"] == split]
        if not self.rows:
            raise ValueError(f"No patches for split {split!r}")
        self.normalization = json.loads((self.directory / "normalization.json").read_text(encoding="utf-8"))
        n = self.normalization
        if n.get("split") != "train" or n.get("method") != "train_global_zscore":
            raise ValueError("Expected training-only global normalization")
        self.mean = float(n["mean_m"])
        self.std = float(n["std_m"])
        if not np.isfinite(self.mean) or not np.isfinite(self.std) or self.std <= 0:
            raise ValueError("Invalid normalization parameters")
        train_ids = {row["source_id"] for row in all_rows if row["split"] == "train"}
        if set(n.get("source_ids", [])) != train_ids:
            raise ValueError("Normalization source IDs differ from training manifest")
        self.verify = verify

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        path = (self.directory / row["path"]).resolve()
        if not path.is_relative_to(self.directory):
            raise ValueError("Patch path escapes dataset directory")
        if self.verify and sha256_file(path) != row["sha256"]:
            raise ValueError(f"Patch checksum mismatch: {path.name}")
        with np.load(path, allow_pickle=False) as source:
            height_m = source["height_m"].astype(np.float32)
            valid = source["valid_mask"].astype(bool)
            if height_m.ndim != 3 or height_m.shape[0] != 1 or valid.shape != height_m.shape:
                raise ValueError("Expected aligned (1,H,W) height and valid_mask arrays")
            if not np.isfinite(height_m[valid]).all():
                raise ValueError("A valid height cell contains NaN or infinity")
            height = np.where(valid, (height_m - self.mean) / self.std, 0).astype(np.float32)
            return {
                "height": height, "height_m": height_m, "valid_mask": valid,
                "land_proxy": source["land_proxy"].astype(bool),
                "slope_deg": source["slope_deg"].astype(np.float32),
                "metadata": json.loads(str(source["metadata"].item())),
            }

    def denormalize(self, height: np.ndarray) -> np.ndarray:
        """Invert the linear transform; invalid cells still require a mask."""
        return np.asarray(height) * self.std + self.mean
