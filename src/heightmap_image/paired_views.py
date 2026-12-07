"""Near/far RGB pairs supervised on exactly the same metric target grid."""
from __future__ import annotations

from collections import defaultdict
import hashlib

from PIL import Image

from .appearance import augment_appearance
from .data import ImageTerrainDataset, _safe_path, preprocess_image, sha256_file
from .island_diversity import PAIRED_CAMERA


class DistancePairs:
    """A bijection per epoch. Every near and far RGB appears once in a full pass.

    The style offset advances every epoch. It is seeded independently for each
    island/pose so a minibatch can mix same-style and cross-style observations.
    On the stage-09 generator different yaw quadrants have different targets.
    """
    def __init__(self, rows, seed, *, held_out_style="screenprint"):
        grouped = defaultdict(lambda: {"near": {}, "far": {}})
        grids = {}
        for index, row in enumerate(rows):
            camera, style = row["camera"], row["style_id"]
            if style == held_out_style:
                raise ValueError(f"Held-out style {style!r} appears in the optimization corpus")
            if camera.get("camera_recipe") != PAIRED_CAMERA or camera.get("distance_role") not in ("near", "far"):
                raise ValueError("Stage 10 requires the stage-09 paired distance cameras")
            key = (row["terrain_id"], camera["camera_pair_id"])
            # The target NPZ includes valid_mask and height_m; check both its
            # physical interpretation and its bytes across distances and styles.
            grid = (row["split"], row["group_id"], camera["source_yaw_quadrants"], row["extent_m"],
                    row["height_size"], row["height_sha256"], row["water_level_m"])
            if grid != grids.setdefault(key, grid):
                raise ValueError(f"Near/far labels do not share one aligned height grid: {key}")
            by_style = grouped[key][camera["distance_role"]]
            if style in by_style:
                raise ValueError(f"Duplicate style for a distance and pose: {key}, {style}")
            by_style[style] = index
        self.entries = []
        for key, views in sorted(grouped.items()):
            if not views["near"] or views["near"].keys() != views["far"].keys():
                raise ValueError(f"Near and far must both contain every style: {key}")
            styles = sorted(views["near"])
            far = tuple(views["far"][style] for style in styles)
            digest = hashlib.sha256(f"{seed}:{key[0]}:{key[1]}".encode()).digest()
            offset = int.from_bytes(digest[:8], "little") % len(far)
            for pos, style in enumerate(styles):
                self.entries.append((views["near"][style], far, offset + pos))
        if not self.entries:
            raise ValueError("No near/far camera pairs")

    def __len__(self):
        return len(self.entries)

    def indices(self, index, epoch):
        near, far, offset = self.entries[index]
        return near, far[(offset + epoch) % len(far)]


class PairedViewDataset:
    def __init__(self, base: ImageTerrainDataset):
        self.base = base
        self.pairs = DistancePairs(base.rows, base.seed)
        self.shape = base.shape
        self.normalization = base.normalization

    def __len__(self):
        return len(self.pairs)

    def set_epoch(self, epoch):
        self.base.set_epoch(epoch)

    def __getitem__(self, index):
        import torch
        near, far = self.pairs.indices(index, self.base.epoch)
        sample = self.base[near]
        row = self.base.rows[far]
        path = _safe_path(self.base.root, row["rgb_path"])
        if self.base.verify and sha256_file(path) != row["rgb_sha256"]:
            raise ValueError(f"Sample checksum mismatch: {row['rgb_path']}")
        with Image.open(path) as photo:
            rgb = preprocess_image(photo, self.base.image_size)
        if self.base.augment:
            rgb = augment_appearance(rgb, seed=self.base.seed, epoch=self.base.epoch,
                                     sample_id=row["sample_id"], role="paired", policy=self.base.appearance_policy)
        sample["far_image"] = torch.from_numpy(rgb)
        sample["far_sample_id"] = row["sample_id"]
        return sample
