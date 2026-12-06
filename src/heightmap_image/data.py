"""Verified image/terrain pairs; NumPy inspection works without PyTorch.

Target-derived coarse maps or anchors are deliberately absent from samples.
RGB is the only observed spatial condition. ``visible_mask`` is a label used
for evaluation; it must not be provided as an input at image-only inference.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .appearance import augment_appearance, validate_appearance_policy
from .geometry import resize_camera, validate_camera

SCHEMA_VERSION = 1
SPLITS = ("train", "val", "test")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute() or "\\" in relative:
        raise ValueError("Dataset paths must be relative POSIX paths")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError("Dataset path escapes its root")
    return path


def load_records(root: str | Path, split: str | None = None) -> list[dict]:
    root = Path(root).resolve()
    records = [json.loads(line) for line in (root/"manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError("Image dataset manifest is empty")
    required = {"sample_id", "terrain_id", "group_id", "split", "style_id", "view_id", "rgb_path",
                "height_path", "aux_path", "rgb_sha256", "height_sha256", "aux_sha256",
                "extent_m", "spacing_m", "height_size", "camera", "renderer"}
    ids = set()
    for row in records:
        missing = required-set(row)
        if missing:
            raise ValueError(f"Missing image sample fields: {sorted(missing)}")
        if row.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION or row["split"] not in SPLITS:
            raise ValueError("Unsupported image dataset schema or split")
        if row["sample_id"] in ids:
            raise ValueError("Duplicate image sample_id")
        ids.add(row["sample_id"])
        for key in ("sample_id", "terrain_id", "group_id", "style_id", "renderer"):
            if not isinstance(row[key], str) or not row[key]:
                raise ValueError(f"{key} must be a nonempty string")
        for key in ("rgb_path", "height_path", "aux_path"):
            _safe_path(root, row[key])
        for key in ("rgb_sha256", "height_sha256", "aux_sha256"):
            value = row[key]
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"Invalid {key}")
        n, extent, spacing = row["height_size"], row["extent_m"], row["spacing_m"]
        if not isinstance(n, int) or n < 3 or not np.isfinite([extent, spacing]).all() or extent <= 0 or spacing <= 0:
            raise ValueError("Invalid metric grid metadata")
        if not math.isclose(extent, (n-1)*spacing, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("Node-centred extent must equal (height_size-1)*spacing_m")
        validate_camera(row["camera"])
    if split is not None:
        if split not in SPLITS:
            raise ValueError("split must be train, val or test")
        records = [row for row in records if row["split"] == split]
        if not records:
            raise ValueError(f"No image samples in {split}")
    return records


def load_normalization(root: str | Path) -> dict:
    norm = json.loads((Path(root)/"normalization.json").read_text(encoding="utf-8"))
    if norm.get("method") != "train_global_zscore" or norm.get("split") != "train":
        raise ValueError("Expected training-only global normalization")
    if not np.isfinite([norm["mean_m"], norm["std_m"]]).all() or norm["std_m"] <= 0:
        raise ValueError("Invalid normalization parameters")
    return norm


def dataset_fingerprint(root: str | Path) -> str:
    root = Path(root)
    metadata = json.loads((root/"dataset.json").read_text(encoding="utf-8"))
    content = sha256_file(root/"manifest.jsonl")+sha256_file(root/"normalization.json")
    content += json.dumps(metadata.get("generation_config", {}), sort_keys=True, separators=(",", ":"))
    # Unity-derived datasets differ through manifest/norm hashes, not host paths.
    return hashlib.sha256(content.encode()).hexdigest()


def _geometry_digest(height: np.ndarray, valid: np.ndarray, extent: float) -> str:
    """Rotation-invariant exact hash catches duplicated terrain across splits."""
    canonical = np.where(valid, height, 0).astype("<f4")
    canonical[canonical == 0] = 0
    return min(hashlib.sha256(np.rot90(canonical, k).tobytes()+np.rot90(valid, k).astype(np.uint8).tobytes()
                              +np.float64(extent).tobytes()).hexdigest() for k in range(4))


def audit_dataset(root: str | Path, *, verify_files: bool = True) -> dict:
    """Raise on leakage/corruption; return a bounded successful audit report."""
    root = Path(root).resolve()
    records = load_records(root)
    metadata = json.loads((root/"dataset.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != SCHEMA_VERSION or metadata.get("status") != "complete":
        raise ValueError("Dataset generation has not completed")
    for filename, key in (("manifest.jsonl", "manifest_sha256"), ("normalization.json", "normalization_sha256")):
        if metadata.get(key) != sha256_file(root/filename):
            raise ValueError(f"{filename} checksum differs from dataset receipt")
    norm = load_normalization(root)
    group_splits, terrain_splits = defaultdict(set), defaultdict(set)
    file_hashes = {}
    checked_heights = set()
    representative_terrains = set()
    geometry_splits = defaultdict(set)
    train_count, train_mean, train_m2 = 0, 0., 0.
    train_min, train_max = np.inf, -np.inf
    cached_height_path, cached_height, cached_valid = None, None, None
    shapes = set()
    for row in records:
        group_splits[row["group_id"]].add(row["split"])
        terrain_splits[row["terrain_id"]].add(row["split"])
        shapes.add(row["height_size"])
        for path_key, hash_key in (("rgb_path", "rgb_sha256"), ("height_path", "height_sha256"), ("aux_path", "aux_sha256")):
            path = _safe_path(root, row[path_key])
            if path in file_hashes and file_hashes[path] != row[hash_key]:
                raise ValueError("One dataset file has inconsistent recorded checksums")
            if path not in file_hashes and verify_files and sha256_file(path) != row[hash_key]:
                raise ValueError(f"Checksum mismatch: {row[path_key]}")
            file_hashes[path] = row[hash_key]
        if verify_files and row["height_path"] != cached_height_path:
            with np.load(_safe_path(root, row["height_path"]), allow_pickle=False) as data:
                cached_height = np.asarray(data["height_m"])
                cached_valid = np.asarray(data["valid_mask"], dtype=bool)
            cached_height_path = row["height_path"]
            if cached_height.shape != (row["height_size"],)*2 or cached_valid.shape != cached_height.shape:
                raise ValueError("Height/mask shape differs from manifest")
            if not cached_valid.any() or not np.isfinite(cached_height[cached_valid]).all():
                raise ValueError("Target height contains invalid labelled cells")
            checked_heights.add(cached_height_path)
        if verify_files and row["terrain_id"] not in representative_terrains:
            representative_terrains.add(row["terrain_id"])
            geometry_splits[_geometry_digest(cached_height, cached_valid, row["extent_m"])].add(row["split"])
            if row["split"] == "train":
                values = cached_height[cached_valid].astype(np.float64)
                batch_count, batch_mean = len(values), float(values.mean())
                delta = batch_mean-train_mean
                total = train_count+batch_count
                train_m2 += float(np.square(values-batch_mean).sum())+delta**2*train_count*batch_count/total
                train_mean += delta*batch_count/total
                train_count = total
                train_min, train_max = min(train_min, values.min()), max(train_max, values.max())
        if verify_files:
            with Image.open(_safe_path(root, row["rgb_path"])) as im:
                if im.mode != "RGB" or im.size != (row["camera"]["width"], row["camera"]["height"]):
                    raise ValueError("RGB dimensions/mode differ from camera")
                im.verify()
            with np.load(_safe_path(root, row["aux_path"]), allow_pickle=False) as aux:
                visible = np.asarray(aux["visible_mask"], dtype=bool)
                water = np.asarray(aux["water_mask"], dtype=bool)
                if visible.shape != (row["height_size"],)*2 or water.shape != visible.shape:
                    raise ValueError("Auxiliary map dimensions differ from height")
                if np.any(visible & water):
                    raise ValueError("Opaque water-covered ground cannot be marked visible")
                if np.any(visible & ~cached_valid):
                    raise ValueError("Visible ground lies outside valid target cells")
                for key in ("terrain_depth", "scene_depth", "image_water_mask", "image_ground_mask"):
                    if key not in aux or aux[key].shape != (row["camera"]["height"], row["camera"]["width"]):
                        raise ValueError(f"Auxiliary {key} shape differs from camera")
                for key in ("terrain_depth", "scene_depth"):
                    depth = aux[key]
                    if np.isinf(depth).any() or np.any(depth[np.isfinite(depth)] <= 0):
                        raise ValueError("Depth must be positive optical Z, with NaN for unknown")
    if any(len(v) != 1 for v in group_splits.values()) or any(len(v) != 1 for v in terrain_splits.values()):
        raise ValueError("Geometry/source group crosses train/val/test splits")
    if len(shapes) != 1:
        raise ValueError("An experiment requires a common height grid size")
    if set(row["split"] for row in records) != set(SPLITS):
        raise ValueError("Dataset must contain train, val and test geometry")
    train_terrains = {row["terrain_id"] for row in records if row["split"] == "train"}
    train_groups = {row["group_id"] for row in records if row["split"] == "train"}
    if set(norm.get("terrain_ids", [])) != train_terrains or set(norm.get("source_ids", [])) != train_groups:
        raise ValueError("Normalization identities differ from training geometry")
    if verify_files:
        if any(len(v) > 1 for v in geometry_splits.values()):
            raise ValueError("Identical terrain geometry appears in different splits")
        std = max(float(np.sqrt(train_m2/train_count)), 1e-6)
        if train_count != norm.get("pixel_count") or not np.isclose(train_mean, norm["mean_m"], rtol=1e-5, atol=1e-5) or not np.isclose(std, norm["std_m"], rtol=1e-5, atol=1e-5):
            raise ValueError("Normalization does not match unique training terrain pixels")
        for key, value in (("min_m", train_min), ("max_m", train_max)):
            if key in norm and not np.isclose(norm[key], value, rtol=1e-5, atol=1e-5):
                raise ValueError(f"Normalization {key} differs from training pixels")
    return {"passed": True, "root": str(root), "samples": len(records), "terrains": len(terrain_splits),
            "groups": len(group_splits), "splits": dict(Counter(row["split"] for row in records)),
            "height_size": next(iter(shapes)), "fingerprint": dataset_fingerprint(root),
            "files_verified": bool(verify_files)}


def _letterbox(rgb: np.ndarray, image_size: int | None, camera: dict) -> tuple[np.ndarray, dict]:
    if image_size is None or rgb.shape[:2] == (image_size, image_size):
        return rgb.copy(), camera
    if not isinstance(image_size, int) or image_size < 8:
        raise ValueError("image_size must be an integer >=8")
    h, w = rgb.shape[:2]
    scale = min(image_size/w, image_size/h)
    resized_w, resized_h = max(1, round(w*scale)), max(1, round(h*scale))
    canvas = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    x, y = (image_size-resized_w)//2, (image_size-resized_h)//2
    resized = np.asarray(Image.fromarray(rgb).resize((resized_w, resized_h), Image.Resampling.BILINEAR))
    canvas[y:y+resized_h, x:x+resized_w] = resized
    updated = resize_camera(camera, (image_size, image_size), scale, (x, y))
    # Integer rounding can make the effective X and Y scales slightly differ.
    k = np.asarray(camera["K"], dtype=float)
    kk = np.asarray(updated["K"], dtype=float)
    kk[0, 0] = k[0, 0]*resized_w/w
    kk[1, 1] = k[1, 1]*resized_h/h
    kk[0, 2] = (k[0, 2]+.5)*resized_w/w-.5+x
    kk[1, 2] = (k[1, 2]+.5)*resized_h/h-.5+y
    updated["K"] = kk.tolist()
    return canvas, updated


def preprocess_image(image: Image.Image | np.ndarray, image_size: int) -> np.ndarray:
    """Training/inference-shared RGB letterbox: float32 CHW in [0,1].

    Array inputs may be uint8 or floating RGB in [0,1]. No centre crop silently
    removes the coastline. Alpha is composited onto a neutral dark background.
    """
    if not isinstance(image_size, int) or image_size < 8:
        raise ValueError("image_size must be an integer >=8")
    if isinstance(image, Image.Image):
        image = ImageOps.exif_transpose(image)
        if "A" in image.getbands():
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            image = Image.alpha_composite(background, rgba)
        rgb = np.array(image.convert("RGB"))
    else:
        rgb = np.asarray(image)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 2:
            raise ValueError("Expected HWC RGB image")
        if rgb.dtype != np.uint8:
            if not np.issubdtype(rgb.dtype, np.floating) or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
                raise ValueError("RGB arrays must be uint8 or finite float in [0,1]")
            rgb = np.rint(rgb*255).astype(np.uint8)
    h, w = rgb.shape[:2]
    # Reuse the exact resizing/padding implementation without requiring a real
    # camera at external-reference inference.
    camera = {"K": [[1., 0., (w-1)/2], [0., 1., (h-1)/2], [0., 0., 1.]],
              "camera_to_world": np.eye(4).tolist(), "height": h, "width": w}
    padded, _ = _letterbox(rgb, image_size, camera)
    return np.ascontiguousarray(padded.transpose(2, 0, 1)/255., dtype=np.float32)


def load_numpy_sample(root: str | Path, row: dict, *, image_size: int | None = None,
                      verify: bool = True, normalization: dict | None = None) -> dict:
    root = Path(root).resolve()
    for path_key, hash_key in (("rgb_path", "rgb_sha256"), ("height_path", "height_sha256"), ("aux_path", "aux_sha256")):
        if verify and sha256_file(_safe_path(root, row[path_key])) != row[hash_key]:
            raise ValueError(f"Sample checksum mismatch: {row[path_key]}")
    with Image.open(_safe_path(root, row["rgb_path"])) as image:
        rgb = np.array(image.convert("RGB"))
    image_rgb, camera = _letterbox(rgb, image_size, row["camera"])
    with np.load(_safe_path(root, row["height_path"]), allow_pickle=False) as target:
        height = np.array(target["height_m"], dtype=np.float32)
        valid = np.array(target["valid_mask"], dtype=bool)
    with np.load(_safe_path(root, row["aux_path"]), allow_pickle=False) as aux:
        visible = np.array(aux["visible_mask"], dtype=bool)
        water = np.array(aux["water_mask"], dtype=bool)
        extra = {key: np.array(aux[key]) for key in ("terrain_depth", "scene_depth", "image_water_mask", "image_ground_mask")
                 if key in aux}
    norm = normalization or load_normalization(root)
    normalized = np.where(valid, (height-norm["mean_m"])/norm["std_m"], 0).astype(np.float32)
    return {"rgb": rgb, "image": np.ascontiguousarray(image_rgb.transpose(2, 0, 1)/255., dtype=np.float32),
            "height": normalized[None], "height_m": height[None], "valid_mask": valid[None],
            "visible_mask": visible[None], "water_mask": water[None],
            "sample_id": row["sample_id"], "terrain_id": row["terrain_id"], "group_id": row["group_id"],
            "style_id": row["style_id"], "extent_m": np.float32(row["extent_m"]),
            "spacing_m": np.float32(row["spacing_m"]), "camera": camera,
            "original_camera": row["camera"], **extra}


class ImageTerrainDataset:
    """Map-style dataset accepted by torch DataLoader, without an eager import.

    Augmentation changes only RGB colour; no unpaired geometric transforms.
    All file hashes are checked at initialization and again on each read by
    default. A style partner shares the same terrain AND camera, never merely
    an approximate scene. Its RGB can be requested for consistency training.
    """
    def __init__(self, root, split="train", image_size=224, augment=False, seed=42,
                 verify=True, return_style_pair=False, appearance_policy="legacy", return_water_regions=False):
        self.appearance_policy = validate_appearance_policy(appearance_policy)
        self.root = self.directory = Path(root).resolve()
        audit_dataset(self.root, verify_files=verify)
        self.rows = load_records(self.root, split)
        self.normalization = load_normalization(self.root)
        self.shape = (self.rows[0]["height_size"],)*2
        extents = {float(row["extent_m"]) for row in self.rows}
        self.extent_m = next(iter(extents)) if len(extents) == 1 else None
        self.resolution_m = self.rows[0]["spacing_m"] if len(extents) == 1 else None
        self.fingerprint = dataset_fingerprint(self.root)
        self.split, self.image_size, self.verify = split, image_size, bool(verify)
        self.augment, self.seed, self.epoch = bool(augment and split == "train"), int(seed), 0
        self.return_style_pair = bool(return_style_pair)
        self.return_water_regions = bool(return_water_regions)
        by_view = defaultdict(list)
        for index, row in enumerate(self.rows):
            by_view[(row["terrain_id"], row["view_id"])].append(index)
        self.partners = {}
        for indices in by_view.values():
            for pos, index in enumerate(indices):
                self.partners[index] = indices[(pos+1) % len(indices)]

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def style_partner(self, index):
        return self.partners[index]

    def numpy_sample(self, index):
        return load_numpy_sample(self.root, self.rows[index], image_size=self.image_size,
                                 verify=self.verify, normalization=self.normalization)

    def numpy_training_sample(self, index):
        """Inspect the actual loader input, including train-only RGB augmentation.

        ``numpy_sample`` remains a clean inspection API. This method is also
        used by ``__getitem__``, so augmentation can be validated without Torch.
        All labels/cameras stay unchanged; a paired RGB shares terrain and view.
        The versioned policy uses independent primary/paired streams. Legacy
        behavior keeps the paired RGB clean for checkpoint reproducibility.
        """
        sample = self.numpy_sample(index)
        if self.return_water_regions:
            from .island_water import water_region_labels
            level = self.rows[index].get("water_level_m")
            sample["water_level_m"] = np.float32(np.nan if level is None else level)
            sample["water_regions"] = water_region_labels(sample["height_m"], sample["valid_mask"],
                extent_m=sample["extent_m"], water_level_m=level)[None]
        if self.augment:
            sample["image"] = augment_appearance(sample["image"], seed=self.seed, epoch=self.epoch,
                sample_id=sample["sample_id"], role="primary", policy=self.appearance_policy)
        if self.return_style_pair:
            other = self.numpy_sample(self.partners[index])
            paired = other["image"]
            if self.augment and self.appearance_policy != "legacy":
                paired = augment_appearance(paired, seed=self.seed, epoch=self.epoch,
                    sample_id=other["sample_id"], role="paired", policy=self.appearance_policy)
            sample["paired_image"] = paired
            sample["has_style_pair"] = self.partners[index] != index
        return sample

    def __getitem__(self, index):
        try:
            import torch
        except ImportError as exc:
            raise ImportError("Training requires PyTorch. Use numpy_sample() for inspection without Torch.") from exc
        sample = self.numpy_training_sample(index)
        result = {key: torch.from_numpy(np.ascontiguousarray(sample[key]))
                  for key in ("image", "height", "height_m", "valid_mask", "visible_mask", "water_mask")}
        result.update({key: sample[key] for key in ("sample_id", "terrain_id", "group_id", "style_id")})
        result["extent_m"] = torch.tensor(float(sample["extent_m"]), dtype=torch.float32)
        result["spacing_m"] = torch.tensor(float(sample["spacing_m"]), dtype=torch.float32)
        result["camera_K"] = torch.tensor(sample["camera"]["K"], dtype=torch.float32)
        result["camera_to_world"] = torch.tensor(sample["camera"]["camera_to_world"], dtype=torch.float32)
        if self.return_water_regions:
            result["water_level_m"] = torch.tensor(sample["water_level_m"], dtype=torch.float32)
            result["water_regions"] = torch.from_numpy(sample["water_regions"])
        if self.return_style_pair:
            result["paired_image"] = torch.from_numpy(sample["paired_image"])
            result["has_style_pair"] = torch.tensor(sample["has_style_pair"])
        return result


# Short alias used in diagnostic notebooks.
load_sample = load_numpy_sample
