"""Render prepared image/height pairs with an existing Unity Editor.

This bridge never installs Unity, edits a game project, or falls back to another
renderer. The small bundled Built-in project is copied to a private work folder.
Only a completely imported and audited dataset is published to ``output_dir``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image

from heightmap_data.download import sha256_file

RENDERER = "unity-terrain-builtin-v1"
_SAMPLE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,180}$")


def _json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _safe_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute() or "\\" in relative:
        raise ValueError("Dataset paths must be relative POSIX paths")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("Dataset path escapes its root")
    return resolved


def _editor_version(path: Path) -> tuple[int, ...]:
    return tuple(int(value) for value in re.findall(r"\d+", str(path.parent.parent.name)))


def detect_unity_editor(editor_path: str | Path | None = None) -> Path:
    """Locate an installed Unity 6 Editor, including Windows Hub from WSL.

    Explicit argument and UNITY_EDITOR take precedence and are never silently
    replaced. No credential or license operations are performed.
    """
    explicit = editor_path or os.environ.get("UNITY_EDITOR")
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Unity executable does not exist: {path}")
        return path.resolve()
    found = []
    for name in ("Unity", "Unity.exe"):
        candidate = shutil.which(name)
        if candidate:
            found.append(Path(candidate))
    roots = [Path("/opt/Unity/Hub/Editor"), Path.home() / "Unity/Hub/Editor",
             Path("/Applications/Unity/Hub/Editor"), Path("/mnt/c/Program Files/Unity/Hub/Editor")]
    if os.name == "nt":
        roots.extend(Path(os.environ.get(variable, default)) / "Unity/Hub/Editor"
                     for variable, default in (("ProgramFiles", "C:/Program Files"),
                                               ("ProgramFiles(x86)", "C:/Program Files (x86)")))
    for root in roots:
        if root.is_dir():
            for pattern in ("6000*/Editor/Unity", "6000*/Editor/Unity.exe", "6000*/Unity.app/Contents/MacOS/Unity"):
                found.extend(path for path in root.glob(pattern) if path.is_file())
    if not found:
        raise FileNotFoundError("Unity 6 Editor was not found. Set UNITY_EDITOR to an existing Unity/Unity.exe; "
                                "the exporter does not install or license an Editor.")
    return max(found, key=_editor_version).resolve()


def _windows_editor_on_wsl(editor: Path) -> bool:
    return os.name != "nt" and editor.suffix.lower() == ".exe"


def editor_visible_path(path: str | Path, editor: str | Path) -> str:
    path = Path(path).resolve()
    if not _windows_editor_on_wsl(Path(editor)):
        return str(path)
    wslpath = shutil.which("wslpath")
    if wslpath is None:
        raise RuntimeError("A Windows Unity.exe requires WSL interoperability (wslpath) or a Windows Python kernel.")
    value = subprocess.run([wslpath, "-w", str(path)], check=True, capture_output=True, text=True).stdout.strip()
    if not value:
        raise RuntimeError("wslpath returned an empty path")
    return value


def _work_base(editor: Path, windows_work_dir: str | Path | None) -> Path | None:
    if not _windows_editor_on_wsl(editor):
        return None
    if windows_work_dir is not None:
        root = Path(windows_work_dir).expanduser().resolve()
    else:
        powershell = shutil.which("powershell.exe")
        wslpath = shutil.which("wslpath")
        if powershell is None or wslpath is None:
            raise RuntimeError("For WSL + Windows Unity set windows_work_dir to a writable /mnt/c/... directory.")
        native = subprocess.run([powershell, "-NoProfile", "-NonInteractive", "-Command",
                                 "[System.IO.Path]::GetTempPath()"],
                                check=True, capture_output=True, text=True).stdout.strip()
        root = Path(subprocess.run([wslpath, "-u", native], check=True,
                                   capture_output=True, text=True).stdout.strip()).resolve()
    # Unity project paths on WSL's network share are unreliable: stage on a local Windows drive.
    if not re.match(r"^/mnt/[a-zA-Z]/", str(root)):
        raise ValueError("Windows Unity work directory must be on a mounted Windows drive such as /mnt/c/...")
    root.mkdir(parents=True, exist_ok=True)
    return root


def build_command(editor: str | Path, project: str | Path, job: str | Path,
                  result: str | Path, log: str | Path) -> list[str]:
    editor = Path(editor)
    return [str(editor), "-batchmode", "-quit", "-projectPath", editor_visible_path(project, editor),
            "-executeMethod", "HeightmapDataset.TerrainDatasetCapture.Run",
            "-heightmapJob", editor_visible_path(job, editor),
            "-heightmapResult", editor_visible_path(result, editor),
            "-logFile", editor_visible_path(log, editor)]


def native_terrain_resolution(size: int) -> int:
    if not isinstance(size, int) or size < 2 or size > 4097:
        raise ValueError("Target side must be an integer in [2, 4097]")
    return max(33, 2 ** math.ceil(math.log2(size - 1)) + 1)


def _camera_job(camera: dict) -> dict:
    if camera.get("projection") != "perspective":
        raise ValueError("Unity exporter currently supports perspective cameras only")
    k, pose = np.asarray(camera["K"], dtype=float), np.asarray(camera["camera_to_world"], dtype=float)
    if k.shape != (3, 3) or pose.shape != (4, 4) or not np.isfinite(k).all() or not np.isfinite(pose).all():
        raise ValueError("Invalid camera matrices")
    expected = "opencv_x_right_y_down_z_forward__world_x_right_y_up_z_north"
    if camera.get("convention") != expected:
        raise ValueError("Camera convention differs from the exporter contract")
    if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("Camera pose must be affine")
    if not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5):
        raise ValueError("Camera basis must be orthonormal")
    if not np.isclose(np.linalg.det(pose[:3, :3]), -1, atol=1e-5):
        raise ValueError("Expected CV-down camera to Unity-up world basis (det=-1)")
    if k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1]) or abs(k[0, 1]) > 1e-6:
        raise ValueError("Invalid or skewed camera intrinsics")
    width, height = int(camera["width"]), int(camera["height"])
    near, far = float(camera["near_m"]), float(camera["far_m"])
    if min(width, height) < 4 or max(width, height) > 4096 or not 0 < near < far:
        raise ValueError("Invalid image dimensions or clipping planes")
    return {"K": k.ravel().tolist(), "camera_to_world": pose.ravel().tolist(), "width": width,
            "height": height, "near_m": near, "far_m": far}


def _resize_render_cameras(rows: list[dict], image_size: int | tuple[int, int] | None) -> list[dict]:
    """Change output pixel dimensions without changing the camera field of view.

    ``image_size`` is square size or (height,width). Pixel centres follow the
    same half-pixel convention as image resizing: c'=(c+.5)*scale-.5. This is
    a re-render with the new camera intrinsics, never a resized source PNG.
    """
    if image_size is None:
        return rows
    if isinstance(image_size, int) and not isinstance(image_size, bool):
        new_height = new_width = image_size
    elif isinstance(image_size, (tuple, list)) and len(image_size) == 2:
        new_height, new_width = image_size
    else:
        raise ValueError("image_size must be an integer or (height,width)")
    if any(isinstance(v, bool) or not isinstance(v, int) or not 4 <= v <= 4096 for v in (new_height, new_width)):
        raise ValueError("Unity image dimensions must be integers in [4,4096]")
    updated = []
    for original in rows:
        row = dict(original)
        old = original["camera"]
        camera = dict(old)
        sx, sy = new_width / old["width"], new_height / old["height"]
        k = np.asarray(old["K"], dtype=np.float64).copy()
        k[0, 0] *= sx; k[0, 1] *= sx
        k[1, 1] *= sy
        k[0, 2] = (k[0, 2] + .5) * sx - .5
        k[1, 2] = (k[1, 2] + .5) * sy - .5
        camera.update(K=k.tolist(), width=new_width, height=new_height)
        row.update(camera=camera, source_camera=old)
        updated.append(row)
    return updated


def _prepare_job(source: Path, rows: list[dict], work: Path, editor: Path,
                 trees: bool, tree_count: int) -> dict:
    inputs, captures = work / "inputs", work / "captures"
    inputs.mkdir(); captures.mkdir()
    samples = []
    for row in rows:
        sample_id = row["sample_id"]
        if not _SAMPLE_ID.fullmatch(sample_id) or sample_id in {".", ".."}:
            raise ValueError("Unsafe sample identifier")
        path = _safe_path(source, row["height_path"])
        with np.load(path, allow_pickle=False) as record:
            height, valid = record["height_m"], record["valid_mask"]
        if height.ndim != 2 or height.shape[0] != height.shape[1] or not np.isfinite(height).all() or not valid.all():
            raise ValueError("Unity rendering requires fully valid, finite, square targets")
        raw = inputs / (sample_id + ".height.f32")
        height.astype("<f4").tofile(raw)
        water = row.get("water_level_m")
        if water is not None and not math.isfinite(float(water)):
            raise ValueError("Nonfinite water level")
        extent = float(row["extent_m"])
        if not math.isfinite(extent) or extent <= 0:
            raise ValueError("extent_m must be finite and positive")
        style = str(row["style_id"])
        if style not in {"natural", "toon", "clay"}:
            raise ValueError(f"Unity does not support style {style!r}")
        seed = int.from_bytes(hashlib.sha256(sample_id.encode()).digest()[:4], "little") & 0x7fffffff
        geometry_identity = f"{row['terrain_id']}:{row['view_id']}"
        geometry_seed = int.from_bytes(hashlib.sha256(geometry_identity.encode()).digest()[:4], "little") & 0x7fffffff
        samples.append({"sample_id": sample_id, "height_file": editor_visible_path(raw, editor),
                        "height_size": int(height.shape[0]), "terrain_resolution": native_terrain_resolution(height.shape[0]),
                        "extent_m": extent, "has_water": water is not None, "water_level_m": float(water or 0),
                        "style": style, "seed": seed, "geometry_seed": geometry_seed,
                        **_camera_job(row["camera"])})
    return {"schema_version": 1, "output_dir": editor_visible_path(captures, editor),
            "samples": samples, "trees": bool(trees), "tree_count": int(tree_count)}


def _read_exact(path: Path, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    expected = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if not path.is_file() or path.stat().st_size != expected:
        raise ValueError(f"Missing/truncated Unity output {path.name}; expected {expected} bytes")
    return np.fromfile(path, dtype=dtype).reshape(shape)


def _visible_nodes(height: np.ndarray, extent: float, camera: dict,
                   depth: np.ndarray, ground_mask: np.ndarray) -> np.ndarray:
    """Depth-test original ML nodes; only pixels classified as ground can qualify."""
    n = height.shape[0]
    axis = np.linspace(-extent / 2, extent / 2, n)
    x, z = np.meshgrid(axis, axis[::-1])
    points = np.stack([x, height, z], axis=-1)
    pose, k = np.asarray(camera["camera_to_world"]), np.asarray(camera["K"])
    pc = (points - pose[:3, 3]) @ pose[:3, :3]
    denominator = np.maximum(pc[..., 2], 1e-8)
    uv = pc @ k.T
    u = np.rint(uv[..., 0] / denominator).astype(np.int64)
    v = np.rint(uv[..., 1] / denominator).astype(np.int64)
    inside = (pc[..., 2] > camera["near_m"]) & (pc[..., 2] < camera["far_m"])
    inside &= (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    uc, vc = np.clip(u, 0, depth.shape[1] - 1), np.clip(v, 0, depth.shape[0] - 1)
    # One pixel's projected footprint plus sub-cell rasterization tolerance.
    tolerance = np.maximum(extent / (n - 1) * 0.75, denominator / k[0, 0] * 1.5)
    return inside & ground_mask[vc, uc] & np.isfinite(depth[vc, uc]) & (np.abs(depth[vc, uc] - pc[..., 2]) <= tolerance)


def _import_outputs(source: Path, stage: Path, rows: list[dict], captures: Path) -> tuple[list[dict], float]:
    updated, max_difference = [], 0.0
    for old in rows:
        row = dict(old)
        size = int(row["height_size"])
        image_shape = (int(row["camera"]["height"]), int(row["camera"]["width"]))
        prefix = captures / row["sample_id"]
        rgb = _read_exact(prefix.with_name(prefix.name + ".rgb.u8"), "u1", (*image_shape, 3))
        height = _read_exact(prefix.with_name(prefix.name + ".target.f32"), "<f4", (size, size)).astype(np.float32)
        scene = _read_exact(prefix.with_name(prefix.name + ".scene.f32"), "<f4", (*image_shape, 2))
        terrain = _read_exact(prefix.with_name(prefix.name + ".terrain.f32"), "<f4", (*image_shape, 2))
        if not np.isfinite(height).all() or not np.isfinite(scene).all() or not np.isfinite(terrain).all():
            raise ValueError("Unity produced nonfinite geometry buffers")
        classes = np.rint(scene[..., 1]).astype(np.int32)
        if not np.isin(classes, [0, 1, 2, 3]).all() or not np.any(classes == 1):
            raise ValueError("Unity depth/semantic pass produced no valid ground or invalid classes")
        scene_depth = np.where(scene[..., 0] > 0, scene[..., 0], np.nan).astype(np.float32)
        terrain_depth = np.where(terrain[..., 0] > 0, terrain[..., 0], np.nan).astype(np.float32)
        water_level = row.get("water_level_m")
        water_mask = np.zeros_like(height, dtype=bool) if water_level is None else height < float(water_level)
        ground_mask = classes == 1
        visible = _visible_nodes(height, row["extent_m"], row["camera"], scene_depth, ground_mask) & ~water_mask
        with np.load(_safe_path(source, row["height_path"]), allow_pickle=False) as original:
            difference = float(np.max(np.abs(height - original["height_m"])))
        max_difference = max(max_difference, difference)
        for key in ("rgb_path", "height_path", "aux_path"):
            _safe_path(stage, row[key]).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(_safe_path(stage, row["rgb_path"]))
        np.savez_compressed(_safe_path(stage, row["height_path"]), height_m=height,
                            valid_mask=np.ones_like(height, dtype=bool), water_mask=water_mask)
        np.savez_compressed(_safe_path(stage, row["aux_path"]), visible_mask=visible, water_mask=water_mask,
                            terrain_depth=terrain_depth, scene_depth=scene_depth,
                            image_water_mask=classes == 2, image_ground_mask=ground_mask,
                            image_vegetation_mask=classes == 3)
        for field in ("rgb", "height", "aux"):
            row[field + "_sha256"] = sha256_file(_safe_path(stage, row[field + "_path"]))
        row.update(renderer=RENDERER, source_height_sha256=old["height_sha256"],
                   target_surface="unity_terrain_sampled_at_ml_nodes",
                   unity_heightmap_resolution=native_terrain_resolution(size),
                   unity_resampling_max_error_m=difference,
                   visibility_method="approximate_projected_node_depth_test",
                   visibility_tolerance="max(0.75*spacing_m,1.5*optical_z/fx)")
        updated.append(row)
    # Shared geometry paths can occur in multiple styles. The resulting digest must agree for every record.
    for row in updated:
        row["height_sha256"] = sha256_file(_safe_path(stage, row["height_path"]))
    return updated, max_difference


def _normalization(stage: Path, rows: list[dict]) -> dict:
    seen, source_ids, total, total_squared, count = set(), set(), 0.0, 0.0, 0
    minimum, maximum = math.inf, -math.inf
    for row in rows:
        if row["split"] != "train" or row["terrain_id"] in seen:
            continue
        seen.add(row["terrain_id"]); source_ids.add(row["group_id"])
        with np.load(_safe_path(stage, row["height_path"]), allow_pickle=False) as item:
            values = item["height_m"][item["valid_mask"].astype(bool)].astype(np.float64)
        total += float(values.sum()); total_squared += float(np.square(values).sum()); count += values.size
        minimum, maximum = min(minimum, float(values.min())), max(maximum, float(values.max()))
    if not count:
        raise ValueError("Unity dataset has no valid train pixels")
    mean = total / count
    std = math.sqrt(max(0.0, total_squared / count - mean * mean))
    if std < 1e-6:
        raise ValueError("Training terrain has effectively zero height variance")
    return {"schema_version": 1, "method": "train_global_zscore", "split": "train", "mean_m": mean,
            "std_m": std, "pixel_count": count, "terrain_ids": sorted(seen), "source_ids": sorted(source_ids),
            "geometry_weighting": "one_unrotated_target_per_terrain", "min_m": minimum, "max_m": maximum}


def render_dataset(source_dir: str | Path, output_dir: str | Path, *, editor_path: str | Path | None = None,
                   project_root: str | Path | None = None, timeout: float = 3600,
                   trees: bool = False, tree_count: int = 80,
                   windows_work_dir: str | Path | None = None,
                   image_size: int | tuple[int, int] | None = None) -> dict:
    """Render all prepared records and return a verified dataset report.

    Source data is read-only. Existing output is reused only with matching source
    fingerprint, template hash and render settings, and after a fresh audit.
    Exceptions retain an Editor log beside the requested output when available.
    ``image_size`` permits small CPU preview records followed by full-resolution
    Unity capture; camera intrinsics, RGB, depth and metadata all use the new size.
    """
    from .data import audit_dataset, dataset_fingerprint, load_records

    source, output = Path(source_dir).resolve(), Path(output_dir).resolve()
    if source == output or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Source and output must be separate, non-nested dataset directories")
    if not math.isfinite(timeout) or timeout <= 0 or not isinstance(tree_count, int) or not 0 <= tree_count <= 5000:
        raise ValueError("Invalid timeout or tree count")
    audit_dataset(source)
    rows = load_records(source)
    if not rows:
        raise ValueError("Source dataset is empty")
    rows = _resize_render_cameras(rows, image_size)
    template = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[2] / "unity/TerrainDataset"
    if not (template / ".heightmap-dataset-project").is_file():
        raise ValueError("project_root must be the dedicated dataset template, not a game project")
    files = sorted(path for folder in ("Assets", "Packages", "ProjectSettings")
                   for path in (template / folder).rglob("*") if path.is_file() and path.suffix != ".meta")
    template_hash = hashlib.sha256("".join(f"{p.relative_to(template)}:{sha256_file(p)}\n" for p in files).encode()).hexdigest()
    request = {"renderer": RENDERER, "source_fingerprint": dataset_fingerprint(source),
               "template_sha256": template_hash, "trees": bool(trees), "tree_count": tree_count,
               "image_size": list(image_size) if isinstance(image_size, (tuple, list)) else image_size}
    if output.exists():
        metadata_path = output / "dataset.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
        if metadata.get("unity_request") != request:
            raise FileExistsError("Output exists with different or incomplete settings; choose another output directory")
        report = audit_dataset(output)
        return {**report, "root": str(output), "backend": "unity", "cached": True,
                "fingerprint": dataset_fingerprint(output)}
    editor = detect_unity_editor(editor_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    work_base = _work_base(editor, windows_work_dir)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-import-", dir=output.parent))
    failure_log = output.parent / f"{output.name}.unity-failed.log"
    try:
        with tempfile.TemporaryDirectory(prefix="heightmap-unity-", dir=work_base) as temporary:
            work = Path(temporary)
            project = work / "Project"
            project.mkdir()
            for folder in ("Assets", "Packages", "ProjectSettings"):
                shutil.copytree(template / folder, project / folder)
            job = _prepare_job(source, rows, work, editor, trees, tree_count)
            job_path, result_path, log_path = work / "job.json", work / "result.json", work / "Editor.log"
            _json(job_path, job)
            command = build_command(editor, project, job_path, result_path, log_path)
            started = time.monotonic()
            try:
                completed = subprocess.run(command, cwd=work, timeout=timeout, check=False,
                                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                if not result_path.is_file():
                    raise RuntimeError(f"Unity did not complete the capture method (exit {completed.returncode}). "
                                       f"Check {failure_log}; compilation, graphics or license startup may have failed.")
                result = json.loads(result_path.read_text(encoding="utf-8-sig"))
                if completed.returncode != 0 or not result.get("success") or result.get("sample_count") != len(rows):
                    raise RuntimeError(f"Unity capture failed: {result.get('error', completed.stderr[-2000:])}")
                new_rows, deviation = _import_outputs(source, stage, rows, work / "captures")
                normalization = _normalization(stage, new_rows)
                _json(stage / "normalization.json", normalization)
                (stage / "manifest.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                                                            for row in new_rows), encoding="utf-8")
                metadata = json.loads((source / "dataset.json").read_text(encoding="utf-8"))
                metadata.update(status="complete", renderer=RENDERER, unity_request=request, unity_result=result,
                                manifest_sha256=sha256_file(stage / "manifest.jsonl"),
                                normalization_sha256=sha256_file(stage / "normalization.json"),
                                unity_resampling_max_error_m=deviation, unity_duration_seconds=time.monotonic() - started)
                _json(stage / "dataset.json", metadata)
                if log_path.is_file():
                    shutil.copy2(log_path, stage / "unity-editor.log")
                audit_dataset(stage)
            except BaseException:
                if log_path.is_file():
                    shutil.copy2(log_path, failure_log)
                raise
        if output.exists():
            raise FileExistsError("Output was created by another process; refusing to replace it")
        os.replace(stage, output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)  # Only this function's uniquely created, unpublished temporary directory.
    report = audit_dataset(output)
    return {**report, "root": str(output), "backend": "unity", "cached": False,
            "fingerprint": dataset_fingerprint(output)}


__all__ = ["detect_unity_editor", "render_dataset", "build_command", "native_terrain_resolution"]
