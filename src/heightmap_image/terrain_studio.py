"""Local terrain studio. RGB inference, explicit camera-frame alignment and Unity export."""
from __future__ import annotations

import base64
import binascii
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, UnidentifiedImageError

from heightmap_ml.export import export_unity
from .data import preprocess_image
from .geometry_detail_study import _digest

MAX_VIEWS = 4
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 16_000_000
RESOLUTIONS = (33, 65, 129, 257, 513, 1025)
# A camera looking east has east at the top of its predicted grid. Rotate its
# top edge clockwise onto the common grid's right (east) edge before fusion.
QUARTER_TURNS_CCW = {"N": 0, "E": -1, "S": 2, "W": 1}
SPREAD_COLORS = ((39, 23, 76), (142, 58, 133), (236, 111, 78), (252, 243, 164))


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stage09_checkpoint(root):
    """Resolve relative to this checkout, even if stage 09 ran in another directory."""
    stage = Path(root) / "runs/island_generalization"
    latest = stage / "latest.json"
    if not latest.is_file():
        raise FileNotFoundError("Нет runs/island_generalization/latest.json. Укажите локальный --checkpoint.")
    pointer = _json(latest)
    if (pointer.get("protocol") != "island_generalization_v1" or
            pointer.get("profile") not in ("pilot", "full", "smoke") or
            any(not re.fullmatch(r"[0-9a-f]{16}", str(pointer.get(k, ""))) for k in ("data_id", "study_id"))):
        raise ValueError("Некорректная запись этапа 09 в latest.json.")
    directory = stage / pointer["profile"] / pointer["data_id"] / pointer["study_id"]
    receipt = _json(directory / "study.json")
    request = receipt.get("request", {})
    if (receipt.get("status") != "training_complete" or receipt.get("study_id") != pointer["study_id"]
            or _digest(request)[:16] != pointer["study_id"] or _digest(request.get("data_spec"))[:16] != pointer["data_id"]
            or not re.fullmatch(r"[0-9a-f]{64}", receipt.get("models", {}).get("joint", {}).get("checkpoint_sha256", ""))):
        raise ValueError("Нужен завершённый этап 09 с хешем модели joint в study.json.")
    checkpoint = directory / "models/joint/checkpoints/last.pt"
    extent = float(receipt["request"]["data_spec"]["extent_m"])
    return checkpoint, receipt["models"]["joint"]["checkpoint_sha256"], extent


def load_studio(root, checkpoint=None, *, local_dino_repo=None, device="auto"):
    from .inference import load_inference, sample_heightmaps

    expected, extent = None, 1024.
    if checkpoint is None:
        checkpoint, expected, extent = stage09_checkpoint(root)
    checkpoint = Path(checkpoint).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Нужен локальный файл весов: {checkpoint}")
    session = load_inference(checkpoint, device=device, local_dino_repo=local_dino_repo)
    if expected and session["checkpoint_sha256"] != expected:
        raise ValueError("SHA-256 модели joint расходится с записью этапа 09.")
    if session["config"]["family"] != "unet":
        raise ValueError("Terrain Studio поддерживает RGB U-Net. Укажите чекпойнт 09 или 10.")
    # load_inference has already applied EMA. Release the optimizer and saved
    # parameter copies for the lifetime of this inference-only process.
    session.pop("checkpoint")
    config = session["config"]
    model = checkpoint.parent.parent.name if checkpoint.parent.name == "checkpoints" else checkpoint.stem
    status = {"model": model, "device": str(session["device"]), "native_size": config["data"]["height_size"],
              "image_size": config["data"]["image_size"], "profile": config["profile"],
              "checkpoint_sha256": session["checkpoint_sha256"], "default_extent_m": extent,
              "max_views": MAX_VIEWS, "resolutions": list(RESOLUTIONS)}

    def predict(image, extent_m):
        return sample_heightmaps(session, image, extent_m)[0]

    return status, predict


def _decode(data, size):
    if not isinstance(data, str):
        raise ValueError("Загрузите изображение JPEG, PNG или WebP.")
    header, separator, payload = data.partition(",")
    if not separator or header not in ("data:image/png;base64", "data:image/jpeg;base64", "data:image/webp;base64"):
        raise ValueError("Поддерживаются JPEG, PNG и WebP.")
    if len(payload) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
        raise ValueError("Размер одного изображения ограничен 8 МиБ.")
    try:
        content = base64.b64decode(payload, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Повреждено представление изображения.") from exc
    if len(content) > MAX_IMAGE_BYTES:
        raise ValueError("Размер одного изображения ограничен 8 МиБ.")
    try:
        with Image.open(BytesIO(content), formats=("PNG", "JPEG", "WEBP")) as image:
            if min(image.size) < 2 or image.width * image.height > MAX_PIXELS:
                raise ValueError("Изображение должно содержать до 16 млн пикселей и минимум 2 × 2 пикселя.")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Для одного ракурса нужен один кадр.")
            prepared = preprocess_image(image, size)
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError("Не удалось прочитать изображение.") from exc
    return prepared, sha256(content).hexdigest()


def _palette(values, stops, colors):
    channels = [np.interp(values, stops, channel) for channel in zip(*colors)]
    return np.stack(channels, axis=-1)


def relief_image(height, extent_m, low, high):
    """Tint in metres about sea level and shade using a common scale across all views."""
    land = _palette(height / max(high, 1.), (0., .10, .40, .75, 1.),
                    ((187, 174, 125), (103, 144, 103), (109, 132, 100), (164, 158, 147), (222, 221, 207)))
    water = _palette(height / max(-low, 1.), (-1., 0.), ((20, 51, 77), (61, 126, 140)))
    rgb = np.where((height >= 0)[..., None], land, water)
    dz, dx = np.gradient(height, extent_m / (len(height) - 1))
    # The light comes from the top left. Flat terrain has a factor of 1.
    illumination = (.77 + .37 * dx + .5 * dz) / np.sqrt(1. + dx**2 + dz**2)
    shade = .68 + .42 * np.clip(illumination, -.5, 1.)
    return Image.fromarray(np.uint8(np.clip(rgb * shade[..., None], 0, 255)))


def _png_url(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def _save_array(archive, name, array):
    stream = BytesIO()
    np.save(stream, np.asarray(array, dtype=np.float32), allow_pickle=False)
    archive.writestr(name, stream.getvalue())


def generate(payload, status, predict):
    """One prediction per photo; cardinal look headings rotate outputs into one frame."""
    if not isinstance(payload, dict):
        raise ValueError("Ожидался JSON-объект параметров.")
    extent = payload.get("extent_m", status["default_extent_m"])
    if type(extent) not in (float, int) or not .1 <= extent <= 1e6:
        raise ValueError("Укажите конечную ширину участка от 0,1 до 1 000 000 м.")
    resolution = payload.get("resolution", 129)
    if type(resolution) is not int or resolution not in RESOLUTIONS:
        raise ValueError("Допустимое разрешение RAW: 33, 65, 129, 257, 513 или 1025.")
    views = payload.get("views")
    if not isinstance(views, list) or not 1 <= len(views) <= MAX_VIEWS:
        raise ValueError("Загрузите от одного до четырёх изображений.")
    inputs, records, digests = [], [], set()
    for index, view in enumerate(views, start=1):
        if not isinstance(view, dict):
            raise ValueError("Для каждого ракурса нужны изображение и направление камеры.")
        heading = view.get("heading")
        if not isinstance(heading, str) or heading not in QUARTER_TURNS_CCW:
            raise ValueError("Для каждого кадра укажите направление взгляда N, E, S или W.")
        name = view.get("name", f"Вид {index}")
        if not isinstance(name, str) or not 1 <= len(name) <= 255:
            raise ValueError("Укажите имя каждого изображения длиной до 255 символов.")
        image, digest = _decode(view.get("image"), status["image_size"])
        if digest in digests:
            raise ValueError("Один и тот же файл загружен дважды. Выберите разные ракурсы.")
        inputs.append(image)
        records.append({"name": name, "heading": heading, "image_sha256": digest,
                        "height_file": f"views/view_{index:02d}_m.npy"})
        digests.add(digest)

    aligned = []
    for image, record in zip(inputs, records):
        grid = np.asarray(predict(image, extent), dtype=np.float32)
        if grid.shape != (status["native_size"],) * 2 or not np.isfinite(grid).all():
            raise RuntimeError("Модель вернула некорректную сетку высот.")
        aligned.append(np.rot90(grid, QUARTER_TURNS_CCW[record["heading"]]))
    stack = np.stack(aligned)
    height = np.median(stack, axis=0)
    lo, hi = float(stack.min()), float(stack.max())
    relief = _png_url(relief_image(height, extent, lo, hi))
    spread = np.ptp(stack, axis=0) if len(stack) > 1 else None
    spread_mean = spread_p95 = spread_max = disagreement = None
    if spread is not None:
        spread_mean, spread_p95, spread_max = (float(spread.mean()), float(np.quantile(spread, .95)), float(spread.max()))
        colors = _palette(np.clip(spread / max(spread_p95, 1e-6), 0., 1.),
                          np.linspace(0., 1., len(SPREAD_COLORS)), SPREAD_COLORS)
        disagreement = _png_url(Image.fromarray(np.uint8(colors)))
    info = {"schema_version": 1, "model": status["model"], "checkpoint_sha256": status["checkpoint_sha256"],
            "extent_m": extent, "native_size": status["native_size"], "views": records, "water_level_m": 0.,
            "aggregation": "pixelwise_median_after_cardinal_alignment", "row0": "north",
            "orientation": "heading points from camera toward centre; output rows N to S, columns W to E",
            "height_file": "height_m.npy", "spread_file": "spread_m.npy" if spread is not None else None,
            "spread_mean_m": spread_mean, "spread_p95_m": spread_p95, "spread_max_m": spread_max,
            "spread_definition": "per-node max minus min across aligned predictions, in metres",
            "png_encoding": "heightmap.png is uint16; row 0 north; use the vertical range in unity.json"}
    stream = BytesIO()
    with TemporaryDirectory(prefix="terrain-studio-") as temp, ZipFile(stream, "w", ZIP_DEFLATED) as archive:
        folder = Path(temp)
        metadata = export_unity(height, folder, resolution_m=extent / (len(height) - 1), size=resolution)
        archive.write(folder / "heightmap.raw", "heightmap.raw")
        archive.write(folder / "unity.json", "unity.json")
        encoded = np.fromfile(folder / "heightmap.raw", dtype="<u2").reshape(resolution, resolution)
        png = BytesIO()
        Image.fromarray(np.ascontiguousarray(encoded[::-1], dtype=np.uint16)).save(png, format="PNG")
        archive.writestr("heightmap.png", png.getvalue())
        archive.writestr("generation.json", json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False))
        _save_array(archive, "height_m.npy", height)
        if spread is not None:
            _save_array(archive, "spread_m.npy", spread)
        for record, grid in zip(records, aligned):
            _save_array(archive, record["height_file"], grid)
    result = {"views": [{**record, "preview": _png_url(relief_image(h, extent, lo, hi))}
                        for record, h in zip(records, aligned)],
              "relief": relief, "disagreement": disagreement, "spread_mean_m": spread_mean,
              "spread_p95_m": spread_p95, "spread_max_m": spread_max,
              "height_min_m": float(height.min()), "height_max_m": float(height.max()),
              "land_fraction": float(np.mean(height >= 0)), "metadata": metadata}
    return result, stream.getvalue()
