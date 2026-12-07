"""Author the sequential image-to-terrain notebooks from one portable registry.

Regeneration preserves locations discovered by metadata.heightmap.step_id.
The builder never runs notebook cells, installs dependencies or trains models.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from heightmap_image.notebook_registry import notebook_path, ordered_steps


def md(source):
    return nbf.v4.new_markdown_cell(source.strip())


def code(source, tags=()):
    return nbf.v4.new_code_cell(source.strip(), metadata={"tags": list(tags)})


COMMON_BOOTSTRAP = r'''from pathlib import Path
import sys, json

ROOT = next((p for p in (Path.cwd().resolve(), *Path.cwd().resolve().parents)
             if (p / "pyproject.toml").is_file() and (p / "src/heightmap_image").is_dir()), None)
if ROOT is None:
    raise RuntimeError("Открой kernel внутри репозитория idea-to-heightmap или одной из его подпапок.")
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from heightmap_image.notebook_registry import navigation, notebook_path
try:
    from IPython.display import Markdown, display
except ImportError:
    print(navigation(ROOT, STEP_ID))
else:
    display(Markdown(navigation(ROOT, STEP_ID)))
print("Корень проекта:", ROOT)'''


def bootstrap(step_id):
    return code(f'STEP_ID = "{step_id}"\n' + COMMON_BOOTSTRAP)


def authored_cells():
    return {
        'environment': [
            md(r'''# 00 · Окружение и единый план исследования

**Вход:** Python 3.12+ из виртуального окружения проекта. **Результат:** проверенная среда и `runs/image_plan.json` с общими параметрами всех следующих этапов.

Настройки корпуса задаются только здесь. Последующие ноутбуки читают сохранённый план: **01 → 02 → 03 → 04 → 05 → 06**. Первый запуск оставь в `smoke`: он создаёт 144 пары и проверяет соединение компонентов. Для качества моделей после этого нужен `pilot/full` и полноценное обучение.'''),
            bootstrap("environment"),
            md(r'''## 1. Общие параметры

`procedural` не требует скачанных DEM; шаг 01 будет явно пропущен. Для `mixed` или `dem` положи GeoTIFF в `data/raw/kartverket/{train,val,test}/{region}/` до шага 01. `BACKEND="unity"` использует уже установленный Unity 6; NumPy-рендер доступен без Editor.

При изменении рецепта подготовленного корпуса меняй `DATASET_TAG`. Параметры моделей и обучения находятся в 04; оценка в 05; свой референс в 06.'''),
            code(r'''PROFILE = "smoke"                 # smoke, pilot, full
SOURCE_MODE = "procedural"         # procedural, mixed, dem
BACKEND = "numpy"                  # numpy или unity
DATASET_TAG = "v1"
SEED = 42
EXTENT_M = 1024.0
TERRAIN_COUNT = {"smoke": 12, "pilot": 150, "full": 2000}[PROFILE]
VIEWS = 4 if PROFILE == "smoke" else 8
STYLES = ("natural", "toon", "clay")
DEM_CONFIG = ROOT / "configs/kartverket.yaml"
DEM_PROCESSED_DIR = ROOT / "data/processed/kartverket_dtm4"
MAX_DEM_TERRAINS = {"smoke": 6, "pilot": 150, "full": 2000}[PROFILE]
UNITY_EDITOR = None                # путь к уже установленному Editor при необходимости
WINDOWS_WORK_DIR = None            # WSL: например Path('/mnt/c/heightmap-work')
UNITY_TREES = False

INSTALL_DEPENDENCIES = True
INSTALL_GEO_DEPENDENCIES = SOURCE_MODE in {"mixed", "dem"}
TORCH_CHANNEL = "auto"             # auto, cpu, cu128
FORCE_TORCH_REINSTALL = False       # намеренная замена уже установленного Torch''', tags=['parameters']),
            md(r'''## 2. Установка и проверка среды

Установка явно включена параметром выше и выполняется в **текущий kernel**. Для NVIDIA автоматически выбирается официальный канал CUDA 12.8 с поддержкой Blackwell; существующий Torch сохраняется, пока не включена переустановка. Источник: [PyTorch / Blackwell](https://pytorch.org/blog/pytorch-2-7/).

Драйвер, Unity Editor и MoGe этим кодом не устанавливаются. Если Python защищён системой, выбери venv/conda kernel; системная защита не отключается. После замены уже импортированной библиотеки перезапусти kernel.'''),
            code(r'''import importlib.util, shutil, subprocess
if sys.version_info < (3, 12):
    raise RuntimeError("Проекту нужен Python 3.12 или новее")
if TORCH_CHANNEL not in {"auto", "cpu", "cu128"}:
    raise ValueError("Неизвестный канал PyTorch")
channel = TORCH_CHANNEL
if channel == "auto":
    gpu_probe = shutil.which("nvidia-smi")
    if gpu_probe is None and Path("/usr/lib/wsl/lib/nvidia-smi").exists():
        gpu_probe = "/usr/lib/wsl/lib/nvidia-smi"
    has_nvidia = False
    if gpu_probe:
        probe = subprocess.run([gpu_probe, "-L"], capture_output=True, text=True, timeout=20)
        has_nvidia = probe.returncode == 0 and "GPU" in probe.stdout
    channel = "cu128" if has_nvidia else "cpu"
print("Канал при установке Torch:", channel)
if INSTALL_DEPENDENCIES:
    if FORCE_TORCH_REINSTALL or importlib.util.find_spec("torch") is None:
        command = [sys.executable, "-m", "pip", "install", "torch>=2.7,<3",
                   "--index-url", f"https://download.pytorch.org/whl/{channel}"]
        if FORCE_TORCH_REINSTALL:
            command += ["--upgrade", "--force-reinstall"]
        subprocess.run(command, check=True, cwd=ROOT)
    extras = ".[image,geo,notebook]" if INSTALL_GEO_DEPENDENCIES else ".[image,notebook]"
    subprocess.run([sys.executable, "-m", "pip", "install", "-e", extras], check=True, cwd=ROOT)
    importlib.invalidate_caches()
else:
    print("Установка отключена; используются имеющиеся зависимости.")''', tags=['environment_install']),
            code(r'''from heightmap_image.workflow import environment_report, save_plan, workflow_status
report = environment_report()
print(json.dumps(report, ensure_ascii=False, indent=2))
if report["packages"]["torch"]:
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sample = torch.ones(16, 16, device=device)
    assert torch.isfinite(sample @ sample).all()
    print("Tensor check:", device, "OK")
else:
    print("Torch отсутствует: подготовка и геометрия доступны, обучение пока недоступно.")
plan = save_plan(ROOT, {
    "profile": PROFILE, "source_mode": SOURCE_MODE, "backend": BACKEND,
    "dataset_tag": DATASET_TAG, "seed": SEED, "extent_m": EXTENT_M,
    "terrain_count": TERRAIN_COUNT, "views": VIEWS, "styles": list(STYLES),
    "dem_config": str(DEM_CONFIG), "dem_processed_dir": str(DEM_PROCESSED_DIR),
    "max_dem_terrains": MAX_DEM_TERRAINS,
    "unity_editor": str(UNITY_EDITOR) if UNITY_EDITOR is not None else None,
    "windows_work_dir": str(WINDOWS_WORK_DIR) if WINDOWS_WORK_DIR is not None else None,
    "unity_trees": UNITY_TREES,
})
print("План:", json.dumps(plan, ensure_ascii=False, indent=2))
print("Статус:", workflow_status(ROOT))
print("Следующий этап:", notebook_path(ROOT, "prepare_dem"))'''),
        ],
        'prepare_dem': [
            md(r'''# 01 · Исходные DEM и подготовка патчей

**Вход:** план из 00; для `mixed/dem` — локальные DTM GeoTIFF. **Результат:** проверенные метрические патчи для шага 02. При `procedural` этот этап явно пропускается, и последовательность продолжается.

Нормализация считается по train, регионы разных split разделены географически. Высоты и datum читаются из конфигурации источника; перепроекция не исправляет неизвестную вертикальную систему.'''),
            bootstrap("prepare_dem"),
            code(r'''from heightmap_image.workflow import load_plan
plan = load_plan(ROOT)
USE_DEM = plan["source_mode"] in {"mixed", "dem"}
print({"source_mode": plan["source_mode"], "dem_required": USE_DEM,
       "prepared_target": plan["dem_processed_dir"]})'''),
            md(r'''## 1. Проверить источники

Для DEM используй структуру `data/raw/kartverket/{train,val,test}/{region}/*.tif`. Соседние тайлы одного региона объединяются до нарезки. Один и тот же регион не должен оказаться в разных splits. Точный datum и атрибуция задаются в файле `DEM_CONFIG`, выбранном в 00.'''),
            code(r'''import importlib.util
inspection = None
CONFIG = None
if USE_DEM:
    import yaml
    from heightmap_data.local import inspect_local_sources, validate_local_config
    CONFIG_PATH = Path(plan["dem_config"])
    CONFIG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    PROCESSED = Path(plan["dem_processed_dir"]).resolve()
    try:
        CONFIG["paths"]["processed"] = PROCESSED.relative_to(ROOT).as_posix()
    except ValueError as error:
        raise ValueError("DEM_PROCESSED_DIR должен быть отдельным каталогом внутри репозитория") from error
    validate_local_config(CONFIG)
    RAW = (ROOT / CONFIG["paths"]["raw"]).resolve()
    files = sorted({p for suffix in ("*.tif", "*.tiff", "*.TIF", "*.TIFF")
                    for p in RAW.glob(f"*/*/**/{suffix}")}) if RAW.exists() else []
    if not files:
        raise FileNotFoundError(f"Не найдены DTM GeoTIFF в {RAW}. Добавь источники или выбери procedural в 00.")
    if importlib.util.find_spec("rasterio") is None and importlib.util.find_spec("osgeo") is None:
        raise RuntimeError("Для GeoTIFF нужен Rasterio/GDAL. Включи INSTALL_GEO_DEPENDENCIES в 00.")
    inspection = inspect_local_sources(CONFIG, ROOT)
    print(f"GeoTIFF: {len(files)}, проверенных источников: {len(inspection)}")
    print(json.dumps(inspection, ensure_ascii=False, indent=2, default=str)[:12000])
else:
    print("DEM не требуются: выбран procedural. Перейди к шагу 02.")'''),
            md(r'''## 2. Подготовить данные и проверить состав

При выборе `mixed/dem` Run All выполняет подготовку автоматически. Совместимый готовый корпус переиспользуется после проверки. Несовместимая папка не перезаписывается; выбери новый `DEM_PROCESSED_DIR` в 00.

Полностью невалидные и неполные окна не заполняются выдуманными высотами. DTM не даёт достоверной глубины озера или моря.'''),
            code(r'''records = []
if USE_DEM:
    from heightmap_data.local import prepare_local_dataset
    summary = prepare_local_dataset(CONFIG, ROOT, force=False)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str)[:12000])
    records = [json.loads(line) for line in (PROCESSED / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    normalization = json.loads((PROCESSED / "normalization.json").read_text(encoding="utf-8"))
    print("Патчи по split:", {split: sum(r["split"] == split for r in records) for split in ("train", "val", "test")})
    print("Train-нормализация:", normalization)
else:
    print("Подготовка DEM пропущена по плану; исходные файлы не требуются.")'''),
            code(r'''if records:
    import numpy as np
    import matplotlib.pyplot as plt
    selected = [next(r for r in records if r["split"] == split) for split in ("train", "val", "test")]
    arrays = []
    for row in selected:
        with np.load(PROCESSED / row["path"], allow_pickle=False) as patch:
            arrays.append(np.where(patch["valid_mask"][0], patch["height_m"][0], np.nan))
    low, high = min(float(np.nanmin(a)) for a in arrays), max(float(np.nanmax(a)) for a in arrays)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for ax, row, array in zip(axes, selected, arrays):
        artist = ax.imshow(array, cmap="terrain", vmin=low, vmax=high)
        ax.set_title(f"{row['split']} · {row['region']}"); ax.set_axis_off()
    fig.colorbar(artist, ax=list(axes), label="Высота, м", shrink=.8)
    plt.show()
print("Следующий этап:", notebook_path(ROOT, "build_dataset"))'''),
        ],
        'build_dataset': [
            md(r'''# 02 · Парный корпус RGB и карт высот

**Вход:** единый план из 00 и, при `mixed/dem`, результат 01. **Результат:** RGB, карты высот, камеры, depth/masks, аудит и `runs/image_workflow.json` для следующих этапов.

Все ракурсы и стили одного острова остаются в одном split. Train-нормализация использует уникальные геометрии. Перспективный NumPy-рендер подходит для smoke; Unity — отдельный явно выбранный backend.'''),
            bootstrap("build_dataset"),
            code(r'''from heightmap_image.workflow import load_plan, save_workflow
from heightmap_image.config import experiment_config
from heightmap_image.synthetic import generate_dataset
from heightmap_image.data import audit_dataset, dataset_fingerprint
from heightmap_image.plots import set_plot_style, plot_dataset, plot_styles
import matplotlib.pyplot as plt
set_plot_style()
plan = load_plan(ROOT)
PROFILE, SOURCE_MODE, RENDER_BACKEND = plan["profile"], plan["source_mode"], plan["backend"]
SEED, EXTENT_M, DATASET_TAG = plan["seed"], plan["extent_m"], plan["dataset_tag"]
VIEWS, STYLES, MAX_DEM_TERRAINS = plan["views"], plan["styles"], plan["max_dem_terrains"]
UNITY_EDITOR, WINDOWS_WORK_DIR, UNITY_TREES = plan["unity_editor"], plan["windows_work_dir"], plan["unity_trees"]
preset = experiment_config("unet", PROFILE)
height_size, image_size = preset["data"]["height_size"], preset["data"]["image_size"]
name = f"image_{PROFILE}_{SOURCE_MODE}_{DATASET_TAG}"
source_dir = ROOT / "data/processed" / f"{name}_numpy"
dataset_dir = ROOT / "data/processed" / f"{name}_{RENDER_BACKEND}"
processed_dir = Path(plan["dem_processed_dir"]) if SOURCE_MODE in {"mixed", "dem"} else None
if processed_dir is not None and not (processed_dir / "manifest.jsonl").is_file():
    raise FileNotFoundError("Не подготовлены DEM. Выполни шаг 01 или выбери procedural в 00.")
procedural_count = 0 if SOURCE_MODE == "dem" else plan["terrain_count"]
print({"profile": PROFILE, "backend": RENDER_BACKEND, "height_size": height_size,
       "final_rgb_size": image_size, "procedural_terrains": procedural_count,
       "views": VIEWS, "styles": STYLES, "extent_m": EXTENT_M})'''),
            md(r'''## 1. Создать или проверить готовый корпус

Unity сначала получает маленькие CPU-превью, затем заново рендерит финальное разрешение. Ошибка Editor завершается явно. DEM-патчи сохраняют географические splits; их метрическое масштабирование и вертикальное смещение записываются в metadata.'''),
            code(r'''data_report = generate_dataset(
    source_dir, terrain_count=procedural_count, height_size=height_size,
    image_size=64 if RENDER_BACKEND == "unity" else image_size,
    views=VIEWS, styles=STYLES, seed=SEED, extent_m=EXTENT_M,
    processed_dir=processed_dir, max_dem_terrains=MAX_DEM_TERRAINS if processed_dir else None,
)
if RENDER_BACKEND == "unity":
    from heightmap_image.unity import render_dataset
    data_report = render_dataset(source_dir, dataset_dir, editor_path=UNITY_EDITOR,
                                 windows_work_dir=WINDOWS_WORK_DIR, trees=UNITY_TREES,
                                 image_size=image_size, timeout=24 * 3600)
print(json.dumps(data_report, ensure_ascii=False, indent=2))'''),
            md(r'''## 2. Проверить фактические пары

Белая маска обозначает видимую землю. Вода и кроны не считаются измеренным дном/землёй. Ближняя сторона карты находится снизу.'''),
            code(r'''audit = audit_dataset(dataset_dir)
print(json.dumps(audit, ensure_ascii=False, indent=2))
plot_dataset(dataset_dir, count=4)
plt.show()'''),
            md(r'''## 3. Проверить смену оформления при одной геометрии

Пары стилей используются для diagnostics и style-consistency loss. Сам корпус остаётся независимым от выбранной архитектуры модели.'''),
            code(r'''plot_styles(dataset_dir)
plt.show()
metadata = json.loads((dataset_dir / "dataset.json").read_text(encoding="utf-8"))
normalization = json.loads((dataset_dir / "normalization.json").read_text(encoding="utf-8"))
print("Состав:", metadata.get("counts", audit))
print("Нормализация по уникальным train-геометриям:", normalization)'''),
            code(r'''workflow = save_workflow(ROOT, {
    "profile": PROFILE, "backend": RENDER_BACKEND, "source_mode": SOURCE_MODE,
    "dataset_dir": str(dataset_dir), "dataset_fingerprint": dataset_fingerprint(dataset_dir),
    "extent_m": EXTENT_M, "dataset_tag": DATASET_TAG,
    "plan_fingerprint": plan["plan_fingerprint"],
})
print("Корпус проверен:", dataset_dir)
print("Следующий этап:", notebook_path(ROOT, "geometry_diagnostics"))'''),
        ],
        'geometry_diagnostics': [
            md(r'''# 03 · Проверка геометрии до обучения

**Вход:** проверенный корпус из 02. **Результат:** отчёт обратной проекции и частичная наблюдаемая heightmap. Основная проверка работает без PyTorch; MoGe включается отдельно.

Используем пример из validation и известную камеру из разметки. Это проверяет согласованность данных, а не точность нейросетевого восстановления произвольного рисунка. После проверки переходи к обучению в 04.'''),
            bootstrap("geometry_diagnostics"),
            code(r'''RUN_MOGE = False
ALLOW_DOWNLOAD = False
MOGE_CHECKPOINT = "Ruicheng/moge-2-vitl-normal"  # либо локальный model.pt
MOGE_REVISION = None
MOGE_DEVICE = "auto"
MOGE_NUM_TOKENS = 1200
METRIC_SCALE = 1.0
SAMPLE_INDEX = 0

from heightmap_image.workflow import load_workflow
workflow = load_workflow(ROOT)
DATASET_DIR = Path(workflow["dataset_dir"])
PROFILE = workflow["profile"]
print({"profile": PROFILE, "dataset": str(DATASET_DIR), "run_moge": RUN_MOGE})''', tags=['parameters']),
            md(r'''## 2. Проверить исходный пример

Берём пример из validation-разбиения. Маски и камера являются разметкой, а не входом основной image-only модели. Растительность и непрозрачная вода исключаются из наблюдаемой поверхности земли.'''),
            code(r'''import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from heightmap_image.data import audit_dataset, load_records, load_numpy_sample, load_normalization
from heightmap_image.geometry import unproject_depth, project_points, partial_heightmap

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titlesize": 11})
audit = audit_dataset(DATASET_DIR)
rows = load_records(DATASET_DIR, split="val")
if not 0 <= SAMPLE_INDEX < len(rows):
    raise IndexError(f"SAMPLE_INDEX должен быть в диапазоне [0, {len(rows)-1}].")
row = rows[SAMPLE_INDEX]
sample = load_numpy_sample(DATASET_DIR, row)
normalization = load_normalization(DATASET_DIR)
camera = row["camera"]
height_m = sample["height_m"][0]
observed_ground = sample["image_ground_mask"].astype(bool)
ground_depth = sample["terrain_depth"].astype(np.float64)
observed_ground &= np.isfinite(ground_depth) & (ground_depth > 0)
if not observed_ground.any():
    raise ValueError("У выбранного кадра нет видимой земной поверхности; выберите другой SAMPLE_INDEX.")
print({"sample_id": row["sample_id"], "renderer": row["renderer"],
       "terrain_id": row["terrain_id"], "visible_ground_pixels": int(observed_ground.sum())})
import hashlib
diagnostic_id = hashlib.sha256(json.dumps({
    "sample_id": row["sample_id"], "run_moge": RUN_MOGE,
    "moge_checkpoint": str(MOGE_CHECKPOINT), "moge_revision": MOGE_REVISION,
    "metric_scale": METRIC_SCALE, "num_tokens": MOGE_NUM_TOKENS,
}, sort_keys=True).encode()).hexdigest()[:12]
REPORT_DIR = ROOT / "reports/image_geometry" / PROFILE / workflow["dataset_fingerprint"][:12] / row["sample_id"] / diagnostic_id
REPORT_DIR.mkdir(parents=True, exist_ok=True)'''),
            md(r'''## 3. Проверить переход «пиксель → мировая точка → пиксель»

Depth здесь — положительная координата **Z в системе камеры**, а не длина луча. Мир: X вправо, Y вверх, Z к дальней стороне карты. Строка 0 heightmap — дальняя сторона.

Обратная проекция должна вернуть исходный пиксель с точностью округления. Это проверка математики и согласованности сохранённых камер; она не измеряет качество нейросети.'''),
            code(r'''world_points = unproject_depth(ground_depth, camera)
reprojected_uv, reprojected_depth = project_points(world_points, camera)
v, u = np.indices(ground_depth.shape)
pixels = np.stack([u, v], axis=-1)
pixel_error = np.linalg.norm(reprojected_uv[observed_ground] - pixels[observed_ground], axis=-1)
depth_error = np.abs(reprojected_depth[observed_ground] - ground_depth[observed_ground])
max_pixel_error = float(pixel_error.max())
max_depth_error = float(depth_error.max())
assert max_pixel_error < 1e-6, f"Нарушена проекция: {max_pixel_error} px"
assert max_depth_error < 1e-6, f"Нарушены единицы depth: {max_depth_error} m"

partial_height_m, partial_valid = partial_heightmap(
    ground_depth, camera, float(row["extent_m"]), height_m.shape,
    pixel_valid=observed_ground,
)
coverage = float(partial_valid.mean())
print({"projection_roundtrip_max_px": max_pixel_error,
       "optical_depth_roundtrip_max_m": max_depth_error,
       "observed_heightmap_fraction": coverage})'''),
            code(r'''fig, axes = plt.subplots(1, 4, figsize=(17, 4), constrained_layout=True)
axes[0].imshow(sample["rgb"])
axes[0].set_title("Входное RGB")
lo, hi = float(height_m.min()), float(height_m.max())
im_height = axes[1].imshow(height_m, cmap="terrain", vmin=lo, vmax=hi)
axes[1].set_title("Полный таргет, м")
fig.colorbar(im_height, ax=axes[1], shrink=.75, label="Высота, м")
im_depth = axes[2].imshow(np.where(observed_ground, ground_depth, np.nan), cmap="viridis")
axes[2].set_title("Наблюдаемый ground depth")
fig.colorbar(im_depth, ax=axes[2], shrink=.75, label="Optical Z, м")
im_partial = axes[3].imshow(partial_height_m, cmap="terrain", vmin=lo, vmax=hi)
axes[3].set_title(f"Частичная карта: {coverage:.1%} узлов")
fig.colorbar(im_partial, ax=axes[3], shrink=.75, label="Высота, м")
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])
fig.savefig(REPORT_DIR / "known_camera_geometry.png", dpi=150, bbox_inches="tight")
plt.show()'''),
            md(r'''Пустые ячейки частичной карты остаются неизвестными. Их нельзя интерпретировать как нулевую высоту или считать наблюдаемыми anchors. Полная карта справа от RGB доступна здесь только потому, что изображение создано из известной геометрии.'''),
            md(r'''## 4. Необязательный MoGe-2

При включении этого режима входом MoGe является RGB. Положение камеры, её угол обзора и ground mask берутся из разметки **только для анализа с известной камерой**. Ошибки оценки depth сохраняются: истинная heightmap не используется для калибровки масштаба или исправления предсказаний.

`METRIC_SCALE` — явный множитель предсказанной глубины. Значение 1 означает доверие собственной оценке масштаба MoGe; оно не гарантирует правильные метры для стилизованного изображения.'''),
            code(r'''moge_report = {"enabled": RUN_MOGE, "executed": False}
moge_prediction = None
if RUN_MOGE:
    from heightmap_image.moge import predict_moge, build_geometry_condition

    k = np.asarray(camera["K"], dtype=np.float64)
    known_fov_x = float(np.degrees(2 * np.arctan(camera["width"] / (2 * k[0, 0]))))
    checkpoint_arg = Path(MOGE_CHECKPOINT).expanduser()
    if not checkpoint_arg.is_absolute() and checkpoint_arg.suffix in {".pt", ".pth"}:
        checkpoint_arg = ROOT / checkpoint_arg
    else:
        checkpoint_arg = MOGE_CHECKPOINT
    moge_prediction = predict_moge(
        DATASET_DIR / row["rgb_path"], ROOT / "data/interim/moge",
        checkpoint=checkpoint_arg, revision=MOGE_REVISION,
        allow_download=ALLOW_DOWNLOAD, device=MOGE_DEVICE,
        fov_x=known_fov_x, num_tokens=MOGE_NUM_TOKENS, max_image_side=768,
    )
    mh, mw = moge_prediction["mask"].shape
    semantic_mask = np.asarray(Image.fromarray(observed_ground.astype(np.uint8) * 255).resize(
        (mw, mh), Image.Resampling.NEAREST)) > 0
    condition = build_geometry_condition(
        moge_prediction, camera_to_world=np.asarray(camera["camera_to_world"]),
        extent_m=float(row["extent_m"]), height_size=height_m.shape[0],
        normalization=normalization, pixel_ground_mask=semantic_mask,
        metric_scale=METRIC_SCALE,
    )
    estimated_valid = condition[1] > 0
    estimated_partial_m = np.where(
        estimated_valid, condition[0] * normalization["std_m"] + normalization["mean_m"], np.nan,
    )
    moge_report = {
        "enabled": True, "executed": True, "mode": "known_camera_fov_and_ground_mask_ablation",
        "observed_heightmap_fraction": float(estimated_valid.mean()),
        "metric_scale": METRIC_SCALE,
        "cache_path": moge_prediction["cache_path"],
        "provenance": moge_prediction["metadata"],
    }
    np.savez_compressed(REPORT_DIR / "moge_known_camera_condition.npz",
                        geometry=condition, partial_height_m=estimated_partial_m,
                        valid_mask=estimated_valid)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    axes[0].imshow(sample["rgb"]); axes[0].set_title("Входное RGB")
    depth_im = axes[1].imshow(moge_prediction["depth"] * METRIC_SCALE, cmap="viridis")
    axes[1].set_title("MoGe depth × metric_scale")
    fig.colorbar(depth_im, ax=axes[1], label="Предсказанные метры", shrink=.75)
    partial_im = axes[2].imshow(estimated_partial_m, cmap="terrain")
    axes[2].set_title("MoGe: карта с известной камерой")
    fig.colorbar(partial_im, ax=axes[2], label="Предсказанная высота, м", shrink=.75)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(REPORT_DIR / "moge_known_camera.png", dpi=150, bbox_inches="tight")
    plt.show()
    print({"mode": moge_report["mode"], "coverage": moge_report["observed_heightmap_fraction"]})
else:
    print("MoGe отключён: пакет и веса не загружались. Выполнена только проверка сохранённой геометрии.")'''),
            md(r'''## 5. Сохранить фактический результат

Этот отчёт не оценивает image-only генератор и не меняет его checkpoint. Сравнение моделей выполняется на этапе 05 после обучения в 04. Для автоматической гибридной модели потребуются условия, доступные и при обучении, и при использовании: оценённая ориентация камеры, масштаб и семантическая маска. Использование ground-truth разметки в этой диагностике явно отмечено.'''),
            code(r'''report = {
    "schema_version": 1,
    "mode": "known_camera_ground_depth_diagnostic",
    "dataset_fingerprint": audit["fingerprint"],
    "sample_id": row["sample_id"], "renderer": row["renderer"],
    "projection_roundtrip_max_px": max_pixel_error,
    "optical_depth_roundtrip_max_m": max_depth_error,
    "observed_heightmap_fraction": coverage,
    "moge": moge_report,
}
report_path = REPORT_DIR / "geometry_report.json"
report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
print("Сохранён отчёт:", report_path)
print("Проверка геометрии:", "пройдена")
print("MoGe:", "выполнен с известной камерой/маской" if moge_report["executed"] else "не запускался")
print("Следующий этап:", notebook_path(ROOT, "train_models"))'''),
        ],
        'train_models': [
            md(r'''# 04 · Обучение моделей по изображению

**Вход:** проверенный корпус из 02; рекомендуемая проверка геометрии в 03. **Результат:** конфигурации, история и best/last checkpoints выбранного `RUN_NAME`.

По умолчанию обучается только regression UNet. DDPM, LDM и DiT доступны через явный `FAMILIES`, но их эксперименты пока приостановлены. Smoke проверяет соединение компонентов и не предназначен для качественных островов. Для улучшения уже готового baseline переходи к 07.'''),
            bootstrap("train_models"),
            code(r'''FAMILIES = ("unet",)             # активное направление; другие семьи доступны явно
SEEDS = (42,)                  # для повторяемости исследования позже (42, 43, 44)
DEVICE = "auto"
ALLOW_MODEL_DOWNLOAD = True   # pilot/full: явное разрешение скачать pinned DINOv2 и веса
RUN_NAME = "baseline"
STYLE_CONSISTENCY_WEIGHT = 0.0
RUN_STYLE_ABLATION = False    # отдельный DDPM с weight=0.05; больше вычислений
CONFIG_OVERRIDES = {}         # общие изменения, например {"training": {"epochs": 30, "learning_rate": 1e-4}}
FAMILY_OVERRIDES = {}         # например {"dit": {"model": {"depth": 8}}}'''),
            md(r'''## 1. Проверка kernel и корпуса

Веса DINOv2 не заменяются случайным энкодером при ошибке сети. Если модель не скачивается, можно явно использовать smoke для проверки цепочки, либо добавить локальный кеш DINO. Официальный исходный код энкодера закреплён на commit; полные веса сохраняются в checkpoint.'''),
            code(r'''import importlib.util
if importlib.util.find_spec("torch") is None:
    raise RuntimeError("В этом kernel нет PyTorch. Сначала выполни 00_environment.ipynb")
import torch
from heightmap_image.workflow import load_workflow, environment_report, train_suite, save_workflow
from heightmap_image.plots import set_plot_style, plot_history
import matplotlib.pyplot as plt
set_plot_style()
workflow = load_workflow(ROOT)
print(json.dumps(environment_report(), ensure_ascii=False, indent=2))
print("Профиль:", workflow["profile"], "Корпус:", workflow["dataset_dir"])
if workflow["profile"] == "smoke":
    torch.set_num_threads(min(4, torch.get_num_threads()))'''),
            md(r'''## 2. Обучение

RGB и физический размер участка — входы модели. Истинные heightmap, visibility, depth и камера используются как целевые данные/диагностика, а не подаются в RGB-only condition.

Включены AdamW, warmup/cosine, AMP на CUDA, EMA обучаемых параметров, накопление градиентов, остановка по validation, best/last checkpoints и продолжение с границы эпохи. Все параметры фиксируются в config.yaml каждого запуска.

Гиперпараметры меняются через CONFIG_OVERRIDES и FAMILY_OVERRIDES; неизвестные названия отклоняются. При изменении семантики уже начатого эксперимента выбирай новый RUN_NAME. Приоритет: профиль → верхние параметры DEVICE/STYLE_CONSISTENCY_WEIGHT → общие overrides → overrides семейства. Размер целевой heightmap должен совпадать с корпусом из 02.'''),
            code(r'''results = train_suite(
    ROOT, families=FAMILIES, seeds=SEEDS, device=DEVICE,
    allow_model_download=ALLOW_MODEL_DOWNLOAD, run_name=RUN_NAME,
    style_consistency_weight=STYLE_CONSISTENCY_WEIGHT,
    config_overrides=CONFIG_OVERRIDES, family_overrides=FAMILY_OVERRIDES,
)
print(json.dumps(results, ensure_ascii=False, indent=2))'''),
            md(r'''## 3. Кривые оптимизации

Loss разных семейств нельзя ранжировать между собой: regression, epsilon prediction и VAE решают разные промежуточные задачи. В 05 сравниваются общие ошибки сгенерированных высот в метрах.'''),
            code(r'''plot_history([row["output_dir"] for row in results.values()])
plt.show()'''),
            md(r'''## 4. Дополнительный эксперимент: устойчивость к стилю

При RUN_STYLE_ABLATION=True отдельно обучается DDPM с одинаковыми noisy terrain, timestep и dropout-mask для двух стилей одной геометрии. Этот прежний эксперимент выключен по умолчанию; активная UNet-абляция находится в 07. Для явного включения DDPM-набора в 05 нужны `INCLUDE_STYLE_ABLATION=True` и `ddpm` в `EVALUATE_FAMILIES`. Набор доступен по checkpoint_sets[f"{RUN_NAME}_style_consistency"].'''),
            code(r'''if RUN_STYLE_ABLATION:
    import copy
    style_overrides = copy.deepcopy(CONFIG_OVERRIDES)
    style_family_overrides = copy.deepcopy(FAMILY_OVERRIDES)
    style_overrides.setdefault("training", {})["style_consistency_weight"] = 0.05
    style_family_overrides.setdefault("ddpm", {}).setdefault("training", {})["style_consistency_weight"] = 0.05
    style_results = train_suite(ROOT, families=("ddpm",), seeds=SEEDS, device=DEVICE,
        allow_model_download=ALLOW_MODEL_DOWNLOAD, run_name=f"{RUN_NAME}_style_consistency", activate_run=False,
        style_consistency_weight=0.05, config_overrides=style_overrides,
        family_overrides=style_family_overrides)
    print(json.dumps(style_results, ensure_ascii=False, indent=2))
else:
    print("Дополнительное обучение style consistency выключено.")
current = load_workflow(ROOT)
save_workflow(ROOT, {"active_run_name": RUN_NAME, "checkpoints": current["checkpoint_sets"][RUN_NAME]})
print("Следующий этап:", notebook_path(ROOT, "evaluate_models"))'''),
        ],
        'evaluate_models': [
            md(r'''# 05 · Сравнение и выбор модели

**Вход:** завершённые checkpoints из 04. **Результат:** общие метрики, diagnostics и проверенный выбор модели для отдельного этапа генерации 06.

По умолчанию берётся UNet из активного `RUN_NAME`. Выбранные семейства сравниваются на одинаковых validation-изображениях и seed; test включается отдельно после выбора эксперимента. Выбор сохраняется вместе с fingerprint корпуса, SHA checkpoint и параметрами sampling.'''),
            bootstrap("evaluate_models"),
            code(r'''RUN_SET = None                    # None: активный RUN_NAME из 04; строка: явный выбор
INCLUDE_STYLE_ABLATION = False
EVALUATE_FAMILIES = ("unet",)      # остальные checkpoints сохраняются, но здесь не оцениваются
DEVICE = "auto"
EVALUATION_SEEDS = (101,)
MAX_EVAL_SAMPLES = None            # весь val для pilot/full; 6 для быстрого smoke
SAMPLING_STEPS = None              # из профиля; общий бюджет для diffusion
GUIDANCE_SCALE = None              # из профиля
RUN_FINAL_TEST = False             # включить один раз после выбора эксперимента
RUN_STYLE_DOMAIN = False           # расширенная проверка внешнего вида — в 07
DOMAIN_SPLIT = "val"               # test только для окончательного анализа''', tags=['parameters']),
            code(r'''from heightmap_image.workflow import load_workflow, get_checkpoints, save_selection
from heightmap_image.evaluation import evaluate_experiment, compare_experiments
from heightmap_image.data import sha256_file
from heightmap_image.plots import set_plot_style, plot_predictions, plot_leaderboard
import matplotlib.pyplot as plt
import hashlib
set_plot_style()
workflow = load_workflow(ROOT)
resolved_run_set = RUN_SET or workflow.get("active_run_name")
checkpoints = get_checkpoints(ROOT, run_set=RUN_SET, include_style_ablation=INCLUDE_STYLE_ABLATION,
                              families=EVALUATE_FAMILIES)
max_samples = (6 if workflow["profile"] == "smoke" else None) if MAX_EVAL_SAMPLES is None else MAX_EVAL_SAMPLES
evaluation_id = hashlib.sha256(json.dumps({
    "data_fingerprint": workflow["dataset_fingerprint"], "seeds": EVALUATION_SEEDS,
    "max_samples": max_samples, "steps": SAMPLING_STEPS, "guidance": GUIDANCE_SCALE,
    "checkpoint_hashes": {name: sha256_file(path) for name, path in checkpoints.items()},
}, sort_keys=True).encode()).hexdigest()[:12]
print("Набор:", resolved_run_set, "Модели:", list(checkpoints))'''),
            md(r'''## 2. Единая validation-оценка

Ограниченная выборка берёт разные Terrain прежде, чем дополнительные стили одного Terrain. При нескольких seed метрики усредняются; лучший случайный результат не выбирается.'''),
            code(r'''validation_reports = []
for name, checkpoint in checkpoints.items():
    report = evaluate_experiment(checkpoint, workflow["dataset_dir"], split="val", device=DEVICE,
        max_samples=max_samples, seeds=EVALUATION_SEEDS, diagnostics=True, save_predictions=3,
        sampling_steps=SAMPLING_STEPS, guidance_scale=GUIDANCE_SCALE,
        output_dir=Path(checkpoint).parent.parent / "evaluation" / evaluation_id / "val")
    validation_reports.append(report)
    print(name, report["metrics"])
comparison_dir = ROOT / "reports/image_workflow" / workflow["profile"] / workflow["dataset_fingerprint"][:12] / resolved_run_set / evaluation_id
leaderboard = compare_experiments(validation_reports, comparison_dir)
plot_leaderboard(leaderboard)
plt.show()
print(json.dumps(leaderboard, ensure_ascii=False, indent=2))'''),
            md(r'''## 3. Смотрим реальные предсказания и реакцию на изображение

Для image-swap сохраняется один и тот же генеративный шум. Для style-swap сохраняются геометрия и камера. Малое изменение при image-swap может означать игнорирование входа; большое изменение при style-swap — нежелательную зависимость от оформления. Эти числа не являются самостоятельной оценкой качества.'''),
            code(r'''for report in validation_reports:
    print(report["family"], report["conditioning"])
    plot_predictions(report, max_rows=2)
    plt.show()'''),
            md(r'''## 4. Выбор по validation, единственная итоговая test-оценка

Критерий выбора — macro RMSE карты высот на validation. Это конкретный воспроизводимый критерий, который не заменяет визуальную проверку композиции. После просмотра test не используй его для бесконечного подбора параметров.'''),
            code(r'''selected_checkpoint = leaderboard[0]["checkpoint"]
print("Выбран по validation:", selected_checkpoint)
if RUN_FINAL_TEST:
    test_report = evaluate_experiment(selected_checkpoint, workflow["dataset_dir"], split="test", device=DEVICE,
        max_samples=max_samples, seeds=EVALUATION_SEEDS, diagnostics=False, save_predictions=3,
        sampling_steps=SAMPLING_STEPS, guidance_scale=GUIDANCE_SCALE,
        output_dir=Path(selected_checkpoint).parent.parent / "evaluation" / evaluation_id / "test")
    print(json.dumps(test_report["metrics"], ensure_ascii=False, indent=2))
    plot_predictions(test_report, max_rows=2)
    plt.show()'''),
            md(r'''## 5. Дополнительный эксперимент: перенос внешнего вида

Проверяем постеризацию, тёплую палитру, чёрно-белое изображение и экранную дымку. В каждой паре сохраняются пиксельная геометрия, размер острова и генеративный шум. Эти преобразования не доказывают перенос на произвольный AI-рисунок: для него нужен отдельный корпус референсов и оценка результатов.

По умолчанию используется validation. При сравнении моделей и выборе настроек не превращай test в рабочую выборку.'''),
            code(r'''if RUN_STYLE_DOMAIN:
    from heightmap_image.domain_eval import STYLE_TRANSFORMS, evaluate_style_domain
    from IPython.display import display, Image as DisplayImage
    for style in STYLE_TRANSFORMS:
        domain_report = evaluate_style_domain(selected_checkpoint, workflow["dataset_dir"],
            split=DOMAIN_SPLIT, style=style, max_samples=8 if max_samples is None else min(max_samples, 8),
            seed=EVALUATION_SEEDS[0], device=DEVICE,
            sampling_steps=SAMPLING_STEPS, guidance_scale=GUIDANCE_SCALE,
            output_dir=Path(selected_checkpoint).parent.parent / "evaluation" / evaluation_id / f"domain_{DOMAIN_SPLIT}_{style}")
        print(style, {"baseline_rmse_m": domain_report["baseline_metrics"]["rmse_m"],
                      "altered_rmse_m": domain_report["altered_metrics"]["rmse_m"],
                      "prediction_change_mae_m": domain_report["prediction_change_mae_m"]})
        if domain_report["previews"]:
            preview = Path(domain_report["output_dir"]) / domain_report["previews"][0]["figure_path"]
            display(DisplayImage(filename=str(preview)))
else:
    print("Проверка controlled style shift выключена.")'''),
            md(r'''## 6. Передать выбранную модель в генерацию

Сохраняются только ссылки на реальные checkpoints и их SHA256. Этап 06 проверяет соответствие текущему корпусу и выбранному эксперименту. Если после этого поменять corpus или активный RUN_NAME, выбор потребуется выполнить заново.'''),
            code(r'''selected_report = next(report for report in validation_reports
                       if Path(report["checkpoint"]).resolve() == Path(selected_checkpoint).resolve())
selection = save_selection(ROOT, selected_checkpoint, run_set=resolved_run_set,
    evaluation_id=evaluation_id, metric="rmse_m", split="val",
    sampling={"sampling_steps": selected_report["request"]["sampling_steps"],
              "guidance_scale": selected_report["request"]["guidance_scale"]})
print("Сохранён выбор:", json.dumps(selection, ensure_ascii=False, indent=2))
print("Следующий этап:", notebook_path(ROOT, "generate_terrain"))'''),
        ],
        'generate_terrain': [
            md(r'''# 06 · Свой референс и экспорт Terrain

**Вход:** выбранная на этапе 05 модель и своё изображение. **Результат:** варианты высот в метрах, превью, 16-bit RAW и параметры Unity.

Этот этап загружает сохранённый выбор и не запускает обучение или сравнение моделей заново. Для произвольного референса нет известной heightmap; reconstruction accuracy ему не приписывается.'''),
            bootstrap("generate_terrain"),
            code(r'''REFERENCE_IMAGE = None            # Path('data/references/island.png'); None: демонстрационный test RGB
GENERATION_SEEDS = (42, 43, 44)
EXPORT_TAG = "reference_v1"
DEVICE = "auto"
EXTENT_M = None                     # None: размер корпуса; другой масштаб требует отдельной оценки
SAMPLING_STEPS = None               # None: настройки выбранной оценки 05
GUIDANCE_SCALE = None               # None: настройки выбранной оценки 05
UNITY_RESOLUTION = None             # None: ближайший допустимый размер 2^n+1''', tags=['parameters']),
            code(r'''from heightmap_image.workflow import load_workflow, load_selection
from heightmap_image.data import load_records, sha256_file
import hashlib
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

workflow = load_workflow(ROOT)
selection = load_selection(ROOT)
selected_checkpoint = selection["checkpoint"]
run_set = selection["run_set"]
sampling = selection.get("sampling") or {}
steps = sampling.get("sampling_steps") if SAMPLING_STEPS is None else SAMPLING_STEPS
guidance = sampling.get("guidance_scale") if GUIDANCE_SCALE is None else GUIDANCE_SCALE
extent = float(workflow["extent_m"] if EXTENT_M is None else EXTENT_M)
if not EXPORT_TAG or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in EXPORT_TAG):
    raise ValueError("EXPORT_TAG: латинские буквы, цифры, _ и -")
if REFERENCE_IMAGE is None:
    demonstration = load_records(workflow["dataset_dir"], split="test")[0]
    reference = Path(workflow["dataset_dir"]) / demonstration["rgb_path"]
    print("Демонстрационный референс:", reference)
else:
    reference = Path(REFERENCE_IMAGE).expanduser()
    reference = reference.resolve() if reference.is_absolute() else (ROOT / reference).resolve()
if not reference.is_file():
    raise FileNotFoundError(reference)
generation_id = hashlib.sha256(json.dumps({
    "checkpoint_sha256": sha256_file(selected_checkpoint), "image_sha256": sha256_file(reference),
    "extent_m": extent, "seeds": GENERATION_SEEDS, "sampling_steps": steps,
    "guidance_scale": guidance, "unity_resolution": UNITY_RESOLUTION,
}, sort_keys=True).encode()).hexdigest()[:12]
export_dir = ROOT / "outputs/image_terrain" / workflow["profile"] / workflow["dataset_fingerprint"][:12] / run_set / EXPORT_TAG / generation_id
print("Checkpoint:", selected_checkpoint)
print({"extent_m": extent, "sampling_steps": steps, "guidance_scale": guidance, "output": str(export_dir)})'''),
            md(r'''## 1. Сгенерировать варианты

Новый референс, checkpoint или параметры образуют отдельный каталог с содержательным идентификатором. Повтор того же запроса проверяет и переиспользует готовые файлы. Для U-Net разные seeds дадут одинаковую карту: регрессия детерминирована.'''),
            code(r'''from heightmap_image.inference import generate_from_image
receipt = generate_from_image(selected_checkpoint, reference, export_dir,
    extent_m=extent, seeds=GENERATION_SEEDS, device=DEVICE,
    sampling_steps=steps, guidance_scale=guidance, unity_resolution=UNITY_RESOLUTION)
print(json.dumps(receipt, ensure_ascii=False, indent=2))'''),
            md(r'''## 2. Посмотреть результаты в одной шкале высот'''),
            code(r'''heights = [np.load(export_dir / variant["height_path"], allow_pickle=False) for variant in receipt["variants"]]
low, high = min(float(h.min()) for h in heights), max(float(h.max()) for h in heights)
fig, axes = plt.subplots(1, len(heights) + 1, figsize=(4 * (len(heights) + 1), 4), constrained_layout=True)
with Image.open(export_dir / "reference.png") as image:
    axes[0].imshow(image)
axes[0].set_title("Референс")
for axis, variant, height in zip(axes[1:], receipt["variants"], heights):
    artist = axis.imshow(height, cmap="terrain", vmin=low, vmax=max(high, low + 1e-5))
    axis.set_title(f"seed {variant['seed']}")
for axis in axes:
    axis.set_axis_off()
fig.colorbar(artist, ax=list(axes[1:]), shrink=.75, label="Высота, м")
plt.show()
print("Экспорт:", export_dir)'''),
            md(r'''## 3. Импорт в Unity

В папке каждого seed находятся `height_m.npy`, `heightmap.raw`, `unity.json` и `preview.png`. В Unity RAW импортируется с Depth=16 bit, Byte Order=Windows, без дополнительного Flip Vertically. Размер X/Z, высота Y и положение Terrain по Y берутся из `unity.json`.

Высотная карта не содержит навесов, пещер, леса, воды или игровых объектов. Следующий цикл для готового UNet baseline — **07_refine_unet**: внешний вид, согласованность стилей и собственные референсы. Для другого корпуса начни с плана 00.'''),
        ],
        'refine_unet': [
            md(r'''# 07 · UNet: от синтетического baseline к внешним изображениям

**Вход:** завершённый UNet baseline из 04 и тот же корпус. **Результат:** отдельные эксперименты с appearance augmentation и style consistency, полная validation, проверка обусловленности RGB и сравнение внешних референсов с экспортом Unity.

Для уже выполненного pilot достаточно запустить этот notebook. Существующий baseline остаётся контрольной моделью. Новые модели обучаются с той же архитектурой, seed и максимальным бюджетом эпох; меняются только аугментации и регуляризация. Early stopping может изменить фактическое число обновлений — оно записывается в history. Это обучение с исходной инициализации decoder, **не fine-tuning из обученного baseline**.

Сначала проверяем перенос формы между оформлениями. По одному художественному RGB нельзя однозначно восстановить скрытый рельеф или реальный метрический масштаб; результат — кандидат Terrain заданного размера. Полезность новых настроек устанавливается после выполнения, заранее улучшение не заявляется.'''),
            bootstrap("refine_unet"),
            md(r'''## 1. Настройки следующего эксперимента

`appearance` включает только изменения внешнего вида. `appearance_consistency` добавляет существующий парный MSE между прогнозами одного Terrain и камеры в разных стилях. Для первого короткого запуска можно оставить один вариант; по умолчанию сравниваются оба. Остальные семейства в этом этапе не загружаются.

Свои PNG/JPEG/WebP/BMP положи в `data/references/images/`. Notebook создаст manifest при первом запуске и задаст всем найденным изображениям выбранный ниже размер участка. Существующий manifest сохраняется; индивидуальные extent/category можно отредактировать в нём. Если картинок пока нет, обучение и validation выполнятся, а внешняя проверка получит явный статус пропуска.'''),
            code(r'''BASELINE_RUN = "baseline"
SEED = 42
EXPERIMENT_TAG = "v1"
VARIANTS = ("appearance", "appearance_consistency")
CONSISTENCY_WEIGHT = 0.1            # стартовая абляция, не найденный оптимум
DEVICE = "auto"
ALLOW_MODEL_DOWNLOAD = False       # использует DINO, уже закэшированный для baseline
RUN_TRAINING = True                # завершённые совместимые run переиспользуются
MAX_VAL_SAMPLES = None             # None = весь validation без скрытого cap
DIAGNOSTIC_SAMPLES = 48             # разнообразные Terrain, ракурсы и стили
RUN_CONTROLS = True
RUN_DOMAIN = True
EVALUATION_ATTEMPT = "v1"          # после прерванной оценки: v2; training runs сохраняются
REFERENCE_ATTEMPT = "v1"           # после прерванного reference inference: v2
REFERENCES_MANIFEST = ROOT / "data/references/manifest.json"
REFERENCE_IMAGES_DIR = ROOT / "data/references/images"
REFERENCE_EXTENT_M = None          # None = заданный размер корпуса; не оценка масштаба по RGB
UNITY_RESOLUTION = None            # исходная сетка + интерполяция к 2^n+1, без новых деталей
INCLUDE_VISUALS_IN_REPORT = True    # локальный ZIP с prediction NPZ и копиями RGB-референсов''', tags=['parameters']),
            code(r'''from heightmap_image.unet_study import (
    plan_unet_study, train_unet_study, study_checkpoints,
    evaluate_unet_study, plot_unet_study, reference_attempt_root, validate_study_attempt,
)
from heightmap_image.references import create_reference_manifest, compare_unet_references
from heightmap_image.workflow import load_workflow
from heightmap_image.plots import set_plot_style
import matplotlib.pyplot as plt
set_plot_style()
plan = plan_unet_study(ROOT, baseline_run=BASELINE_RUN, seed=SEED,
    tag=EXPERIMENT_TAG, variants=VARIANTS, consistency_weight=CONSISTENCY_WEIGHT,
    device=DEVICE, allow_model_download=ALLOW_MODEL_DOWNLOAD)
validate_study_attempt(EVALUATION_ATTEMPT)
validate_study_attempt(REFERENCE_ATTEMPT)
workflow = load_workflow(ROOT)
reference_extent = float(workflow["extent_m"] if REFERENCE_EXTENT_M is None else REFERENCE_EXTENT_M)
reference_suite = create_reference_manifest(REFERENCES_MANIFEST, REFERENCE_IMAGES_DIR,
                                           extent_m=reference_extent, category="unlabelled")
print("Study:", plan["study_id"], "corpus:", plan["request"]["dataset_fingerprint"][:12])
print("Попытка оценки:", EVALUATION_ATTEMPT, "попытка референсов:", REFERENCE_ATTEMPT)
for name, model in plan["models"].items():
    c = model["config"]
    print(name, {"run": model["run_name"], "epochs": c["training"]["epochs"],
                 "policy": c["data"].get("appearance_policy", "legacy"),
                 "style_weight": c["training"]["style_consistency_weight"]})
print("Внешние референсы:", reference_suite["status"],
      "requested extent:", reference_extent, "m")'''),
            md(r'''## 2. Посмотреть фактическую аугментацию

Проверяем только RGB: heightmap, камера и маски остаются неизменными. Crop, rotation и случайный perspective warp здесь не применяются. Входы validation/test остаются исходными. Визуальная вариативность сама по себе ещё не доказывает устойчивость модели.'''),
            code(r'''from heightmap_image.data import ImageTerrainDataset
sample_config = next(model["config"] for name, model in plan["models"].items() if name != "baseline")
training_preview = ImageTerrainDataset(plan["dataset_dir"], split="train",
    image_size=sample_config["data"]["image_size"], augment=True, seed=SEED,
    appearance_policy="appearance_v1", return_style_pair=True)
fig, axes = plt.subplots(3, 3, figsize=(10, 9), constrained_layout=True)
for row_index in range(3):
    index = min(row_index * 7, len(training_preview) - 1)
    training_preview.set_epoch(row_index + 1)
    clean = training_preview.numpy_sample(index)
    changed = training_preview.numpy_training_sample(index)
    for ax, array, title in zip(axes[row_index],
        (clean["image"], changed["image"], changed["paired_image"]),
        ("Исходный RGB", "Train RGB", "Другой стиль той же геометрии")):
        ax.imshow(array.transpose(1, 2, 0)); ax.set_title(title); ax.set_axis_off()
plt.show()
del training_preview'''),
            md(r'''## 3. Обучить два варианта UNet

Baseline не обучается повторно. Совместимый завершённый вариант переиспользуется, незавершённый продолжается с epoch checkpoint. При изменении гиперпараметров выбери новый `EXPERIMENT_TAG`. Истории с разными consistency weights нельзя напрямую ранжировать по val loss: эта регуляризация входит в существующий validation objective; сравнение ниже использует независимые метрики высоты.'''),
            code(r'''if RUN_TRAINING:
    training_report = train_unet_study(plan)
    print("Статус:", training_report["status"])
checkpoints = study_checkpoints(plan)
print("UNet checkpoints:", list(checkpoints))'''),
            md(r'''## 4. Полный validation и проверки использования RGB

Все модели оцениваются на одинаковом полном val при `MAX_VAL_SAMPLES=None`. Дополнительная подвыборка распределяется по Terrain, view и style. Проверки сравнивают правильный RGB, RGB другого Terrain и постоянную карту из среднего **train**. Отдельно оцениваются grayscale/fog/posterize/warm palette. Test в этом цикле не используется.

Если оценка прервалась и повтор сообщает об incomplete output, поменяй только `EVALUATION_ATTEMPT`, например на `v2`, и повтори ячейку параметров и оценку (или весь notebook). Новый каталог оценки не затронет training runs; прежние частичные файлы сохраняются. При неизменной попытке завершённые проверенные результаты переиспользуются. Метки попыток: 1–32 латинские буквы/цифры/`_`/`-`, первый символ — буква или цифра.'''),
            code(r'''evaluation = evaluate_unet_study(plan, device=DEVICE, max_samples=MAX_VAL_SAMPLES,
    diagnostic_samples=DIAGNOSTIC_SAMPLES, seed=101, save_predictions=3,
    run_controls=RUN_CONTROLS, run_domain=RUN_DOMAIN, attempt=EVALUATION_ATTEMPT)
for name, item in evaluation["models"].items():
    print(name, {"mae_m": item["metrics"]["mae_m"], "rmse_m": item["metrics"]["rmse_m"],
                 "coverage": item["breakdown"]["coverage"]})
    if item["controls"]:
        print("  controls RMSE:", {key: value["rmse_m"] for key, value in item["controls"]["metrics"].items()})
plot_unet_study(evaluation)
plt.show()
print("Лучший по clean val:", evaluation["best_by_clean_val_rmse"])
print("Отчёт:", evaluation["output_dir"])'''),
            md(r'''## 5. Собственные фотографии и стилизованные референсы

Каждая модель получает одно и то же изображение и заданный физический extent. Сохраняются оригинал, фактический model input, NPY, Unity RAW, metadata и сравнительное изображение с общей шкалой высот. Для этих картинок нет эталонных высот, поэтому MAE/RMSE и автоматический победитель не вычисляются.

Смотри на крупную композицию, расположение возвышенностей/впадин, береговую линию, пригодность формы для дальнейшего редактирования и стабильность при смене оформления. Наличие леса, озера и воды на RGB не означает, что модель автоматически создаст эти объекты в Unity.

Если inference или экспорт референсов прервался, поменяй только `REFERENCE_ATTEMPT` на новую метку и повтори ячейку параметров и этот этап. `EXPERIMENT_TAG` и `EVALUATION_ATTEMPT` менять не требуется: модели и validation сохраняются, частичные reference outputs остаются в предыдущем каталоге.'''),
            code(r'''reference_output = reference_attempt_root(plan, attempt=REFERENCE_ATTEMPT)
reference_report = compare_unet_references(checkpoints, REFERENCES_MANIFEST,
    reference_output, device=DEVICE, seed=SEED, unity_resolution=UNITY_RESOLUTION)
print("Внешняя проверка:", reference_report["status"])
if reference_report["status"] == "complete":
    from IPython.display import display, Image as DisplayImage
    for item in reference_report["previews"][:6]:
        display(DisplayImage(filename=str(Path(reference_report["output_dir"]) / item["figure_path"])))
    print("Все результаты:", reference_report["output_dir"])
    print("Шаблон ручной оценки:",
          (Path(reference_report["output_dir"]) / reference_report["review_template_path"]).resolve())
else:
    print("Добавь изображения в data/references/images/ и повтори preflight и эту ячейку; обучение переиспользуется.")'''),
            md(r'''## 6. Сохранить результат для разбора

Сохрани notebook, затем выполни последнюю ячейку. Архив включает конфиги/истории, CSV/JSON, небольшие prediction NPZ и сравнительные PNG, но не веса. Он создаётся локально и никуда автоматически не отправляется. Внешние изображения и результаты попадают в архив в пределах лимитов collector; просматривай состав перед отправкой.

Прислать: архив и 2–3 референса, где сравнение особенно удачное или неудачное. Выбор по clean val — лишь один критерий; adoption нового checkpoint выполняется после разбора качества и внешних примеров. Активный baseline этим notebook не подменяется.'''),
            code(r'''import subprocess
command = [sys.executable, str(ROOT / "scripts/collect_run_report.py")]
if INCLUDE_VISUALS_IN_REPORT:
    command.append("--include-visuals")
subprocess.run(command, cwd=ROOT, check=True)
print("Сохрани этот notebook с выводами. Новые архивы находятся в outputs/run_reports/.")'''),
        ],
        'geometry_detail': geometry_detail_cells(),
        'island_generalization': island_generalization_cells(),
        'paired_views': paired_view_cells(),
    }


def geometry_detail_cells():
    return [
        md(r'''# 08 · UNet: формы островов и детализация 64 → 128 → 256

**Вход:** окружение проекта и сохранённый профиль из 00; предыдущие результаты могут использоваться как справочный baseline. **Результат:** новые корпуса, контролируемая матрица UNet, фиксированный validation с известной геометрией, внешние референсы и Unity-экспорт.

Для готового pilot можно сразу выполнить этот notebook. Пять основных вариантов последовательно проверяют новый генератор, разрешение heightmap и плотность RGB-токенов. Все новые модели используют appearance augmentation и consistency=0. Улучшение качества устанавливается измерениями после запуска.

В pilot исходный рельеф действительно создаётся на 256×256. Карты 64/128 получаются из него при неизменных RGB и камерах. Старые данные и активный checkpoint сохраняются в прежнем workflow. Первый Run All включает CPU-рендер и пять обучений; это полноценный исследовательский запуск, который может занять часы. Повторный запуск проверяет кеш и продолжает незавершённое обучение.'''),
        bootstrap("geometry_detail"),
        md(r'''## 1. Параметры

`PROFILE=None` читает существующий профиль. Pilot: 300 обучающих/validation/test геометрий на каждый из двух генераторов, 4 ракурса × 3 стиля, 30 эпох. Отдельный benchmark содержит 30 validation-островов, полученных из другого seed; его служебная train-нормализация не применяется к прогнозам моделей. Smoke использует маленькие сети и сетки 16/32/64 для проверки соединения компонентов.

`legacy` — новый контроль с прежними формами/камерами, но тем же числом геометрий, аугментациями и бюджетом, что у остальных новых вариантов. `geometry` меняет данные; `detail` увеличивает цель до128; `tokens` сохраняет128 и увеличивает сетку токенов до16×16; `ultra` увеличивает цель до256. `losses` — дополнительная, выключенная по умолчанию абляция функции потерь.

Для короткого прохода можно задать `VARIANTS=("geometry", "detail")`. Для полноценного сравнения оставь пять вариантов. Изменение рецепта создаёт отдельные идентификаторы; менять epochs в существующем checkpoint для resume не нужно.'''),
        code(r'''PROFILE = None                    # None: профиль существующего проекта; либо smoke/pilot/full
EXPERIMENT_TAG = "v1"
SEED = 42                         # инициализация/обучение модели
DATA_SEED = 1042                  # новые train/val/test геометрии
BENCHMARK_SEED = 2042             # независимые геометрии общего benchmark
TERRAIN_COUNT = None              # pilot:300, smoke:12
BENCHMARK_TERRAIN_COUNT = None    # pilot:32 = 1 служебный train + 30 val + 1 test
VIEWS = None                      # pilot:4, smoke:2
EPOCHS = None                     # pilot:30, smoke:1
IMAGE_SIZE = None                 # pilot:224; full:448; DINO требует кратность14
VARIANTS = ("legacy", "geometry", "detail", "tokens", "ultra")
INCLUDE_DETAIL_LOSS = False       # добавляет отдельный вариант losses, не меняет основные
CPU_RENDER_WORKERS = 2            # 1–4 процесса; одинаковые данные при любом значении
DEVICE = "auto"
ALLOW_MODEL_DOWNLOAD = False      # использует ранее закэшированный DINOv2-S
ENCODER_LOCAL_REPO = None         # при None наследуется совместимый offline-путь baseline
ENCODER_WEIGHTS_PATH = None
RUN_TRAINING = True
INCLUDE_PREVIOUS_BASELINE = True
INCLUDE_LEGACY_VALIDATION = True
EVALUATION_ATTEMPT = "v1"          # после прерванной оценки: новая метка, например v2
REFERENCE_ATTEMPT = "v1"
REFERENCES_MANIFEST = ROOT / "data/references/manifest.json"
REFERENCE_IMAGES_DIR = ROOT / "data/references/images"
INCLUDE_VISUALS_IN_REPORT = True''', tags=['parameters']),
        code(r'''from heightmap_image.geometry_detail_study import (
    plan_geometry_detail_study, describe_geometry_detail_study, preflight_geometry_detail_study,
    prepare_geometry_detail_study, plot_geometry_detail_targets, train_geometry_detail_study,
    geometry_detail_checkpoints, evaluate_geometry_detail_study, geometry_detail_reference_root,
)
from heightmap_image.references import create_reference_manifest, compare_unet_references
from heightmap_image.plots import set_plot_style
import matplotlib.pyplot as plt
set_plot_style()
chosen_variants = tuple(VARIANTS)
if INCLUDE_DETAIL_LOSS and "losses" not in chosen_variants:
    chosen_variants += ("losses",)
plan = plan_geometry_detail_study(ROOT, profile=PROFILE, tag=EXPERIMENT_TAG, seed=SEED,
    data_seed=DATA_SEED, benchmark_seed=BENCHMARK_SEED, terrain_count=TERRAIN_COUNT,
    benchmark_terrain_count=BENCHMARK_TERRAIN_COUNT, views=VIEWS, epochs=EPOCHS,
    image_size=IMAGE_SIZE, variants=chosen_variants, device=DEVICE,
    allow_model_download=ALLOW_MODEL_DOWNLOAD, encoder_local_repo=ENCODER_LOCAL_REPO,
    encoder_weights_path=ENCODER_WEIGHTS_PATH, include_previous_baseline=INCLUDE_PREVIOUS_BASELINE,
    include_legacy_validation=INCLUDE_LEGACY_VALIDATION)
preflight = preflight_geometry_detail_study(plan, require_training=True)
print("Предварительная проверка:", preflight)
for row in describe_geometry_detail_study(plan):
    print(row)
print("Исторические модели:", list(plan["historical"]))
print("Каталог исследования:", plan["study_dir"])
reference_suite = create_reference_manifest(REFERENCES_MANIFEST, REFERENCE_IMAGES_DIR,
    extent_m=plan["request"]["data_spec"]["extent_m"], category="unlabelled")
print("Внешние референсы:", reference_suite["status"])'''),
        md(r'''## 2. Проверить геометрию до дорогого рендера

Шесть типов береговой линии сочетаются с островами, горными хребтами, озёрами, плато и каньонами. На рисунке — истинные карты генератора, не предсказания UNet. Уровень воды задан в метрах. Картина ниже позволяет проверить, появились ли нужные бухты и полуострова до обучения.'''),
        code(r'''from heightmap_image.terrain_shapes import plot_island_gallery
report_dir = Path(plan["report_dir"])
report_dir.mkdir(parents=True, exist_ok=True)
plot_island_gallery(size=plan["request"]["data_spec"]["master_height_size"],
    seed=DATA_SEED, extent_m=plan["request"]["data_spec"]["extent_m"],
    output_path=report_dir / "geometry_preview.png")
plt.show()'''),
        md(r'''## 3. Создать нативные корпуса и производные разрешения

Рендер использует одну геометрию глубины/видимости для разных стилей одного ракурса. Несколько CPU-процессов вычисляют независимые виды; запись и порядок примеров остаются детерминированными. Частичный корпус продолжается по проверенным progress-записям.

Пониженные цели сохраняют оригинальные RGB и камеры побайтно. Высоты ресемплируются в той же мировой системе координат, видимость проверяется относительно нативной поверхности. Нормализация каждой обучающей цели оценивается только по train. Benchmark фиксируется до обучения и не пересекается с train кандидатов.'''),
        code(r'''data_report = prepare_geometry_detail_study(plan, render_workers=CPU_RENDER_WORKERS)
print("Данные:", data_report["status"])
for name, item in data_report["datasets"].items():
    print(name, {"fingerprint": item["fingerprint"][:12],
                 "samples": item["audit"]["samples"], "height_size": item["audit"]["height_size"]})
for name, item in data_report["benchmarks"].items():
    print("Benchmark", name, {"RGB": item["sample_count"], "terrain": item["terrain_count"],
                               "id": item["benchmark_id"]})
fig = plot_geometry_detail_targets(plan)
fig.savefig(report_dir / "resolution_targets.png", dpi=140)
plt.show()'''),
        md(r'''## 4. Обучить UNet

Все новые варианты стартуют со свежих обучаемых весов и одинакового pretrained DINOv2-S. Для256 используется microbatch1 и accumulation8; у64/128 — microbatch2 и accumulation4. Эффективный batch остаётся8. В smoke размеры меньше. Фактические optimizer steps, время эпох и CUDA allocator peaks сохраняются в истории.

Веса дополнительных multiscale/normal losses — стартовые гипотезы. Они включаются только в варианте `losses`. Базовые абляции продолжают использовать L1 + физический gradient loss. Более высокое разрешение даёт возможность представить мелкие формы, но не гарантирует улучшения ошибки или художественного переноса.'''),
        code(r'''if RUN_TRAINING:
    training_report = train_geometry_detail_study(plan)
    print("Обучение:", training_report["status"])
    for name, item in training_report["models"].items():
        print(name, {"global_step": item["result"]["global_step"],
                     "resources": item["result"].get("resources")})
candidates = geometry_detail_checkpoints(plan)
print("Готовые кандидаты:", list(candidates))'''),
        md(r'''## 5. Оценить на общих истинных картах высот

Все кандидаты получают одинаковые RGB общего benchmark. Прогноз декодируется собственной train-нормализацией модели в метры и переводится на фиксированную сетку истинной поверхности. Интерполяция64→256 не считается восстановленной детализацией. Метрики включают RMSE, градиенты/нормали, IoU суши/воды и береговые границы в метрах. Отсутствующий берег отражается статусом и coverage.

Новый benchmark и прежний validation — отдельные suites. Исторический baseline обучался с другим бюджетом; причинные сравнения делай между новыми `legacy → geometry → detail → tokens → ultra`. Test не используется для выбора, активный checkpoint автоматически не меняется. После прерванной оценки измени только `EVALUATION_ATTEMPT`.'''),
        code(r'''from heightmap_image.geometry_benchmark import plot_geometry_comparison, plot_geometry_benchmark
evaluation = evaluate_geometry_detail_study(plan, device=DEVICE,
    attempt=EVALUATION_ATTEMPT, save_predictions=3)
for suite_name, suite in evaluation["suites"].items():
    print("Validation suite:", suite_name)
    for row in suite["comparison"]["rows"]:
        print({key: row.get(key) for key in ("candidate", "native_height_size", "rmse_m",
            "normal_error_deg", "land_iou", "water_iou", "shoreline_f1", "shoreline_mean_distance_m")})
    plot_geometry_comparison(suite["comparison"])
    plt.show()
    selected_name = "ultra" if "ultra" in suite["reports"] else next(iter(suite["reports"]))
    plot_geometry_benchmark(suite["reports"][selected_name], max_previews=3)
    plt.show()
print("Evaluation:", evaluation["status"], evaluation["output_dir"])'''),
        md(r'''## 6. Сравнить на собственных референсах и экспортировать Terrain

Референсы остаются теми же, что в07. Каждая модель экспортирует свою нативную карту в метрах и Unity RAW допустимого размера 2^n+1. Сетка257×257 для результата256×256 — формат экспорта, а не дополнительные предсказанные детали. Неполный вид берега остаётся неоднозначным входом; первым целевым режимом здесь является обзор полного острова.

Без эталонных высот для художественных картинок численный победитель не вычисляется. Смотри на бухты, полуострова, озёра и плоские участки, которые действительно видны на изображении. После прерванного экспорта измени только `REFERENCE_ATTEMPT`.'''),
        code(r'''checkpoints = {name: item["checkpoint"] for name, item in candidates.items()}
reference_report = compare_unet_references(checkpoints, REFERENCES_MANIFEST,
    geometry_detail_reference_root(plan, attempt=REFERENCE_ATTEMPT),
    device=DEVICE, seed=SEED, unity_resolution=None)
print("Референсы:", reference_report["status"])
if reference_report["status"] == "complete":
    from IPython.display import display, Image as DisplayImage
    for item in reference_report["previews"][:4]:
        display(DisplayImage(filename=str(Path(reference_report["output_dir"]) / item["figure_path"])))
    print("Результаты и Unity RAW:", reference_report["output_dir"])
else:
    print("Внешних изображений пока нет. Добавь их в data/references/images/ для отдельной проверки переноса.")'''),
        md(r'''## 7. Сохранить результат итерации

Сохрани notebook с выводами и пришли ZIP, созданный ниже. В него входят данные именно последнего geometry/detail study: план, рецепты, конфиги, histories, CSV/JSON метрик, ограниченные NPZ/PNG и внешняя галерея при включённом флаге. Сырые корпуса и веса исключены. Коллектор сообщает пропуски по размеру/числу файлов; ничего автоматически не отправляется.

При ошибке также выполни сборщик: частичные метаданные нужны для диагностики. Для фиксации результата полезны ZIP, этот notebook с выводами и указание, какие бухты/озёра на внешних сравнениях сохранились или исчезли.'''),
        code(r'''import subprocess
command = [sys.executable, str(ROOT / "scripts/collect_run_report.py"), "--geometry-detail"]
if INCLUDE_VISUALS_IN_REPORT:
    command.append("--include-visuals")
subprocess.run(command, cwd=ROOT, check=True)
print("Сохрани notebook с выводами. Архив: outputs/run_reports/.")'''),
    ]


def island_generalization_cells():
    return [
        md("""# 09 · Обобщение UNet на разных островах

Один **Run All** создаёт корпус, обучает пять моделей, сравнивает их на общей validation и собирает результаты. При готовом 08 открой этот ноутбук в прежнем kernel. Подробный протокол расположен в `docs/ISLAND_GENERALIZATION.md`. Для проверки качества нужен профиль pilot. Smoke проверяет соединение этапов на маленькой CNN."""),
        bootstrap("island_generalization"),
        code('''PROFILE = None                  # унаследовать профиль 08 или основного workflow
DEVICE = "auto"
INCLUDE_PREVIOUS = True        # присоединить готовые веса и validation этапа 08
ALLOW_MODEL_DOWNLOAD = False
ENCODER_LOCAL_REPO = None      # при переносе можно указать новый локальный checkout DINO
ENCODER_WEIGHTS_PATH = None
RENDER_WORKERS = 2             # 1–4
ATTEMPT = "v1"''', tags=["parameters"]),
        md("""## 1. Проверить окружение и условия сравнения

У всех пяти моделей одинаковые исходные RGB, seed, размер сетки и число доступных шагов. Архивные кандидаты имеют собственный бюджет и статистики нормализации."""),
        code('''from heightmap_image.island_generalization import (
    plan_island_generalization, preflight_island_generalization, prepare_island_generalization,
    train_island_generalization, evaluate_island_generalization, reference_island_generalization,
)
from html import escape
from IPython.display import HTML, Image as DisplayImage, display

def show_rows(rows, fields):
    def cell(value):
        return escape(f"{value:.4f}" if isinstance(value, float) else str(value if value is not None else "—"))
    header = "".join(f"<th>{cell(k)}</th>" for k in fields)
    body = "".join("<tr>" + "".join(f"<td>{cell(row.get(k))}</td>" for k in fields) + "</tr>" for row in rows)
    display(HTML(f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"))

plan = plan_island_generalization(ROOT, profile=PROFILE, device=DEVICE, include_previous=INCLUDE_PREVIOUS,
    allow_model_download=ALLOW_MODEL_DOWNLOAD, encoder_local_repo=ENCODER_LOCAL_REPO, encoder_weights_path=ENCODER_WEIGHTS_PATH)
print("Профиль:", plan["profile"], " / ID:", plan["study_id"])
print("Варианты:", ", ".join(plan["models"]), " / архивные:", list(plan["historical"]))
print(preflight_island_generalization(plan))'''),
        md("""## 2. Создать корпус и проверить покрытие

В pilot основной корпус содержит 600 островов. В независимом validation каждый из 48 островов имеет четыре ракурса и четыре стиля. Стиль screenprint добавлен только в диагностический корпус. В данных ниже показаны фактические статистики по островам выбранного запуска."""),
        code('''data = prepare_island_generalization(plan, render_workers=RENDER_WORKERS)
print("Нормализация высот для обучения:", data["normalization"])
print(json.dumps(data["terrain_coverage"], ensure_ascii=False, indent=2))
print("Фиксированные наборы:", list(data["benchmarks"]))'''),
        code('''import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from heightmap_image.data import load_records

source = Path(data["datasets"]["challenge"]["path"])
rows = load_records(source, "val")
near = next(r for r in rows if r["style_id"] == "natural" and r["camera"]["distance_role"] == "near")
far = next(r for r in rows if r["terrain_id"] == near["terrain_id"] and r["style_id"] == "natural"
           and r["camera"]["camera_pair_id"] == near["camera"]["camera_pair_id"] and r["camera"]["distance_role"] == "far")
assert near["height_sha256"] == far["height_sha256"]
fig, axes = plt.subplots(1, 3, figsize=(11, 3))
for ax, row, title in zip(axes[:2], [near, far], ["Близкая камера", "Дальняя камера"]):
    with Image.open(source / row["rgb_path"]) as im:
        ax.imshow(np.asarray(im))
    ax.set_title(title)
with np.load(source / near["height_path"]) as target:
    heat = axes[2].imshow(target["height_m"].squeeze(), cmap="terrain")
fig.colorbar(heat, ax=axes[2], label="м")
axes[2].set_title("Общая карта высот")
for ax in axes:
    ax.axis("off")
plt.show()'''),
        md("""## 3. Обучить пять вариантов

Mixed задаёт контроль. Styled добавляет стилизацию, fusion — промежуточные признаки, water — потери для воды. Joint объединяет оба изменения поверх styled. Для сравнения берётся EMA последней запланированной эпохи. Завершённые эпохи можно переиспользовать после перезапуска."""),
        code('''trained = train_island_generalization(plan)
print(trained["status"])
for name, entry in trained["models"].items():
    print(name, entry["result"].get("epoch"), entry["checkpoint_sha256"][:12])'''),
        md("""## 4. Сравнить качество

Ошибки в метрах, береговой F1, озёра и связь бухт с морем считаются на тех же островах для каждого кандидата. Для метрик с редкими объектами проверяй покрытие. Парные интервалы получаются повторной выборкой целых островов."""),
        code('''evaluation = evaluate_island_generalization(plan, attempt=ATTEMPT, device=DEVICE)
summary = evaluation["summary"]
rows = [{**r, "lake_n": r["coverage"]["lake_recall"]["terrains"]} for r in summary["rows"]]
show_rows(rows, ["suite", "candidate", "terrain_count", "rmse_m", "shoreline_f1", "land_fraction_bias",
                 "lake_recall", "lake_precision", "lake_n", "bay_ocean_recall"])
show_rows([r for r in summary["paired"] if r["metric"] in ("rmse_m", "shoreline_f1", "lake_recall")],
          ["suite", "contrast", "metric", "delta", "ci95", "terrain_count"])'''),
        code('''show_rows([r for r in summary["camera_pairs"] if r["pair_count"]],
          ["suite", "candidate", "pair_count", "terrain_count", "far_minus_near", "mean_absolute_drift"])
style_rows = [r for r in summary["breakdown"] if r["suite"] == "crossed" and r["field"] == "style_id"
              and r["value"] in ("natural", "screenprint")]
show_rows(style_rows, ["candidate", "value", "terrain_count", "rmse_m", "shoreline_f1", "land_fraction_bias"])'''),
        md("""## 5. Проверить свои изображения и сохранить результаты

Положи игровые RGB в `data/references/images/` перед запуском. Галерея помогает вручную оценить положение хребта, форму озера и выход бухты. Последняя ячейка положит ZIP с отчётом и изображениями сравнений в `outputs/run_reports/`."""),
        code('''refs = reference_island_generalization(plan, attempt=ATTEMPT, device=DEVICE)
print(refs["status"])
for row in refs.get("previews", [])[:4]:
    display(DisplayImage(filename=str(Path(refs["output_dir"]) / row["figure_path"])))'''),
        code('''import subprocess
subprocess.run([sys.executable, str(ROOT / "scripts/collect_run_report.py"), "--island-generalization",
                "--include-visuals"], cwd=ROOT, check=True)
print("Для разбора результата сохрани этот ноутбук с выводами и ZIP из outputs/run_reports/.")'''),
    ]


def paired_view_cells():
    return [
        md("""# 10 · Один остров с разных ракурсов

Проверим, помогает ли согласование двух предсказаний сохранить берег и озеро, когда камера отдаляется и меняется стиль. Достаточно **Run All** в окружении завершённого этапа 09. По окончании появятся две модели, сравнение с исходной joint09 и архив для разбора. Протокол и формулы находятся в `docs/PAIRED_VIEWS.md`."""),
        bootstrap("paired_views"),
        md("""## 1. Выбрать исходный эксперимент

По умолчанию используется завершённый 09 из `runs/island_generalization/latest.json`. Его веса, корпус и frozen validation должны оставаться в проекте. Если указатель уже сменился, задай путь к нужной папке 09 с plan.json и study.json."""),
        code('''PARENT_STUDY_DIR = None
DEVICE = "auto"
LOCAL_DINO_REPO = None   # путь к локальному DINO checkout после переноса окружения
EPOCHS = None           # бюджет по профилю родителя
CONSISTENCY_WEIGHT = 0.15
ATTEMPT = "v1"
from heightmap_image.paired_study import plan_paired_study, train_paired_study
from heightmap_image.paired_evaluation import evaluate_paired_study

plan = plan_paired_study(ROOT, parent_study_dir=PARENT_STUDY_DIR, epochs=EPOCHS,
    device=DEVICE, consistency_weight=CONSISTENCY_WEIGHT, local_dino_repo=LOCAL_DINO_REPO)
print("Профиль", plan["profile"], "· study", plan["study_id"])
print("Начальные веса", plan["parent_checkpoint_sha256"])
print("Замороженные выборки", list(plan["benchmarks"]))'''),
        md("""## 2. Сравнить две стратегии обучения

Control и paired получают один начальный checkpoint, одинаковые пары изображений и целевые карты. У paired появляется дополнительный штраф за различие предсказаний двух видов. Каждая обученная модель по-прежнему умеет принимать один RGB."""),
        code('''trained = train_paired_study(plan)
print(trained["status"])
for name, model in trained["models"].items():
    print(name, model["checkpoint_sha256"], model["checkpoint"])'''),
        md("""## 3. Измерить качество на общих островах

В pilot отложенный экранный растр screenprint отсутствует в train. Smoke использует знакомый toon для быстрой проверки кода. Сводная таблица охватывает также старые validation-наборы, если они записаны в 09."""),
        code('''from IPython.display import Markdown, display

evaluation = evaluate_paired_study(plan, device=DEVICE, attempt=ATTEMPT)
summary = evaluation["summary"]
models = summary["models"]
def table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    def render(value):
        if value is None:
            return "—"
        return f"{value:.3f}" if isinstance(value, float) else str(value)
    display(Markdown("\\n".join("| " + " | ".join(map(render, line)) + " |" for line in lines)))

table(["Выборка", "Модель", "Островов", "RMSE, м", "F1 берега", "Recall озёр"],
      [[row[k] for k in ("suite", "candidate", "terrain_count", "rmse_m", "shoreline_f1", "lake_recall")]
       for row in evaluation["suites"]])
print("Стиль для проверки", summary["challenge_style"])
table(["Модель", "Стиль", "Дистанция", "F1 берега", "RMSE, м"],
      [[r["candidate"], r["style"], r["distance"], r["shoreline_f1"], r["rmse_m"]]
       for r in summary["by_style_distance"] if r["style"] in ("natural", summary["challenge_style"])])
table(["Модель", "RGB", "Пар в этом стиле", "Дрейф far − near, п.п.", "Ложные озёра", "Острова с озером"],
      [[name, r["view_count"], r["challenge_pair_count"], r["challenge_drift_pp"], r["false_lake_count"],
        r["lake_terrain_count"]] for name, r in models.items()])'''),
        md("""## 4. Прочитать эффекты и ограничения

Сравни paired прежде всего с control. Это эффект дополнительного штрафа при одинаковом бюджете. Сравнение с joint09 показывает общую пользу дообучения. Для F1 и полноты озёр положительный знак означает улучшение, для RMSE и среднего абсолютного дрейфа преимущество даёт снижение."""),
        code('''import matplotlib.pyplot as plt

fields = [("challenge_far_f1", "Берег вдали · " + summary["challenge_style"], "F1"),
          ("challenge_absolute_drift_pp", "Средний |дрейф площади|", "п.п."),
          ("natural_f1", "Берег · natural", "F1")]
fig, axes = plt.subplots(1, len(fields), figsize=(11, 3.4), layout="constrained")
for ax, (metric, title, units) in zip(axes, fields):
    ax.bar(models.keys(), [row[metric] for row in models.values()], color=["#697681", "#929bc0", "#137a6c"])
    ax.set(title=title, ylabel=units)
    if units == "F1":
        ax.set_ylim(0, 1)
plt.show()

effect_rows = []
for baseline, metrics in summary["paired_minus"].items():
    for key, item in metrics.items():
        ci = item["ci95"]
        effect_rows.append([baseline, key, item["delta"], f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else None,
                            item["terrain_count"]])
table(["paired минус", "Метрика", "Δ", "95% bootstrap", "Островов"], effect_rows)
print("Решение по validation", summary["decision"])
print("Невыполненные критерии", [k for k, ok in summary["checks"].items() if not ok])'''),
        md("""## 5. Собрать результат

В архив войдут протокол, таблицы по каждому RGB, ограниченные примеры предсказаний и контрольные суммы. Сохрани ноутбук с выводами и передай его вместе с этим ZIP для интерпретации. Для ручной проверки в веб-интерфейсе путь к каждой модели напечатан на шаге 2."""),
        code('''import subprocess
bundle = subprocess.run([sys.executable, str(ROOT / "scripts/collect_run_report.py"),
    "--paired-study", plan["study_dir"], "--paired-attempt", ATTEMPT, "--include-visuals"],
    cwd=ROOT, check=True, capture_output=True, text=True)
print(json.loads(bundle.stdout)["archive"])'''),
    ]


def build_notebooks(root=ROOT):
    root = Path(root).resolve()
    specifications = authored_cells()
    steps = ordered_steps(root)
    if set(specifications) != {step["id"] for step in steps}:
        raise ValueError("Authored notebooks and workflow registry disagree")
    paths = []
    # Resolve every location before writing: duplicate IDs must fail before any mutation.
    targets = {step["id"]: notebook_path(root, step["id"], must_exist=False) for step in steps}
    for step in steps:
        step_id = step["id"]
        cells = specifications[step_id]
        for index, cell in enumerate(cells):
            cell.id = hashlib.sha256(f"{step_id}:{index}:{cell.cell_type}:{cell.source}".encode()).hexdigest()[:16]
        notebook = nbf.v4.new_notebook(cells=cells)
        notebook.metadata.update(
            kernelspec={"display_name": "Python 3", "language": "python", "name": "python3"},
            language_info={"name": "python", "version": "3.12"},
            heightmap={"step_id": step_id, "workflow": "image_terrain", "schema_version": 1},
        )
        nbf.validate(notebook)
        path = targets[step_id]
        path.parent.mkdir(parents=True, exist_ok=True)
        nbf.write(notebook, path)
        paths.append(path)
        print(path.relative_to(root))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    build_notebooks(args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
