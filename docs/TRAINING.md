# От GeoTIFF до обученной heightmap-модели

Этот документ описывает отдельный coarse/anchor baseline в `notebooks/baselines/`. Основной RGB-маршрут находится в [IMAGE_WORKFLOW.md](IMAGE_WORKFLOW.md).

## Что готово и что проверено

Репозиторий содержит локальный pipeline Kartverket, четыре экспериментальные архитектуры, общие условия, обучение с checkpoint/resume, оценку и экспорт. Ноутбуки не скачивают исходники, не устанавливают зависимости и не запускают обучение сами по себе. Действия включаются явными флагами.

Наличие кода не означает наличие обученных весов. При подготовке этого этапа PyTorch/CUDA и настоящие Kartverket GeoTIFF в рабочем окружении отсутствовали. Проверка синтаксиса, схем notebook/config и безопасного запуска с пропуском обучения не заменяет forward/backward или GPU-прогон. Числа качества, VRAM и скорости после обучения нужно получить в своём окружении и сохранить в отчётах.

Снимок проверки на 30 ноября 2026 года: **45 тестов выполнены, 16 пропущены**, поскольку PyTorch отсутствует; strict training gate не пройден. В трёх новых notebook последовательно выполнена **21 безопасная Python-ячейка** через AST-runner, не через Jupyter kernel. Реальные Høydedata не загружались, forward/backward и синтетический training smoke не выполнялись. Зависимости в этой сессии не устанавливались. Эти ограничения остаются открытыми перед переводом экспериментальной ветки из draft в готовую к использованию после runtime-проверок.

Задача текущих моделей — **условная генерация высот из крупной формы и опорных высот**. Входных фотографий, RGB-энкодера и text-to-terrain здесь ещё нет. Для обучения условия процедурно получаются из известных карт высот; отдельно требуется проверить перенос на пользовательские рисунки.

## 1. Окружение

Запускайте команды из корня репозитория. Используйте одно Python-окружение для ноутбуков, обучения и CLI; имя kernel само по себе не доказывает, что это тот же Python.

Проверка окружения без установки пакетов:

```bash
python scripts/check_environment.py --mode all
python -c "import sys; print(sys.executable); print(sys.version)"
python -c "import numpy, scipy, matplotlib, yaml; print(numpy.__version__)"
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

Для GeoTIFF нужен rasterio либо GDAL. Для интерактивной работы — Jupyter с kernel того же окружения. Для обучения — совместимая с устройством сборка PyTorch; устанавливается отдельно согласно [официальному выбору сборки](https://pytorch.org/get-started/locally/). Автоматической установки из notebook нет.

Если окружение создаётся с нуля, ниже команды для **самостоятельной явной установки**; при подготовке репозитория они не выполнялись:

```bash
python -m venv .venv
```

Активируйте его: Windows PowerShell — `.venv\Scripts\Activate.ps1`, Linux/macOS — `source .venv/bin/activate`. Сначала выберите совместимую CUDA/CPU-сборку PyTorch на официальной странице, затем установите проект и extras в это же окружение:

```bash
python -m pip install -e ".[train,geo,notebook]"
python -m ipykernel install --user --name idea-to-heightmap --display-name "Idea to Heightmap"
python -m jupyterlab
```

Extra `train` требует PyTorch `>=2.7,<3`, но сама граница версии не гарантирует поддержку вашей GPU. После установки повторите tensor probe и проверьте выбранный kernel. Для уже работающего GDAL-окружения extra `geo` можно не добавлять: pipeline допускает оба геопространственных backend.

Проверка доступной GPU и простой операции:

```python
import torch

print(torch.__version__, torch.version.cuda)
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
    probe = torch.ones(2, device="cuda")
    print((probe + 1).cpu())
else:
    print("CUDA недоступна; для функциональной проверки можно выбрать device=cpu")
```

GPU из предыдущих логов проекта имеет 16 ГБ VRAM, но бюджет конкретной архитектуры здесь не измерен. Начните с маленького batch и проверьте настоящий forward/backward. `torch.cuda.is_available()` проверяет доступность устройства, а не успешное обучение полной модели.

## 2. Расположение локальных данных

Положите выбранные Kartverket **DTM** GeoTIFF по схеме:

```text
data/raw/kartverket/
  train/region_train_a/*.tif
  val/region_val_a/*.tif
  test/region_test_a/*.tif
```

Названия регионов — ваши идентификаторы. Каждый регион относится ровно к одному split; одинаковый регион нельзя переименовать и использовать повторно как независимую выборку. Прилегающие тайлы одного региона объединяются в VRT **до перепроекции**, поэтому швы исходных 1-км файлов не обязаны быть границами примеров. Внутри региона обязательны одна исходная CRS, шаг и выравнивание пиксельной сетки; разные регионы могут иметь разные исходные метрические CRS. Подробности и требования к экспорту: [KARTVERKET.md](KARTVERKET.md).

Проверьте метаданные выбранного экспорта: тип DTM/terrain, метры, CRS, NoData, вертикальный datum, источник/атрибуцию. DTM нужен для поверхности земли; DSM может содержать растительность и здания. Само расширение `.tif` не определяет тип продукта. Маска `height > 1 м` — технический land proxy, а не достоверная карта воды. Отрицательная высота не означает измеренную батиметрию.

`configs/kartverket.yaml` по умолчанию задаёт:

| Настройка | Значение | Следствие |
|---|---:|---|
| `target_crs` | EPSG:25833 | Единая метрическая сетка; проверьте пригодность для выбранных регионов |
| `vertical_datum` | NN2000 | Объявление системы высот; вертикального преобразования pipeline не делает |
| `resolution_m` | 4 | Высота усредняется на сетку 4 м при уменьшении разрешения |
| `patch_size`, `stride` | 256, 256 | Неперекрывающиеся патчи с footprint 1024 м |
| `min_valid_fraction` | 1.0 | Полностью валидные патчи для текущего diffusion benchmark |
| `split_buffer_m` | 1024 | Пространственная проверка разделения регионов между split |
| `limits.max_patches` | null | Полный проход; целое число задаёт явный ограниченный smoke-набор |

Не смешивайте пилот CopDEM30 и Kartverket4 простым объединением файлов: отличаются физический шаг, происхождение поверхности и datum. Для отдельного эксперимента используйте отдельный processed-каталог и отдельную train-нормализацию.

## 3. Проверить и подготовить данные

Сначала inspect:

```bash
python scripts/prepare_local_data.py --config configs/kartverket.yaml --inspect
```

После проверки исходников:

```bash
python scripts/prepare_local_data.py --config configs/kartverket.yaml
```

Inspect не доказывает истинность объявленного NN2000, если GeoTIFF не содержит достаточного вертикального описания. Статус «declared» означает именно объявление, а не автоматически распознанное измерение. Сверьте его с документацией экспорта.

Если metadata указывают `NN2000:2018` или `NN2000:2025`, укажите точную реализацию в `vertical_datum`; общей строки `NN2000` для таких файлов недостаточно. Pipeline проверяет противоречия, но не выполняет вертикальную трансформацию между реализациями.

Для работы из Python:

```python
from pathlib import Path
import yaml
from heightmap_data.local import inspect_local_sources, prepare_local_dataset

root = Path.cwd()
config = yaml.safe_load((root / "configs/kartverket.yaml").read_text(encoding="utf-8"))
inspection = inspect_local_sources(config, root)
summary = prepare_local_dataset(config, root, force=False)
```

Если пакет ещё не установлен в активное окружение, ноутбуки добавляют `root/src` в `sys.path`; CLI-скрипты делают это самостоятельно.

Основные артефакты:

- `data/processed/kartverket_dtm4/manifest.jsonl` — состав набора, география, hashes и split.
- `patches/*.npz` — `height_m`, `valid_mask`, land proxy, уклон и metadata.
- `normalization.json` — одна train-only нормализация для всех split.
- `summary.json`, `sources.json` — сводка принятых/отброшенных патчей и происхождение GeoTIFF.
- `reports/kartverket_dtm4/` — отчёты подготовки, когда они созданы фактическим запуском.

Повторная подготовка без `--force` проверяет совместимость существующих результатов. Для другой выборки/настроек удобнее новый processed-путь: так сохраняется происхождение предыдущего эксперимента. `--force` — явная пересборка производных данных, не способ незаметно продолжить старый training run на другой выборке.

Ноутбук [01_prepare_dem.ipynb](../notebooks/01_prepare_dem.ipynb) показывает инвентарь, manifest, нормализацию и примеры каждого split. Перед ним запусти новый 00 с SOURCE_MODE="dem" или "mixed". Для этих режимов отсутствие GeoTIFF является ошибкой входных данных; procedural явно пропускает DEM-этап.

## 4. Проверить смысл conditioning

Формат `condition` одинаков для четырёх семейств: coarse height, coarse presence, anchor height, anchor mask. Нормализованные высоты имеют общий train-scale. Маски отделяют «неизвестно» от числового нуля.

Стартовые параметры:

```yaml
conditioning:
  coarse_factor: 32
  anchor_count: 32
  coarse_dropout: 0.15
  anchor_dropout: 0.1
```

Для 256 × 256 coarse-условие строится из сетки 8 × 8. Anchors выбираются из target. Validation фиксирует условия через seed и patch id; train обновляет их с эпохой. Геометрические аугментации — согласованные повороты на 90° и отражения — меняют target и valid mask до построения подсказок.

В [baselines/01_train_height_conditioned.ipynb](../notebooks/baselines/01_train_height_conditioned.ipynb) сначала посмотрите target и все четыре канала. Если coarse по ошибке равен полному target или masks перепутаны, красивые training-loss не докажут обучение полезному генератору. Здесь pipeline намеренно даёт сильную подсказку крупной формы; это часть постановки, а не восстановление невидимой географии.

## 5. Первый функциональный прогон

Ещё до размещения реальных GeoTIFF можно выполнить отдельный интеграционный smoke на **явно синтетических** 32 × 32 картах и уменьшенных сетях:

```bash
python scripts/smoke_heightmap.py --output runs/smoke
```

Скрипт требует PyTorch и на CPU последовательно проверяет четыре training/sampling-пути, сохранение/чтение checkpoint, оценку, экспорт и resume завершённого запуска. Он не скачивает данные и не оценивает геологическое качество. Синтетический fixture сохраняется только в выбранной smoke-папке; повторный запуск требует нового пустого output. Отсутствие PyTorch завершает команду ошибкой `Smoke NOT run`, а не успешным отчётом. Это дополнительная возможность baseline notebook 01 с отдельным выключенным флагом.

Тестовый gate:

```bash
python scripts/test_training.py
```

Режим `--allow-skips` существует для ограниченной диагностики окружения без зависимости; его успех не является полным model gate. Он явно отмечает skipped проверки.

Сначала проверьте `unet`, затем остальные семейства по отдельности. В `notebooks/baselines/01_train_height_conditioned.ipynb`:

```python
SELECTED_MODELS = ["unet"]
SMOKE_RUN = True
RUN_TRAIN = True
```

Smoke-режим копирует конфигурацию, ставит одну эпоху, два train-batch, один val-batch, batch size 1 и отдельный `runs/smoke_<family>`. Для LDM сокращает также VAE-этап. Это проверка связности pipeline, сохранения checkpoint и численной конечности, а не обучение пригодной модели. Существующий run без явного resume не перезаписывается.

После smoke проверьте:

1. `history.csv` содержит конечные losses и реальные completed steps.
2. `last.pt` загружается; в LDM завершены обе стадии, если нужны inference/checkpoint `best.pt`.
3. Evaluation и generation читают checkpoint того же run и физического масштаба.
4. Высоты, ориентация, диапазон и импорт RAW соответствуют сохранённым metadata.

В `notebooks/baselines/02_evaluate_height_conditioned.ipynb` пути по умолчанию указывают на полноценные `runs/<family>`, поэтому для оценки smoke нужно явно поменять `CHECKPOINTS` на `runs/smoke_<family>/checkpoints/best.pt`. Не выдавайте smoke-результат за сравнение качества.

## 6. Запустить эксперименты

Четыре YAML-конфига:

```bash
python scripts/train_heightmap.py --config configs/experiments/unet.yaml
python scripts/train_heightmap.py --config configs/experiments/ddpm.yaml
python scripts/train_heightmap.py --config configs/experiments/ldm.yaml
python scripts/train_heightmap.py --config configs/experiments/dit.yaml
```

Команды перечислены для выбора/последовательного выполнения, не означают необходимость запускать четыре обучения одновременно на одной GPU. Notebook позволяет выбрать несколько семейств и выполнить их последовательно с теми же функциями.

Стартовые YAML задают следующие значения; это экспериментальные параметры, а не измеренная оптимальная загрузка VRAM:

| Семейство | Batch | Accumulation | Learning rate | Эпохи |
|---|---:|---:|---:|---:|
| U-Net | 8 | 1 | 2e-4 | 100 |
| DDPM | 4 | 1 | 2e-4 | 100 |
| LDM | 4 | 1 | 2e-4 | VAE 20, denoiser 100 |
| DiT | 2 | 2 | 1e-4 | 100 |

API:

```python
from pathlib import Path
from heightmap_ml.config import load_experiment
from heightmap_ml.training import train

root = Path.cwd()
config = load_experiment(root / "configs/experiments/unet.yaml")
result = train(config, root=root)
```

Для отдельного эксперимента меняйте `output_dir`. Существующий каталог с checkpoints защищён от неявного нового старта. Копия итоговой конфигурации сохраняется внутри run; не полагайтесь только на имя YAML после последующих правок.

### Как подобрать память

Начните с `batch_size=1`, `num_workers=0`; при необходимости включите AMP и увеличьте `grad_accumulation`. Эффективный batch одной GPU примерно равен их произведению, но activation memory определяется прежде всего реальным batch size. Уменьшение `num_workers` меняет загрузку CPU/RAM, а не размер model activations на GPU.

Если памяти всё ещё недостаточно, уменьшите `base_channels` для U-Net или `hidden_size`/`depth` для DiT. Изменение patch size данных меняет физическую задачу; это отдельный набор/эксперимент. Увеличение числа sampling steps повышает время inference, но не размер training batch. Измеряйте VRAM и время в своём окружении вместо предположения, что любая конфигурация помещается в 16 ГБ.

## 7. Что сохраняется и как продолжить обучение

Стандартные результаты run:

| Файл | Содержание |
|---|---|
| `config.json` | Валидированная конфигурация с defaults |
| `environment.json` | Python, NumPy, PyTorch, CUDA, устройство |
| `history.csv` | `phase, epoch, global_step, train_loss, val_loss, lr, seconds` |
| `checkpoints/last.pt` | Последняя завершённая эпоха и состояния для resume |
| `checkpoints/best.pt` | Лучший completed train-checkpoint по val objective своей модели |
| `checkpoints/vae_best.pt` | Лучший VAE-этап, только для LDM |
| `latent_normalization.json` | Train-derived latent scale, только для LDM |
| `result.json` | Итог фактически завершённого запуска |

Checkpoint включает модель, EMA, VAE при наличии, optimizer/scheduler/scaler, RNG, эпоху/шаг, config, нормализацию и fingerprint данных. Сохранение выполняется через временный файл и атомарную замену файла checkpoint.

Продолжение прерванного запуска:

```bash
python scripts/train_heightmap.py --config configs/experiments/ddpm.yaml --resume runs/ddpm/checkpoints/last.pt
```

Либо:

```python
result = train(config, root=root, resume=root / "runs/ddpm/checkpoints/last.pt")
```

Resume поддерживается на границах сохранённых эпох. При остановке в середине эпохи продолжение начинается с последней завершённой; состояние каждого minibatch не сохраняется.

**Нельзя одновременно считать запуск точным resume и менять его задачу.** Проверяются fingerprints данных и значимых параметров конфигурации, включая epochs, conditioning, architecture и schedule. Разрешены перенос processed-пути при прежнем содержимом, другое устройство и число workers. Перенос output-пути допустим при копировании всего run, включая соответствующий исторический `best.pt` или `vae_best.pt`: одного `last.pt` в пустой папке недостаточно. Это не обещание побитового совпадения между CPU/GPU или версиями PyTorch. Если нужно увеличить первоначальный бюджет эпох или поменять модель, создайте новый эксперимент; автоматического «fine-tune из произвольной архитектуры» здесь нет.

При LDM `last.pt` со стадией `vae` продолжает VAE, затем выбирает лучший VAE, вычисляет latent scale по train и начинает denoiser. `last.pt` со стадией `train` восстанавливает frozen VAE и сохранённый scale. `vae_best.pt` сам по себе не является готовой diffusion-моделью.

Возобновление старого `best.pt` в папке, где история содержит более новые эпохи, отклоняется: используйте `last.pt`. Исторический best сохраняется как best, даже если последняя эпоха хуже; он не подменяется последним checkpoint при переносе run. Checkpoints загружаются как state dict с `weights_only=True`; используйте файлы собственных/доверенных запусков.

## 8. Сравнение моделей

```bash
python scripts/evaluate_heightmap.py --checkpoint runs/unet/checkpoints/best.pt --data data/processed/kartverket_dtm4 --split val --output reports/model_comparison/unet/val
```

Для других семейств поменяйте checkpoint и output, сохраняя остальные настройки. Notebook 04 позволяет установить одно `SAMPLING_STEPS` и `MAX_SAMPLES` для выбранных моделей.

Результаты — `metrics.json` и `per_sample.csv`. Измеряйте карты после генерации в физических единицах. Noise MSE из training validation используется для выбора checkpoint внутри diffusion-семейства; она не сопоставима с L1 регрессора или objective VAE.

`coarse_rmse_m` сравнивает block averages generated/target до bilinear upsampling coarse-условия. Для проверки разнообразия diffusion укажите `--samples-per-condition 4`: `conditional_sample_std_m` станет средним пиксельным standard deviation между draws при одном условии. U-Net допускает только один draw, а при одном draw diversity возвращается как `null`. Ошибки усредняются по всем draws; выбора лучшего sample нет. Ограниченный `--max-samples` выбирает первые патчи в manifest, а не репрезентативную случайную выборку, и подходит прежде всего для проверки выполнения.

Фиксируйте:

- Один manifest, split, normalization и физический resolution.
- Одинаковую постановку условий, seed и число generated samples на условие.
- Число sampling steps, guidance и наличие/отсутствие postprocessing.
- MAE/RMSE высот, ошибку уклонов, anchors и coarse consistency.
- Для нескольких seeds — вариативность при неизменном условии; отдельно время генерации.

Для LDM сначала проверьте VAE reconstruction: потерянные на сжатии детали ограничивают итог. Для ручных подсказок отдельно проверьте отклонение от условий; evaluation на target-derived controls не подтверждает перенос на произвольные пользовательские карты.

Не подбирайте гиперпараметры по test и не выбирайте наиболее красивый test seed. После фиксации протокола выполните итоговый test-проход. Один небольшой регион в каждом split позволяет провести пилот, но не даёт уверенной оценки переноса на всю Норвегию.

## 9. Генерация по собственной крупной форме

Условие сохраняется через специальный helper, независимо от PyTorch:

```python
from pathlib import Path
import numpy as np
from heightmap_ml.conditioning import save_condition

coarse = np.full((8, 8), 120.0, dtype=np.float32)
coarse[3:5, 3:5] = 40.0
coarse[0, 0] = np.nan  # неизвестная область, а не нулевая высота
anchor_heights = np.zeros((256, 256), dtype=np.float32)
anchor_mask = np.zeros((256, 256), dtype=bool)
anchor_heights[128, 128] = 40.0
anchor_mask[128, 128] = True
path = save_condition(
    Path("data/conditions/my_terrain_v1.npz"),
    coarse_height_m=coarse,
    anchor_height_m=anchor_heights,
    anchor_mask=anchor_mask,
)
```

Это пример заданных человеком ограничений, не измеренный рельеф. `save_condition` не перезаписывает существующий файл. Anchors должны иметь полный размер checkpoint; coarse может быть меньше. Высоты задаются в метрах, не в z-score; нормализация загружается из checkpoint. Границы масштаба/datum должны соответствовать обучению.

```bash
python scripts/generate_heightmap.py --checkpoint runs/ddpm/checkpoints/best.pt --condition data/conditions/my_terrain_v1.npz --output outputs/ddpm_manual_seed7 --seed 7
```

Без `--condition` задаётся пустое условие. Такой режим имеет смысл для diffusion с обученной безусловной ветвью. Для U-Net генератор требует хотя бы coarse или anchors и отклоняет пустое условие; она остаётся детерминированной при фиксированном condition. Guidance сильнее единицы — параметр эксперимента; он не гарантирует точность anchors и может ухудшать геометрию. Для U-Net guidance не применяется.

По умолчанию модель не исправляет anchors жёсткой постпроекцией. Если включаете соответствующую опцию генератора, сообщайте это при сравнении: исправленные вручную точки не являются исходным предсказанием.

## 10. Unity и дальнейшая работа

Генератор сохраняет исходные float-высоты `height_m.npy`, `preview.png`, `heightmap.raw`, `unity.json` и параметры запуска `generation.json`. Используйте JSON именно этого экспорта: в нём фиксируются диапазон, горизонтальный размер, endian и ориентация. Нормализованный training tensor напрямую в Terrain не импортируется.

Исходные 256 samples и размер Terrain heightmap вида `2^n+1` — разные сетки. Default exporter приводит 256 к 257 через bilinear resampling; оно не добавляет измеренных деталей. Для массива размером 256 и шагом 4 м расстояние между центрами крайних samples равно 1020 м, а footprint исходного растра — 1024 м. Exporter выбирает `Terrain size X/Z=1020 м`, сохраняя span центров, и отдельно записывает footprint в metadata.

RAW — unsigned 16-bit little-endian (`Windows` byte order). Переворот строк north→south уже выполнен; `unity_flip_vertically=false`. Высота восстанавливается как `world_y = terrain_position_y_m + raw/65535 × terrain_size_y_m`. По умолчанию диапазон выбирается отдельно для карты: base=floor(min), span=max(1, ceil(max)−base). Для нескольких Terrain-тайлов задавайте единый явный диапазон через `--base-height-m` и `--terrain-height-m`, чтобы избежать разных scale и лишней квантизации между тайлами. Слишком узкий диапазон отклоняется вместо молчаливого clipping.

Сначала импортируйте один результат и сверьте известную опорную точку/ориентацию. Затем сравнивайте несколько карт. Heightmap не описывает навесы или пещеры; вода, vegetation, erosion simulation, связность острова и игровые маршруты здесь не создаются автоматически. Это отдельные слои поверх исследуемого генератора высот.

Подробные формулы, loss reduction и инициализация: [ARCHITECTURES.md](ARCHITECTURES.md). Порядок notebook и ограничения execution: [notebooks/README.md](../notebooks/README.md).
