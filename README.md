# idea-to-heightmap

Управляемая генерация карт высот для Unity. В репозитории реализованы подготовка локальных **Kartverket DTM GeoTIFF**, четыре модели на PyTorch, обучение, оценка, генерация и экспорт 16-bit RAW.

**Текущий статус: экспериментальный код, draft до проверки обучения.** Реальные данные Høydedata и обученные веса пока отсутствуют. Подготовка данных проверена на синтетических GeoTIFF через GDAL; PyTorch в среде подготовки PR отсутствовал, поэтому forward/backward и генерация нейросетями ещё не выполнялись. Полный статус и воспроизводимые проверки: [docs/TRAINING_VALIDATION.md](docs/TRAINING_VALIDATION.md).

Текущие модели получают **крупную форму рельефа и опорные высоты**, а возвращают подробную карту высот. Фотоэнкодер, пары «фотография → DEM» и text-to-terrain требуют отдельного этапа. Условия обучения процедурно строятся из известных DEM; качество на пользовательских рисунках необходимо проверять отдельно.

## С чего начать

1. Подготовить одно Python-окружение для CLI и ноутбуков.
2. Проверить модели на маленьком синтетическом наборе командой `smoke_heightmap.py`.
3. Разместить скачанные DTM GeoTIFF в папках регионов и пройти notebook 02.
4. Начать с U-Net в notebook 03, затем обучать остальные семейства.
5. Сравнить результаты в физических единицах и экспортировать карту в notebook 04.

### Окружение

Python 3.12+; для обучения нужен PyTorch `>=2.7,<3`. Выберите CPU/CUDA-сборку через [официальную страницу PyTorch](https://pytorch.org/get-started/locally/), совместимую с вашей GPU и драйвером. Затем **в выбранном окружении**:

```bash
python -m pip install -e ".[geo,train,notebook]"
python scripts/check_environment.py --mode all
python scripts/test_training.py
python scripts/smoke_heightmap.py --output runs/smoke
```

Это команды для явной установки и запуска пользователем. Скрипты и ноутбуки сами пакеты не устанавливают. Для существующего GDAL-окружения extra `geo` можно опустить; иначе он устанавливает Rasterio. `check_environment.py --require-cuda` дополнительно требует успешной операции на CUDA. Строгий `test_training.py` возвращает ошибку, если обязательные проверки пропущены.

Smoke использует отдельные синтетические карты 32×32 и маленькие версии всех четырёх сетей. Он проверяет обучение, сохранение/чтение checkpoint, оценку, генерацию, экспорт и resume. Это проверка соединения кода, не оценка качества природного рельефа. Для повторного smoke выберите новый пустой output.

Подробная установка, kernel и команды: [docs/TRAINING.md](docs/TRAINING.md).

### Куда положить скачанные данные

```text
data/raw/kartverket/
  train/region_train_a/*.tif
  train/region_train_b/*.tif
  val/region_val_a/*.tif
  test/region_test_a/*.tif
```

Нужен численный **DTM / terrengmodell, GeoTIFF, высоты в метрах**. Один регион относится только к одному split. Соседние тайлы помещаются в одну папку региона; для val/test выбираются географически отдельные территории. Внутри региона нужны одна исходная CRS и общая пиксельная сетка. До нарезки создаётся виртуальная мозаика, поэтому патч может пересекать швы исходных файлов.

В `configs/kartverket.yaml` проверьте вертикальный датум и атрибуцию выбранного экспорта. Шаблон `NN2000` — декларация, а не автоматически измеренное свойство. Если экспорт содержит конкретную реализацию, укажите её точно.

```bash
python scripts/prepare_local_data.py --config configs/kartverket.yaml --inspect
python scripts/prepare_local_data.py --config configs/kartverket.yaml
python -m jupyter lab notebooks/02_kartverket_prepare.ipynb
```

По умолчанию: `EPSG:25833`, шаг **4 м**, патч **256×256**, stride 256, footprint **1024×1024 м**. Между регионами разных split проверяется буфер 1024 м. Нормализация рассчитывается только по принятым train-пикселям. Сохраняются высоты в метрах, маски, геопривязка и SHA-256.

Нужны области хотя бы в несколько километров: одиночный исходный тайл 1×1 км меньше целевого патча. Полностью невалидные и неполные окна не дополняются выдуманными высотами. Default-фильтр `min_relief_m: 1.0` убирает почти плоские патчи, включая одинаковое нулевое море; он также исключает почти плоскую сушу и озёра, что следует учитывать при анализе выборки.

Исходники не перезаписываются. Повторная подготовка проверяет checksum; `--force` пересобирает производные данные с сохранением прежнего каталога в backup. Подробный контракт, ограничения и лицензия: [docs/KARTVERKET.md](docs/KARTVERKET.md).

## Четыре модели

| Семейство | Код | Роль в эксперименте |
|---|---|---|
| U-Net | `models/unet.py:UNetRegressor` | Детерминированная исходная модель: остаток к крупной форме, L1 и ошибка физического градиента |
| Conditional DDPM | `models/unet.py:ConditionalUNet`, `diffusion.py` | Диффузия в пространстве высот, обучение предсказанию шума, DDIM и classifier-free guidance |
| Latent diffusion | `models/vae.py`, `ConditionalUNet` | Сначала VAE со сжатием ×4, затем замороженный VAE и диффузия в латентном пространстве |
| DiT | `models/dit.py` | Диффузионный Transformer, spatial conditioning и adaLN-Zero |

Это компактные реализации для сравнения архитектур, с отдельными YAML в `configs/experiments/`. Скачивание pretrained-весов не требуется. Transformer не объявляется лучшей моделью заранее: результат зависит от объёма данных, бюджета и протокола оценки.

Общий вход содержит четыре канала: `coarse_height`, `coarse_presence`, `anchor_height`, `anchor_mask`. При размере 256 и `coarse_factor=32` крупная форма строится из сетки 8×8. Нулевое значение высоты отделено маской от неизвестного. Все модели используют одну train-нормализацию; у диффузии нет искусственного ограничения физических высот диапазоном `[-1, 1]`.

Формулы, блоки, потери, инициализация, sampling и ограничения: [docs/ARCHITECTURES.md](docs/ARCHITECTURES.md).

## Обучение и продолжение

```bash
python scripts/train_heightmap.py --config configs/experiments/unet.yaml
python scripts/train_heightmap.py --config configs/experiments/ddpm.yaml
python scripts/train_heightmap.py --config configs/experiments/ldm.yaml
python scripts/train_heightmap.py --config configs/experiments/dit.yaml
```

Запускайте семейства последовательно, начав с U-Net. YAML задаёт batch size, accumulation, learning rate, epochs, EMA, AMP, seeds и output. Для CPU можно добавить `--device cpu`; бюджет GPU и скорость пока не измерены.

В `runs/<family>/` сохраняются конфигурация, сведения об окружении, `history.csv`, `result.json` и checkpoints. В LDM стадия VAE выполняется до обучения denoiser, а latent scale оценивается только по train. Checkpoint хранит модель, EMA, optimizer, scheduler, scaler, RNG, нормализацию и fingerprints данных/конфигурации.

```bash
python scripts/train_heightmap.py --config configs/experiments/ddpm.yaml --resume runs/ddpm/checkpoints/last.pt
```

Resume выполняется с границы эпохи и требует весь каталог run, включая соответствующий best checkpoint. Изменение семантики эксперимента или данных требует нового запуска; старый checkpoint не может заменить более позднюю фазу/эпоху. Для отдельного эксперимента задайте новый `output_dir` в копии YAML.

## Оценка, свои условия и Unity

```bash
python scripts/evaluate_heightmap.py --checkpoint runs/unet/checkpoints/best.pt --data data/processed/kartverket_dtm4 --split val --output reports/training/unet_val
```

Сравнивайте **MAE/RMSE в метрах, ошибку уклона, anchors и coarse-согласованность**. При нескольких генерациях оценивается также разнообразие. Training/validation loss U-Net, VAE и diffusion имеют разный смысл и не являются общим рейтингом. Test оставляйте для итоговой оценки после выбора настроек на val.

Пример сохранения собственной крупной формы в физических метрах:

```python
from pathlib import Path
import numpy as np
from heightmap_ml.conditioning import save_condition

# Замените пример своей сеткой. NaN обозначает неизвестную область.
coarse = np.full((8, 8), 80.0, dtype=np.float32)
save_condition(Path("data/conditions/example.npz"), coarse_height_m=coarse)
```

```bash
python scripts/generate_heightmap.py --checkpoint runs/unet/checkpoints/best.pt --condition data/conditions/example.npz --output outputs/example
```

Результат: `height_m.npy`, `preview.png`, `generation.json`, `heightmap.raw` и `unity.json`. Checkpoint содержит нормализацию и физический масштаб, поэтому исходный датасет для генерации не нужен. Собственные условия и вывод проверяются на конечность значений; нет молчаливого clipping высот. Опорные высоты по умолчанию являются мягкими условиями; `--project-anchors` — отдельно отмеченная коррекция результата.

RAW имеет 16-bit unsigned little-endian формат и допустимый размер `2^n+1` (по умолчанию 256→257). `unity.json` задаёт точные параметры импорта, вертикальный диапазон и положение Terrain по Y. При 256 отсчётах с шагом 4 м расстояние между крайними центрами — **1020 м**; экспорт сохраняет именно этот размер, отдельно указывая footprint 1024 м. При генерации соседних Terrain задавайте общий вертикальный диапазон; сам код пока не обеспечивает бесшовность между независимо сгенерированными участками.

## Ноутбуки и структура

| Файл | Содержание |
|---|---|
| [02_kartverket_prepare.ipynb](notebooks/02_kartverket_prepare.ipynb) | Инвентарь GeoTIFF, подготовка, аудит, нормализация, просмотр патчей |
| [03_train_models.ipynb](notebooks/03_train_models.ipynb) | Проверка окружения/условий, выбор моделей, smoke, обучение, кривые |
| [04_evaluate_generate.ipynb](notebooks/04_evaluate_generate.ipynb) | Сравнение в метрах, свои условия, генерация и Unity-экспорт |
| [1_1_data_exploration.ipynb](notebooks/1_data_exploration/1_1_data_exploration.ipynb) | Сохранённый предыдущий пилот Copernicus DEM |

Действия в новых ноутбуках включаются явными флагами. Открытие или безопасный Run All не запускает обучение, скачивание или установку. Пока входов нет, вывод показывает отсутствующие данные/зависимости, а не выдуманные результаты.

```text
configs/kartverket.yaml        # локальные DTM и физический масштаб
configs/experiments/           # unet, ddpm, ldm, dit
src/heightmap_data/            # источники, геометрия, патчи, аудит и анализ
src/heightmap_ml/              # модели, условия, обучение, оценка, экспорт
notebooks/02_...04_...         # интерактивные этапы
scripts/                      # те же этапы через CLI
tests/test_heightmap_*.py     # инварианты и интеграционные проверки
docs/                         # математика, данные, запуск, статус проверки
```

Данные, отчёты, `runs/`, `outputs/` и веса исключены из Git. Полезные Makefile-цели: `make check`, `make test`, `make smoke`, `make data`, `make train CONFIG=configs/experiments/unet.yaml`. `make data` теперь готовит локальный Kartverket; прежний downloader доступен как `make data-copernicus`.

## Границы текущего этапа

- Патчи — фрагменты рельефа, не обязательно целые острова. Нет гарантии замкнутого берега, гидрологии, игрового маршрута или связности карты.
- Heightmap представляет одну высоту на точку плоскости; навесы/пещеры требуют другой геометрии.
- DTM и маска `height > 1 м` не дают достоверного дна озёр, моря или карты воды.
- Нужны независимые регионы и анализ покрытия. Множество соседних патчей не заменяет географическое разнообразие.
- Качество, потребление VRAM, время обучения и перенос на пользовательские условия ещё не измерены. Четыре сети пока являются экспериментальными кандидатами.

## Предыдущий пилот и исходный шаблон

Copernicus DEM сохранён отдельно: `configs/data.yaml`, `scripts/data_pipeline.py`, [docs/DATASET.md](docs/DATASET.md), [data/SOURCES.md](data/SOURCES.md). В предыдущем пилоте получено 286 патчей 128×128 при 30 м: train 51, val 68, test 167. Это DSM с другим масштабом и вертикальным датумом; его нельзя просто смешать с Kartverket4.

```bash
python scripts/data_pipeline.py all --config configs/data.yaml
python scripts/test_data_pipeline.py
```

Старые `src/models/`, `src/api/`, `params.yaml`, `configs/config.yaml` относятся к исходному CSV/Random Forest шаблону. Они сохранены, но не используются новыми моделями. Исходный README: [docs/legacy/README_template.md](docs/legacy/README_template.md).
