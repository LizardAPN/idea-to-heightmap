# idea-to-heightmap

**Перспективное изображение → численная карта высот → Unity Terrain.** Активное направление — UNet и перенос на фотографии и стилизованные изображения. Проект содержит генератор обучающих пар, воспроизводимое обучение, оценку и экспорт 16-bit RAW. DDPM, LDM и DiT сохранены в коде и существующих результатах; новые запуски по умолчанию используют только UNet.

## Один последовательный маршрут

Первый baseline проходит **00 → 01 → 02 → 03 → 04 → 05 → 06** в kernel окружения проекта. Для уже обученного baseline следующий цикл — **07_refine_unet**: повторять подготовку корпуса и обучение контрольной модели не требуется. Настройки корпуса задаются в 00, каждый этап проверяет свои входы. В реестре восемь notebooks, 00–07.

| Шаг | Ноутбук | Вход → результат |
|---|---|---|
| 00 | [Окружение и план](notebooks/00_environment.ipynb) | Python kernel и параметры → проверка среды, сохранённый план |
| 01 | [Исходные DEM](notebooks/01_prepare_dem.ipynb) | GeoTIFF → проверенные DTM-патчи; для procedural этап явно пропускается |
| 02 | [Парный датасет](notebooks/02_build_dataset.ipynb) | Геометрии → RGB, высоты, камеры, маски, splits и аудит |
| 03 | [Геометрическая диагностика](notebooks/03_geometry_diagnostics.ipynb) | Подготовленные данные → проверка проекции, видимости и частичной heightmap |
| 04 | [Обучение](notebooks/04_train_models.ipynb) | Корпус и гиперпараметры → checkpoints, история и активный эксперимент |
| 05 | [Оценка и выбор](notebooks/05_evaluate_models.ipynb) | Активные checkpoints → общие метрики, диагностика стиля, выбранная модель |
| 06 | [Генерация и экспорт](notebooks/06_generate_terrain.ipynb) | Выбранная модель и референс → NPY, RAW, preview, параметры Unity |
| 07 | [Улучшение UNet](notebooks/07_refine_unet.ipynb) | Готовый baseline → два контролируемых варианта, полная validation и внешняя галерея |

Первый запуск использует `smoke`: 12 геометрий × 4 ракурса × 3 стиля, 144 пары. Для него не нужны исходные DEM, Unity и DINO. Маленькие сети обучаются на нескольких minibatch: это проверка всей цепочки, а не оценка качества генерации.

Для исследования выбери `PROFILE="pilot"` в **00**, затем снова пройди этапы. Для собственных DEM там же задай `SOURCE_MODE="mixed"` или `"dem"`; скачанные GeoTIFF положи в `data/raw/kartverket/{train,val,test}/{region}/`. Для настоящего рендера Terrain выбери Unity backend и уже установленный Editor. Открытие файлов ничего не запускает; **Run All выполняет указанные в них действия**, включая явно включённую установку в 00.

**Фактические проверки и ограничения:** [IMAGE_VALIDATION.md](docs/IMAGE_VALIDATION.md). Исторический CPU CI опубликованного `master` до UNet-refinement прошёл 119 RGB-тестов без пропусков, 39 DEM-тестов и семь smoke notebooks в настоящих Jupyter kernels. Эти числа не являются проверкой нового этапа 07; его актуальная валидация описана отдельно в указанном документе. Качество новых вариантов и перенос на внешние AI-референсы требуют экспериментов; прежний CPU smoke не проверял GPU, pretrained DINO или настоящий Unity Editor.

## Архитектуры

| Семейство | Выход модели | Назначение |
|---|---|---|
| `unet` | Heightmap одним проходом | Активная модель: baseline и два appearance-варианта в 07 |
| `ddpm` | Шум непосредственно в карте высот | Сохранённый pixel diffusion; дальнейшие эксперименты приостановлены |
| `ldm` | Шум в латентах TerrainVAE через U-Net | Сохранённый latent diffusion; дальнейшие эксперименты приостановлены |
| `dit` | Шум в латентах TerrainVAE через Transformer | Сохранённый Transformer; дальнейшие эксперименты приостановлены |

Все модели получают RGB и заданный физический размер участка. В pilot/full используются пространственные токены замороженного DINOv2; в smoke — небольшой обучаемый CNN. Целевые высоты, depth и истинная камера не подаются в RGB-only conditioning. Все виды и стили одного острова остаются в одном split; нормализация оценивается только по train.

04 по умолчанию обучает `FAMILIES=("unet",)`, 05 оценивает `EVALUATE_FAMILIES=("unet",)`. В 05 `MAX_EVAL_SAMPLES=None` означает весь validation для pilot/full и быстрый лимит 6 для smoke; test и дополнительные domain-проверки включаются явно. 06 использует сохранённый выбор без повторного обучения.

07 сравнивает существующий baseline с `appearance` и `appearance_consistency`. Новые варианты получают свежую инициализацию обучаемых частей по тому же seed, тот же pretrained encoder и одинаковый максимальный бюджет эпох/early stopping из baseline config. Это контролируемая абляция, а не продолжение обучения baseline. По умолчанию новые веса DINO не скачиваются. Для внешней галереи положи RGB в `data/references/images/`: notebook создаёт фиксированный manifest и сравнивает кандидатов на одинаковых входах. Study сохраняет отдельные результаты и **не меняет активную selection**. Полный протокол: [UNET_REFINEMENT.md](docs/UNET_REFINEMENT.md).

## Где находится логика

| Путь | Ответственность |
|---|---|
| `notebooks/workflow.json` | Единственный реестр порядка, ID, зависимостей и исходных путей этапов |
| `src/heightmap_image/` | RGB-датасет, rendering, модели, обучение, оценка, inference, workflow и реестр |
| `src/heightmap_data/` | Подготовка GeoTIFF/DEM, географические splits и аудит |
| `src/heightmap_ml/` | Общие компоненты высотных моделей и отдельные эксперименты по крупной форме |
| `configs/image/` | 12 конфигураций: четыре модели × smoke/pilot/full |
| `data/references/` | Инструкция и example manifest; собственные изображения и рабочий manifest остаются локальными |
| `unity/TerrainDataset/` | Отдельный проект для автоматического Terrain-рендера |
| `tests/`, `scripts/` | Проверки контрактов и CLI того же API |

Параметры и результаты разделены: `runs/image_plan.json` хранит выбранный рецепт, `runs/image_workflow.json` — подготовленный корпус, завершённые эксперименты и проверенный выбор модели. Внутренние пути сохраняются относительно репозитория. При смене корпуса или активного эксперимента прежний выбор модели не используется.

Ноутбуки имеют постоянный `metadata.heightmap.step_id`. Их можно перемещать **внутри `notebooks/`**: сборщик, validator и навигация находят реальные пути по ID. Два экземпляра одного этапа дают явную ошибку. Правила переноса и соответствие старых имён: [NOTEBOOK_MIGRATION.md](docs/NOTEBOOK_MIGRATION.md).

## Документация

- [LOCAL_RUN_GUIDE.md](docs/LOCAL_RUN_GUIDE.md) — что запустить после получения PR, критерии успешного smoke и как собрать один архив для проверки результата.
- [UNET_REFINEMENT.md](docs/UNET_REFINEMENT.md) — следующий цикл готового baseline: appearance, consistency, controls и внешние референсы.
- [IMAGE_WORKFLOW.md](docs/IMAGE_WORKFLOW.md) — запуск, параметры каждого этапа, данные, повторные эксперименты и экспорт.
- [PROJECT_ARCHITECTURE.md](docs/PROJECT_ARCHITECTURE.md) — связи пакетов, контракты этапов и актуальность состояния.
- [IMAGE_ARCHITECTURES.md](docs/IMAGE_ARCHITECTURES.md) — архитектуры сетей, лоссы, инициализация, VAE, DDIM, EMA и ограничения.
- [UNITY_DATASET.md](docs/UNITY_DATASET.md) — Unity Editor, Windows/WSL, depth, masks и сетка Terrain.
- [IMAGE_VALIDATION.md](docs/IMAGE_VALIDATION.md) — какие проверки действительно выполнены.

## Проверки и CLI

```bash
python scripts/validate_image_notebooks.py
python scripts/test_image_pipeline.py
python scripts/validate_image_notebooks.py --execute
python scripts/image_pipeline.py status
```

Первый вызов проверяет структуру и синтаксис восьми зарегистрированных notebooks. Второй требует все численные проверки; отсутствие Torch даёт exit 2. Третий запускает зарегистрированный smoke-маршрут в настоящих Jupyter kernels текущего Python с заранее установленными зависимостями. Фактически выполненные проверки перечислены в IMAGE_VALIDATION. Последний вызов показывает готовность основного workflow без обучения; отдельный study 07 хранит собственные receipts. Проверки не устанавливают пакеты автоматически.

## Отдельные baseline и архив

Эксперименты по **крупной форме и опорным высотам** находятся в [notebooks/baselines/](notebooks/baselines/README.md). Они используют `heightmap_ml` и `configs/experiments/`; описание — [TRAINING.md](docs/TRAINING.md) и [ARCHITECTURES.md](docs/ARCHITECTURES.md). Они не являются обязательными шагами RGB-маршрута.

Предыдущий Copernicus EDA сохранён в [notebooks/archive/](notebooks/archive/README.md), вместе с исходным download pipeline и [описанием данных](docs/DATASET.md). Старые CSV/Random Forest модули `src/models`, `src/api` и соответствующие конфиги сохранены как исходный шаблон и не входят в новый маршрут.

Данные, пользовательские изображения, веса, runs и outputs исключены из Git. Heightmap описывает одну высоту на X/Z: навесы, пещеры, вода, растительность и игровая логика требуют других слоёв проекта.
