# Согласованная архитектура проекта

Проект разделяет план эксперимента, фактические артефакты и вычислительные модули. Первый baseline проходит notebooks 00–06; следующий цикл готового baseline — 07_refine_unet. Активное направление использует UNet, а код DDPM/LDM/DiT сохранён для явных отдельных запусков. Notebook выбирает параметры, вызывает API и показывает результат; логика находится в `src/`.

## Пакеты и ответственность

| Слой | Код | Контракт |
|---|---|---|
| Реестр этапов | `notebooks/workflow.json`, `heightmap_image.notebook_registry` | Восемь этапов 00–07: порядок, постоянные IDs, зависимости и реальные пути |
| План и состояние | `heightmap_image.workflow` | Параметры корпуса, актуальность данных, активные checkpoints, selection |
| Геоданные | `heightmap_data` | GeoTIFF, CRS/масштаб/nodata, splits по регионам, аудит |
| Парные данные | `synthetic`, `rendering`, `geometry`, `data`, `unity` | Численная геометрия → согласованные RGB/heightmap/depth/masks |
| Модели | `encoders`, `models`, `diffusion` | RGB + extent → регрессия или условная генерация heightmap |
| Обучение | `training` | Loss, оптимизация, VAE, EMA, checkpoints, продолжение |
| Внешний вид train RGB | `appearance`, `data` | Детерминированные geometry-preserving transforms и пары одного Terrain/камеры |
| Проверка качества | `metrics`, `evaluation`, `domain_eval`, `unet_evaluation` | Метрики в метрах, view/style breakdown, корректный/неверный RGB и train-mean controls |
| UNet study | `unet_study` | Baseline и два контролируемых варианта; самостоятельные receipts без смены active selection |
| Внешние референсы | `references` | Папка RGB → фиксированный manifest → сопоставимые прогнозы и шаблон ручного обзора |
| Inference и экспорт | `inference`, общий `heightmap_ml.export` | Проверенный checkpoint + RGB → NPY/RAW/metadata |
| Интерфейсы | notebooks, `__main__`, `cli_paths` | Вызов того же API, пути от корня проекта |

`heightmap_ml` также содержит самостоятельный coarse/anchor baseline и общие компоненты VAE/noise/export, используемые RGB-моделями. Это осознанная зависимость, а не второй набор настроек текущего notebook pipeline. Старый CSV/Random Forest шаблон остаётся отдельно и не импортируется основным RGB-маршрутом.

## Поток артефактов

| Этап | Что читает | Что публикует локально |
|---|---|---|
| 00 | Параметры пользователя и Python kernel | `runs/image_plan.json` |
| 01 | План и DEM config | Prepared DEM для mixed/dem; procedural проходит без DEM |
| 02 | План и выбранные источники | Парный corpus, audit, fingerprint и привязку к плану |
| 03 | Текущий corpus, validation sample | Геометрический отчёт по corpus/sample/config ID |
| 04 | Corpus/profile и training overrides | UNet baseline по умолчанию, checkpoints в именованном наборе |
| 05 | Активные UNet checkpoints, полный pilot/full val, opt-in test/domain | Метрики и selection с SHA256 checkpoint |
| 06 | Проверенную selection и RGB | Варианты Terrain с receipt и параметрами Unity |
| 07 | Готовый UNet baseline, corpus, локальные внешние RGB/manifest | Два кандидата, полный val, controls/domain, reference comparisons и study receipts |

03 — рекомендуемая диагностика перед обучением. Основной trainer зависит от проверенного корпуса 02; MoGe не является обязательной зависимостью. В реестре это отражено отдельно от линейного пользовательского порядка.

## План и фактическое состояние

`runs/image_plan.json` хранит желаемый рецепт: profile, source mode, backend, seed, размер участка, количество геометрий/видов, стили и расположение источников. `plan_fingerprint` фиксирует семантику выбранного рецепта. Адрес установленного Unity Editor и временная папка не определяют геометрию корпуса.

`runs/image_workflow.json` schema 2 хранит фактические результаты: dataset path/fingerprint, связанный plan fingerprint, checkpoint sets, active run и selection. Сохранение нового плана не удаляет старые datasets или runs и не объявляет старый corpus автоматически соответствующим новому рецепту.

`runs/unet_studies/.../study.json` описывает отдельный цикл 07 и хранит кандидатов и их checkpoint hashes. `study_checkpoints` разрешает их из study; 07 не регистрирует candidate sets в `runs/image_workflow.json` и не вызывает `save_workflow`. Активный run и selection основного workflow сохраняются, а стандартный 06 продолжает использовать прежний выбор. Численная validation и визуальный обзор внешних форм остаются различными основаниями для решения.

Связать данные с планом может этап 02, публикующий `dataset_dir` вместе с `dataset_fingerprint`. Проверяются фактические настройки генерации и backend. До этого продолжение с изменённым планом возвращает сообщение с нужным этапом.

## Инвалидация зависимых результатов

- Новый corpus/profile сбрасывает указатели на checkpoints и selection текущего workflow. Файлы прежних запусков остаются на диске.
- Новый план требует повторной подготовки/проверки 02.
- Изменение checkpoint set или active run сбрасывает выбранную модель.
- При чтении selection проверяются corpus, plan, run set, наличие checkpoint и его SHA256.
- Style-абляция хранится под `<RUN_NAME>_style_consistency` и не меняет активный основной запуск.
- Study 07 сохраняет кандидатов и receipts отдельно от основного workflow и не меняет его selection. Изменение байтов выбранного для 06 checkpoint по-прежнему выявляется по SHA.
- 06 использует selection, а не случайный первый `.pt` в каталоге.

Это защита от устаревших результатов при последовательном Run All. Она не заменяет научный протокол: настройки подбираются на validation, test используется для финальной оценки.

## Пути и перемещения

Единый `notebook_registry.project_root` находит корень по `pyproject.toml` и пакету `src/heightmap_image`. Workflow и CLI используют этот resolver. Начальная bootstrap-ячейка каждого notebook находит тот же корень до импорта пакета, включая запуск из глубокой подпапки.

Внутренние data/checkpoint пути на диске сохраняются относительно ROOT; публичные функции возвращают абсолютные пути текущего расположения. Внешние пути остаются явными абсолютными путями. Кеши evaluation после проверки содержимого возвращают актуальные локаторы без изменения численных результатов и request hashes.

Старый schema1 читается совместимо. Для переноса абсолютных путей нужен записанный исходный project root; недоступный путь без происхождения не подменяется датасетом с похожим именем. Загрузка read-only; миграция записывается при следующем save.

Каждый основной notebook имеет `metadata.heightmap.step_id`. Registry задаёт рекомендуемое первоначальное место; discovery находит перенесённый файл по ID. Builder, validator и runtime navigation используют один discovery API. Дубликат ID является неоднозначностью и отклоняется. Builder разрешает все выходные пути до записи и генерирует стабильные cell IDs.

## Конфигурации и воспроизводимость

Профили сетей определены в `heightmap_image.config.experiment_config`, экспортированы в 12 YAML и могут изменяться notebook overrides. Итоговый конфиг, dataset fingerprint, RNG и optimizer state сохраняются в run. `load_config` сохраняет прежний YAML round-trip; CLI отдельно разрешает пути относительно проекта.

04 и 05 по умолчанию выбирают только UNet. В 05 `MAX_EVAL_SAMPLES=None` использует весь pilot/full validation, а smoke — до шести случаев; test/domain выключены до явного включения. В 07 оба appearance-варианта обучаются со свежей инициализацией по тому же seed и с максимальным бюджетом epochs/early stopping из baseline config. Архитектура, pretrained encoder и нормализация сохраняются; скачивание DINO по умолчанию запрещено, используется готовый кэш. Это позволяет отделить изменение appearance-рецепта от продолженного обучения старого checkpoint.

Рабочий reference manifest задаёт список `id/image`, категории, notes и пользовательский extent. SHA исходных файлов вычисляются при сравнении и записываются в request/receipt; изменение bytes создаёт другой comparison. Folder scan не расширяет существующий список автоматически. Для внешних непарных изображений сохраняются прогнозы и визуальные сравнения, но не reconstruction metrics без target. Полный протокол: [UNET_REFINEMENT.md](UNET_REFINEMENT.md).

Evaluation/generation IDs строятся из содержательных параметров и SHA файлов. Перенос ROOT не создаёт другой эксперимент. Два набора с разными данными или checkpoint bytes не переиспользуют результат только потому, что каталог называется одинаково.

Ни реестр этапов, ни управление состоянием не требуют Torch. Это позволяет проверять переносы, splits, параметры и целостность до запуска GPU-обучения. Фактический статус численных проверок: [IMAGE_VALIDATION.md](IMAGE_VALIDATION.md). Исторический master CI с 119 RGB/39 DEM тестами и семью kernels относится к версии до UNet-refinement и не доказывает проверку нового восьмого этапа.

## Отдельное исследование геометрии и детализации (08)

`geometry_detail_study.py` связывает `terrain_shapes.py`/`synthetic.py` → `multires.py` → существующее UNet training → `geometry_benchmark.py` → `references.py`. Notebook остаётся тонким последовательным интерфейсом. `coast_metrics.py` задаёт физические метрики суши/воды; `detail_losses.py` — явно включаемую supervised-абляцию.

Сначала создаются native masters256 с независимыми train/benchmark seeds. Производные64/128 сохраняют RGB/камеры/terrain groups. Обучение использует собственную train-нормализацию каждого корпуса; общий benchmark хранит физическую truth и проверяет отсутствие пересечения с TRAIN. Старый `evaluate_experiment` сохраняет строгую проверку training fingerprint.

У исследования отдельные data ID, study ID, training receipts и попытки evaluation/reference. `runs/geometry_detail/latest.json` служит указателем для коллектора; `runs/image_workflow.json`, исходные данные и selected checkpoint не переписываются. Исторический baseline включается как descriptive reference с другим бюджетом. Подробности, матрица и контракты: [UNET_GEOMETRY_DETAIL.md](UNET_GEOMETRY_DETAIL.md).
