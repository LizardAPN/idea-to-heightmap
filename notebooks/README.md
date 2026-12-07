# Последовательность ноутбуков

Первый baseline: **00 → 01 → 02 → 03 → 04 → 05 → 06**. Для готового baseline — **07_refine_unet**, затем **08_geometry_and_detail**. При уже выполненном07 можно сразу открыть08. Запускай выбранный этап сверху вниз в Python kernel проекта. Параметры корпуса задаются в 00; дальнейшие notebooks читают план и проверенные результаты предыдущих этапов.

| № | Ноутбук | Задача | Следующий результат |
|---|---|---|---|
| 00 | [00_environment.ipynb](00_environment.ipynb) | Окружение и выбор рецепта | `runs/image_plan.json` |
| 01 | [01_prepare_dem.ipynb](01_prepare_dem.ipynb) | Локальные GeoTIFF; procedural явно пропускает этот шаг | DEM manifest либо сообщение о пропуске |
| 02 | [02_build_dataset.ipynb](02_build_dataset.ipynb) | Генерация пар и аудит splits/масштаба | Корпус и его fingerprint |
| 03 | [03_geometry_diagnostics.ipynb](03_geometry_diagnostics.ipynb) | Проверка камеры, depth, наблюдаемой земли | Отчёт по текущему корпусу и примеру |
| 04 | [04_train_models.ipynb](04_train_models.ipynb) | UNet baseline и гиперпараметры | Активный набор checkpoints |
| 05 | [05_evaluate_models.ipynb](05_evaluate_models.ipynb) | Сравнение и выбор по validation | Проверенный selected checkpoint |
| 06 | [06_generate_terrain.ipynb](06_generate_terrain.ipynb) | Свой RGB и экспорт | NPY, RAW, JSON, preview |
| 07 | [07_refine_unet.ipynb](07_refine_unet.ipynb) | Следующий цикл готового UNet baseline | Два appearance-варианта, validation, controls и внешняя галерея |
| 08 | [08_geometry_and_detail.ipynb](08_geometry_and_detail.ipynb) | Новые формы и детализация UNet | Native256, цели64/128/256, frozen benchmark, референсы и Unity RAW |

Установка Python-пакетов в 00 включена явным параметром `INSTALL_DEPENDENCIES`. Для `pilot/full` скачивание DINO разрешается в 04; Unity и MoGe автоматически не устанавливаются. Первоначальный `smoke` рассчитан на проверку соединения компонентов. Качество его карт не оценивается как результат обучения на полноценном корпусе.

**Первый baseline:** 00–06. **Готовый baseline:** сразу 07 с его `BASELINE_RUN`; корпус и контрольная модель переиспользуются. 04 и 05 по умолчанию ограничены UNet. DDPM/LDM/DiT остаются доступными явно, но в активный следующий цикл не входят.

**Что менять:** рецепт/источник/профиль — в 00; самостоятельные training overrides — в 04; протокол основной оценки — в 05; референс — в 06; appearance-абляции и внешнюю галерею — в 07. В 05 `MAX_EVAL_SAMPLES=None` использует весь pilot/full validation, а smoke — до шести случаев. `RUN_FINAL_TEST=False` и `RUN_STYLE_DOMAIN=False` по умолчанию; включать их нужно явно. При смене данных снова пройди 02–05. Для новых training settings используй новый `RUN_NAME`.

07 обучает `appearance` и `appearance_consistency` со свежей инициализацией по тому же seed и тем же максимальным бюджетом эпох/early stopping, что в baseline config. Он не продолжает baseline и не меняет активную selection. `ALLOW_MODEL_DOWNLOAD=False` использует ранее подготовленный DINO-кэш. Собственные изображения положи в `data/references/images/`; фиксированный manifest создаётся при первом запуске и затем проверяется. Подробности и ограничения: [UNET_REFINEMENT.md](../docs/UNET_REFINEMENT.md).

03 — рекомендуемая диагностика до обучения. Её MoGe-раздел выключен по умолчанию и не требуется для основных моделей. Проверки известной камеры используют validation-пример, чтобы не просматривать test при отладке геометрии.

08 создаёт отдельный study и новые корпуса; исходный план/selection сохраняются. По умолчанию запускаются пять контролируемых UNet с appearance и consistency=0. Для pilot:300 геометрий на генератор,4ракурса×3стиля,30эпох; CPU-рендер и несколько обучений могут занимать часы. Параметры и короткий режим — [UNET_GEOMETRY_DETAIL.md](../docs/UNET_GEOMETRY_DETAIL.md). Структура/синтаксис и настоящее численное выполнение — отдельные проверки; фактический статус указан в IMAGE_VALIDATION.

09 запускается после настройки окружения. Один **Run All** обучает пять UNet и оценивает их на общих эталонах. Готовые результаты 08 подключаются автоматически при совпадении профиля. [Ноутбук](09_island_generalization.ipynb) · [Описание эксперимента](../docs/ISLAND_GENERALIZATION.md).

10 продолжает готовый `joint` из 09. Открой [10_paired_views.ipynb](10_paired_views.ipynb) и выбери **Run All** для обучения двух вариантов, сравнения на тех же островах и сборки ZIP. Для ручной проверки своего рисунка уже после 09 можно запустить [Terrain Studio](../docs/TERRAIN_STUDIO.md).

## Перемещение файлов

Порядок этапов 00–10 определён в [workflow.json](workflow.json), идентичность этапа — в `metadata.heightmap.step_id`. Можно перемещать notebook в подпапки внутри `notebooks/`: пути данных остаются привязаны к корню проекта, сборщик и validator находят файл по ID, а исполняемая навигация строится по фактическим расположениям.

Не создавай два активных файла с одинаковым step ID. Для новой самостоятельной исследовательской копии убери `metadata.heightmap` у копии. Jupyter `.ipynb_checkpoints` в поиск активных этапов не включаются. Подробности и таблица старых имён: [NOTEBOOK_MIGRATION.md](../docs/NOTEBOOK_MIGRATION.md).

## Другие маршруты

- [baselines/](baselines/README.md) — крупная форма/опорные высоты → heightmap, отдельный эксперимент.
- [archive/](archive/README.md) — сохранённый Copernicus EDA.

Эти ноутбуки не включены в последовательный RGB Run All.

## Проверки

`python scripts/validate_image_notebooks.py` читает реестр, находит реальные файлы, проверяет nbformat и синтаксис. Флаг `--execute` выполняет основной маршрут в настоящих kernels из папки **каждого фактического notebook**, что проверяет работу относительных путей. Установка 00 выключается только в исполняемой копии; зависимости должны уже присутствовать.

Результаты и ограничения текущей проверки: [IMAGE_VALIDATION.md](../docs/IMAGE_VALIDATION.md).
