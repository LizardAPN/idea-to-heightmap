# Фактическая проверка последовательного RGB workflow

## Geometry/detail, этап 08 — локальная проверка 2 декабря 2026

Эта секция относится к новым островным формам/камерам, нативным картам 256 и производным 64/128, фиксированному benchmark, физическим метрикам берега, дополнительным losses, telemetry и notebook 08. Новые GPU-модели в среде подготовки не обучались; улучшение точности не заявлено.

| Проверка | Фактический результат |
|---|---|
| `python scripts/test_image_pipeline.py --allow-missing-torch` | 234 теста: 197 выполнены успешно, 37 Torch-dependent пропущены из-за отсутствия PyTorch |
| `python -m unittest discover -s tests -p test_collect_run_report.py -v` | 14/14 прошли, без пропусков |
| `/usr/bin/python3 scripts/validate_image_notebooks.py` | nbformat и синтаксис всех 9 notebooks 00–08 прошли с уже установленным nbformat |
| Геометрия/визуальный контроль | Галерея шести береговых типов и одинаковые RGB с целями разных разрешений построены и просмотрены; это исходные данные генератора |
| `git diff --check` | Проходит |

Новые проверки действительно создают корпуса и multires targets, сравнивают RGB/hashes, оценивают аналитические береговые границы в метрах, проверяют отсутствие train overlap, cache corruption, возобновление, физические координаты и collector. Один/два spawn-процесса дали одинаковый dataset fingerprint; ускоренный style-reuse путь сохранил legacy RGB/разметку и ранее зафиксированный fingerprint. Orchestration tests явно подменяют training/inference; это проверка соединения компонентов, а не численная проверка сети.

Среди 37 пропусков есть тесты градиентов новых losses, настоящий forward/backward 128/256 и реальные end-to-end training/benchmark smoke. PyTorch не найден ни в основном Python 3.12, ни в уже установленном системном Python 3.13. `nbclient`/`ipykernel` тоже отсутствуют: новый notebook не выполнялся в настоящем Jupyter kernel. Зависимости и веса при подготовке не устанавливались. Новый GitHub CI для этой версии ещё не запускался; прежние успешные CI не закрывают этот пробел.

В окружении проекта с объявленными зависимостями обязательные оставшиеся gates:

```bash
python scripts/test_image_pipeline.py
python -m unittest discover -s tests -p test_collect_run_report.py -v
python scripts/validate_image_notebooks.py --execute
```

CI workflow обновлён на все 9 этапов и сохраняет geometry/detail reports. Это конфигурация предстоящей проверки, не запись об уже пройденном CI. Полный протокол: [UNET_GEOMETRY_DETAIL.md](UNET_GEOMETRY_DETAIL.md).


## UNet refinement — локальная проверка 2 декабря 2026

Этот раздел относится к новому этапу **07_refine_unet**, appearance augmentation, accuracy controls, внешним референсам и новым default-настройкам 04/05. Улучшение качества новых UNet здесь **не измерялось**: новые веса не обучены, пользовательские checkpoints не запускались.

| Проверка | Фактический результат |
|---|---|
| `python scripts/test_image_pipeline.py --allow-missing-torch` | **172 tests: 144 выполнены успешно, 28 пропущены**, exit 0 в явно ограниченном режиме |
| `python -m unittest discover -s tests -p 'test_collect_run_report.py' -v` | **6/6 успешно**, без skips |
| `/usr/bin/python3 scripts/validate_image_notebooks.py` | Схема nbformat и Python-синтаксис всех **8 notebooks 00–07** проходят |
| `git diff --check` | Нет whitespace errors |

Новые проверки исполняют реальную NumPy/Pillow-аугментацию, подготовку и валидацию manifest, парсинг/агрегацию CSV, балансировку diagnostic IDs, preprocessing, экспорт численных fixture heightmaps, проверку hashes и сборку ZIP. В orchestration/reference/control тестах **training и inference заменены явно обозначенными test doubles**. Это проверка контрактов, а не численная проверка обученной сети. Проверены независимые попытки evaluation/reference после прерывания, сохранность baseline/selection, отказ от повреждённых JPEG до обучения и контроль metadata кэшированных preview.

В среде подготовки нет PyTorch; 28 Torch-dependent tests пропущены именно по этой причине. Строгий numerical gate и выполнение нового notebook в настоящем Jupyter kernel **не завершены**. Никакие пакеты, pretrained weights или Unity Editor при этой проверке не устанавливались. Исторический успешный CPU CI ниже относится к прежнему коду и не закрывает этот пробел.

Workflow GitHub Actions настроен на строгие тесты и выполнение всех восьми smoke notebooks после публикации изменения. Настройка CI не является доказательством его успешного запуска. Далее требуются численный CPU gate, обучение новых вариантов в пользовательском окружении и отдельный разбор их внешних референсов. Даже успешный CPU smoke не измеряет перенос на художественные изображения.

## Исторический отчёт — 30 ноября 2026

Все результаты в следующих разделах относятся к прежнему согласованному маршруту **00–06** и указанным commit/CI run. Они сохранены как история проверки базового pipeline; это не отчёт о запуске нового этапа 07.

### Подтверждённая CPU CI после публикации

[GitHub Actions run 46486501809](https://github.com/LizardAPN/idea-to-heightmap/actions/runs/46486501809), workflow **Image terrain CPU checks**, job **smoke**, завершился с `success`. Проверен commit `285d041630a3e100a47f5e0747a0cc7af40764c4`, опубликованный в PR #3. Его дерево исходников совпадает с локальным проверенным `5eaff1e`.

На Ubuntu с Python 3.12 и CPU PyTorch выполнено:

- **39/39 DEM tests**, без пропусков;
- **119/119 RGB tests**, `Executed: 119; skipped: 0`, включая численные модельные проверки;
- **все семь notebooks 00–06 в настоящих Jupyter kernels**, включая короткое обучение четырёх семейств, оценку/выбор и экспорт;
- загрузка исполненных notebook и отчётов в artifact `image-terrain-cpu-validation`.

Это подтверждает техническую работоспособность CPU smoke. GPU/CUDA на пользовательской машине, pretrained DINO/MoGe, настоящий Unity Editor, качество pilot и перенос на художественные референсы этим запуском не проверялись. Пять тестов добавленного после PR #3 сборщика отчётов отдельно прошли локально; они включены в CI дополнения.

### Локальная среда подготовки и её пределы

Доступны Python 3.12.14 и системный Python 3.13, NumPy, SciPy, Pillow, Matplotlib, PyYAML; в системном Python есть nbformat и GDAL. **PyTorch, Unity Editor и C# compiler отсутствуют.** Пакеты, Editor, DINO/MoGe и исходные DTM в этой проверке не устанавливались/не скачивались.

### Локальные проверки до публикации

| Проверка | Результат |
|---|---|
| `scripts/test_image_pipeline.py --allow-missing-torch` | **119 tests: 92 passed, 27 skipped**, exit 0 только в явно ограниченном режиме |
| `scripts/test_data_pipeline.py` | **39/39 passed**, без skips; реальные операции GDAL на синтетических GeoTIFF |
| `scripts/validate_image_notebooks.py` | Все **7 этапов** найдены через registry; nbformat и AST проходят |
| Перенос всех семи notebook в глубокие подпапки временной копии | Validator находит каждый по постоянному ID; builder сохраняет новые места и не создаёт файлы по старым путям |
| Повторный rebuild notebook | Побайтово идентичен; стабильные cell IDs |
| Дубли ID и потеря metadata | Явные ошибки; Jupyter `.ipynb_checkpoints` не считаются активными копиями |
| Перенос workflow вместе с проектом | Относительные пути, schema1 migration, checkpoints, выбор и SHA проверены тестами без Torch |
| CLI из root и вложенной папки | Одинаковое разрешение путей; `status` работает без Torch |
| Перенос evaluation/domain cache | Возвращаются актуальные локаторы; request hashes, сохранённый JSON и численные данные не подменяются |
| Локальные Markdown-ссылки | Проверены; битых ссылок в актуальной документации не найдено |

19 workflow tests включают прежние overrides и новые plan/state/selection contracts. 11 path tests проверяют CLI, кеши и отключение установщика только в execution copy; 6 registry tests — перемещения, навигацию, дубли и порядок зависимостей. Эти числа входят в общие 119 tests, а не добавляются к ним повторно.

27 пропущенных Torch tests уже содержат реальные forward/backward, обучение четырёх семейств, EMA/checkpoint reload, RNG resume, accumulation, style/noise, inference и RAW-проверки. Их пропуск **не является успешным численным запуском**. Строгий runner без `--allow-missing-torch` считает пропуски незавершённой проверкой и возвращает exit 2.

### Реально выполненная последовательность 00–03

Новые исходники исполнялись из cwd `notebooks/` через `scripts/execute_data_notebook.py`. Это последовательный AST runner обычных Python-ячеек, **не Jupyter kernel**. В исполняемой копии 00 установлен `INSTALL_DEPENDENCIES=False`; исходный параметр для пользователя сохранён.

| Ноутбук | Выполненные code cells | Error outputs |
|---|---:|---:|
| 00_environment | 4/4 | 0 |
| 01_prepare_dem, procedural mode | 5/5 | 0 |
| 02_build_dataset | 6/6 | 0 |
| 03_geometry_diagnostics | 7/7 | 0 |

01 правильно сообщил, что DEM не нужен. 02 проверил и переиспользовал реальный корпус, созданный первоначальной RGB-реализацией:

```text
12 независимых геометрий, 144 RGB-пары
train 96, val 24, test 24
heightmap 32 × 32, RGB 64 × 64
extent 1024 м, стили natural/toon/clay
```

Состояние теперь хранит schema 2 и относительный dataset path. Corpus fingerprint и привязка к `image_plan.json` совпадают. CLI `status` фактически показал `plan_ready=true`, `dataset_ready=true`, `training_ready=false` и следующий обязательный этап `04_train_models`.

03 использует validation sample `procedural_42_000000_v000_natural`. Получено:

```text
projection_roundtrip_max_px = 1.5888218580782548e-14
optical_depth_roundtrip_max_m = 4.547473508864641e-13
observed_heightmap_fraction = 0.3564453125
```

Это проверка известной камеры и сохранённой разметки. Она не измеряет качество нейросети. MoGe выключена и не запускалась. Два графика датасета и график геометрии просмотрены: подписи читаемы, depth и маски согласованы с высотами.

Исполненные copies, HTML и QA-изображения находятся локально в игнорируемой папке `reports/sequential_notebooks/`. В архив исходников generated artifacts не включены.

### Дополнительно: настоящий путь GeoTIFF → DEM → RGB-пары

В отдельном временном проекте выполнена ветка `SOURCE_MODE="dem"` на трёх синтетических GeoTIFF 64×64, исходный шаг 2 м, EPSG:25833. Train/val/test имеют разные формы и регионы, разнесённые на 4 км. Это тестовые численные данные, не скачанные реальные территории Kartverket.

Фактические ячейки 01 прошли 5/5, ячейки 02 — 6/6, оба exit 0, без error outputs. GDAL подготовил три DEM-патча 32×32 с шагом 4 м, по одному на split. Затем получены шесть пар RGB/heightmap с одним ракурсом и двумя стилями: train/val/test по две пары. Аудит вернул `passed=true` и `files_verified=true`; workflow создан в schema 2.

Рабочие plan/workflow основного проекта побайтово совпали до и после проверки. Исполненные copies и verification JSON сохранены в `reports/sequential_notebooks/dem_fixture/`. Это подтверждает новую DEM-ветку подготовки без скачивания и без обучения моделей.

### Что не выполнялось в локальной среде

**Локально 04–06 не выполнялись**: Torch отсутствует. Эти этапы позднее успешно выполнены в CPU CI, описанной выше. Pretrained DINO, GPU training и Unity Editor не запускались ни в локальной проверке, ни в указанном smoke CI. Python Unity tests используют обозначенный stub процесса; они подтверждают контракт импорта и поведения при сбое, но не компиляцию C#/shader.

После подготовки окружения:

```bash
python scripts/test_image_pipeline.py
python scripts/validate_image_notebooks.py --execute
```

Kernel-runner создаёт временную kernelspec текущего Python, исполняет каждый notebook из его фактической папки и сохраняет copies даже при ошибке. Проверка требует smoke/procedural/numpy defaults и отключает установку/downloads в исполняемых копиях. На временной копии с перенесёнными notebook отсутствие Torch корректно завершило `--execute` с exit 2 **до выполнения ячеек и создания runs**.

GitHub Actions запущена после публикации; успешный run и точный проверенный commit указаны в начале отчёта. Наличие workflow-файла само по себе не считается результатом CI.

После CPU smoke отдельно нужны pilot с реальным DINO/GPU, маленький корпус через настоящий Unity Editor и проверка качества на независимых регионах/художественных референсах. Accuracy, скорость, VRAM и преимущество одной архитектуры над другой пока не измерены.
