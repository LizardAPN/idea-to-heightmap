# Новая последовательность и перенос ноутбуков

Основной маршрут теперь имеет непрерывную нумерацию **00–06**. Оценка и генерация разделены; геометрическая диагностика расположена до обучения. Все notebook перемещения сохраняют исходники в истории Git.

## Соответствие прежним файлам

| Прежнее расположение | Текущее расположение | Изменение роли |
|---|---|---|
| `notebooks/00_image_environment.ipynb` | `notebooks/00_environment.ipynb` | Дополнительно задаёт единый план корпуса |
| `notebooks/02_kartverket_prepare.ipynb` | `notebooks/01_prepare_dem.ipynb` | Читает source mode из плана; procedural явно пропускается |
| `notebooks/05_image_dataset.ipynb` | `notebooks/02_build_dataset.ipynb` | Читает общие параметры из 00 и регистрирует проверенный corpus |
| `notebooks/08_optional_geometry.ipynb` | `notebooks/03_geometry_diagnostics.ipynb` | До обучения, на validation, через общий workflow API |
| `notebooks/06_image_experiments.ipynb` | `notebooks/04_train_models.ipynb` | Основной именованный run и связанная style-абляция |
| `notebooks/07_image_evaluate_generate.ipynb` | `notebooks/05_evaluate_models.ipynb` + `notebooks/06_generate_terrain.ipynb` | Оценка сохраняет selection; генерация использует её отдельно |
| `notebooks/03_train_models.ipynb` | `notebooks/baselines/01_train_height_conditioned.ipynb` | Отдельный coarse/anchor baseline |
| `notebooks/04_evaluate_generate.ipynb` | `notebooks/baselines/02_evaluate_height_conditioned.ipynb` | Оценка отдельного baseline |
| `notebooks/1_data_exploration/1_1_data_exploration.ipynb` | `notebooks/archive/01_copernicus_eda.ipynb` | Сохранённое предыдущее EDA |

## Если ты перемещаешь notebook сам

Можно переименовать или перенести файл в любую подпапку **внутри `notebooks/`**. Сохраняй его metadata:

```json
{
  "heightmap": {
    "workflow": "image_terrain",
    "schema_version": 1,
    "step_id": "train_models"
  }
}
```

`step_id` обозначает роль, а не имя файла. Встроенный registry найдёт такой notebook, даже если он теперь лежит в `notebooks/experiments/cv/train.ipynb`. Следующий builder пишет туда же, validator проверяет его, runtime navigation строит ссылки к его настоящему расположению.

Существующий файл без ID не считается автоматически нужным этапом по похожему имени. Два активных файла с одинаковым ID дают явную ошибку. Для исследовательской копии, не являющейся этапом основного workflow, убери у копии `metadata.heightmap`; основной экземпляр оставь с ID. Jupyter `.ipynb_checkpoints` автоматически исключаются.

Статические ссылки README указывают рекомендуемые пути из реестра. После собственного переноса исполняемая навигация и validator покажут реальные пути; при желании обнови поле `path` в `notebooks/workflow.json` и статические ссылки README. Нумерация и зависимости хранятся в registry, не выводятся из сортировки файлов.

## Если переносишь весь репозиторий

Сохрани вместе с исходниками нужные `data/processed`, `runs` и при необходимости `outputs`. Они исключены из Git и не входят в архив исходного кода. В schema2 внутренние пути относительные; текущий ROOT подставляется при загрузке.

Прежний schema1 читается без установки моделей. Если доступны исходные данные и checkpoint, следующая запись переведёт состояние в schema2. Абсолютный legacy путь с неизвестным прежним корнем автоматически не угадывается. Новый план из 00 привязывается к corpus только после успешного 02; это ожидаемая проверка актуальности.

Менять параметры экспериментов можно в ячейках. `scripts/build_image_notebooks.py` — инструмент разработки, который заново создаёт авторское содержимое ячеек; для обычного обучения он не нужен. Он сохраняет расположение файлов, но не предназначен для сохранения произвольных пользовательских правок внутри регенерируемых ячеек.
