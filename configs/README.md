# Конфигурации

| Путь | Назначение |
|---|---|
| `image/smoke/*.yaml` | Четыре RGB-модели, tiny encoder, короткая CPU-проверка |
| `image/pilot/*.yaml` | Четыре RGB-модели, DINOv2-S/14, heightmap 64² |
| `image/full/*.yaml` | Четыре RGB-модели, DINOv2-B/14, heightmap 256² |
| `kartverket.yaml` | Локальные DTM GeoTIFF: paths, datum, CRS, шаг, окна, фильтры, географический buffer и лимиты |
| `experiments/unet.yaml` | Детерминированная U-Net |
| `experiments/ddpm.yaml` | Диффузия в пространстве высот |
| `experiments/ldm.yaml` | VAE, затем latent diffusion |
| `experiments/dit.yaml` | Диффузионный Transformer |
| `data.yaml` | Предыдущий Copernicus DEM pilot с URL, размерами и SHA-256 |
| `config.yaml` | Сохранённый legacy CSV/Random Forest шаблон; не используется новым обучением |

**RGB-конфиги** читаются через `heightmap_image.config.load_config`; профили заданы в `heightmap_image.config.experiment_config`. В notebook 04 YAML править не нужно: `CONFIG_OVERRIDES` и `FAMILY_OVERRIDES` задают изменения, а корпус берётся из плана 00 и результата 02. Для CLI пути разрешаются относительно корня проекта; `--project-root` задаёт его явно. Стандартные YAML указывают на `image_<profile>_procedural_v1_numpy`, совпадающий с первоначальным рецептом ноутбуков. Подробно: [IMAGE_WORKFLOW.md](../docs/IMAGE_WORKFLOW.md).

**Прежние эксперименты по крупной форме** читаются через `heightmap_ml.config.load_experiment`. Проверяются ключи, значения и совместимость параметров. Конфиг содержит family, seed, data, conditioning, model, diffusion, vae, training и output_dir. Общие значения по умолчанию зафиксированы в `src/heightmap_ml/config.py`.

Для нового эксперимента скопируйте YAML и задайте отдельный output_dir. Обучение сохраняет развёрнутый конфиг и fingerprint. Resume допускает изменение пути данных/output, device и num_workers, но требует ту же семантику модели, schedule, conditioning и обучения, включая общее число epochs. Весь каталог run должен быть перенесён вместе с last/best checkpoints.

Не смешивайте prepared-наборы с разным resolution_m или vertical_datum. Изменение масштаба, split, raw-файлов или фильтров требует новой подготовки и новой train-нормализации. `vertical_datum` берётся из метаданных экспорта; значения NN2000:2018 и NN2000:2025 не взаимозаменяемы.

Подробные команды: [TRAINING.md](../docs/TRAINING.md). Математика и значения коэффициентов: [ARCHITECTURES.md](../docs/ARCHITECTURES.md).

## Последовательные UNet-абляции

Этап08 получает конфиги через `plan_geometry_detail_study` и сохраняет каждый в `runs/geometry_detail/<profile>/<data_id>/<study_id>/models/<variant>/config.yaml`. Генератор планов фиксирует DINOv2-S и один decoder для64/128/256; прежний full YAML с DINOv2-B автоматически не используется. Источник параметров — ячейка настроек08 и явные profile defaults API. Детали: [UNET_GEOMETRY_DETAIL.md](../docs/UNET_GEOMETRY_DETAIL.md).
