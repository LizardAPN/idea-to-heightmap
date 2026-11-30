PYTHON ?= python
CONFIG ?= configs/experiments/unet.yaml
LOCAL_CONFIG ?= configs/kartverket.yaml
CHECKPOINT ?= runs/unet/checkpoints/best.pt
DATASET ?= data/processed/kartverket_dtm4
EVAL_OUTPUT ?= reports/training/unet_val
SMOKE_OUTPUT ?= runs/smoke

.PHONY: help install install-train install-dev install-prod check test data-test test-legacy lint format data data-inspect data-copernicus data-download data-prepare data-analyze smoke train evaluate train-legacy evaluate-legacy serve docker clean mlflow-ui

help:
	@echo "  make check              Проверить зависимости и устройство без установки"
	@echo "  make test               Строгий gate данных и моделей; skips дают ошибку"
	@echo "  make data-test          Проверить только подготовку/анализ данных"
	@echo "  make smoke              Маленький synthetic CPU smoke всех моделей"
	@echo "  make data-inspect       Проверить локальные Kartverket GeoTIFF"
	@echo "  make data               Подготовить локальные Kartverket GeoTIFF"
	@echo "  make train CONFIG=...   Обучить один YAML-эксперимент"
	@echo "  make evaluate CHECKPOINT=... DATASET=... EVAL_OUTPUT=..."
	@echo "  make data-copernicus    Скачать и обработать предыдущий Copernicus pilot"
	@echo "  make install-train      Явно установить train/geo/notebook extras"
	@echo "  make train-legacy       Старый CSV/Random Forest шаблон"
	@echo "Переменная PYTHON задаёт интерпретатор. Команды и ограничения: docs/TRAINING.md"

install:
	$(PYTHON) -m pip install -e .

install-train:
	$(PYTHON) -m pip install -e '.[train,geo,notebook]'

install-dev:
	$(PYTHON) -m pip install -e '.[dev]'

install-prod:
	$(PYTHON) -m pip install -e '.[production]'

check:
	$(PYTHON) scripts/check_environment.py --mode all

test:
	$(PYTHON) scripts/test_training.py

data-test:
	$(PYTHON) scripts/test_data_pipeline.py

smoke:
	$(PYTHON) scripts/smoke_heightmap.py --output "$(SMOKE_OUTPUT)"

data-inspect:
	$(PYTHON) scripts/prepare_local_data.py --config "$(LOCAL_CONFIG)" --inspect

data:
	$(PYTHON) scripts/prepare_local_data.py --config "$(LOCAL_CONFIG)"

train:
	$(PYTHON) scripts/train_heightmap.py --config "$(CONFIG)"

evaluate:
	$(PYTHON) scripts/evaluate_heightmap.py --checkpoint "$(CHECKPOINT)" --data "$(DATASET)" --split val --output "$(EVAL_OUTPUT)"

data-copernicus:
	$(PYTHON) scripts/data_pipeline.py all --config configs/data.yaml

data-download:
	$(PYTHON) scripts/data_pipeline.py download --config configs/data.yaml

data-prepare:
	$(PYTHON) scripts/data_pipeline.py prepare --config configs/data.yaml

data-analyze:
	$(PYTHON) scripts/data_pipeline.py analyze --config configs/data.yaml

test-legacy:
	PYTHONPATH=. $(PYTHON) -m pytest tests/test_data.py tests/test_models.py -v --cov=src

train-legacy:
	PYTHONPATH=. $(PYTHON) src/models/train.py

evaluate-legacy:
	PYTHONPATH=. $(PYTHON) src/models/evaluate.py

lint:
	$(PYTHON) -m flake8 src/ tests/
	$(PYTHON) -m black --check src/ tests/
	$(PYTHON) -m isort --check-only src/ tests/

format:
	$(PYTHON) -m black src/ tests/
	$(PYTHON) -m isort src/ tests/

serve:
	PYTHONPATH=. $(PYTHON) -m uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000

docker:
	docker build -t ml-project .

mlflow-ui:
	PYTHONPATH=. $(PYTHON) -m mlflow ui

clean:
	find . -name "*.pyc" -exec rm -f {} \;
	find . -name "__pycache__" -exec rm -rf {} \;
	find . -name ".pytest_cache" -exec rm -rf {} \;
	find . -name ".coverage" -exec rm -f {} \;
