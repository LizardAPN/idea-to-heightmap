UV = uv
PYTHON ?= python

.PHONY: help install install-dev install-prod test test-legacy lint format data data-download data-prepare data-analyze data-test train evaluate serve docker clean mlflow-ui

help:
	@echo "Доступные команды:"
	@echo "  make install     Установить базовые зависимости"
	@echo "  make install-dev Установить зависимости для разработки"
	@echo "  make install-prod Установить зависимости для продакшена"
	@echo "  make test        Проверить новый DEM pipeline (unittest)"
	@echo "  make test-legacy Проверить старый CSV/Random Forest шаблон (нужен legacy extra)"
	@echo "  make lint        Проверить код линтером"
	@echo "  make format      Форматировать код"
	@echo "  make data        Скачать, подготовить и проанализировать DEM"
	@echo "  make data-test   Проверить новый DEM pipeline (то же, что make test)"
	@echo "  make train       Старый CSV-шаблон: обучение Random Forest"
	@echo "  make evaluate    Старый CSV-шаблон: оценка модели"
	@echo "  make serve       Запустить API сервер"
	@echo "  make docker      Собрать Docker образ"
	@echo "  make mlflow-ui   Запустить интерфейс MLflow"
	@echo "  make clean       Очистить временные файлы"

install:
	PYTHONPATH=. $(UV) pip install -e .

install-dev:
	PYTHONPATH=. $(UV) pip install -e .[dev]

install-prod:
	PYTHONPATH=. $(UV) pip install -e .[production]

test: data-test

test-legacy:
	PYTHONPATH=. $(UV) run pytest tests/test_data.py tests/test_models.py -v --cov=src

lint:
	PYTHONPATH=. $(UV) run flake8 src/ tests/
	PYTHONPATH=. $(UV) run black --check src/ tests/
	PYTHONPATH=. $(UV) run isort --check-only src/ tests/

format:
	PYTHONPATH=. $(UV) run black src/ tests/
	PYTHONPATH=. $(UV) run isort src/ tests/

data:
	$(PYTHON) scripts/data_pipeline.py all --config configs/data.yaml

data-download:
	$(PYTHON) scripts/data_pipeline.py download --config configs/data.yaml

data-prepare:
	$(PYTHON) scripts/data_pipeline.py prepare --config configs/data.yaml

data-analyze:
	$(PYTHON) scripts/data_pipeline.py analyze --config configs/data.yaml

data-test:
	$(PYTHON) scripts/test_data_pipeline.py

train:
	PYTHONPATH=. $(UV) run python src/models/train.py

evaluate:
	PYTHONPATH=. $(UV) run python src/models/evaluate.py

serve:
	PYTHONPATH=. $(UV) run uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000

docker:
	docker build -t ml-project .

mlflow-ui:
	PYTHONPATH=. $(UV) run mlflow ui

clean:
	find . -name "*.pyc" -exec rm -f {} \;
	find . -name "__pycache__" -exec rm -rf {} \;
	find . -name ".pytest_cache" -exec rm -rf {} \;
	find . -name ".coverage" -exec rm -f {} \;
