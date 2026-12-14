.PHONY: help all setup download-data data train-baseline train-serving-model train-transformer calibrate eval-val eval-test drift benchmark docs-build docs-check serve ui docker-build docker-run test lint format

PYTHON ?= python
IMAGE_NAME ?= cfpb-triage-engine:latest

help: ## Show available Makefile targets
	@$(PYTHON) -c "import re, pathlib; lines = pathlib.Path('Makefile').read_text().splitlines(); print('\n'.join(f'  {m.group(1):20s} {m.group(2)}' for l in lines if (m := re.match(r'^([a-zA-Z0-9_-]+):.*?## (.*)$$', l))))"

all: data train-baseline calibrate drift benchmark docs-check test lint ## Run end-to-end reproducible pipeline (excluding one-time locked test eval)

setup: ## Install package with dev dependencies
	$(PYTHON) -m pip install -e ".[dev]"

download-data: ## Download official CFPB complaint exports into RAW_DATA_DIR
	PYTHONPATH=src $(PYTHON) scripts/download_data.py --config configs/config.yaml

data: ## Prepare and validate leakage-free chronological splits
	PYTHONPATH=src $(PYTHON) scripts/prepare_data.py --config configs/config.yaml

train-baseline: ## Train majority and TF-IDF + LogReg baselines with MLflow tracking
	PYTHONPATH=src $(PYTHON) scripts/train_baseline.py --config configs/config.yaml

train-serving-model: ## Train baseline, fit temperature scaler, and write models/model_manifest.json
	PYTHONPATH=src $(PYTHON) scripts/train_serving_model.py --config configs/config.yaml

train-transformer: ## Fine-tune configurable HuggingFace transformer
	PYTHONPATH=src $(PYTHON) scripts/train_transformer.py --config configs/config.yaml

calibrate: ## Run validation calibration, review-threshold tuning, and error sampling
	PYTHONPATH=src $(PYTHON) scripts/analyze_val_phase4.py --config configs/config.yaml

eval-val: ## Evaluate saved model on validation split
	PYTHONPATH=src $(PYTHON) scripts/evaluate_val.py --config configs/config.yaml

eval-test: ## Evaluate ONCE on locked test split (guarded by --confirm-final-test)
	PYTHONPATH=src $(PYTHON) scripts/evaluate_test.py --config configs/config.yaml --confirm-final-test

drift: ## Run validation vs test drift and OOV checks
	PYTHONPATH=src $(PYTHON) scripts/check_drift.py --config configs/config.yaml

benchmark: ## Benchmark predictor and FastAPI latency
	PYTHONPATH=src $(PYTHON) scripts/benchmark_latency.py --config configs/config.yaml --n-samples 500

docs-build: ## Regenerate README.md and docs/MODEL_CARD.md tables from reports/
	PYTHONPATH=src $(PYTHON) scripts/build_report_tables.py

docs-check: ## Fail if README.md or docs/MODEL_CARD.md tables drift from reports/
	PYTHONPATH=src $(PYTHON) scripts/build_report_tables.py --check

serve: ## Start FastAPI inference server
	PYTHONPATH=src $(PYTHON) -m uvicorn complaints.serving.app:app --host 0.0.0.0 --port 8000

ui: ## Launch Streamlit analyst dashboard
	PYTHONPATH=src $(PYTHON) -m streamlit run src/complaints/serving/streamlit_app.py

docker-build: ## Build production serving Docker image
	docker build -t $(IMAGE_NAME) .

docker-run: ## Run serving Docker container on port 8000
	docker run --rm -p 8000:8000 $(IMAGE_NAME)

test: ## Run pytest unit test suite
	$(PYTHON) -m pytest

lint: ## Run ruff lint and format checks
	$(PYTHON) -m ruff check src scripts tests
	$(PYTHON) -m ruff format --check src scripts tests

format: ## Auto-format Python code with ruff
	$(PYTHON) -m ruff format src scripts tests
