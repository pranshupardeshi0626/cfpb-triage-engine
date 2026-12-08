.PHONY: setup data train-baseline train-transformer eval-val eval-test serve ui test lint

PYTHON ?= python

setup:
	$(PYTHON) -m pip install -e ".[dev]"

data:
	PYTHONPATH=src $(PYTHON) scripts/prepare_data.py --config configs/config.yaml

train-baseline:
	PYTHONPATH=src $(PYTHON) scripts/train_baseline.py --config configs/config.yaml

train-transformer:
	PYTHONPATH=src $(PYTHON) scripts/train_transformer.py --config configs/config.yaml

eval-val:
	PYTHONPATH=src $(PYTHON) scripts/evaluate_val.py --config configs/config.yaml

eval-test:
	PYTHONPATH=src $(PYTHON) scripts/evaluate_test.py --config configs/config.yaml --confirm-final-test

serve:
	PYTHONPATH=src $(PYTHON) -m uvicorn complaints.serving.app:app --host 0.0.0.0 --port 8000

ui:
	PYTHONPATH=src $(PYTHON) -m streamlit run src/complaints/serving/streamlit_app.py

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src scripts tests
	$(PYTHON) -m ruff format --check src scripts tests
