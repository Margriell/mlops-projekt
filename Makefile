PYTHON = python
KATALOGI = src/ tests/

.PHONY: install data lint format test tune train export-model all serve clean

install:
	pip install -r requirements.txt

data:
	dvc pull

lint:
	ruff check $(KATALOGI)

format:
	ruff format $(KATALOGI)
	ruff check --fix $(KATALOGI)

test:
	pytest tests/ -v

tune: data
	$(PYTHON) -m src.tune

train: data
	$(PYTHON) -m src.train

# Lab 10: model z rejestru do artefakty/ (wymaga MLflow, poza 'all')
export-model:
	$(PYTHON) -m src.export_model

# Lab 5: serwer API (poza 'all', bo dziala bezterminowo)
serve:
	$(PYTHON) -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload

# Lab 4, cw. samodzielne: usuwanie plikow tymczasowych (dziala na Windows i Linux)
clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for n in ('__pycache__', '.pytest_cache', '.ruff_cache') for p in pathlib.Path('.').rglob(n) if '.venv' not in p.parts]"

all: lint test train
