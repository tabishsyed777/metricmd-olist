PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; elif [ -x ../.venv/bin/python ]; then echo ../.venv/bin/python; else echo python3; fi)
export PYTHONPATH := src

.PHONY: help setup data incidents eval test dashboard serve task clean

help:
	@echo "make setup       create a local venv and install dependencies"
	@echo "make data        build the Olist warehouse fact table"
	@echo "make incidents   generate 60 seeded incidents + context store"
	@echo "make eval        run the benchmark (prints top-1/top-3 vs baseline)"
	@echo "make test        run the unit test suite"
	@echo "make dashboard   build the dashboard payload"
	@echo "make serve       serve API + frontend on :8000"
	@echo "make task        run the 'explain this metric movement' adapter"

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -e ".[dev]"

data:
	$(PYTHON) -m metricmd.cli build-data

incidents:
	$(PYTHON) -m metricmd.cli build-incidents

eval: data incidents
	$(PYTHON) -m metricmd.cli eval

test:
	$(PYTHON) -m pytest -q

dashboard:
	$(PYTHON) -m metricmd.cli dashboard

serve:
	$(PYTHON) -m metricmd.cli serve

task:
	$(PYTHON) -m metricmd.cli tasks --name "explain this metric movement" --payload '{"incident_id":"INC-0001"}'

clean:
	rm -rf data/artifacts .pytest_cache
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
