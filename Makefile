PY := .venv/bin/python
PIP := .venv/bin/pip

setup:
	python3 -m venv .venv || true
	$(PIP) install -e ".[dev,app]"

test:
	$(PY) -m pytest tests -q

lint:
	$(PY) -m compileall -q src app tests

app:
	.venv/bin/streamlit run app/streamlit_app.py

ingest:
	$(PY) -m fplq.cli.main ingest current

.PHONY: setup test lint app ingest
