PYTHON ?= python
CONFIG ?= configs/pilot.yaml

.PHONY: help test smoke download prepare notebook

help:
	$(PYTHON) -m math_rag --help

test:
	$(PYTHON) -m pytest -q

smoke:
	$(PYTHON) -m math_rag smoke

download:
	$(PYTHON) -m math_rag download --config $(CONFIG)

prepare:
	$(PYTHON) -m math_rag prepare --config $(CONFIG)

notebook:
	$(PYTHON) -m math_rag notebook --execute
