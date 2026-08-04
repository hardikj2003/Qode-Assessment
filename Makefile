.PHONY: help install install-dev demo collect analyze test cov lint fmt type check bench clean

PYTHON ?= python3.12
VENV   := .venv
BIN    := $(VENV)/bin

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

$(VENV):
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip

install: $(VENV)  ## Install runtime dependencies
	$(BIN)/pip install -r requirements.txt

install-dev: $(VENV)  ## Install runtime + development dependencies
	$(BIN)/pip install -r requirements-dev.txt

demo: ## Run the full pipeline on generated fixture data
	$(BIN)/python main.py demo

collect: ## Scrape tweets (needs Chrome; credentials recommended)
	$(BIN)/python main.py collect --target 2000

analyze: ## Re-analyse data already on disk
	$(BIN)/python main.py analyze

test: ## Run the test suite
	$(BIN)/python -m pytest

cov: ## Run tests with a coverage report
	$(BIN)/python -m pytest --cov=src --cov-report=term-missing --cov-report=html

lint: ## Lint
	$(BIN)/python -m ruff check src tests main.py scripts

fmt: ## Auto-fix lint findings
	$(BIN)/python -m ruff check --fix src tests main.py scripts

type: ## Type-check
	$(BIN)/python -m mypy src

check: lint type test  ## Lint, type-check and test

bench: ## Benchmark storage codecs and pipeline throughput
	$(BIN)/python -m scripts.benchmark_storage

clean: ## Remove generated artefacts and caches
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf data/raw/* data/processed/* data/checkpoints/* logs/*