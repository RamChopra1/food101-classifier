# Shortcuts for common tasks. Run `make help` to list them.
.PHONY: help install test lint format serve docker-build docker-run deploy

help:  ## Show this help
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

install:  ## Create .venv and install everything (needs uv)
	uv venv --python 3.12 && uv pip install -r requirements.txt && uv pip install -e .

test:  ## Run the test suite
	pytest -q

lint:  ## Check code style
	ruff check . && ruff format --check .

format:  ## Auto-format the code
	ruff format . && ruff check --fix .

serve:  ## Run the app locally on http://localhost:8080
	MODEL_DIR=models/serving uvicorn app.main:app --port 8080 --reload

docker-build:  ## Build the Docker image
	docker build -t food101 .

docker-run:  ## Run the Docker image on http://localhost:8080
	docker run --rm -p 8080:8080 food101

deploy:  ## Deploy to Google Cloud Run (needs PROJECT_ID=...)
	./scripts/deploy_cloud_run.sh
