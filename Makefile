.PHONY: setup ingest train validate pipeline serve frontend-install frontend-dev frontend-build test lint check

setup:
	uv sync

ingest:
	uv run modelguard ingest --config configs/pipeline.yaml

train:
	uv run modelguard train --config configs/pipeline.yaml

validate:
	uv run modelguard validate --config configs/pipeline.yaml --policy configs/governance_thresholds.yaml

pipeline:
	uv run modelguard pipeline --config configs/pipeline.yaml --policy configs/governance_thresholds.yaml

serve:
	uv run uvicorn modelguard.api.app:app --host 0.0.0.0 --port 8000 --reload

frontend-install:
	cd frontend && npm install

frontend-dev:
	cd frontend && npm run dev

frontend-build:
	cd frontend && npm run build

test:
	uv run pytest -v

lint:
	uv run ruff check src tests

check: lint test
	cd frontend && npm run build && npm test
