PYTHON ?= python3

.PHONY: help install build up down restart clean logs test test-api test-web test-pipeline \
        lint format coverage contract dev-api dev-web preview features train inference backfill \
        ingest sync-atlas

help:
	@echo "install      bootstrap .venv and install backend, pipeline, scripts, and frontend deps"
	@echo "dev-api      run the FastAPI service on :8000 (reload)"
	@echo "dev-web      run the Vite dev server on :5173"
	@echo "preview      build the site and serve it on :4319, proxying /api"
	@echo "up / down    start / stop the docker stack (add --profile mlops for MLflow)"
	@echo "test         run backend + pipeline + frontend test suites"
	@echo "test-api     FastAPI tests (offline, dependency-overridden)"
	@echo "test-pipeline  pipeline unit tests; add MONGO_URI for the integration suite"
	@echo "test-web     Vitest"
	@echo "lint         ruff + black (backend scripts pipeline tests) + tsc + oxlint"
	@echo "format       black + ruff --fix (backend scripts pipeline tests)"
	@echo "coverage     backend + pipeline/scripts pytest coverage reports"
	@echo "contract     regenerate backend/openapi.json and frontend/src/api/generated.ts"
	@echo "features / train / inference   run a pipeline stage"
	@echo "ingest / backfill / sync-atlas data jobs (see docs/handoff.md)"

install:
	@test -x .venv/bin/python || $(PYTHON) -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install \
		-r backend/requirements.txt \
		-r pipeline/requirements.txt \
		-r scripts/requirements.txt \
		ruff black pytest-cov mongomock
	cd frontend && npm ci

# --- development -----------------------------------------------------------

dev-api:
	.venv/bin/python -m uvicorn app.main:app --app-dir backend --reload --port 8000

dev-web:
	cd frontend && npm run dev

# Production bundle with the same /api proxy the dev server uses: the only way
# to look at a build without spending a Netlify deploy (quota is shared).
preview:
	cd frontend && npm run build && npx vite preview --port 4319

# --- containers ------------------------------------------------------------

build:
	docker compose build

up:
	docker compose up -d

down:
	docker compose down

restart: down build up

clean:
	docker compose down --rmi local
	docker image prune -f

logs:
	docker compose logs -f

# --- quality ---------------------------------------------------------------

test: test-api test-pipeline test-web

test-api:
	.venv/bin/python -m pytest backend/tests -q

test-pipeline:
	.venv/bin/python -m pytest tests/unit -q

test-web:
	cd frontend && npm test

lint:
	.venv/bin/python -m ruff check backend scripts pipeline tests
	.venv/bin/python -m black --check backend scripts pipeline tests
	cd frontend && npm run typecheck && npm run lint

format:
	.venv/bin/python -m black backend scripts pipeline tests
	.venv/bin/python -m ruff check --fix backend scripts pipeline tests

coverage:
	.venv/bin/python -m pytest backend/tests --cov=backend/app --cov-report=term-missing
	.venv/bin/python -m pytest tests/unit --cov=pipeline --cov=scripts --cov-report=term-missing

contract:
	.venv/bin/python backend/scripts/dump_openapi.py
	npm --prefix frontend run gen:api

# --- data ------------------------------------------------------------------

backfill:
	.venv/bin/python scripts/backfill_historical_data.py

ingest:
	.venv/bin/python scripts/ingest_weather.py

# --- pipeline stages (Batch E: pandas, no Spark) ----------------------------

features:
	.venv/bin/python -m pipeline.features

train:
	.venv/bin/python -m pipeline.train

inference:
	.venv/bin/python -m pipeline.inference

sync-atlas:
	.venv/bin/python scripts/sync_to_atlas.py
