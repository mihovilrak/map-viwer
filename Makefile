.DEFAULT_GOAL := help
.PHONY: help install lint format typecheck test test-unit test-integration \
        coverage docs build up down logs clean prod-up prod-down check

DEV_COMPOSE  := docker compose -f infra/docker-compose.dev.yml
PROD_COMPOSE := docker compose -f infra/docker-compose.prod.yml
ENV_FILE     := $(if $(wildcard .env),--env-file .env,)

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

install: ## Install backend (uv) and frontend (npm) dependencies
	cd backend && uv sync --all-groups
	cd frontend && npm ci

lint: ## Lint backend (ruff) and frontend (eslint, prettier)
	cd backend && uv run ruff check . && uv run ruff format --check .
	cd frontend && npm run lint && npm run format:check

format: ## Auto-format backend and frontend
	cd backend && uv run ruff check --fix . && uv run ruff format .
	cd frontend && npm run lint:fix && npm run format

typecheck: ## Type-check backend (ty) and frontend (tsc)
	cd backend && uv run ty check
	cd frontend && npm run typecheck

test: ## Run all tests (backend integration tests need Docker)
	cd backend && uv run pytest
	cd frontend && npm test

test-unit: ## Backend unit tests only + frontend tests
	cd backend && uv run pytest -m "not integration"
	cd frontend && npm test

test-integration: ## Backend integration tests (testcontainers PostGIS)
	cd backend && uv run pytest -m integration --no-cov

coverage: ## Backend + frontend tests with coverage reports
	cd backend && uv run pytest --cov-report=html
	cd frontend && npm run test:coverage

check: lint typecheck test ## Everything CI runs (except Docker builds)

docs: ## Build Sphinx backend docs (warnings are errors)
	cd backend && uv run sphinx-build -W --keep-going -b html docs/source docs/build/html

build: ## Build backend and frontend Docker images
	docker build -t map-viewer-backend backend
	docker build -t map-viewer-frontend --target production frontend

up: ## Start the dev stack (PostGIS, backend with reload, Vite)
	$(DEV_COMPOSE) $(ENV_FILE) up -d --build

down: ## Stop the dev stack
	$(DEV_COMPOSE) $(ENV_FILE) down

logs: ## Follow dev stack logs
	$(DEV_COMPOSE) $(ENV_FILE) logs -f

clean: ## Stop the dev stack and delete its volumes (DESTROYS dev data)
	$(DEV_COMPOSE) $(ENV_FILE) down -v

prod-up: ## Start the production stack (needs POSTGRES_PASSWORD)
	$(PROD_COMPOSE) $(ENV_FILE) up -d --build

prod-down: ## Stop the production stack
	$(PROD_COMPOSE) $(ENV_FILE) down
