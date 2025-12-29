.PHONY: help start stop logs test clean

# Default target
help:
	@echo "Map Viewer - Development Commands"
	@echo ""
	@echo "Available commands:"
	@echo "  make start       - Start all services (PostGIS, Tegola, Backend, Frontend)"
	@echo "  make stop        - Stop all services"
	@echo "  make logs        - View logs from all services"
	@echo "  make test        - Run all tests (backend + frontend)"
	@echo "  make clean       - Stop services and remove volumes"
	@echo "  make help        - Show this help message"
	@echo ""

start:
	@echo "Starting Map Viewer services..."
	@if [ -f scripts/start-local.sh ]; then \
		bash scripts/start-local.sh; \
	else \
		docker compose -f infra/docker-compose.dev.yml up -d; \
	fi

stop:
	@echo "Stopping Map Viewer services..."
	@docker compose -f infra/docker-compose.dev.yml down

logs:
	@docker compose -f infra/docker-compose.dev.yml logs -f

test:
	@echo "Running backend tests..."
	@cd backend && uv run pytest
	@echo "Running frontend tests..."
	@cd frontend && npm test

clean:
	@echo "Stopping services and removing volumes..."
	@docker compose -f infra/docker-compose.dev.yml down -v

