#!/usr/bin/env bash
# Start the development stack (PostGIS, FastAPI with reload, Vite) and wait
# until every service reports healthy.
#
# Usage: ./scripts/start-local.sh
set -euo pipefail

cd "$(dirname "$0")/.."

info() { printf '\033[0;32m[INFO]\033[0m %s\n' "$*"; }
error() { printf '\033[0;31m[ERROR]\033[0m %s\n' "$*" >&2; }

if ! docker compose version >/dev/null 2>&1; then
  error "Docker Compose v2 ('docker compose') is required."
  exit 1
fi

env_args=()
if [[ -f .env ]]; then
  env_args=(--env-file .env)
else
  info "No .env found; using built-in development defaults (see .env.example)."
fi

info "Starting PostGIS, backend and frontend..."
docker compose -f infra/docker-compose.dev.yml "${env_args[@]}" up -d --build --wait

info "Services are ready:"
info "  Frontend:     http://localhost:5173"
info "  Backend API:  http://localhost:8000/docs"
info "Logs: make logs   Stop: make down"
