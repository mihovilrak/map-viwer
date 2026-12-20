#!/usr/bin/env bash
# Generate a standalone Redoc HTML page for the backend API.
#
# The OpenAPI schema is exported directly from the FastAPI app, so neither a
# running server nor a database is needed.
#
# Usage: ./scripts/generate-redoc.sh [output-html]
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
output="${1:-${root}/docs/static/backend/api.html}"
schema="${root}/docs/_generated/openapi.json"

mkdir -p "$(dirname "${schema}")" "$(dirname "${output}")"

(cd "${root}/backend" && uv run --frozen python -c \
  "import json; from app.main import app; print(json.dumps(app.openapi(), indent=2))") >"${schema}"

npx --yes @redocly/cli@${REDOCLY_CLI_VERSION:-2.97.0} build-docs "${schema}" --output "${output}"
echo "Redoc page written to ${output}"
