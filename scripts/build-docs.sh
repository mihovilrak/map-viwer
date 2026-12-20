#!/usr/bin/env bash
# Build every documentation artefact and the Docusaurus site.
#
#   1. Sphinx (backend reference)      -> docs/static/backend/sphinx/
#   2. Redoc (OpenAPI reference)       -> docs/static/backend/api.html
#   3. TypeDoc (frontend reference)    -> docs/docs/frontend/reference/
#   4. Docusaurus                      -> docs/build/
#
# No running backend or database is required. Node dependencies are installed
# with `npm ci` when node_modules is missing.
#
# Usage: ./scripts/build-docs.sh
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "${root}"

step() { printf '\n\033[0;32m==> %s\033[0m\n' "$*"; }
npm_install() { [ -d "$1/node_modules" ] || (cd "$1" && npm ci); }

step "Sphinx"
(cd backend && uv run --frozen --group docs sphinx-build -W --keep-going -b html docs/source docs/build/html)
rm -rf docs/static/backend/sphinx
mkdir -p docs/static/backend/sphinx
cp -r backend/docs/build/html/. docs/static/backend/sphinx/

step "Redoc"
./scripts/generate-redoc.sh docs/static/backend/api.html

step "TypeDoc"
npm_install frontend
(cd frontend && npm run docs:typedoc)

step "Docusaurus"
npm_install docs
(cd docs && npm run build)

step "Done: docs/build/"
