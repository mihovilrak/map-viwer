#!/bin/bash
#
# Build all documentation artifacts and Docusaurus site.
# Generates TypeDoc, Ladle, Redoc, ER diagrams, and builds the Docusaurus site.
#
# Usage: ./scripts/build-docs.sh
#

set -euo pipefail

err() {
  echo "[$(date +'%Y-%m-%dT%H:%M:%S%z')]: $*" >&2
}

main() {
  echo "Building documentation..."

  # Create output directories
  mkdir -p docs/_generated/typedoc
  mkdir -p docs/_generated
  mkdir -p docs/static/backend

  # 1. Generate TypeDoc (requires backend to be running or use pre-generated)
  echo "Generating TypeDoc..."
  cd frontend
  npm run docs:typedoc || err "TypeDoc generation skipped (backend may not be running)"
  cd ..

  # 2. Build Ladle
  echo "Building Ladle..."
  cd frontend
  npm run ladle:build || err "Ladle build skipped"
  # Copy Ladle build to Docusaurus static
  if [[ -d "build/ladle" ]]; then
    mkdir -p ../docs/static/ladle
    cp -r build/ladle/* ../docs/static/ladle/
    echo "Ladle copied to docs/static/ladle/"
  fi
  cd ..

  # 3. Generate Redoc (requires backend to be running)
  echo "Generating Redoc..."
  ./scripts/generate-redoc.sh http://localhost:8000/openapi.json docs/_generated/redoc.html || \
    err "Redoc generation skipped (backend may not be running)"

  # 4. Copy Redoc to Docusaurus static
  if [[ -f "docs/_generated/redoc.html" ]]; then
    cp docs/_generated/redoc.html docs/static/backend/api.html
    echo "Redoc copied to docs/static/backend/api.html"
  fi

  # 5. Copy Sphinx documentation (if built)
  echo "Copying Sphinx documentation..."
  if [[ -d "backend/docs/build/html" ]]; then
    mkdir -p docs/static/backend/sphinx
    cp -r backend/docs/build/html/* docs/static/backend/sphinx/
    echo "Sphinx documentation copied to docs/static/backend/sphinx/"
  else
    err "Sphinx documentation not found (run 'cd backend && uv run sphinx-build docs/source docs/build/html' to generate)"
  fi

  # 6. Generate ER diagram (optional, requires database)
  echo "Generating ER diagram..."
  ./scripts/generate-er-diagram.sh postgresql://gis:gis@localhost:5432/gis docs/_generated/er_diagram.png || \
    err "ER diagram generation skipped (database may not be accessible)"

  # 7. Copy TypeDoc to Docusaurus docs
  echo "Copying TypeDoc documentation..."
  if [[ -d "docs/_generated/typedoc" ]]; then
    mkdir -p docs/docs/frontend
    find docs/_generated/typedoc -name "*.md" -exec cp --parents {} docs/docs/frontend/ \; 2>/dev/null || true
    echo "TypeDoc copied to docs/docs/frontend/"
  fi

  # 8. Copy database docs
  echo "Copying database documentation..."
  cp -r ../docs/database docs/docs/ 2>/dev/null || true

  # 9. Copy infrastructure docs
  echo "Copying infrastructure documentation..."
  cp -r ../infra/docs/* docs/docs/infrastructure/ 2>/dev/null || true
  cp -r ../infra/playbooks docs/docs/infrastructure/ 2>/dev/null || true

  # 10. Build Docusaurus
  echo "Building Docusaurus site..."
  cd docs
  if ! npm install; then
    err "Failed to install Docusaurus dependencies"
    exit 1
  fi
  if ! npm run build; then
    err "Failed to build Docusaurus site"
    exit 1
  fi
  cd ..

  echo "Documentation build complete!"
  echo "Output: docs/build/"
}

main "$@"

