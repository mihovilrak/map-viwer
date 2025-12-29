#!/bin/bash
#
# Generate Redoc HTML documentation from OpenAPI spec.
#
# Usage: ./scripts/generate-redoc.sh [openapi-url] [output-path]
#

set -euo pipefail

err() {
  echo "[$(date +'%Y-%m-%dT%H:%M:%S%z')]: $*" >&2
}

main() {
  local openapi_url="${1:-http://localhost:8000/openapi.json}"
  local output_path="${2:-docs/_generated/redoc.html}"

  # Create output directory if it doesn't exist
  mkdir -p "$(dirname "${output_path}")"

  # Generate Redoc HTML
  if ! npx --yes redoc-cli bundle "${openapi_url}" -o "${output_path}"; then
    err "Failed to generate Redoc documentation"
    exit 1
  fi

  echo "Redoc documentation generated at: ${output_path}"
}

main "$@"

