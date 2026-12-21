#!/bin/bash
#
# Generate ER diagram from database using ERAlchemy.
# Requires uv and Graphviz (eralchemy runs via uvx; no install needed).
#
# Usage: ./scripts/generate-er-diagram.sh [database-url] [output-path]
#

set -euo pipefail

err() {
  echo "[$(date +'%Y-%m-%dT%H:%M:%S%z')]: $*" >&2
}

main() {
  local database_url="${1:-postgresql://gis:gis@localhost:5432/gis}"
  local output_path="${2:-docs/_generated/er_diagram.png}"

  # Create output directory if it doesn't exist
  mkdir -p "$(dirname "${output_path}")"

  # Generate ER diagram using ERAlchemy
  # Note: Requires Graphviz to be installed on the system
  # On Ubuntu/Debian: sudo apt-get install graphviz
  # On macOS: brew install graphviz
  # On Windows: Download from https://graphviz.org/download/

  if ! uvx --with psycopg2-binary eralchemy -i "${database_url}" -o "${output_path}"; then
    err "Failed to generate ER diagram"
    err "Note: If this fails, ensure Graphviz is installed on your system."
    exit 1
  fi

  echo "ER diagram generated at: ${output_path}"
}

main "$@"

