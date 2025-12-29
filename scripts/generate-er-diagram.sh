#!/bin/bash
# Generate ER diagram from database
# Usage: ./scripts/generate-er-diagram.sh [database-url] [output-path]

DATABASE_URL="${1:-postgresql://gis:gis@localhost:5432/gis}"
OUTPUT_PATH="${2:-docs/_generated/er_diagram.png}"

# Create output directory if it doesn't exist
mkdir -p "$(dirname "$OUTPUT_PATH")"

# Generate ER diagram using ERAlchemy
# Note: Requires Graphviz to be installed on the system
# On Ubuntu/Debian: sudo apt-get install graphviz
# On macOS: brew install graphviz
# On Windows: Download from https://graphviz.org/download/

python -m eralchemy -i "$DATABASE_URL" -o "$OUTPUT_PATH"

echo "ER diagram generated at: $OUTPUT_PATH"
echo "Note: If this fails, ensure Graphviz is installed on your system."

