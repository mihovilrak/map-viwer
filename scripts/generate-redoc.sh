#!/bin/bash
# Generate Redoc HTML documentation from OpenAPI spec
# Usage: ./scripts/generate-redoc.sh [openapi-url] [output-path]

OPENAPI_URL="${1:-http://localhost:8000/openapi.json}"
OUTPUT_PATH="${2:-docs/_generated/redoc.html}"

# Create output directory if it doesn't exist
mkdir -p "$(dirname "$OUTPUT_PATH")"

# Generate Redoc HTML
npx --yes redoc-cli bundle "$OPENAPI_URL" -o "$OUTPUT_PATH"

echo "Redoc documentation generated at: $OUTPUT_PATH"

