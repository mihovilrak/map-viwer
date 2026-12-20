#!/bin/bash
#
# Ingest a vector file into PostGIS database.
# Transforms the input vector data to EPSG:3857 (Web Mercator) during ingestion.
#
# Requires GDAL/OGR installed and DATABASE_URL environment variable set.
#
# NOTE: this is a low-level helper. It writes a plain table into the `public`
# schema and does NOT register a layer, so the result is not visible in the
# app. To add a layer to the map viewer, upload through the API instead
# (`uv run tools/test_upload.py --file <path>`), which stores data in
# `layer_data.vec_<id>` and records it in the `layers` table.
#
# Usage: ./tools/ingest_vector.sh <vector_file> <layer_name>
#

set -euo pipefail

err() {
  echo "[$(date +'%Y-%m-%dT%H:%M:%S%z')]: $*" >&2
}

main() {
  if [[ $# -lt 2 ]]; then
    err "Usage: $0 <vector_file> <layer_name>"
    exit 1
  fi

  local input="$1"
  local layer="$2"

  if [[ -z "${DATABASE_URL:-}" ]]; then
    err "DATABASE_URL env var is required (e.g., postgresql://gis:gis@localhost:5432/gis)"
    exit 1
  fi

  if ! ogr2ogr -f "PostgreSQL" "${DATABASE_URL}" "${input}" -nln "${layer}" \
    -lco GEOMETRY_NAME=geom -t_srs EPSG:3857 -overwrite; then
    err "Failed to ingest vector file"
    exit 1
  fi

  echo "Ingested ${input} into ${layer} (transformed to EPSG:3857)"
}

main "$@"

