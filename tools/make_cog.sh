#!/bin/bash
#
# Convert a raster file to Cloud Optimized GeoTIFF (COG) format.
# Transforms the input raster to EPSG:3857 (Web Mercator) before COG creation.
#
# Usage: ./tools/make_cog.sh <input.tif> <output_cog.tif>
#

set -euo pipefail

err() {
  echo "[$(date +'%Y-%m-%dT%H:%M:%S%z')]: $*" >&2
}

main() {
  if [[ $# -lt 2 ]]; then
    err "Usage: $0 <input.tif> <output_cog.tif>"
    exit 1
  fi

  local input="$1"
  local output="$2"
  local temp_warped="${input%.*}_3857.tif"

  if ! gdalwarp -t_srs EPSG:3857 -r bilinear "${input}" "${temp_warped}"; then
    err "Failed to transform raster to EPSG:3857"
    exit 1
  fi

  if ! gdal_translate -of COG -co COMPRESS=LZW -co OVERVIEWS=AUTO "${temp_warped}" "${output}"; then
    err "Failed to create COG"
    rm -f "${temp_warped}"
    exit 1
  fi

  rm -f "${temp_warped}"
  echo "Created COG at ${output} (transformed to EPSG:3857)"
}

main "$@"

