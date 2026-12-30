#!/usr/bin/env bash
#
# Convert a raster to a Cloud Optimized GeoTIFF with the same GDAL options as the
# backend's raster ingest. The raster keeps its coordinate system and pixels.
# Uploading through the API does this automatically; this script is for preparing
# files by hand.
#
# Usage: ./tools/make_cog.sh <input> <output_cog.tif>
#
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <input> <output_cog.tif>" >&2
  exit 1
fi

gdal_translate -of COG \
  -co COMPRESS=DEFLATE -co STATISTICS=YES -co BIGTIFF=IF_SAFER \
  "$1" "$2"
echo "Created COG at $2"
