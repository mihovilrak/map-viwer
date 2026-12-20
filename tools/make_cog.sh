#!/usr/bin/env bash
#
# Convert a raster to a Cloud Optimized GeoTIFF in EPSG:3857, using the same
# GDAL options as the backend's raster ingest (single gdalwarp pass, no
# intermediate file). Uploading through the API does this automatically; this
# script is for preparing files by hand.
#
# Usage: ./tools/make_cog.sh <input> <output_cog.tif> [resampling]
#   resampling: GDAL resampling method (default: bilinear; use "near" for
#               categorical or paletted rasters)
#
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <input> <output_cog.tif> [resampling]" >&2
  exit 1
fi

gdalwarp -overwrite -t_srs EPSG:3857 -r "${3:-bilinear}" -of COG \
  -co COMPRESS=DEFLATE -co STATISTICS=YES -co BIGTIFF=IF_SAFER \
  "$1" "$2"
echo "Created COG at $2 (EPSG:3857)"
