#!/usr/bin/env bash
set -euo pipefail

# Usage: ./tools/make_cog.sh input.tif output_cog.tif

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <input.tif> <output_cog.tif>"
  exit 1
fi

INPUT="$1"
OUTPUT="$2"

TEMP_WARPED="${INPUT%.*}_3857.tif"
gdalwarp -t_srs EPSG:3857 -r bilinear "$INPUT" "$TEMP_WARPED"
gdal_translate -of COG -co COMPRESS=LZW -co OVERVIEWS=AUTO "$TEMP_WARPED" "$OUTPUT"
rm -f "$TEMP_WARPED"
echo "Created COG at $OUTPUT (transformed to EPSG:3857)"

