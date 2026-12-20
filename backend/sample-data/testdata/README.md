# Test Data for Map Viewer Uploads

This directory contains sample geospatial data files for testing the upload functionality of the Map Viewer application.

## Test Files

| File | Type | Description |
|------|------|-------------|
| `sample.geojson` | GeoJSON | 5 major US cities as Point features (WGS84) |
| `sample.tif` | GeoTIFF | 20x20 pixel raster from GDAL test suite |
| `sample_cog.tif` | Cloud Optimized GeoTIFF | COG created from sample.tif |
| `sample.gpkg` | GeoPackage | GeoPackage with US cities layer |
| `sample_shapefile.zip` | ESRI Shapefile (zipped) | Shapefile with US cities (multi-file format in zip) |

## Directory Structure

```
backend/sample-data/testdata/
├── README.md              # This file
├── sample.geojson         # GeoJSON vector file
├── sample.tif             # GeoTIFF raster file
├── sample_cog.tif         # Cloud Optimized GeoTIFF
├── sample.gpkg            # GeoPackage vector file
├── sample_shapefile.zip   # Zipped Shapefile
└── sample_shapefile/      # Extracted shapefile components
    ├── sample_points.shp
    ├── sample_points.shx
    ├── sample_points.dbf
    └── sample_points.prj
```

## Usage

### Via curl (command line)

```bash
# Upload GeoJSON
curl -X POST "http://localhost:8000/api/layers/upload" \
  -F "file=@backend/sample-data/testdata/sample.geojson" \
  -F "layer_name=test_geojson"

# Upload GeoTIFF (layer_name is optional for every format)
curl -X POST "http://localhost:8000/api/layers/upload" \
  -F "file=@backend/sample-data/testdata/sample.tif"

# Upload COG
curl -X POST "http://localhost:8000/api/layers/upload" \
  -F "file=@backend/sample-data/testdata/sample_cog.tif"

# Upload GeoPackage
curl -X POST "http://localhost:8000/api/layers/upload" \
  -F "file=@backend/sample-data/testdata/sample.gpkg" \
  -F "layer_name=test_geopackage"

# Upload Shapefile (zipped)
curl -X POST "http://localhost:8000/api/layers/upload" \
  -F "file=@backend/sample-data/testdata/sample_shapefile.zip" \
  -F "layer_name=test_shapefile"
```

### Via the frontend

1. Open the app and click **Upload**.
2. Drop one of the files or click to browse; the layer name is optional and
   defaults to the file name.
3. Click **Upload** and wait for the ingestion job to finish.

### Via the helper script

```bash
uv run tools/test_upload.py --sample geopackage   # geojson, shapefile, geotiff, cog
```

## Test Data Sources

- `sample.tif`: GDAL test suite byte.tif (20x20 pixel test raster)
- `sample.geojson`: Custom GeoJSON with 5 major US cities
- Other formats: Generated from sample.geojson using GDAL/ogr2ogr

## Supported formats

See the [HTTP API reference](../../../docs/docs/backend/api.md#supported-formats).

## Notes

- All vector data is automatically transformed to EPSG:3857 (Web Mercator) during ingestion
- All raster data is automatically converted to Cloud Optimized GeoTIFF (COG) format during ingestion
- Shapefiles must be uploaded as a ZIP file containing all required component files (.shp, .shx, .dbf, optionally .prj)
- Each upload returns `202` with a `job_id`; poll `GET /api/layers/jobs/{job_id}` until it is `completed`.


