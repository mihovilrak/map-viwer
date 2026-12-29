# Sample data

Small datasets for manual testing, demos and the integration tests.

## CRS samples

Each keeps its coordinate system and is transformed for the map:

| File                    | Geometry    | Source CRS                      |
| ----------------------- | ----------- | ------------------------------- |
| `points_wgs84.geojson`  | Points      | EPSG:4326 (WGS 84)              |
| `lines_utm33n.geojson`  | LineStrings | EPSG:32633 (UTM zone 33N)       |
| `polygons_3857.geojson` | Polygons    | EPSG:3857 (as the map)          |

All samples cover Croatia (cities, motorways, national parks, airports, a
synthetic elevation model and a land-cover raster), so they overlap on the
map. Regenerate them with `uv run tools/make_sample_data.py`.

## Format samples

[`testdata/`](testdata/README.md) has one file per supported input format
(GeoJSON, GeoPackage, zipped Shapefile, GeoTIFF, COG). Upload one to a
running backend with:

```bash
uv run tools/test_upload.py --sample shapefile   # geojson, geopackage, geotiff, cog
uv run tools/test_upload.py --file backend/sample-data/lines_utm33n.geojson
```
