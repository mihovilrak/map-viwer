# Tools

Helper scripts for exercising a running Map Viewer backend. The Python tools
are self-contained [PEP 723](https://peps.python.org/pep-0723/) scripts: `uv run`
installs their dependencies into a cached environment, no project setup needed.

## test_upload.py

Uploads a file, then follows the ingest job until it finishes.

```bash
uv run tools/test_upload.py                          # bundled GeoJSON sample
uv run tools/test_upload.py --sample geotiff
uv run tools/test_upload.py --file ~/data/roads.gpkg --layer-name Roads
uv run tools/test_upload.py --url https://example.com/data.geojson
uv run tools/test_upload.py --api-url http://localhost:8088 --no-wait
```

| Option         | Meaning                                                              |
| -------------- | -------------------------------------------------------------------- |
| `--sample`     | Bundled file from `backend/sample-data/testdata`: `cog`, `geojson`, `geopackage`, `geotiff`, `shapefile` (default `geojson`) |
| `--file`       | Local file to upload                                                 |
| `--url`        | Download this URL to a temporary file and upload it                  |
| `--api-url`    | Backend base URL (default `http://localhost:8000`)                   |
| `--layer-name` | Display name (default: file name)                                    |
| `--no-wait`    | Exit as soon as the upload is accepted                               |
| `--timeout`    | Seconds to wait for ingestion (default 300)                          |

`--sample`, `--file` and `--url` are mutually exclusive.

## mcp_server.py

An [MCP](https://modelcontextprotocol.io) server (stdio) that lets an AI
assistant drive the API. Tools: `list_samples`, `upload`, `job_status`,
`list_layers`, `delete_layer`.

```bash
MAP_VIEWER_API_URL=http://localhost:8000 uv run tools/mcp_server.py
```

`.cursor/mcp-config.json` registers it for Cursor. For Claude Code:

```bash
claude mcp add map-viewer -e MAP_VIEWER_API_URL=http://localhost:8000 -- uv run tools/mcp_server.py
```

## make_sample_data.py

Regenerates the demo datasets in `backend/sample-data/` (vector layers in
three CRSs plus synthetic rasters, all over Croatia so they overlap).

```bash
uv run tools/make_sample_data.py
```

## make_cog.sh

Converts a raster to a Cloud Optimized GeoTIFF in EPSG:3857 with the same GDAL
options the backend uses. Uploading through the API already does this; the
script is for preparing files by hand. Needs GDAL.

```bash
./tools/make_cog.sh input.tif output_cog.tif [resampling]   # default bilinear; "near" for categorical data
```

## ingest_vector.sh

Low-level `ogr2ogr` import of a vector file into PostGIS (`DATABASE_URL`). It
does **not** register a layer, so the result is not shown in the app — use
`test_upload.py --file` for that.

```bash
DATABASE_URL=postgresql://gis:gis@localhost:5432/gis ./tools/ingest_vector.sh roads.gpkg roads
```
