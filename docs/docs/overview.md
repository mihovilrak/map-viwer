# Overview

Map Viewer is a small web GIS: upload vector or raster files, and view them
as tiled layers on an interactive map.

## Features

- **Upload** GeoJSON, zipped Shapefiles, GeoPackage, KML/KMZ, GML, GPX, DXF,
  FlatGeobuf, GeoTIFF/COG, ERDAS IMG and JPEG 2000 (up to 512 MiB by default).
- **Asynchronous ingestion** with job status polling and upload progress.
- **Vector tiles** rendered on the fly by PostGIS (`ST_AsMVT`).
- **Raster tiles** rendered from Cloud Optimized GeoTIFFs by rio-tiler.
- **Layer management**: list, zoom to extent, show/hide, delete.
- **Layers keep their coordinate system**; the map draws them in EPSG:3857.

## Stack

| Part       | Technology                                                        |
| ---------- | ----------------------------------------------------------------- |
| Frontend   | Preact 11, TypeScript 6, OpenLayers 10, Vite 8                    |
| Backend    | Python 3.15, FastAPI, psycopg 3, Alembic, GDAL, rasterio, rio-tiler |
| Database   | PostgreSQL 19 + PostGIS 3.7                                       |
| Serving    | nginx 1.31 (SPA, reverse proxy, tile cache)                       |
| Tooling    | uv, ruff, ty, pytest, Sphinx; npm, ESLint, Prettier, Vitest, Playwright, TypeDoc; Docker Compose |

## How it works

1. The browser uploads a file to `POST /api/layers/upload` and gets `202` with a `job_id`.
2. A background task imports it: vectors with `ogr2ogr` into
   `layer_data.vec_<id>`, rasters with GDAL into a COG.
3. The frontend polls `GET /api/layers/jobs/{job_id}` until it is `completed`,
   then reloads `GET /api/layers`.
4. OpenLayers requests `/tiles/vector/{id}/{z}/{x}/{y}.pbf` or
   `/tiles/raster/{id}/{z}/{x}/{y}.png`; nginx caches the tiles.

See [Architecture](./infrastructure/architecture.md) for diagrams.

## Documentation map

- [Quick start](./quickstart.md) — run it locally.
- [Frontend](./frontend/introduction.md) — app structure and TypeScript API.
- [Backend](./backend/introduction.md) — services, Python API (Sphinx) and HTTP API (Redoc).
- [Database](./database/schema.md) — schema, ingestion commands, migrations.
- [Infrastructure](./infrastructure/architecture.md) — architecture, nginx, deployment.
- [Troubleshooting](./troubleshooting.md).
