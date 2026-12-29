# Architecture

Three services: a Preact single-page app served by nginx, a FastAPI backend,
and PostgreSQL/PostGIS. The backend renders both vector and raster tiles
itself; there is no separate tile server.

```mermaid
graph LR
    Browser[Browser<br/>Preact + OpenLayers]
    subgraph frontend[frontend container]
        Nginx[nginx<br/>SPA, proxy, tile cache]
    end
    subgraph backend[backend container]
        API[FastAPI]
        Storage[(backend_data<br/>uploads, jobs, COGs)]
    end
    DB[(PostgreSQL 19<br/>PostGIS 3.7)]

    Browser -->|/, /assets| Nginx
    Browser -->|/api, /tiles| Nginx
    Nginx -->|proxy| API
    API -->|ST_AsMVT, metadata| DB
    API -->|rio-tiler| Storage
    API -->|ogr2ogr| DB
    API -->|GDAL| Storage
```

In development, the Vite dev server takes nginx's place and proxies `/api`,
`/tiles`, `/health`, `/docs` and `/redoc` to the backend.

## Upload and ingestion

```mermaid
sequenceDiagram
    participant UI as Frontend
    participant API as FastAPI
    participant BG as Background task
    participant DB as PostGIS
    participant FS as Storage

    UI->>API: POST /api/layers/upload (multipart file, layer_name)
    API->>FS: stream to uploads/<upload_id>/ (size-limited)
    API->>FS: create jobs/<job_id>.json (pending)
    API-->>UI: 202 {job_id, upload_id, filename, status}
    API->>BG: run ingestion
    alt vector (GeoJSON, zipped Shapefile, GPKG, KML/KMZ, GML, GPX, DXF, FGB)
        BG->>DB: ogr2ogr → layer_data.vec_<id>
    else raster (GeoTIFF, IMG, JP2)
        BG->>FS: gdal_translate → cog/<id>.tif (COG)
    end
    BG->>DB: INSERT INTO layers
    BG->>FS: job completed / failed, delete upload
    loop until completed or failed
        UI->>API: GET /api/layers/jobs/{job_id}
    end
    UI->>API: GET /api/layers
```

Zip archives are never extracted: after checking the member count and total
uncompressed size, GDAL reads the main dataset in place through `/vsizip/`
(hidden files and `__MACOSX` are ignored).

On startup the backend fails jobs a previous process left `pending` or
`processing` and removes their leftover uploads. Finished job files are deleted
after `JOB_RETENTION_HOURS` (default 7 days), checked at startup and hourly;
after that `GET /api/layers/jobs/{job_id}` returns 404.

## Tile requests

```mermaid
sequenceDiagram
    participant Map as OpenLayers
    participant Nginx
    participant API as FastAPI
    participant DB as PostGIS
    participant FS as COG

    Map->>Nginx: GET /tiles/vector/{id}/{z}/{x}/{y}.pbf
    alt cached
        Nginx-->>Map: tile (X-Cache-Status: HIT)
    else
        Nginx->>API: proxy
        API->>DB: ST_AsMVT over layer_data.vec_<id>
        API-->>Nginx: 200 MVT or 204 empty
        Nginx-->>Map: tile (cached 24 h)
    end

    Map->>Nginx: GET /tiles/raster/{id}/{z}/{x}/{y}.png
    Nginx->>API: proxy (if not cached)
    API->>FS: rio-tiler reads the COG window
    API-->>Nginx: PNG (transparent outside the data)
```

## Components

### Frontend (`frontend/`)

Preact 11, TypeScript, OpenLayers 10, built by Vite 8. A desktop-GIS layout:
a QGIS-style layers panel with swatches and raster legends, basemap switcher,
map tools (zoom box, extent history, identify, measure), a status bar with
coordinates and scale, a layer properties dialog for symbology and labels,
and an upload dialog with progress and job polling. Vector layers are MVT
tile layers (source layer `layer`) styled in the browser; rasters are PNG
tiles rendered by the backend.

### Backend (`backend/`)

FastAPI on Python 3.15.

- `app/api/` — routers for uploads/jobs, layers and tiles.
- `app/services/` — ingestion (file-type detection, zip safety, `ogr2ogr`,
  GDAL for rasters), the file-based job store, upload storage and MVT rendering.
- `app/db/` — `LayerRepository` protocol with PostgreSQL and in-memory
  implementations, and the psycopg connection pool.
- Alembic owns the schema; `docker-entrypoint.sh` runs `alembic upgrade head`.

Ingestion runs as a FastAPI background task in the API process. Job state is a
JSON file per job; jobs still pending when the process restarts are marked
failed on startup. The job store is local to the host, so run one backend
replica (or move jobs to a shared queue before scaling out).

### Database

PostgreSQL 19 + PostGIS 3.7: the `layers` metadata table and one table per
vector layer in the `layer_data` schema. See [Database Schema](../database/schema.md).

## Ports

| Service              | Dev                 | Prod                      |
| -------------------- | ------------------- | ------------------------- |
| Frontend             | 5173 (Vite)         | `HTTP_PORT` (default 80)  |
| Backend              | 8000                | internal only             |
| PostgreSQL           | 5432                | internal only             |

Dev ports are bound to `127.0.0.1`.

## Coordinate system

Layers are stored in the coordinate system of their source. The map uses
EPSG:3857 (Web Mercator): PostGIS transforms geometries for vector tiles, helped
by an index on the transformed geometry, and rio-tiler reprojects raster tiles.
nginx caches both. Extents and the geometry editing API also use EPSG:3857.
