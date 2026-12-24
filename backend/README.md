# Map Viewer backend

A FastAPI service that ingests vector and raster files, keeps layer metadata
in PostGIS and serves vector (MVT) and raster (PNG) XYZ tiles.

## Layout

```text
app/
├── main.py              # app factory, lifespan (DB pool), CORS, /health
├── core/config.py       # Settings (pydantic-settings, env vars / .env)
├── api/
│   ├── deps.py          # FastAPI dependencies (settings, pool, repo, jobs)
│   ├── ingest.py        # POST /api/layers/upload, GET /api/layers/jobs/{id}
│   ├── layers.py        # list / get / bbox / delete layers
│   └── tiles.py         # /tiles/vector/... .pbf and /tiles/raster/... .png
├── db/
│   ├── models.py        # LayerMetadata dataclass + API schemas
│   └── database.py      # LayerRepository protocol: in-memory + PostGIS
├── services/
│   ├── ingestion.py     # file-kind detection, name validation, pipeline
│   ├── ingestion_job.py # JSON-file job store
│   ├── upload_storage.py
│   ├── ingest_vector.py # ogr2ogr → layer_data.vec_<id> (EPSG:3857)
│   ├── ingest_raster.py # gdalwarp → COG (EPSG:3857)
│   └── vector_tiles.py  # ST_AsMVT tile query
└── utils/               # GDAL subprocess helpers, zip safety, geo math
alembic/                 # migrations (schema owner)
tests/                   # pytest; `integration` marker = PostGIS container
docs/source/             # Sphinx (autodoc + napoleon, Google docstrings)
```

## Setup

You need Python 3.15, [uv](https://docs.astral.sh/uv/), and GDAL command-line
tools (`gdal-bin`) for ingestion. You also need a PostGIS database. The quickest
is `docker compose -f ../infra/docker-compose.dev.yml up -d postgres`.

```bash
uv sync --all-groups               # .venv from uv.lock
cp ../.env.example .env            # adjust DATABASE_URL etc.
uv run alembic upgrade head        # create/upgrade the schema
uv run uvicorn app.main:app --reload
```

Open http://localhost:8000/docs for the interactive API docs.

## API

| Method & path                                | Purpose                                  |
| -------------------------------------------- | ---------------------------------------- |
| `POST /api/layers/upload`                    | Multipart `file` (+ optional `layer_name`); returns **202** with a `job_id` |
| `GET /api/layers/jobs/{job_id}`              | `pending` → `processing` → `completed` (with `layer`) or `failed` (with `error`) |
| `GET /api/layers`                            | All layers, oldest first                 |
| `GET /api/layers/{id}`                       | One layer                                |
| `GET /api/layers/{id}/bbox`                  | Extent in EPSG:3857 and lon/lat          |
| `DELETE /api/layers/{id}`                    | Drop the layer's table or COG; returns 204 |
| `GET /tiles/vector/{id}/{z}/{x}/{y}.pbf`     | MVT, source layer name `layer`           |
| `GET /tiles/raster/{id}/{z}/{x}/{y}.png`     | PNG rendered by rio-tiler                |
| `GET /health`                                | Liveness check                           |

The file type is detected from the extension:

- **Vector:** GeoJSON, a zipped Shapefile, GeoPackage, KML/KMZ, GML, GPX, DXF,
  FlatGeobuf, or a zip containing one of these.
- **Raster:** GeoTIFF, `.img`, JPEG2000.

Uploads are size-limited, and zips are checked for path traversal and zip
bombs.

## Configuration

Settings are read from environment variables or `backend/.env`. Names are
case-insensitive. [`.env.example`](../.env.example) documents every option.

| Variable                     | Default                              |
| ---------------------------- | ------------------------------------ |
| `DATABASE_URL`               | `postgresql://gis:gis@localhost:5432/gis` |
| `STORAGE_DIR`                | `<tmp>/map_viewer/uploads`           |
| `RASTER_CACHE_DIR`           | `<tmp>/map_viewer/cog`               |
| `ALLOW_ORIGINS`              | `http://localhost:5173` (JSON list or CSV) |
| `MAX_UPLOAD_SIZE_BYTES`      | 512 MiB                              |
| `MAX_ZIP_MEMBERS`            | 1000                                 |
| `MAX_ZIP_UNCOMPRESSED_BYTES` | 2 GiB                                |
| `COMMAND_TIMEOUT_SECONDS`    | 1800                                 |
| `DB_POOL_MIN_SIZE` / `DB_POOL_MAX_SIZE` | 1 / 10                    |
| `DB_STATEMENT_TIMEOUT_MS`    | 60000                                |
| `JOB_RETENTION_HOURS`        | 168 (finished job files; `0` keeps them) |
| `MAX_TABLE_PAGE_SIZE`        | 500 (attribute table rows per request) |
| `MAX_SELECTED_FEATURES`      | 100000 (features in one selection)   |
| `MAX_EDIT_FEATURES`          | 5000 (geometries loaded or saved at once) |

## Quality checks

```bash
uv run ruff format .            # format (ruff format --check . in CI)
uv run ruff check .             # lint
uv run ty check                 # types
uv run pytest -m "not integration"   # unit tests, no Docker
uv run pytest                   # + integration tests (testcontainers PostGIS)
uv run sphinx-build -W -b html docs/source docs/build/html
```

To run the integration tests against an existing database instead of a
container, set `TEST_DATABASE_URL`. Use a throwaway database.

To run the tests in Docker, use the same image CI could use:
`docker compose -f ../infra/docker-compose.test.yml run --rm --build test-runner`.

## Migrations

Alembic owns the schema. The Docker entrypoint runs `alembic upgrade head`
when the container starts; set `SKIP_MIGRATIONS=1` to disable this. To add a
migration:

```bash
uv run alembic revision -m "describe change"   # then edit alembic/versions/...
uv run alembic upgrade head
```

Vector data lives in the `layer_data` schema, in one table per layer
(`vec_<id>`). The `layers` table in `public` holds the metadata.

## Docker image

`Dockerfile` has these stages:

| Stage     | Purpose                                                     |
| --------- | ----------------------------------------------------------- |
| `builder` | `uv sync --frozen --no-dev` into `/app/.venv`               |
| `base`    | `gdal-bin` and a non-root `app` user                        |
| `test`    | Adds all dependency groups. The source is bind-mounted.     |
| `runtime` | The default stage: the venv and Alembic. Runs as non-root with a healthcheck. |

`g++` is installed only in the build stages, because `numexpr` (pulled in by
rio-tiler) has no Python 3.15 wheels yet.
