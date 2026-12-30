# Backend

The backend is a FastAPI application (Python 3.15) in `backend/`, managed
with [uv](https://docs.astral.sh/uv/).

- [HTTP API reference](./api.md) (Redoc)
- [Python API reference](pathname:///backend/sphinx/index.html) (Sphinx)
- Swagger UI on a running backend: [http://localhost:8000/docs](http://localhost:8000/docs)

## Layout

| Path                          | Contents |
| ----------------------------- | -------- |
| `app/main.py`                 | App factory, lifespan (DB pool, stale-job cleanup), CORS, `/health` |
| `app/core/config.py`          | Settings (`pydantic-settings`, read from environment / `.env`) |
| `app/api/`                    | Routers: `ingest.py` (upload, jobs), `layers.py`, `tiles.py`; `deps.py` (dependencies) |
| `app/schemas.py`              | Public response models |
| `app/db/`                     | `LayerMetadata` model, connection pool, `LayerRepository` (PostGIS and in-memory) |
| `app/services/ingestion.py`   | File-kind detection, zip inspection, the ingestion pipeline |
| `app/services/ingest_vector.py` | `ogr2ogr` import into `layer_data.vec_<id>` |
| `app/services/ingest_raster.py` | GDAL to a Cloud Optimized GeoTIFF |
| `app/services/ingestion_job.py` | File-based job store |
| `app/services/upload_storage.py` | Streaming upload storage with a size limit |
| `app/services/vector_tiles.py` | `ST_AsMVT` tile rendering |
| `app/utils/`                  | GDAL subprocess helpers, coordinate helpers |
| `alembic/`                    | Database migrations (they own the schema) |
| `tests/`                      | pytest suite |

## Development

```bash
cd backend
uv sync --all-groups                 # creates .venv with Python 3.15
uv run alembic upgrade head          # needs DATABASE_URL
uv run uvicorn app.main:app --reload # or: make up (whole stack in Docker)
```

GDAL command-line tools (`ogr2ogr`, `gdalwarp`) must be on `PATH` for
ingestion; the Docker image already has them.

## Quality checks

```bash
uv run ruff check . && uv run ruff format --check .
uv run ty check
uv run pytest -m "not integration"   # fast unit tests
uv run pytest                        # + integration tests (needs Docker)
uv run pytest -n auto                # the same on all processors
```

Integration tests start a PostGIS container with testcontainers. Set
`TEST_DATABASE_URL` to use an existing database instead. The build fails if
coverage drops below 70% (it is currently about 98%).

## Python documentation

Docstrings use the Google style and are rendered by Sphinx (autodoc,
napoleon, MyST):

```bash
make docs   # = uv run sphinx-build -W --keep-going -b html docs/source docs/build/html
```

Warnings fail the build.

## Migrations

```bash
uv run alembic upgrade head
uv run alembic revision -m "describe the change"
```

The Docker entrypoint runs `alembic upgrade head` on start unless
`SKIP_MIGRATIONS=1`. See [Migrations](../database/migrations.md).
