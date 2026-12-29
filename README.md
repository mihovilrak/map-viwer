# Map Viewer

Upload vector or raster geodata and view it on a web map.

- **Vectors** (GeoJSON, zipped Shapefile, GeoPackage, KML/KMZ, GML, GPX, DXF,
  FlatGeobuf) are loaded into PostGIS with `ogr2ogr`. The backend serves them
  as Mapbox Vector Tiles built with `ST_AsMVT`.
- **Rasters** (GeoTIFF, `.img`, JPEG2000) are converted to Cloud Optimized
  GeoTIFFs with `gdal_translate`. The backend serves them as PNG XYZ tiles with
  rio-tiler.
- Data keeps its own coordinate system. It is transformed to EPSG:3857 only to
  draw it on the map.
- Vector layers have a QGIS-style attribute table: sort, select and filter with
  expressions, edit cells, add, rename and delete fields, a field calculator
  that saves to PostGIS, and CSV export.
- Geometries can be edited on the map in an edit session with undo and redo:
  draw, move, rotate, scale, split, reshape, merge, holes, parts, offset and
  simplify, with snapping, topological editing and a construction panel for
  exact distances, angles and coordinates. New empty layers can be created.

| Part     | Stack                                                            |
| -------- | ---------------------------------------------------------------- |
| Backend  | Python 3.15, FastAPI, psycopg 3, Alembic, GDAL, rio-tiler, uv    |
| Database | PostgreSQL 19 + PostGIS 3.7                                      |
| Frontend | Preact 11, TypeScript 6, OpenLayers 10, Vite 8                   |
| Serving  | nginx 1.31 (static files + reverse proxy), Docker Compose        |
| Docs     | Sphinx (Python), TypeDoc, Redoc (OpenAPI), Docusaurus (site)     |
| Quality  | ruff, ty, pytest + testcontainers; ESLint, Prettier, Vitest      |

## Quick start (Docker)

```bash
cp .env.example .env        # optional, the dev stack has defaults
make up                     # or: ./scripts/start-local.sh
```

| Service      | URL                          |
| ------------ | ---------------------------- |
| Frontend     | http://localhost:5173        |
| API (Swagger)| http://localhost:8000/docs   |
| PostGIS      | localhost:5432 (`gis`/`gis`) |

To upload a sample file from the command line, run
`uv run tools/test_upload.py --sample geojson` (see [tools/README.md](tools/README.md)).

### Production

```bash
POSTGRES_PASSWORD=$(openssl rand -hex 24) make prod-up    # serves on :80 (HTTP_PORT)
```

nginx in the frontend image serves the static app and forwards `/api`,
`/tiles` and `/health` to the backend, so everything is on one origin. Put a
TLS-terminating proxy in front of it; see
[infra/nginx.conf.example](infra/nginx.conf.example).

> **Upgrading from PostgreSQL 17:** the database moved to PostgreSQL 19 and
> its volume is now mounted at `/var/lib/postgresql`, as PostgreSQL 18+
> images expect. Old data volumes are **not** upgraded automatically. Follow
> [infra/README.md](infra/README.md#upgrading-postgresql).

## Local development (without Docker for the apps)

```bash
make install                                   # uv sync + npm ci
docker compose -f infra/docker-compose.dev.yml up -d postgres
cd backend && uv run alembic upgrade head && uv run uvicorn app.main:app --reload
cd frontend && npm run dev                     # proxies /api and /tiles to :8000
```

GDAL command-line tools (`ogr2ogr`, `gdalwarp`) must be installed for
ingestion to work outside Docker.

## Common tasks

```bash
make help              # all targets
make check             # everything CI runs: lint, types, tests, docs
make test-unit         # fast tests, no Docker
make test-integration  # backend tests against a PostGIS testcontainer
make docs              # Sphinx docs (warnings are errors)
./scripts/build-docs.sh  # full docs site (Sphinx + Redoc + TypeDoc + Docusaurus)
```

## Repository layout

| Path        | Contents                                                     |
| ----------- | ------------------------------------------------------------ |
| `backend/`  | FastAPI app, Alembic migrations, tests, Sphinx docs          |
| `frontend/` | Preact app, Vitest tests, Playwright e2e, nginx config       |
| `infra/`    | Compose files for the dev, prod, test and docs stacks        |
| `docs/`     | Docusaurus site that bundles all generated documentation     |
| `scripts/`  | Start, docs build, Redoc and ER-diagram helpers              |
| `tools/`    | Upload CLI, MCP server for AI assistants, GDAL helpers       |

Further reading: [backend/README.md](backend/README.md),
[frontend/README.md](frontend/README.md), [infra/README.md](infra/README.md),
[docs/README.md](docs/README.md) and [AGENTS.md](AGENTS.md), which covers
conventions for contributors and AI assistants.

## CI

`.github/workflows/ci.yml` runs on pushes and PRs to `main` and `develop`:

- **Backend:** ruff (lint and format), ty, pytest including the PostGIS
  integration tests (coverage at least 70%), and Sphinx.
- **Frontend:** tsc, ESLint, Prettier, Vitest (coverage at least 60%) and
  the production build.
- **Docker:** both images are built.

`docs.yml` builds the documentation site.
