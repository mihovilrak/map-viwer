# AGENTS.md

Guidance for AI coding agents working in this repository.

Map Viewer: upload vector/raster GIS files, view them as tiles on an
OpenLayers map with a QGIS-style layer panel. FastAPI + PostGIS backend, Preact frontend, nginx in production.

## Commands

Run from the repo root unless noted. `make help` lists every target.

```bash
make install            # backend: uv sync --all-groups; frontend: npm ci
make check              # lint + typecheck + all tests (what CI runs, minus Docker)
make lint | format | typecheck | test | test-unit | test-integration | coverage
make docs               # Sphinx backend docs, warnings are errors
make up | down | logs   # dev stack (PostGIS, backend with reload, Vite) in Docker
make prod-up            # production stack; needs POSTGRES_PASSWORD
./scripts/build-docs.sh # Sphinx + Redoc + TypeDoc + Docusaurus -> docs/build/
```

Backend (in `backend/`):

```bash
uv run ruff check . && uv run ruff format --check .
uv run ty check
uv run pytest -m "not integration"     # fast, no Docker
uv run pytest tests/test_tiles.py -k raster
```

Frontend (in `frontend/`):

```bash
npm run typecheck && npm run lint && npm run format:check
npm test                                # Vitest
npm run build                           # tsc + vite build
npm run e2e                             # Playwright (needs the app running)
```

Backend tests in Docker against a real PostGIS (closest to CI):

```bash
docker compose -f infra/docker-compose.test.yml run --rm --build test-runner
docker compose -f infra/docker-compose.test.yml down -v
```

## Architecture

- `backend/app/main.py`: app factory; lifespan opens the psycopg pool and
  marks interrupted jobs failed.
- `app/api/`: thin routers. `ingest.py` (`POST /api/layers/upload` -> 202 +
  job, `GET /api/layers/jobs/{id}`), `layers.py` (list/get/bbox/delete),
  `attributes.py` (attribute table: fields, rows, select, calculate, cell, export),
  `geometries.py` (features query/save, offset), `layer_data.py` (helpers
  shared by those two),
  `tiles.py` (`/tiles/vector/...pbf`, `/tiles/raster/...png`). Dependencies
  in `deps.py`.
- `app/services/`: the logic. `ingestion.py` (pipeline, kind detection, zip
  inspection via `/vsizip/`, never extracted), `ingest_vector.py` (ogr2ogr to
  `layer_data.vec_<id>`), `ingest_raster.py` (`gdal_translate -of COG`),
  `ingestion_job.py` (JSON job files), `upload_storage.py`,
  `attributes.py` (attribute table queries and changes), `expressions.py`
  (the typed expression language, compiled to `psycopg.sql`),
  `geometries.py` (load and save geometries, new empty layers),
  `layer_tables.py` (transactions and helpers shared with `attributes.py`),
  `vector_tiles.py` (`ST_AsMVT`, source layer `layer`), `raster_render.py`
  (rio-tiler PNG tiles, colour ramps, legend, pixel values).
- `backend/packages/mapviewer/`: Python package for the GIS and table tools, shipped
  in the backend's wheel. `tools.py` (tools, inputs, settings, registry),
  `pipeline.py`, `batch.py`, `context.py` (log, progress, cancelling), `data.py`
  (what tools exchange), `expressions.py`, `postgis.py` (`Workspace`: read layers, create results,
  measure in metres), `files.py`
  (open files from users safely), `text_tables.py` (CSV), `web.py` (the only way to load
  web addresses), `library/` (the tools, a module per category),
  `catalogue.csv` (all planned tools, see `docs/docs/backend/tools.md`).
  Only `expressions.py`, `postgis.py` and `library/` may import third-party packages. Python 3.13
  or later, own ruff settings.
- `app/db/`: `LayerMetadata` dataclass and `LayerRepository` protocol with
  Postgres and in-memory implementations.
- `app/schemas.py`: public response models (`LayerOut` hides table names and
  file paths).
- `backend/alembic/`: migrations own the schema. The Docker entrypoint runs
  `alembic upgrade head` unless `SKIP_MIGRATIONS=1`.
- `frontend/src/`: `App.tsx` (layout, layer state, identify), `map/`
  (`MapController` wrapping OpenLayers, basemaps, vector styles, symbology,
  measure), `components/` (`LayerTree`, `LayerProperties`, `MapToolbar`,
  `StatusBar`, `IdentifyPanel`, `AttributeTable`, `CellEditor`, `ExportDialog`, `ExpressionEditor`, `FieldDialogs`, `Swatch`, `UploadDialog`), `api.ts` (typed
  client, tile URL helpers), `toast.tsx` (own toast module).
- `frontend/src/edit/`: geometry editing. `session.ts` (`EditSession`: changes,
  undo/redo, save payload; every tool commits through `apply`),
  `EditController.ts` (pointer events, owned by `MapController`),
  `useEditing.ts` (hook for the UI), `arrangement.ts` (noding and faces, the
  base of `overlayOps.ts` split/merge and `validity.ts`), `geometryOps.ts`,
  `shapeOps.ts`, `topology.ts`, `snapping.ts`, `construction.ts`. UI:
  `EditToolbar`, `EditToolOptions`, `ConstructionPanel`, `SnappingDialog`,
  `EditDialogs`, `NewLayerDialog` in `components/`.
- `frontend/nginx.conf`: production server: SPA, proxy to `backend:8000`,
  tile cache, rate limits, security headers/CSP.
- `infra/`: compose files (dev, prod, test, docs) and a host TLS nginx example.
- `docs/`: Docusaurus site; generated references are git-ignored.
- `tools/`: PEP 723 `uv run` scripts (upload tester, MCP server) and GDAL
  shell helpers.

## Rules

- **Layers keep the coordinate system of their source** (`layers.srid`); never
  add `-t_srs` to ingestion. EPSG:3857 is only for the map: tiles, all stored and
  returned extents, and the geometry editing API. Vector layers have a second GiST
  index on `ST_Transform(geom, 3857)`; build that expression with
  `mapviewer.postgis.web_geometry()`, or the index is not used. Measure in a suitable
  system, never in 3857 or in degrees.
- **Schema changes need an Alembic migration.** Do not create tables from app
  code (per-layer data tables in `layer_data` are the exception).
- **SQL:** parameters for values, `psycopg.sql.Identifier` for names. Table
  names come from `vec_<uuid hex>` only.
- **Attribute and geometry changes** increment `layers.data_version` in the same transaction;
  it is part of the vector tile URL (`?v=`), which keeps caches correct.
- **Edited geometries** come from `/features/query`, never from tiles, which are
  clipped and simplified. Changes to `src/edit/` geometry code need cases in
  `edgeCases.test.ts` (holes, touching corners, nearly equal borders).
- **Subprocesses:** argument lists (no shell), timeout from settings, the DB
  password via `PGPASSWORD`, never on the command line.
- **Files and addresses from users:** open files with `input_options()`, and run GDAL
  programs through `run_process` or `Workspace.run_program`, which keep them off the
  network. Load web addresses with `mapviewer.web.WebClient`, never with GDAL.
- **API contract:** layers are listed oldest first; delete returns 204; empty
  vector tiles return 204; errors are `{"detail": ...}`. If you change the
  API, update `frontend/src/api.ts`, its tests and `docs/docs/backend/api.md`.
- **Python:** 3.15, uv only (no pip/requirements.txt), ruff for lint and
  format, ty for types, Google-style docstrings (Sphinx with `-W` must pass).
  New code needs tests; tests needing PostGIS are marked `integration`
  (testcontainers, or `TEST_DATABASE_URL`). `pytest -n auto` runs them in parallel. Coverage gate: 70% backend,
  60% frontend.
- **Tools:** every tool has tests of its results by value, of each setting and of edge
  cases. `tests/test_library_contract.py` also runs every registered tool on difficult
  data; special inputs and exceptions, with the reason, are in `tests/tool_inputs.py`.
- **Frontend:** Preact, not React: hooks from `preact/hooks`, `class` and
  `onInput` work as in DOM. Strict TypeScript with TSDoc. TypeScript is pinned
  to 6.0 until typescript-eslint and TypeDoc support 7.
- **Secrets:** never commit `.env`; document new settings in `.env.example`
  and `backend/app/core/config.py`.
- Keep `README.md`, `docs/docs/`, `PROJECT_STATUS.md` and
  `backend/migrations/CHANGELOG.md` in step with behaviour changes.

## Gotchas

- `numexpr` has no Python 3.15 wheel, so the backend builder and test
  Docker stages install `g++`. Do not remove it.
- PostgreSQL 18+ images mount the data volume at `/var/lib/postgresql`
  (not `.../data`). Major upgrades need dump/restore (`infra/README.md`).
- nginx caches tiles for 24 h; a deleted or replaced layer can show stale
  tiles until the cache is purged.
- Jobs live in files on the backend volume, so run one backend replica.
- `docs/package.json` uses npm `overrides` to patch Docusaurus's transitive
  dependencies; re-check with `npm audit` after upgrades.
- `Instructions.md` / `Instructions-docs.md` are the owner's local notes
  (git-ignored). Do not delete them.
- `CLAUDE.md` only imports this file (`@AGENTS.md`); edit guidance here.
