# Project status

Last updated: 2026-12-29 (v0.2.0, unreleased).

## Decisions

- Vector tiles are rendered by PostGIS (`ST_AsMVT`) from tables in the
  `layer_data` schema. Tegola was removed.
- Raster tiles are rendered on the fly from Cloud Optimized GeoTIFFs with
  rio-tiler.
- Layers keep the coordinate system of their source, so that rasters are not
  resampled and tools can measure correctly. Tiles, extents and the geometry
  editing API use EPSG:3857. Layers ingested before 2026-12-28 stay in 3857.
- Ingestion runs as a FastAPI background task; job state is kept in JSON files
  on the backend data volume, so the backend runs as a single replica.
- Alembic owns the database schema; migrations run when the backend starts.
- Frontend: Preact + TypeScript + Vite + OpenLayers (Preact instead of React
  to keep the bundle small).
- Tooling: uv, ruff, ty, pytest, Sphinx (backend); npm, ESLint, Prettier,
  Vitest, Playwright, TypeDoc (frontend); Docusaurus (docs site).
- Splitting and merging use our own planar code (`frontend/src/edit/`), not
  turf: with nearly equal borders and holes, turf lost holes or returned
  invalid polygons, and several of its functions assume degrees.

## Done

- [x] Upload with progress, background ingestion, job polling, stale-job
      recovery.
- [x] Vector (ogr2ogr) and raster (GDAL to COG) ingestion with hardening:
      size limits, zip limits, safe file names, subprocess timeouts.
- [x] Vector and raster tile endpoints; layer list, bbox and delete.
- [x] Production stack: nginx with tile cache, rate limiting, security
      headers; health checks; host-level TLS example.
- [x] CI: lint, type check, tests, docs build, Docker builds.
- [x] Docs: Sphinx, Redoc, TypeDoc and Docusaurus.
- [x] Upgrade to PostgreSQL 19 / PostGIS 3.7, Python 3.15, Node 26, nginx 1.31.
- [x] Housekeeping: finished job files expire (`JOB_RETENTION_HOURS`), orphaned
      uploads are removed on startup.
- [x] Frontend nginx container runs as a non-root user.
- [x] OpenLayers map UI: QGIS-style layer tree with swatches and legends,
      layer styling, basemaps, bounded extent, measure and identify tools.
- [x] Raster legend and pixel-value endpoints; colour ramps for rasters.
- [x] Attribute table for vector layers: sort, select, filter, edit cells,
      add, rename and delete fields, field calculator with a small expression
      language, CSV export.
- [x] Geometry editing in edit sessions with undo and redo: drawing, vertices,
      move, copy, rotate, scale, split, reshape, merge, rings, parts, offset,
      simplify; snapping, topological editing, construction panel; new empty
      layers.
- [x] Tables without geometry as layers: upload of CSV, XLSX, ODS and DBF.
- [x] Tools sidebar with categories and search, and a dialog with settings, log and
      help. Results are saved as a new layer, replace the input, or are exported.
- [x] API to run tools, batches and pipelines, with progress, log and cancelling.
- [x] 1,023 GIS and table tools (424 of the 451 in stage 1): vector geometry, overlay,
      selection, geometry checks, attributes, tables, charts, rasters, terrain,
      hydrology, spectral indices, interpolation, kriging, density, image processing,
      networks, spatial statistics, projections, import (files, WFS, OGC API) and
      export.
- [x] One test that runs every tool on difficult inputs, new tools included.
- [x] GDAL programs cannot reach the network, so addresses inside uploaded files are
      never loaded.
- [x] Regenerated sample data (`tools/make_sample_data.py`).

## In progress

- The other tools of the catalogue of 1,165 (`docs/docs/backend/tools.md`). Tools that run
  trained networks wait for a build of ONNX Runtime for Python 3.15; point clouds
  need a new layer type and come last; three tools of stage 1 were left out on
  purpose.
- Later: scripting and a visual model builder, both on the `mapviewer` package.

## Possible next steps

- Authentication (there is none, so anyone can change layer data; see the
  HTTP API docs).
- A real job queue if more than one backend replica is needed.
- Purge the nginx tile cache for a layer when it is deleted.
- Save layer styles on the server (they are kept in the browser today).
