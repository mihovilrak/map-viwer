# Releases

## v0.2.0 (unreleased)

A modernisation of the whole stack. Tegola is gone: vector tiles are now
rendered by PostGIS directly.

### Platform

- PostgreSQL 19 + PostGIS 3.7, Python 3.15, Node.js 26, nginx 1.31.
- Backend tooling: uv and `pyproject.toml`, ruff, ty, pytest, Sphinx.
- Frontend: Preact 11 (instead of React; about a third of the bundle size),
  Vite 8, OpenLayers 10, TypeScript 6, ESLint 10, Vitest 5.
- Docs site: Docusaurus 3.10.

### Features and fixes

- GIS-style map UI on OpenLayers: a QGIS-like layer tree (visibility
  checkboxes, drag to reorder, context menu, zoom to layer) with
  symbology swatches and raster legends; a layer properties panel (fill,
  stroke, point size, opacity, raster colour ramps); basemap switcher (OpenStreetMap,
  OpenTopoMap, Esri light/dark gray and imagery, none); a map extent bounded
  to the world; tools for zoom, full extent, distance and area measurement,
  and identify (vector attributes and raster pixel values); a status bar with
  cursor coordinates, scale and zoom.
- Attribute table for vector layers: sorting, select by expression, invert,
  move selection to top, show only selected, filter, editing single cells,
  adding, renaming and deleting fields, a field calculator that writes to
  PostGIS, and CSV export. See the
  [expression reference](./backend/expressions.md).
- New endpoints: `GET /api/layers/{id}/legend`, `GET /api/layers/{id}/value`
  and an optional `colormap` on raster tiles.
- New sample data (`tools/make_sample_data.py`) that ingests and displays
  correctly.
- Uploads are ingested in the background (`202` plus job polling) with an
  upload progress bar; jobs left unfinished by a restart are marked failed.
- Housekeeping: finished job files are deleted after `JOB_RETENTION_HOURS`
  (default 7 days); uploads orphaned by a restart are removed on startup.
- Vector tiles via `ST_AsMVT`; data lives in the `layer_data` schema.
- Rasters are converted to a COG with their original pixels.
- Layers keep the coordinate system of their source and are transformed only for
  the map. Layers uploaded earlier stay in EPSG:3857.
- `DELETE /api/layers/{id}` removes a layer and its data.
- Hardened uploads: size limit, safe file names, zip member and size limits,
  no zip extraction, subprocess timeouts, no database password on command
  lines, and no access to the network for GDAL programs.
- Production nginx: tile cache, rate limiting, security headers, gzip; runs
  as a non-root user.
- Migrations run automatically when the backend container starts.

### Breaking changes

- New API: `POST /api/layers/upload` now starts ingestion itself; the
  separate `ingest` endpoint is gone. See the [HTTP API](./backend/api.md).
- Layers ingested by the Tegola-based version have no data in
  `layer_data` and return 404 for tiles. Upload them again.
- PostgreSQL 17 data volumes cannot be used by PostgreSQL 19 directly.
  Dump and restore them as described in `infra/README.md`
  ("Upgrading PostgreSQL").

## v0.1.0

Initial version: vector ingestion to EPSG:3857, raster to COG, vector tiles
through Tegola, raster tiles through rio-tiler, MapLibre viewer.

## Upgrading

```bash
git pull
make install          # backend and frontend dependencies
make prod-up          # rebuilds images; migrations run on start
```

See [Build and deploy](./infrastructure/playbooks/build-and-deploy.md).
Commit history: [GitHub](https://github.com/mihovilrak/map-viwer/commits/main).
