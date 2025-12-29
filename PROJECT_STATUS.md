# Project Status

## Decisions

- Vector tiles served via Tegola pointing at PostGIS; FastAPI proxies metadata and ingress.
- Raster tiles generated on the fly from COGs via rio-tiler.
- Frontend uses React + Vite + TypeScript with MapLibre.

## Milestones

- [x] Create project skeleton and configs.
- [x] Implement ingestion pipeline wired to PostGIS with metadata persistence.
- [x] Wire Tegola map definitions to uploaded layers (automated per-layer map generation).
- [x] Raster COG ingestion and XYZ endpoint.
- [x] Frontend layer list + zoom-to-bbox and tile overlays.
- [x] CI pipeline (lint + test) and sample datasets.
- [x] Add automated Tegola map generation aligned with ingested layers.
- [x] Sample datasets for testing (GeoJSON in multiple CRS).
- [x] Tegola integration tests with testcontainers.
- [x] Comprehensive unit test coverage for all services.
- [x] Documentation generation system (Ladle, TypeDoc, Redoc, Docusaurus, Alembic).

## Notes

- Follow Google Style Guide for Python docstrings and TS linting.
- Keep `Instructions.md` aligned with actual endpoints as they evolve.
- Tegola config shipped as template; add per-layer map entries or generation script as layers are ingested.
- Python tooling now standardized on uv (env/install), ruff (lint+format), pyright (types). TypeScript docs via tsdoc.
- Documentation system: Ladle for component docs, TypeDoc for TypeScript API, Redoc for OpenAPI, Docusaurus for central docs site, Alembic for migrations.
