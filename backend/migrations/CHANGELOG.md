# Database Migration Changelog

This file documents all database schema changes made through Alembic migrations.

## Migration History

Layers in their own coordinate system (2026-12-28) needed no migration:
`layers.srid` already exists, and layers ingested earlier stay in EPSG:3857.

Geometry editing and new empty layers (2026-12-24) needed no migration: they use
the existing `layers.bbox_*` columns (empty for a layer without features) and
`layers.data_version`.

### b2d4f5a60002 - layer_data_version (2026-12-21)

**Description**: Version number for a layer's attribute data.

**Changes**:

- Adds `layers.data_version` (`INTEGER NOT NULL DEFAULT 1`). It is incremented
  in the same transaction as every field or value change and is part of the
  vector tile URL, so cached tiles never show old attributes.

**Rollback**: Drops the column.

---

### a1c2e3f40001 - layer_data_schema (2026-12-20)

**Description**: Dedicated schema for ingested vector tables and listing index.

**Changes**:

- Creates the `layer_data` schema. Every ingested vector layer is written to
  `layer_data.vec_<layer_id>` (columns `fid`, `geom`, plus source attributes),
  keeping user data out of `public` alongside the `layers` and `alembic_version`
  tables.
- Creates index `ix_layers_created_at` on `layers (created_at)` (layers are listed
  oldest first).
- Sets `layers.created_at` to `NOT NULL`.

**Notes**: Layers ingested before this revision (Tegola era) reference tables in
`public`; their vector tile endpoint now returns 404 ("Layer data not found").
Re-ingest them, or delete them via `DELETE /api/layers/{id}`.

**Rollback**: Drops the index and `NOT NULL` constraint, then drops the
`layer_data` schema only if it is empty.

---

### 6fcd36138a6e - initial_layers_table (2025-12-27)

**Description**: Creates the initial layers table for storing layer metadata.

**Changes**:

- Enables PostGIS extension if not already present
- Creates `layers` table with the following schema:
  - `id` (TEXT, PRIMARY KEY): Unique identifier for the layer
  - `name` (TEXT, NOT NULL): Human-readable layer name
  - `source` (TEXT, NOT NULL): Source file path or identifier
  - `provider` (TEXT, NOT NULL): Data provider type (postgis, geopackage, cog, mbtiles)
  - `table_name` (TEXT): PostGIS table name for vector layers
  - `geom_type` (TEXT): Geometry type (Point, LineString, Polygon, etc.)
  - `srid` (INTEGER): Spatial reference system identifier (should be 3857 after ingestion)
  - `bbox_minx`, `bbox_miny`, `bbox_maxx`, `bbox_maxy` (DOUBLE PRECISION): Bounding box coordinates in Web Mercator (EPSG:3857)
  - `local_path` (TEXT): Path to COG file for raster layers
  - `created_at` (TIMESTAMPTZ): Timestamp of layer creation

**Rollback**: Drops the layers table.

---

## Migration Workflow

### Creating a New Migration

```bash
cd backend
uv run alembic revision -m "description_of_changes"
```

Edit the generated migration file in `alembic/versions/` to add upgrade and downgrade functions.

### Applying Migrations

```bash
cd backend
uv run alembic upgrade head
```

### Rolling Back Migrations

```bash
cd backend
uv run alembic downgrade -1  # Roll back one migration
uv run alembic downgrade base  # Roll back all migrations
```

### Viewing Migration History

```bash
cd backend
uv run alembic history
uv run alembic current
```

## Notes

- Geometries are stored in the coordinate system of their source (`layers.srid`); `bbox_*` is in EPSG:3857
- Alembic owns the schema: run `uv run alembic upgrade head` before starting the API (the Docker entrypoint does this). The app never creates tables itself, except per-layer `layer_data.vec_*` tables written by `ogr2ogr`
- Migrations use raw SQL since the project doesn't use SQLAlchemy ORM models
