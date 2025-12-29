# Database Migration Changelog

This file documents all database schema changes made through Alembic migrations.

## Migration History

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

- All geometries stored in PostGIS must be in EPSG:3857 (Web Mercator)
- The `layers` table is created automatically by `PostgresLayerRepository` on initialization
- Migrations use raw SQL since the project doesn't use SQLAlchemy ORM models

