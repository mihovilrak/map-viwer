# Database Schema Documentation

## Overview

The map viewer backend uses PostgreSQL with PostGIS extension for storing geospatial vector data and layer metadata.

## Schema Diagram

An ER diagram can be generated using ERAlchemy or SchemaSpy. For now, see the table definitions below.

## Tables

### `layers`

Stores metadata for all ingested layers (both vector and raster).

**Columns**:

| Column | Type | Constraints | Description |
| -------- | ------ | ------------- | ------------- |
| `id` | TEXT | PRIMARY KEY | Unique identifier for the layer |
| `name` | TEXT | NOT NULL | Human-readable layer name |
| `source` | TEXT | NOT NULL | Source file path or identifier |
| `provider` | TEXT | NOT NULL | Data provider type: `postgis`, `geopackage`, `cog`, or `mbtiles` |
| `table_name` | TEXT | NULL | PostGIS table name for vector layers |
| `geom_type` | TEXT | NULL | Geometry type: `Point`, `LineString`, `Polygon`, `MultiPoint`, etc. |
| `srid` | INTEGER | NULL | Spatial reference system identifier (should be 3857 after ingestion) |
| `bbox_minx` | DOUBLE PRECISION | NULL | Minimum X coordinate of bounding box (Web Mercator) |
| `bbox_miny` | DOUBLE PRECISION | NULL | Minimum Y coordinate of bounding box (Web Mercator) |
| `bbox_maxx` | DOUBLE PRECISION | NULL | Maximum X coordinate of bounding box (Web Mercator) |
| `bbox_maxy` | DOUBLE PRECISION | NULL | Maximum Y coordinate of bounding box (Web Mercator) |
| `local_path` | TEXT | NULL | Path to COG file for raster layers |
| `created_at` | TIMESTAMPTZ | DEFAULT now() | Timestamp of layer creation |

**Indexes**: Primary key on `id`.

**Notes**:

- All geometries stored in PostGIS tables must be in EPSG:3857 (Web Mercator)
- The `srid` column should always be 3857 after ingestion
- Bounding box coordinates are stored in Web Mercator (EPSG:3857) units

## PostGIS Features

### Geometry Columns

Vector layers are stored in PostGIS tables with geometry columns. The geometry column type depends on the ingested data:

- **Point**: Single point geometries
- **LineString**: Linear features (roads, rivers, etc.)
- **Polygon**: Areal features (boundaries, land parcels, etc.)
- **MultiPoint**, **MultiLineString**, **MultiPolygon**: Multi-part geometries

All geometry columns are created with SRID 3857 (Web Mercator).

### Spatial Indexes

PostGIS automatically creates GIST (Generalized Search Tree) indexes on geometry columns for efficient spatial queries.

### Common Spatial Queries

#### ST_Intersects

Check if two geometries intersect:

```sql
SELECT * FROM layers_table
WHERE ST_Intersects(geom, ST_MakeEnvelope(minx, miny, maxx, maxy, 3857));
```

#### ST_DWithin

Find geometries within a distance:

```sql
SELECT * FROM layers_table
WHERE ST_DWithin(geom, ST_MakePoint(x, y, 3857), distance_in_meters);
```

#### ST_AsMVT

Generate Mapbox Vector Tiles (used by Tegola):

```sql
SELECT ST_AsMVT(q, 'layer_name', 4096, 'geom')
FROM (
  SELECT id, ST_AsMVTGeom(geom, ST_TileEnvelope(z, x, y), 4096, 64, true) AS geom
  FROM layers_table
  WHERE geom && ST_TileEnvelope(z, x, y)
) AS q;
```

## Load/Import Instructions

### Vector Data

Vector data is ingested using `ogr2ogr` with the following critical transformation:

```bash
ogr2ogr -f PostgreSQL \
  "PG:host=localhost dbname=gis user=gis password=gis" \
  source_file.geojson \
  -nln table_name \
  -t_srs EPSG:3857 \
  -lco GEOMETRY_NAME=geom \
  -lco FID=id
```

**Key parameters**:

- `-t_srs EPSG:3857`: **CRITICAL** - Transforms all geometries to Web Mercator
- `-nln table_name`: Sets the PostGIS table name
- `-lco GEOMETRY_NAME=geom`: Names the geometry column
- `-lco FID=id`: Sets the feature ID column

### Raster Data

Raster data is converted to Cloud Optimized GeoTIFF (COG) format with EPSG:3857 transformation:

```bash
# First, transform to EPSG:3857
gdalwarp -t_srs EPSG:3857 -r bilinear source.tif transformed.tif

# Then, convert to COG
gdal_translate \
  -of COG \
  -co COMPRESS=LZW \
  -co TILED=YES \
  -co BLOCKXSIZE=512 \
  -co BLOCKYSIZE=512 \
  transformed.tif output.cog.tif
```

## SRID Requirements

**CRITICAL**: All data must be transformed to EPSG:3857 (Web Mercator) at ingestion time.

- **Why**: Web Mercator is the standard coordinate system for web mapping
- **When**: Transformation happens during ingestion, not at runtime
- **Verification**: The `srid` column in the `layers` table should always be 3857

## Migration History

See `backend/migrations/CHANGELOG.md` for detailed migration history.
