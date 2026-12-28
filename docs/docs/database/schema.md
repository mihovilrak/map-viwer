# Database Schema

PostgreSQL 19 with PostGIS 3.7. Alembic (`backend/alembic/`) owns the schema;
the backend runs `alembic upgrade head` on start.

| Schema       | Contents                                                      |
| ------------ | ------------------------------------------------------------- |
| `public`     | `layers` (metadata for every layer), `alembic_version`        |
| `layer_data` | One table per vector layer or plain table: `vec_<layer_id>`   |

Raster layers are not stored in the database: they are Cloud Optimized GeoTIFFs
on disk, referenced by `layers.local_path`.

An ER diagram can be generated with `./scripts/generate-er-diagram.sh [database-url]`.

## `layers`

| Column       | Type             | Constraints   | Description                                          |
| ------------ | ---------------- | ------------- | ---------------------------------------------------- |
| `id`         | TEXT             | PRIMARY KEY   | UUID hex                                             |
| `name`       | TEXT             | NOT NULL      | Display name                                         |
| `source`     | TEXT             | NOT NULL      | Original upload filename (never a server path)       |
| `provider`   | TEXT             | NOT NULL      | `postgis` (vector), `cog` (raster) or `table` (no geometry) |
| `table_name` | TEXT             |               | `vec_<id>` in `layer_data`, vectors and tables       |
| `geom_type`  | TEXT             |               | e.g. `MultiPolygon`, or `raster`; NULL for tables    |
| `srid`       | INTEGER          |               | EPSG code of the stored data; NULL for tables, and if a raster has none |
| `bbox_minx` … `bbox_maxy` | DOUBLE PRECISION |  | Extent in EPSG:3857; NULL for tables                 |
| `local_path` | TEXT             |               | COG path, rasters only; a new file when a tool changes the raster |
| `created_at` | TIMESTAMPTZ      | NOT NULL, DEFAULT now() | Registration time                          |
| `data_version` | INTEGER        | NOT NULL, DEFAULT 1 | Incremented when fields, attribute values or geometries change |

Indexes: primary key on `id`, `ix_layers_created_at` on `created_at`. Layers are
listed oldest first (`ORDER BY created_at, id`).

## `layer_data.vec_<id>`

Created by `ogr2ogr` during ingest, or by `POST /api/layers` for a new empty layer:

| Column     | Description                                              |
| ---------- | -------------------------------------------------------- |
| `fid`      | Primary key; used as the MVT feature id                  |
| `geom`     | Geometry in the source's coordinate system, promoted to `Multi*`, GiST index; a second one on `ST_Transform(geom, 3857)` unless it is 3857 |
| *others*   | Source attributes; all become MVT feature properties     |

The attribute table can add, rename and delete attribute columns and update their values
(`app/services/attributes.py`), but not `fid` or `geom`. Geometry editing adds, changes
and deletes rows (`app/services/geometries.py`) and updates the layer's extent.

Plain tables have no `geom` column. They come from CSV, Excel, OpenDocument and dBase
files (`app/services/ingest_table.py`) and from tools.

A tool that changes a layer itself writes a new table, which then takes the name of the
old one in a transaction that also updates the row in `layers`. If the layer's
`data_version` changed while the tool was running, nothing is replaced. Other tables of
running tools are called `vec_<uuid>` as well and are dropped when the run ends; the
names are noted in a file, so that they are also dropped after a crash.

Deleting a layer drops its table.

## Ingestion

Data keeps its coordinate system. Files without one are rejected.

Vectors (`app/services/ingest_vector.py`):

```bash
ogr2ogr -f PostgreSQL PG:... source.gpkg <source_layer> \
  -nln layer_data.vec_<id> -nlt PROMOTE_TO_MULTI \
  -lco GEOMETRY_NAME=geom -lco FID=fid -lco SPATIAL_INDEX=GIST
```

The password is passed through `PGPASSWORD`, not on the command line. Only the
first layer of a multi-layer source is imported.

Rasters (`app/services/ingest_raster.py`) — straight to COG, with the original pixels:

```bash
gdal_translate -of COG \
  -co COMPRESS=DEFLATE -co STATISTICS=YES -co BIGTIFF=IF_SAFER \
  source.tif layer.cog.tif
```

Rotated, sheared or flipped rasters are first resampled to a regular grid in
their own coordinate system, with `gdalwarp`.

Tables (`app/services/ingest_table.py`): the CSV file is read by the backend and copied
with `COPY`; other formats are converted to CSV by `ogr2ogr` first. A column gets a type
other than `text` only if all its values fit, so codes such as `00123` stay text.

## Vector tiles

`app/services/vector_tiles.py` renders each tile with `ST_AsMVT`:

```sql
WITH bounds AS (SELECT ST_TileEnvelope(:z, :x, :y) AS env)
SELECT ST_AsMVT(mvt, 'layer', 4096, 'geom', 'fid')
FROM (
    SELECT t.fid,
           ST_AsMVTGeom(ST_Transform(geom, 3857), bounds.env, 4096, 64, true) AS geom,
           to_jsonb(t) - 'geom' - 'fid' AS props
    FROM layer_data.vec_<id> AS t, bounds
    WHERE ST_Transform(geom, 3857) && ST_Expand(bounds.env, <64-pixel margin in metres>)
) AS mvt
WHERE mvt.geom IS NOT NULL;
```

Every tile contains one MVT layer named `layer` (the `source-layer` clients select).
Empty tiles return HTTP 204.

See the [PostGIS reference](./postgis-reference.md) for more queries and the
[migrations page](./migrations.md) for schema history.
