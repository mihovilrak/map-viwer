# Database Schema

PostgreSQL 19 with PostGIS 3.7. Alembic (`backend/alembic/`) owns the schema;
the backend runs `alembic upgrade head` on start.

| Schema       | Contents                                                      |
| ------------ | ------------------------------------------------------------- |
| `public`     | `layers` (metadata for every layer), `alembic_version`        |
| `layer_data` | One table per vector layer: `vec_<layer_id>`                  |

Raster layers are not stored in the database: they are Cloud Optimized GeoTIFFs
on disk, referenced by `layers.local_path`.

An ER diagram can be generated with `./scripts/generate-er-diagram.sh [database-url]`.

## `layers`

| Column       | Type             | Constraints   | Description                                          |
| ------------ | ---------------- | ------------- | ---------------------------------------------------- |
| `id`         | TEXT             | PRIMARY KEY   | UUID hex                                             |
| `name`       | TEXT             | NOT NULL      | Display name                                         |
| `source`     | TEXT             | NOT NULL      | Original upload filename (never a server path)       |
| `provider`   | TEXT             | NOT NULL      | `postgis` (vector) or `cog` (raster)                 |
| `table_name` | TEXT             |               | `vec_<id>` in `layer_data`, vectors only             |
| `geom_type`  | TEXT             |               | e.g. `MultiPolygon`, or `raster`                     |
| `srid`       | INTEGER          |               | Always 3857                                          |
| `bbox_minx` … `bbox_maxy` | DOUBLE PRECISION |  | Extent in EPSG:3857                                  |
| `local_path` | TEXT             |               | COG path, rasters only                               |
| `created_at` | TIMESTAMPTZ      | NOT NULL, DEFAULT now() | Registration time                          |
| `data_version` | INTEGER        | NOT NULL, DEFAULT 1 | Incremented when fields, attribute values or geometries change |

Indexes: primary key on `id`, `ix_layers_created_at` on `created_at`. Layers are
listed oldest first (`ORDER BY created_at, id`).

## `layer_data.vec_<id>`

Created by `ogr2ogr` during ingest, or by `POST /api/layers` for a new empty layer:

| Column     | Description                                              |
| ---------- | -------------------------------------------------------- |
| `fid`      | Primary key; used as the MVT feature id                  |
| `geom`     | Geometry in EPSG:3857, promoted to `Multi*`, GiST index  |
| *others*   | Source attributes; all become MVT feature properties     |

The attribute table can add, rename and delete attribute columns and update their values
(`app/services/attributes.py`), but not `fid` or `geom`. Geometry editing adds, changes
and deletes rows (`app/services/geometries.py`) and updates the layer's extent.

Deleting a layer drops its table.

## Ingestion

Everything is transformed to EPSG:3857 **at ingest time**, never per request.

Vectors (`app/services/ingest_vector.py`):

```bash
ogr2ogr -f PostgreSQL PG:... source.gpkg <source_layer> \
  -nln layer_data.vec_<id> -t_srs EPSG:3857 -nlt PROMOTE_TO_MULTI \
  -lco GEOMETRY_NAME=geom -lco FID=fid -lco SPATIAL_INDEX=GIST
```

The password is passed through `PGPASSWORD`, not on the command line. Only the
first layer of a multi-layer source is imported.

Rasters (`app/services/ingest_raster.py`) — a single `gdalwarp` pass straight to COG:

```bash
gdalwarp -overwrite -t_srs EPSG:3857 -r bilinear -of COG \
  -co COMPRESS=DEFLATE -co STATISTICS=YES -co BIGTIFF=IF_SAFER \
  [-dstalpha] source.tif layer.cog.tif
```

`-r near` is used for paletted rasters; `-dstalpha` is added when the source has
neither nodata nor alpha, so the area outside the footprint is transparent.

## Vector tiles

`app/services/vector_tiles.py` renders each tile with `ST_AsMVT`:

```sql
WITH bounds AS (SELECT ST_TileEnvelope(:z, :x, :y) AS env)
SELECT ST_AsMVT(mvt, 'layer', 4096, 'geom', 'fid')
FROM (
    SELECT t.fid,
           ST_AsMVTGeom(t.geom, bounds.env, 4096, 64, true) AS geom,
           to_jsonb(t) - 'geom' - 'fid' AS props
    FROM layer_data.vec_<id> AS t, bounds
    WHERE t.geom && ST_Expand(bounds.env, <64-pixel margin in metres>)
) AS mvt
WHERE mvt.geom IS NOT NULL;
```

Every tile contains one MVT layer named `layer` (the `source-layer` clients select).
Empty tiles return HTTP 204.

See the [PostGIS reference](./postgis-reference.md) for more queries and the
[migrations page](./migrations.md) for schema history.
