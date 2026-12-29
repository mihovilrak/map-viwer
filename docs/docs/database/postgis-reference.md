# PostGIS Reference

## Spatial Reference Systems (SRID)

### EPSG:3857 (Web Mercator)

**Standard for web mapping**. Map tiles, extents and the geometry editing API use
it. Layers are stored in the coordinate system of their source; do not measure
in 3857, where lengths are stretched.

- **Units**: Meters
- **Bounds**: Approximately -20037508.34 to 20037508.34 in both X and Y
- **Use Case**: Web map tiles, MapLibre GL, Leaflet, Google Maps

### EPSG:4326 (WGS84)

**Geographic coordinate system**. Used for input data that needs transformation.

- **Units**: Degrees (latitude/longitude)
- **Bounds**: -180 to 180 (longitude), -90 to 90 (latitude)
- **Use Case**: GPS coordinates, GeoJSON from many sources

## Geometry Types

### Point

Single coordinate point.

```sql
ST_MakePoint(x, y, 3857)
```

### LineString

Connected sequence of line segments.

```sql
ST_MakeLine(ARRAY[
  ST_MakePoint(x1, y1, 3857),
  ST_MakePoint(x2, y2, 3857)
])
```

### Polygon

Closed area bounded by rings.

```sql
ST_MakePolygon(
  ST_MakeLine(ARRAY[
    ST_MakePoint(x1, y1, 3857),
    ST_MakePoint(x2, y2, 3857),
    ST_MakePoint(x3, y3, 3857),
    ST_MakePoint(x1, y1, 3857)  -- Close the ring
  ])
)
```

## Spatial Indexes

PostGIS uses GIST (Generalized Search Tree) indexes for efficient spatial queries.

### Creating Spatial Index

```sql
CREATE INDEX idx_layer_geom ON layers_table USING GIST (geom);
```

### Index Usage

Spatial indexes are automatically used for:

- `ST_Intersects()`
- `ST_Contains()`
- `ST_Within()`
- `ST_DWithin()`
- Bounding box operators (`&&`)

## Common Spatial Functions

### ST_Intersects

Check if two geometries intersect.

```sql
SELECT * FROM table
WHERE ST_Intersects(geom, ST_MakeEnvelope(minx, miny, maxx, maxy, 3857));
```

### ST_DWithin

Find geometries within a distance (in meters for EPSG:3857).

```sql
SELECT * FROM table
WHERE ST_DWithin(geom, ST_MakePoint(x, y, 3857), 1000);  -- Within 1km
```

### ST_AsMVT

Generate Mapbox Vector Tiles (MVT) for tile serving.

```sql
SELECT ST_AsMVT(q, 'layer_name', 4096, 'geom')
FROM (
  SELECT 
    id,
    ST_AsMVTGeom(
      geom,
      ST_TileEnvelope(z, x, y),
      4096,
      64,
      true
    ) AS geom
  FROM layers_table
  WHERE geom && ST_TileEnvelope(z, x, y)
) AS q;
```

### ST_TileEnvelope

Get the bounding box for a tile.

```sql
SELECT ST_TileEnvelope(z, x, y) AS bbox;
```

### ST_AsMVTGeom

Transform geometry to tile coordinate system.

```sql
ST_AsMVTGeom(geom, ST_TileEnvelope(z, x, y), 4096, 64, true)
```

Parameters:

- `geom`: Source geometry
- `bbox`: Tile bounding box (from `ST_TileEnvelope`)
- `4096`: Extent of tile coordinate system
- `64`: Buffer in tile coordinates
- `true`: Clip geometry to tile bounds

## Coordinate Transformation

### Transform to Web Mercator

```sql
ST_Transform(geom, 3857)
```

### Get Current SRID

```sql
ST_SRID(geom)
```

### Verify SRID

```sql
SELECT ST_SRID(geom) FROM table WHERE id = 'layer_id';
-- Should return 3857
```

## Performance Tips

1. **Always use spatial indexes**: GIST indexes are essential for performance
2. **Use bounding box operators first**: `&&` operator is faster than `ST_Intersects`
3. **Transform at ingestion**: Don't transform at query time, transform during ingestion
4. **Use tile envelopes**: For tile generation, use `ST_TileEnvelope` for efficient queries

## Troubleshooting

### Geometry Not Visible

- Check SRID: `SELECT ST_SRID(geom) FROM table;`
- Verify bounding box: `SELECT ST_Extent(geom) FROM table;`
- Check if geometry is valid: `SELECT ST_IsValid(geom) FROM table;`

### Slow Queries

- Ensure spatial index exists: `\d table_name` in psql
- Use `EXPLAIN ANALYZE` to check index usage
- Consider using `ST_Intersects` with bounding box pre-filter

### Invalid Geometries

```sql
-- Find invalid geometries
SELECT id, ST_IsValidReason(geom) FROM table WHERE NOT ST_IsValid(geom);

-- Fix invalid geometries (if needed)
UPDATE table SET geom = ST_MakeValid(geom) WHERE NOT ST_IsValid(geom);
```
