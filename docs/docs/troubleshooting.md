# Troubleshooting

Common issues and solutions.

## Backend Issues

### API Not Responding

**Symptoms**: 500 errors, connection refused

**Solutions**:

1. Check if backend is running: `curl http://localhost:8000/health`
2. Check logs: `docker-compose logs backend`
3. Verify environment variables in `.env`

### Database Connection Errors

**Symptoms**: "connection refused", "authentication failed"

**Solutions**:

1. Verify `DATABASE_URL` in `.env`
2. Check PostgreSQL is running: `docker ps | grep postgres`
3. Test connection: `psql $DATABASE_URL -c "SELECT 1;"`

## Frontend Issues

### Map Not Loading

**Symptoms**: Blank map, no tiles

**Solutions**:

1. Check browser console for errors
2. Verify backend is accessible: `curl http://localhost:8000/health`
3. Check API base URL: `echo $VITE_API_BASE_URL`

### Layers Not Appearing

**Symptoms**: Empty layer list

**Solutions**:

1. Check API response: `curl http://localhost:8000/api/layers`
2. Verify layers exist in database
3. Check browser network tab for API errors

## Ingestion Issues

### Vector Ingestion Fails

**Symptoms**: Error during vector ingestion

**Solutions**:

1. Verify GDAL is installed: `ogr2ogr --version`
2. Check file format is supported
3. Verify file is not corrupted
4. Check backend logs for detailed error

### Raster Ingestion Fails

**Symptoms**: Error during raster ingestion

**Solutions**:

1. Verify GDAL is installed: `gdalinfo --version`
2. Check file is a valid GeoTIFF
3. Verify sufficient disk space
4. Check backend logs

### Coordinate System Errors

**Symptoms**: Features in wrong location

**Solutions**:

1. Verify SRID is 3857: `SELECT srid FROM layers WHERE name = 'layer_name';`
2. Re-ingest with `-t_srs EPSG:3857` flag
3. Check bounding box coordinates are reasonable

## Tile Serving Issues

### Vector Tiles Not Loading

**Symptoms**: Empty tiles, 404 errors

**Solutions**:

1. Check Tegola is running: `curl http://localhost:8080/capabilities`
2. Verify layer exists: `GET /api/layers`
3. Check Tegola config has layer entry
4. Verify table exists in PostGIS

### Raster Tiles Not Loading

**Symptoms**: Empty tiles, 500 errors

**Solutions**:

1. Verify COG file exists at `local_path`
2. Check file permissions
3. Verify SRID is 3857
4. Test COG with rio-tiler directly

## Performance Issues

### Slow Tile Generation

**Solutions**:

1. Create spatial index: `CREATE INDEX ON table_name USING GIST (geom);`
2. Analyze table: `ANALYZE table_name;`
3. Check COG is properly optimized

### High Memory Usage

**Solutions**:

1. Increase container memory limits
2. Optimize COG tile size
3. Reduce concurrent requests

## Getting Help

- Check [Backend Documentation](/docs/backend/introduction)
- Review [Database Schema](/docs/database/schema)
- See [Infrastructure Documentation](/docs/infrastructure/architecture)
- Open an issue on GitHub
