# Troubleshooting Runbook

## Common Issues

### Backend API Not Responding

**Symptoms**: 500 errors, connection refused

**Diagnosis**:

```bash
# Check if backend is running
curl http://localhost:8000/health

# Check logs
docker-compose logs backend

# Check if port is in use
netstat -an | grep :8000
```

**Solutions**:

1. Restart backend: `docker-compose restart backend`
2. Check environment variables in `.env`
3. Verify database connection: `echo $DATABASE_URL`

### Database Connection Errors

**Symptoms**: "connection refused", "authentication failed"

**Diagnosis**:

```bash
# Test database connection
psql $DATABASE_URL -c "SELECT 1;"

# Check PostgreSQL logs
docker-compose logs postgres

# Verify database is running
docker ps | grep postgres
```

**Solutions**:

1. Verify `DATABASE_URL` format: `postgresql://user:pass@host:5432/dbname`
2. Check PostgreSQL container: `docker-compose ps postgres`
3. Restart database: `docker-compose restart postgres`

### Vector Tiles Not Loading

**Symptoms**: Empty tiles, 404 errors

**Diagnosis**:

```bash
# Check Tegola is running
curl http://localhost:8080/capabilities

# Verify layer exists in database
psql $DATABASE_URL -c "SELECT name, table_name FROM layers WHERE provider = 'postgis';"

# Check Tegola config
cat infra/tegola-config.toml
```

**Solutions**:

1. Verify layer was ingested: `GET /api/layers`
2. Check Tegola config has layer entry
3. Verify table exists: `psql $DATABASE_URL -c "\dt"`
4. Check SRID is 3857: `SELECT srid FROM layers WHERE name = 'layer_name';`

### Raster Tiles Not Loading

**Symptoms**: Empty tiles, 500 errors

**Diagnosis**:

```bash
# Check COG file exists
ls -lh $RASTER_CACHE_DIR/*.cog.tif

# Verify layer metadata
psql $DATABASE_URL -c "SELECT name, local_path FROM layers WHERE provider = 'cog';"

# Test rio-tiler
python -c "from rio_tiler.io import COGReader; print(COGReader('path/to/cog.tif'))"
```

**Solutions**:

1. Verify COG file exists at `local_path`
2. Check file permissions: `ls -l $RASTER_CACHE_DIR`
3. Verify SRID is 3857 in metadata
4. Test COG with rio-tiler directly

### File Upload Failures

**Symptoms**: 413 errors, upload timeout

**Diagnosis**:

```bash
# Check file size limits
grep MAX_UPLOAD_SIZE backend/app/core/config.py

# Check disk space
df -h

# Check storage directory permissions
ls -ld $STORAGE_DIR
```

**Solutions**:

1. Increase `MAX_UPLOAD_SIZE` in settings (default 512MB)
2. Free up disk space
3. Check storage directory permissions: `chmod 755 $STORAGE_DIR`

### Coordinate System Issues

**Symptoms**: Features in wrong location, empty map

**Diagnosis**:

```bash
# Check SRID in database
psql $DATABASE_URL -c "SELECT name, srid FROM layers;"

# Verify geometry SRID
psql $DATABASE_URL -c "SELECT ST_SRID(geom) FROM table_name LIMIT 1;"

# Check bounding box coordinates
psql $DATABASE_URL -c "SELECT bbox_minx, bbox_miny, bbox_maxx, bbox_maxy FROM layers WHERE name = 'layer_name';"
```

**Solutions**:

1. Verify all geometries are in EPSG:3857 (SRID = 3857)
2. Re-ingest data with `-t_srs EPSG:3857` flag
3. Check bounding box coordinates are in Web Mercator range

## Log Collection

### Backend Logs

```bash
# Docker logs
docker-compose logs backend

# Follow logs
docker-compose logs -f backend

# Last 100 lines
docker-compose logs --tail=100 backend
```

### Database Logs

```bash
docker-compose logs postgres
```

### Tegola Logs

```bash
docker-compose logs tegola
```

### Application Logs

Backend logs are written to stdout/stderr and captured by Docker.

## Performance Issues

### Slow Tile Generation

**Diagnosis**:

- Check database query performance
- Verify spatial indexes exist
- Check COG file structure

**Solutions**:

1. Create spatial index: `CREATE INDEX ON table_name USING GIST (geom);`
2. Analyze table: `ANALYZE table_name;`
3. Check COG is properly optimized

### High Memory Usage

**Diagnosis**:

```bash
# Check container memory
docker stats

# Check system memory
free -h
```

**Solutions**:

1. Increase container memory limits in docker-compose
2. Optimize COG tile size
3. Reduce concurrent requests

## Emergency Procedures

### Complete Service Restart

```bash
cd infra
docker-compose down
docker-compose up -d
```

### Database Reset (⚠️ DESTRUCTIVE)

```bash
# Backup first!
pg_dump $DATABASE_URL > backup.sql

# Drop and recreate
docker-compose exec postgres psql -U gis -d gis -c "DROP SCHEMA public CASCADE; CREATE SCHEMA public;"

# Run migrations
cd backend
uv run alembic upgrade head
```

### Clear All Data

```bash
# Clear uploads
rm -rf $STORAGE_DIR/*

# Clear COGs
rm -rf $RASTER_CACHE_DIR/*

# Clear database
docker-compose exec postgres psql -U gis -d gis -c "TRUNCATE layers CASCADE;"
```
