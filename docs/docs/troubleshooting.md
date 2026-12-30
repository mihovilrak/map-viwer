# Troubleshooting

Commands below use the dev stack. For production, replace
`-f infra/docker-compose.dev.yml` with `-f infra/docker-compose.prod.yml`
(the Makefile wraps the common ones: `make logs`, `make up`, `make down`).

```bash
DC="docker compose -f infra/docker-compose.dev.yml"
$DC ps                      # health of postgres, backend, frontend
$DC logs -f backend         # or: make logs
```

## The backend is not responding

- `curl http://localhost:8000/health` should return `{"status":"ok"}`
  (in production, through nginx: `curl http://localhost/health`, or the
  `HTTP_PORT` you set).
- **503 "Database unavailable"**: PostGIS is down or `DATABASE_URL` is wrong.
  Check `$DC logs postgres` and test the connection:

  ```bash
  $DC exec postgres psql -U gis -d gis -c 'SELECT postgis_full_version();'
  ```

- **The backend container keeps restarting**: the entrypoint runs
  `alembic upgrade head` first; a failed migration shows in the logs. Set
  `SKIP_MIGRATIONS=1` only to debug.
- **PostgreSQL refuses to start after an upgrade** ("database files are
  incompatible with server"): the volume holds data from an older major
  version. Follow "Upgrading PostgreSQL" in `infra/README.md`.

## Upload or ingestion fails

The job status says why: `curl http://localhost:8000/api/layers/jobs/<job_id>`
(`status: failed` with an `error`).

| Symptom | Cause and fix |
| ------- | ------------- |
| 400 Unsupported file type | See the supported extensions in the [HTTP API](./backend/api.md#supported-formats). |
| 413 | File larger than `MAX_UPLOAD_SIZE_BYTES` (512 MiB). Raise it **and** `client_max_body_size` in `frontend/nginx.conf` (and in the host nginx, if any). |
| 429 | nginx rate limit (production). Retry later. |
| Shapefile fails | Upload the `.shp` with its `.shx`, `.dbf` and `.prj` in one `.zip`. |
| Zip rejected | Too many members (`MAX_ZIP_MEMBERS`, 1000) or too large uncompressed (`MAX_ZIP_UNCOMPRESSED_BYTES`, 2 GiB). |
| Job failed "interrupted" | The backend restarted while the job ran. Upload again. |
| Timeout | A GDAL command ran longer than `COMMAND_TIMEOUT_SECONDS` (1800). |
| No space left on device | Uploads, job files and COGs are in the backend data volume (`/data`). Delete unused layers or grow the disk. |

To reproduce a GDAL error by hand, run the same tool inside the backend
container:

```bash
$DC exec backend ogrinfo -so /data/uploads/<upload_id>/<file>
$DC exec backend gdalinfo /data/uploads/<upload_id>/<file>
```

## Features are in the wrong place

Layers are transformed from their own coordinate system for the map, so this
usually means the source file names a wrong one. Files without a coordinate
system are rejected. Check with
`ogrinfo -so` / `gdalinfo` (look for the CRS), fix the source, and upload it
again. To inspect stored data:

```bash
$DC exec postgres psql -U gis -d gis -c \
  "SELECT name, srid, bbox_minx, bbox_miny, bbox_maxx, bbox_maxy FROM layers;"
$DC exec postgres psql -U gis -d gis -c \
  "SELECT ST_SRID(geom), count(*) FROM layer_data.vec_<id> GROUP BY 1;"
```

## Tiles do not show

- Look at the browser's network tab for the tile requests.
- **Vector tiles return 404 "Layer data not found"**: the layer's table in
  `layer_data` is missing. Layers created by the old Tegola-based version
  have no data there; upload them again.
- **Vector tiles return 204**: no features in that tile; zoom to the layer.
- **Raster tiles return 404**: the COG is missing from `/data/cog/`. Upload
  again.
- **Tiles look stale after deleting or replacing a layer** (production): nginx
  caches tiles for 24 hours. Clear the cache:

  ```bash
  docker compose -f infra/docker-compose.prod.yml exec frontend \
    sh -c 'rm -rf /var/cache/nginx/tiles/*'
  ```

  The `X-Cache-Status` response header shows whether a tile came from the
  cache.

## The frontend does not load

- Dev: `http://localhost:5173`; Vite proxies `/api`, `/tiles`, `/docs`,
  `/redoc` and `/health` to the backend. If you set `VITE_API_BASE_URL`, it
  must be reachable from the browser and allowed by `ALLOW_ORIGINS`.
- Production: the page is served by nginx on `HTTP_PORT` (default 80). A blank page with
  CSP errors in the console usually means an external resource was added
  without updating the `Content-Security-Policy` in `frontend/nginx.conf`.

## Slow tiles

- Vector tables get a GiST index on `geom` at import. Run
  `ANALYZE layer_data.vec_<id>;` after very large imports.
- Very large rasters: COGs are built with overviews, so slowness is usually
  disk I/O; check the nginx cache hit rate with `X-Cache-Status`.

## Start over (development only)

This **deletes all dev data** (database and uploaded files):

```bash
make clean && make up
```
