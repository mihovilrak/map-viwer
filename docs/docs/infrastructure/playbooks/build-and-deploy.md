# Build and Deploy Runbook

## Prerequisites

- Docker Engine with Compose v2
- For local (non-Docker) work: [uv](https://docs.astral.sh/uv/), Node.js 26, GDAL CLI tools

## Development

```bash
make up                 # PostGIS + backend (--reload) + Vite, see infra/README.md
make logs
make down               # keep data; `make clean` deletes the dev volumes
```

| Service    | URL                          |
| ---------- | ---------------------------- |
| App        | http://localhost:5173        |
| API docs   | http://localhost:8000/docs   |
| PostgreSQL | localhost:5432 (`gis`/`gis`) |

## Before deploying

```bash
make check      # ruff, ty, eslint, prettier, tsc, all tests
make build      # backend and frontend images
```

CI (`.github/workflows/ci.yml`) runs the same checks and builds both images.

## Deploy

```bash
export POSTGRES_PASSWORD=$(openssl rand -hex 24)   # store it safely; needed for every start
make prod-up
```

or with an env file:

```bash
docker compose --env-file .env -f infra/docker-compose.prod.yml up -d --build
```

Relevant variables (see `.env.example`):

| Variable                | Default                | Notes                                          |
| ----------------------- | ---------------------- | ---------------------------------------------- |
| `POSTGRES_PASSWORD`     | —                      | Required                                       |
| `POSTGRES_USER` / `_DB` | `gis`                  |                                                |
| `HTTP_PORT`             | `80`                   | Use a private port behind a TLS proxy          |
| `ALLOW_ORIGINS`         | `http://localhost`     | Only for other trusted origins; the app is same-origin |
| `MAX_UPLOAD_SIZE_BYTES` | `536870912` (512 MiB)  | Also change `client_max_body_size` in both nginx configs |

On start the backend runs `alembic upgrade head` (skip with `SKIP_MIGRATIONS=1`).
For HTTPS see [Nginx Configuration](../nginx-config.md).

## Health checks

```bash
curl -fsS http://localhost/health                     # {"status":"ok"}
docker compose -f infra/docker-compose.prod.yml ps    # all services "healthy"
docker compose -f infra/docker-compose.prod.yml exec postgres \
  psql -U gis -c "SELECT version(), postgis_full_version();"
```

Smoke test with a real upload:

```bash
uv run tools/test_upload.py --api-url http://localhost --sample geojson
uv run tools/test_upload.py --api-url http://localhost --sample geotiff
```

## Backups

```bash
docker compose -f infra/docker-compose.prod.yml exec -T postgres \
  pg_dump -U gis -Fc gis > map_viewer_$(date +%F).dump
docker run --rm -v map-viewer_backend_data:/data -v "$PWD":/backup alpine \
  tar czf /backup/backend_data_$(date +%F).tgz -C /data .
```

Both are needed: vector data is in the database, rasters are COG files in
`backend_data`.

## Rollback

1. Check out the previous release and `make prod-up` again (images are rebuilt).
2. If the new release added migrations, downgrade **before** switching code:

   ```bash
   docker compose -f infra/docker-compose.prod.yml exec backend alembic downgrade <revision>
   ```

3. If a migration cannot be reversed, restore the database backup.

## Upgrading PostgreSQL major versions

A new major version cannot open the old data directory. Dump and restore; see
`infra/README.md` → *Upgrading PostgreSQL* for the 17 → 19 procedure.
