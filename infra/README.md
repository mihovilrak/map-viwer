# Infrastructure

Docker Compose stacks for development, production, tests and docs tooling.
All images are pinned to current releases: `postgis/postgis:19-3.7`,
`python:3.15-slim-trixie`, `node:26-alpine`, `nginxinc/nginx-unprivileged:1.31-alpine`.

| File                      | Purpose                                                       | Make target              |
| ------------------------- | ------------------------------------------------------------- | ------------------------ |
| `docker-compose.dev.yml`  | PostGIS + backend (`--reload`, source mounted) + Vite dev server | `make up` / `down` / `clean` |
| `docker-compose.prod.yml` | PostGIS + backend + nginx serving the built frontend          | `make prod-up` / `prod-down` |
| `docker-compose.test.yml` | Backend test suite (unit + integration) against PostGIS      | —                        |
| `docker-compose.docs.yml` | Throwaway backend + PostGIS for browsing the live API docs    | —                        |
| `nginx.conf.example`      | Host-level TLS reverse proxy in front of the prod stack       | —                        |

## Development

```bash
make up            # or: docker compose -f infra/docker-compose.dev.yml up --build
```

- Frontend: <http://localhost:5173> (Vite proxies `/api`, `/tiles`, `/health`, `/docs`, `/redoc`)
- Backend: <http://localhost:8000> (Swagger UI at `/docs`)
- PostgreSQL: `localhost:5432`, user/password/db `gis` by default

All dev ports are bound to `127.0.0.1`. Credentials can be overridden through the
environment or `--env-file .env` (see `.env.example`). `make clean` deletes the
dev volumes.

## Production

```bash
POSTGRES_PASSWORD=$(openssl rand -hex 24) make prod-up
```

`POSTGRES_PASSWORD` is required; the stack refuses to start without it. Only
the frontend container publishes a port (`HTTP_PORT`, default `80`). Its nginx
(`frontend/nginx.conf`) serves the SPA and proxies `/api`, `/tiles` and
`/health` to the backend, and adds:

- security headers and a strict CSP (relaxed only for `/docs`, `/redoc`, `/openapi.json`),
- gzip and one-year immutable caching for hashed `/assets/`,
- rate limits on the API and uploads,
- a 24 h tile cache in the `tile_cache` volume,
- no root: nginx runs as uid 101 and listens on 8080 inside the container.

Volumes: `postgres_data` (database), `backend_data` (uploads and COGs),
`tile_cache`. An old `map-viewer_nginx_tile_cache` volume from before v0.2.0
is no longer used and can be removed with `docker volume rm`.

For HTTPS, run the stack on a private port (`HTTP_PORT=8088`) and put a
TLS-terminating proxy in front of it, e.g. `nginx.conf.example`.

> Deleting a layer does not purge its tiles from the nginx cache. They expire
> after 24 h; to drop them immediately, remove the cache volume contents
> (`docker compose -f infra/docker-compose.prod.yml exec frontend sh -c 'rm -rf /var/cache/nginx/tiles/*'`).

## Tests

```bash
docker compose -f infra/docker-compose.test.yml run --rm --build test-runner
docker compose -f infra/docker-compose.test.yml down -v
```

The runner is the `test` stage of `backend/Dockerfile`. Integration tests use
`TEST_DATABASE_URL` pointing at the `postgres-test` service instead of starting
their own testcontainers database.

## Upgrading PostgreSQL

The stacks moved from PostgreSQL 17 to 19. A major version cannot read an older
data directory, and since PostgreSQL 18 the official image keeps its data under
`/var/lib/postgresql/<major>/docker` with the volume mounted at
`/var/lib/postgresql` (previously `/var/lib/postgresql/data`). An existing
volume from the old stack must therefore be migrated with a dump and restore.

Example for the production stack (adapt the project/volume names for dev):

```bash
# 1. With the OLD checkout/stack still running, dump everything.
docker compose -f infra/docker-compose.prod.yml exec -T postgres \
  pg_dumpall -U gis > map_viewer_pg17.sql

# 2. Stop the old stack and move the old volume out of the way
#    (keep it until the new stack is verified).
docker compose -f infra/docker-compose.prod.yml down
docker volume ls | grep postgres_data          # find the exact name
docker volume create map-viewer_postgres_data_pg17
docker run --rm -v map-viewer_postgres_data:/from \
  -v map-viewer_postgres_data_pg17:/to alpine sh -c 'cp -a /from/. /to/'
docker volume rm map-viewer_postgres_data

# 3. Start only the new database, restore, then start the rest.
docker compose -f infra/docker-compose.prod.yml up -d postgres
docker compose -f infra/docker-compose.prod.yml exec -T postgres \
  psql -U gis -d postgres < map_viewer_pg17.sql
POSTGRES_PASSWORD=... make prod-up
```

The backend runs `alembic upgrade head` on start, which adds the newer
migrations (the `layer_data` schema and the `created_at` index). Uploaded files
and COGs live in `backend_data` and are unaffected.

Vector layers ingested by the old Tegola-based version stored their data
outside the `layer_data` schema; their tiles return 404 and they need to be
uploaded again (or deleted).
