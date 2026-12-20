# Quick start

Run Map Viewer locally in a few minutes.

## Prerequisites

- Docker with Compose v2 (`docker compose`)
- Optional, for running checks outside Docker:
  [uv](https://docs.astral.sh/uv/) (installs Python 3.15 itself), Node.js 26
  and GDAL command-line tools (`ogr2ogr`, `gdalwarp`)

## 1. Clone

```bash
git clone https://github.com/mihovilrak/map-viwer.git
cd map-viwer
cp .env.example .env   # optional; dev defaults work without it
```

## 2. Start the dev stack

```bash
make up    # or ./scripts/start-local.sh
```

This builds and starts, and waits until all are healthy:

| Service  | URL                                                    |
| -------- | ------------------------------------------------------ |
| Frontend | [http://localhost:5173](http://localhost:5173) (Vite, hot reload) |
| Backend  | [http://localhost:8000/docs](http://localhost:8000/docs) (FastAPI, auto-reload) |
| PostGIS  | `localhost:5432`                                       |

Ports are bound to `127.0.0.1` only. Database migrations run automatically
when the backend starts.

```bash
curl http://localhost:8000/health   # {"status":"ok"}
```

## 3. Upload a layer

### In the browser

1. Open [http://localhost:5173](http://localhost:5173).
2. Click **Upload** and pick (or drop) a file, e.g. from `backend/sample-data/`.
3. A progress bar shows the upload, then the ingestion job is polled.
4. When it finishes, the layer appears in the list and the map zooms to it.

### From the command line

```bash
uv run tools/test_upload.py --file backend/sample-data/points_wgs84.geojson
```

or with curl:

```bash
curl -F file=@backend/sample-data/points_wgs84.geojson http://localhost:8000/api/layers/upload
# {"job_id": "...", "upload_id": "...", "filename": "...", "status": "pending"}
curl http://localhost:8000/api/layers/jobs/<job_id>
curl http://localhost:8000/api/layers
```

## 4. Develop

```bash
make install     # uv sync + npm ci
make check       # lint, type-check and test everything
make docs        # Sphinx backend docs
make logs        # follow the dev stack logs
make down        # stop (keeps data); `make clean` also deletes volumes
```

Run `make help` for every target.

## Next steps

- [Overview](./overview.md) and [Architecture](./infrastructure/architecture.md)
- [HTTP API](./backend/api.md)
- [Build and deploy](./infrastructure/playbooks/build-and-deploy.md)
- [Troubleshooting](./troubleshooting.md)
