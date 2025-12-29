# Build and Deploy Runbook

## Prerequisites

- Docker and docker-compose installed
- Node.js 20+ for frontend
- Python 3.12+ with uv for backend
- GDAL installed on system (for ingestion)

## Local Development Setup

### 1. Start Infrastructure Services

```bash
cd infra
docker-compose up -d
```

This starts:

- PostgreSQL + PostGIS on port 5432
- Tegola on port 8080
- Backend on port 8000
- Frontend on port 5173

### 2. Backend Setup

```bash
cd backend
uv sync
uv run uvicorn app.main:app --reload
```

### 3. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

### 4. Verify Services

- Backend API: <http://localhost:8000/docs>
- Frontend: <http://localhost:5173>
- Tegola: <http://localhost:8080>

## Production Build

### Backend

```bash
cd backend
docker build -t map-viewer-backend .
```

### Frontend

```bash
cd frontend
npm run build
```

Output: `frontend/dist/`

## Deployment Steps

### 1. Database Migrations

```bash
cd backend
uv run alembic upgrade head
```

### 2. Environment Variables

Ensure `.env` file contains:

```env
DATABASE_URL=postgresql://user:pass@host:5432/dbname
TEGOLA_BASE_URL=http://tegola:8080
ALLOW_ORIGINS=https://yourdomain.com
STORAGE_DIR=/path/to/uploads
RASTER_CACHE_DIR=/path/to/cogs
```

### 3. Start Services

```bash
cd infra
docker-compose -f docker-compose.prod.yml up -d
```

## Health Checks

### Backend API

```bash
curl http://localhost:8000/health
```

Expected: `{"status": "ok"}`

### Database

```bash
docker exec -it map_viewer_postgres psql -U gis -d gis -c "SELECT version();"
```

### Tegola

```bash
curl http://localhost:8080/capabilities
```

## Rollback Procedure

### 1. Database Rollback

```bash
cd backend
uv run alembic downgrade -1  # Roll back one migration
```

### 2. Service Rollback

```bash
cd infra
docker-compose down
docker-compose -f docker-compose.previous.yml up -d
```

### 3. Frontend Rollback

Deploy previous build from version control.

## Troubleshooting

### Services Not Starting

1. Check logs: `docker-compose logs`
2. Verify ports are not in use: `netstat -an | grep :8000`
3. Check Docker: `docker ps`

### Database Connection Issues

1. Verify DATABASE_URL in `.env`
2. Check PostgreSQL is running: `docker ps | grep postgres`
3. Test connection: `psql $DATABASE_URL`

### Ingestion Failures

1. Verify GDAL is installed: `ogr2ogr --version`
2. Check file permissions on storage directories
3. Review backend logs for error messages
