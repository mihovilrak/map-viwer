# Quickstart Guide

Get the map viewer up and running in minutes.

## Prerequisites

- Docker and docker-compose
- Node.js 20+ (for frontend)
- Python 3.12+ with uv (for backend)
- GDAL installed on system (for ingestion)

## Step 1: Clone the Repository

```bash
git clone https://github.com/your-org/map-viewer.git
cd map-viewer
```

## Step 2: Start Infrastructure Services

```bash
cd infra
docker-compose up -d
```

This starts:

- PostgreSQL + PostGIS on port 5432
- Tegola on port 8080
- Backend on port 8000
- Frontend on port 5173

Wait for services to be healthy (about 10-20 seconds).

## Step 3: Set Up Backend

```bash
cd backend
uv sync
uv run uvicorn app.main:app --reload
```

The backend API will be available at <http://localhost:8000>

Verify it's working:

```bash
curl http://localhost:8000/health
```

## Step 4: Set Up Frontend

In a new terminal:

```bash
cd frontend
npm install
npm run dev
```

The frontend will be available at <http://localhost:5173>

## Step 5: Verify Installation

1. Open <http://localhost:5173> in your browser
2. You should see the map viewer interface
3. The layer list should be empty initially

## Step 6: Upload Your First Layer

### Using the Web Interface

1. Click "Upload" button
2. Select a GeoJSON or GeoTIFF file
3. Click "Ingest" after upload completes
4. The layer should appear in the list
5. Click "View" to see it on the map

### Using the API

```bash
# Upload a file
curl -X POST http://localhost:8000/api/layers/upload \
  -F "file=@your-file.geojson"

# Response: {"upload_id": "..."}

# Ingest as vector layer
curl -X POST "http://localhost:8000/api/layers/ingest/{upload_id}?kind=vector&layer_name=my_layer"

# List layers
curl http://localhost:8000/api/layers
```

## Next Steps

- Read the [API Documentation](/docs/backend/api)
- Explore [Frontend Documentation](/docs/frontend/introduction)
- Check out [Database Schema](/docs/database/schema)
- Review [Troubleshooting Guide](/docs/troubleshooting) if you encounter issues

## Troubleshooting

### Services Not Starting

Check logs:

```bash
docker-compose logs
```

### Backend Connection Errors

Verify database is running:

```bash
docker ps | grep postgres
```

### Frontend Not Loading

Check if backend is accessible:

```bash
curl http://localhost:8000/health
```

See [Troubleshooting](/docs/troubleshooting) for more help.
