# Overview

Map Viewer is a geospatial data ingestion and visualization platform that enables users to upload vector and raster files and immediately view them as interactive map layers.

## Features

- **Vector Data Ingestion**: Accepts any OGR-compliant vector format (GeoJSON, Shapefile, GeoPackage, etc.)
- **Raster Data Ingestion**: Accepts raster files and converts them to Cloud Optimized GeoTIFF (COG) format
- **Automatic Coordinate Transformation**: All data is transformed to EPSG:3857 (Web Mercator) at ingestion time
- **Vector Tile Serving**: Serves vector tiles via Tegola from PostGIS
- **Raster Tile Serving**: Generates raster tiles on-demand from COGs using rio-tiler
- **Interactive Map Interface**: Web-based map viewer with layer management

## Architecture

The system consists of:

- **Frontend**: React + TypeScript + MapLibre GL JS
- **Backend**: FastAPI (Python) for API and ingestion
- **Database**: PostgreSQL + PostGIS for vector storage
- **Tile Server**: Tegola for vector tiles, rio-tiler for raster tiles

See [Infrastructure Architecture](/docs/infrastructure/architecture) for detailed architecture diagrams.

## Technology Stack

### Frontend

- React 18
- TypeScript
- MapLibre GL JS
- Vite

### Backend

- FastAPI
- Python 3.12+
- PostgreSQL + PostGIS
- GDAL/OGR for data processing
- rio-tiler for raster tiles

### Infrastructure

- Docker + docker-compose
- Tegola for vector tiles
- Nginx (optional, for production)

## Quick Start

1. **Start services**:

   ```bash
   cd infra
   docker-compose up -d
   ```

2. **Start backend**:

   ```bash
   cd backend
   uv sync
   uv run uvicorn app.main:app --reload
   ```

3. **Start frontend**:

   ```bash
   cd frontend
   npm install
   npm run dev
   ```

4. **Access the application**:
   - Frontend: <http://localhost:5173>
   - Backend API: <http://localhost:8000/docs>

See [Quickstart Guide](/docs/quickstart) for detailed setup instructions.

## Key Concepts

### Coordinate System

**All data must be in EPSG:3857 (Web Mercator)**:

- Vector geometries are transformed at ingestion using `ogr2ogr -t_srs EPSG:3857`
- Raster data is transformed at ingestion using `gdalwarp -t_srs EPSG:3857`
- Bounding boxes are stored in Web Mercator coordinates
- Tiles are served in Web Mercator projection

### Layer Types

- **Vector Layers**: Stored in PostGIS, served as Mapbox Vector Tiles (MVT) via Tegola
- **Raster Layers**: Stored as COG files, served as PNG tiles via rio-tiler

### Ingestion Workflow

1. Upload file via `POST /api/layers/upload`
2. Ingest file via `POST /api/layers/ingest/{id}?kind=vector|raster`
3. Data is transformed to EPSG:3857 and stored
4. Layer metadata is stored in the `layers` table
5. Layer is available for tile serving

## Documentation Structure

- **[Quickstart](/docs/quickstart)**: Get up and running quickly
- **[Frontend Documentation](/docs/frontend/introduction)**: React components and TypeScript API
- **[Backend Documentation](/docs/backend/introduction)**: FastAPI endpoints and services
- **[Database Documentation](/docs/database/schema)**: Schema, PostGIS reference, migrations
- **[Infrastructure Documentation](/docs/infrastructure/architecture)**: Deployment, Docker, Nginx
- **[Troubleshooting](/docs/troubleshooting)**: Common issues and solutions

## Next Steps

- Read the [Quickstart Guide](/docs/quickstart)
- Explore the [API Documentation](/docs/backend/api)
- Check out [Frontend Documentation](/docs/frontend/introduction)
