# System Architecture

## Overview

The map viewer system consists of four main components:

1. **Frontend**: React + TypeScript + MapLibre GL JS
2. **Backend**: FastAPI (Python) for API and ingestion
3. **Database**: PostgreSQL + PostGIS for vector storage
4. **Tile Server**: Tegola for vector tiles, rio-tiler for raster tiles

## Architecture Diagram

```mermaid
flowchart TB
    subgraph "Client"
        Browser[Web Browser]
    end
    
    subgraph "Frontend"
        React[React App<br/>MapLibre GL]
    end
    
    subgraph "Backend Services"
        FastAPI[FastAPI<br/>Port 8000]
        Tegola[Tegola<br/>Port 8080]
    end
    
    subgraph "Storage"
        PostGIS[(PostgreSQL + PostGIS<br/>Port 5432)]
        COG[COG Files<br/>Local Storage]
    end
    
    Browser -->|HTTP| React
    React -->|REST API| FastAPI
    React -->|Vector Tiles| FastAPI
    React -->|Raster Tiles| FastAPI
    FastAPI -->|Proxies| Tegola
    FastAPI -->|Read/Write| PostGIS
    FastAPI -->|Read| COG
    Tegola -->|Query| PostGIS
    
    style Browser fill:#e1f5ff
    style React fill:#c8e6c9
    style FastAPI fill:#fff9c4
    style Tegola fill:#fff9c4
    style PostGIS fill:#ffccbc
    style COG fill:#ffccbc
```

## Data Flow

### Vector Ingestion Flow

```mermaid
sequenceDiagram
    participant User
    participant Frontend
    participant FastAPI
    participant PostGIS
    participant Tegola
    
    User->>Frontend: Upload vector file
    Frontend->>FastAPI: POST /api/layers/upload
    FastAPI->>FastAPI: Save file to storage
    FastAPI-->>Frontend: Return upload_id
    
    Frontend->>FastAPI: POST /api/layers/ingest/{id}?kind=vector
    FastAPI->>FastAPI: Transform to EPSG:3857 (ogr2ogr)
    FastAPI->>PostGIS: Import geometries
    FastAPI->>PostGIS: Store metadata in layers table
    FastAPI->>FastAPI: Update Tegola config
    FastAPI-->>Frontend: Return layer metadata
    
    Frontend->>FastAPI: GET /tiles/vector/{layer}/{z}/{x}/{y}.pbf
    FastAPI->>Tegola: Proxy request
    Tegola->>PostGIS: Query geometries
    Tegola->>Tegola: Generate MVT
    Tegola-->>FastAPI: Return MVT
    FastAPI-->>Frontend: Return MVT
```

### Raster Ingestion Flow

```mermaid
sequenceDiagram
    participant User
    participant Frontend
    participant FastAPI
    participant COG
    
    User->>Frontend: Upload raster file
    Frontend->>FastAPI: POST /api/layers/upload
    FastAPI->>FastAPI: Save file to storage
    FastAPI-->>Frontend: Return upload_id
    
    Frontend->>FastAPI: POST /api/layers/ingest/{id}?kind=raster
    FastAPI->>FastAPI: Transform to EPSG:3857 (gdalwarp)
    FastAPI->>FastAPI: Convert to COG (gdal_translate)
    FastAPI->>COG: Save COG file
    FastAPI->>PostGIS: Store metadata in layers table
    FastAPI-->>Frontend: Return layer metadata
    
    Frontend->>FastAPI: GET /tiles/raster/{id}/{z}/{x}/{y}.png
    FastAPI->>COG: Read tile from COG (rio-tiler)
    COG-->>FastAPI: Return PNG tile
    FastAPI-->>Frontend: Return PNG tile
```

## Service Ports

| Service | Port | Description |
| --------- | ------ | ------------- |
| Frontend | 5173 | Vite dev server |
| FastAPI | 8000 | REST API |
| Tegola | 8080 | Vector tile server |
| PostgreSQL | 5432 | Database |

## Component Responsibilities

### Frontend (React + MapLibre GL)

- Display interactive map
- Fetch layer metadata from API
- Render vector tiles (MVT) from Tegola
- Render raster tiles (PNG) from FastAPI
- Zoom to layer bounding boxes

### Backend (FastAPI)

- Accept file uploads
- Ingest vector files to PostGIS (with EPSG:3857 transformation)
- Ingest raster files to COG format (with EPSG:3857 transformation)
- Store layer metadata
- Proxy vector tile requests to Tegola
- Generate raster tiles from COGs using rio-tiler
- Serve REST API for layer management

### Database (PostgreSQL + PostGIS)

- Store vector geometries in EPSG:3857
- Store layer metadata
- Enable spatial queries and indexing

### Tegola

- Generate Mapbox Vector Tiles (MVT) from PostGIS
- Serve tiles via HTTP
- Configured via `infra/tegola-config.toml`

## Coordinate System

**All data must be in EPSG:3857 (Web Mercator)**:

- Vector geometries: Transformed at ingestion using `ogr2ogr -t_srs EPSG:3857`
- Raster data: Transformed at ingestion using `gdalwarp -t_srs EPSG:3857`
- Bounding boxes: Stored in Web Mercator coordinates
- Tiles: Served in Web Mercator projection

## Security Considerations

- Input validation on all API endpoints
- Parameterized SQL queries to prevent injection
- File size limits (default 512MB)
- Layer name sanitization (alphanumeric + underscore only)
- CORS configuration via `ALLOW_ORIGINS` environment variable
