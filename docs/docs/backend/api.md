# Backend API Reference

The backend API is documented using Redoc.

## Interactive Documentation

- [Redoc API Reference](/backend/api.html) - Full API documentation

import IframeEmbed from '@site/src/components/IframeEmbed';

<!-- markdownlint-disable MD033 -->
<IframeEmbed
  src="/backend/api.html"
  title="FastAPI Redoc Documentation"
  height="800px"
  linkText="Open in new tab"
/>
<!-- markdownlint-enable MD033 -->

## OpenAPI Specification

The OpenAPI specification is available at:

- JSON: <http://localhost:8000/openapi.json>
- YAML: <http://localhost:8000/openapi.yaml> (if configured)

## Endpoints

### Layer Management

- `POST /api/layers/upload` - Upload a file
- `POST /api/layers/ingest/{id}` - Ingest an uploaded file
- `GET /api/layers` - List all layers
- `GET /api/layers/{id}` - Get layer metadata
- `GET /api/layers/{id}/bbox` - Get layer bounding box

### Tile Serving

- `GET /tiles/vector/{layer}/{z}/{x}/{y}.pbf` - Vector tiles (proxied to Tegola)
- `GET /tiles/raster/{id}/{z}/{x}/{y}.png` - Raster tiles (from COG)

### Health

- `GET /health` - Health check endpoint

## Authentication

Currently, the API does not require authentication. In production, add authentication middleware.

## Rate Limiting

Rate limiting can be configured via Nginx or FastAPI middleware.

## Error Handling

All errors return JSON responses with appropriate HTTP status codes:

```json
{
  "detail": "Error message"
}
```
