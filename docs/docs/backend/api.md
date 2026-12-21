# HTTP API reference

The full, generated reference is below (Redoc, built from the FastAPI OpenAPI
schema by `scripts/build-docs.sh`).

- [Open the Redoc reference in a new tab](pathname:///backend/api.html)
- A running backend also serves Swagger UI at `/docs`, Redoc at `/redoc` and
  the schema at `/openapi.json`.

import IframeEmbed from '@site/src/components/IframeEmbed';

<!-- markdownlint-disable MD033 -->
<IframeEmbed
  src="/backend/api.html"
  title="FastAPI Redoc Documentation"
  height="800px"
  linkText="Open in new tab"
/>
<!-- markdownlint-enable MD033 -->

## Endpoints

### Upload and jobs

| Method | Path                       | Description |
| ------ | -------------------------- | ----------- |
| POST   | `/api/layers/upload`       | Multipart form: `file` (required), `layer_name` (optional, defaults to the file name stem). Returns **202** `{job_id, upload_id, filename, status}`; ingestion runs in the background. |
| GET    | `/api/layers/jobs/{job_id}` | Job status: `pending`, `processing`, `completed` (with `layer`) or `failed` (with `error`). |

### Layers

| Method | Path                     | Description |
| ------ | ------------------------ | ----------- |
| GET    | `/api/layers`            | All layers, oldest first. |
| GET    | `/api/layers/{id}`       | One layer. |
| GET    | `/api/layers/{id}/bbox`  | `{bbox, bbox_lonlat}`. |
| GET    | `/api/layers/{id}/legend?colormap=` | Raster legend matching the tiles: `{kind, entries, min, max}`. `kind` is `rgb`, `palette` (one entry per class, labels from `class_<value>` band tags) or `continuous` (a ramp from `min` to `max`). Vector layers return **400**. |
| GET    | `/api/layers/{id}/value?lon=&lat=` | Raster identify: `{values: [{band, value, label}]}` at a WGS84 point; empty outside the raster, `value` is `null` on nodata. Vector layers return **400**; coordinates out of range return **422**. |
| DELETE | `/api/layers/{id}`       | Delete the layer and its data (table or COG). Returns **204**. |

A layer looks like this (internal table names and file paths are not exposed):

```json
{
  "id": "3f2c...",
  "name": "points_wgs84",
  "source": "points_wgs84.geojson",
  "provider": "postgis",
  "geom_type": "MultiPoint",
  "srid": 3857,
  "bbox": [1713000.0, 5750000.0, 1780000.0, 5800000.0],
  "bbox_lonlat": [15.39, 45.81, 15.99, 46.1],
  "created_at": "2026-12-20T10:00:00Z"
}
```

`provider` is `postgis` for vector layers and `cog` for rasters.

### Tiles

| Method | Path                                    | Description |
| ------ | --------------------------------------- | ----------- |
| GET    | `/tiles/vector/{id}/{z}/{x}/{y}.pbf`    | Mapbox Vector Tile (source layer name `layer`); **204** when the tile is empty. |
| GET    | `/tiles/raster/{id}/{z}/{x}/{y}.png`    | PNG rendered from the COG; transparent outside the data. Optional `?colormap=` applies a colour ramp to single-band rasters without a palette. |

`colormap` is one of `gray`, `viridis`, `magma`, `inferno`, `plasma`,
`cividis`, `turbo`, `terrain`, `gist_earth`, `spectral`, `rdylgn`, `rdylbu`,
`coolwarm`, `blues`, `greens`, `reds`, `ylorrd`; anything else returns **422**.

Tiles are sent with `Cache-Control: public, max-age=86400`, and nginx caches
them in production. Coordinates outside the zoom level's range return 400.

### Health

`GET /health` returns `{"status": "ok"}`.

## Status codes and errors

Errors are JSON: `{"detail": "..."}`.

| Code | When |
| ---- | ---- |
| 400  | Unsupported file type; tile index out of range. |
| 404  | Unknown layer, job or layer data. |
| 413  | Upload larger than `MAX_UPLOAD_SIZE_BYTES` (512 MiB by default). |
| 422  | Invalid `layer_name` or request validation error. |
| 429  | Rate limited by nginx (production). |
| 503  | Database unavailable. |

## Supported formats

- **Vector:** `.geojson`, `.json`, `.gpkg`, `.kml`, `.kmz`, `.gml`, `.gpx`,
  `.dxf`, `.fgb`, and `.zip` (e.g. a zipped Shapefile). Only the first layer
  of a multi-layer source is imported. A bare `.shp` cannot work without its
  sidecar files, so upload Shapefiles as a zip.
- **Raster:** `.tif`, `.tiff`, `.geotiff`, `.img`, `.jp2`.

## Authentication and rate limiting

There is no authentication. Do not expose the app to untrusted users without
putting authentication in front of it (for example in the host nginx).

In production, the frontend nginx limits each client IP to 10 requests/s on
`/api/` (burst 20; uploads burst 5). See
[nginx configuration](../infrastructure/nginx-config.md).
