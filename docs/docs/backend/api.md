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
| POST   | `/api/layers`            | Create an empty vector layer: `{name, geometry_type, fields: [{name, type}], srid}`. `srid` is the EPSG code to store it in (default 3857). `geometry_type` is `Point`, `LineString` or `Polygon`. Returns **201** and the layer, whose `bbox` is `null` until it has features. |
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
  "created_at": "2026-12-20T10:00:00Z",
  "data_version": 1
}
```

`provider` is `postgis` for vector layers, `cog` for rasters and `table` for
[tables without geometry](#plain-tables).
`data_version` increases whenever fields, attribute values or geometries change.

### Attribute table

For vector layers and plain tables; rasters return **400**. Conditions and formulas use the
[expression language](./expressions.md).

| Method | Path under `/api/layers/{id}` | Description |
| ------ | ----------------------------- | ----------- |
| GET    | `/fields`         | `[{name, type, kind}]`: PostgreSQL type and type in expressions. |
| POST   | `/rows`           | One page of rows: `{total, matched, fields, rows: [{fid, values}]}`. Body (all optional): `filter`, `sort` (a field or `fid`), `descending`, `selected` (fids), `only_selected`, `selected_first`, `offset`, `limit` (at most `MAX_TABLE_PAGE_SIZE`). |
| POST   | `/select`         | `{fids}` matching `expression` and `filter`. With `invert` (the current selection), it is returned with every match flipped. |
| POST   | `/selection/bbox` | `{bbox}` of `fids` in EPSG:3857, or `null`. Only for vector layers. |
| POST   | `/fields`         | Add an empty field: `{name, type}`. |
| POST   | `/fields/rename`  | Rename a field: `{name, new_name}`. **409** if the new name is taken. |
| POST   | `/fields/delete`  | Delete fields: `{names}`. |
| POST   | `/calculate`      | Store `expression` in `field` for `fids` (all features if omitted). `new_type` creates the field first. `preview: true` only evaluates the first feature. Returns `{layer, updated, preview_fid, preview_value}`. |
| POST   | `/cell`           | Change one value: `{fid, field, value}`. `value` is text that is converted to the field's type, or `null`. Returns `{layer, value}` with the value as stored. |
| POST   | `/export`         | Download rows as CSV (UTF-8 with a byte order mark): `fid` and all fields, without geometry. Same body as `/rows`, without `offset` and `limit`. |

Field types are `text`, `integer`, `decimal`, `boolean`, `date` and `datetime`.
Changes are permanent, happen completely or not at all, and return the updated
layer with a higher `data_version`.

### Plain tables

A file without geometry (`.csv`, `.xlsx`, `.ods`, `.dbf`) becomes a table: `provider` is
`table`, and `geom_type`, `srid` and `bbox` are `null`. It has rows and fields like a
vector layer, but no tiles (**404**) and no geometries (**400**, also for `$area`,
`$length`, `$x` and `$y` in expressions).

- The first row must hold the field names. Empty and repeated names, and names that are
  too long, are changed; `fid` and `geom` get `_1` at the end.
- Only the first sheet with data is read.
- CSV files can use a comma, semicolon, tab or `|` between values. The encoding is found
  out: UTF-8, UTF-16, Windows-1250 or Latin-1.
- A field is a number, date, time or true/false only if that fits all its values. Codes
  with leading zeros stay text, and so do numbers with a decimal comma.
- Columns with coordinates stay ordinary fields.

### Tools

Tools run in the background, at most `MAX_CONCURRENT_RUNS` at the same time; up to 100
more wait. See [GIS and table tools](./tools.md).

| Method | Path | Description |
| ------ | ---- | ----------- |
| GET    | `/api/tools`              | All tools in the order of the sidebar: `[{id, name, category, group, description, stage, available}]`. Planned tools have `available: false`. |
| GET    | `/api/tools/{id}`         | Everything a dialog needs: `help`, `inputs`, `outputs`, `params`, `delivery` and export `formats`. **404** if the tool cannot run yet. |
| POST   | `/api/tools/uploads`      | Multipart `file` as a temporary input. Returns **201** `{upload_id, filename, type}`, where `type` is `vector`, `raster`, `table` or `file`. Deleted after 24 hours. |
| POST   | `/api/tools/{id}/run`     | Run a tool: `{inputs, params, output}`. Returns **202** and the run. |
| POST   | `/api/tools/{id}/batch`   | Run it for several `items` (at most 1,000): `{items: [{inputs, params}], output}`. An item that fails does not stop the others. |
| GET    | `/api/tools/runs/{run_id}` | State, log and results. Poll it until `status` is `completed`, `failed` or `cancelled`. |
| POST   | `/api/tools/runs/{run_id}/cancel` | Stop a run. Returns **202**; the status changes when the tool has stopped. |
| GET    | `/api/tools/runs/{run_id}/files/{name}` | Download a result. |
| POST   | `/api/pipelines/check`    | `{problems}` of a `{pipeline}`; empty if it can run. |
| POST   | `/api/pipelines/run`      | Run a pipeline: `{pipeline, inputs, params, output}`. Returns **202** and the run. |

```json
{
  "inputs": {
    "layer": { "layer": "3f2c...", "fids": [4, 7] },
    "overlay": { "upload": "9a10..." }
  },
  "params": { "distance": 50 },
  "output": { "mode": "new", "name": "Near the roads" }
}
```

An input is a layer, optionally limited to the features in `fids`, or an upload. Inputs
with `many: true` take a list.

| `output` | Result |
| -------- | ------ |
| `{"mode": "new", "name": "..."}` | New layers. Without `name`, they are named after the tool and its input. |
| `{"mode": "in_place"}` | The data of the layer in the first input is replaced. Not possible for uploads or selected features. If the layer was changed while the tool was running, the run fails and the layer stays as it is. |
| `{"mode": "export", "format": "gpkg"}` | Files. `format` is one of the tool's `formats`; it is not needed if the result is a file already. |
| `{"mode": "auto"}` | Reports and selections, returned in the run |

`delivery` lists what a tool offers; `report` and `selection` stand for `auto`. The first
output counts for `formats`. A tool that changes attributes returns the kind of layer it
is given: `types` tells which formats can hold which kind.

| Data | Formats |
| ---- | ------- |
| Vector | `gpkg`, `geojson` (RFC 7946, EPSG:4326), `shp` (a zip archive), `kml` (EPSG:4326), `fgb`, `csv` (attributes only), `dxf` (geometries only) |
| Table  | `csv`, `xlsx` |
| Raster | `tif`, `png` (values other than 8 bit are stretched) |
| Report | `json`, `csv` |

A run looks like this:

```json
{
  "id": "77ab...",
  "tool": "buffer",
  "name": "Buffer",
  "status": "completed",
  "progress": 1.0,
  "log": [{ "time": "2026-12-28T10:00:00+00:00", "level": "info", "message": "Buffer started", "source": "" }],
  "error": null,
  "layers": [],
  "files": [{ "name": "roads buffer.gpkg", "size": 98304 }],
  "reports": [],
  "selections": [],
  "items": [],
  "created_at": "2026-12-28T10:00:00+00:00",
  "updated_at": "2026-12-28T10:00:02+00:00"
}
```

- `layers` are new or changed layers. A changed layer has the same `id` and a higher
  `data_version`; rasters too, so add `?v=` to their tile URLs as well.
- `reports` are `{name, values, tables, charts}`, `selections` are `{layer_id, fids}`.
- `items` has the `status` and `error` of each batch item. A batch only fails if all its
  items fail.
- `source` of a log line is the step of a pipeline or the number of a batch item. The log
  keeps the last 1,000 lines.
- Wrong inputs and settings are answered with **400** before the run starts, if they can be
  found without reading the data.
- Runs and their files are deleted after `JOB_RETENTION_HOURS`. A restart of the server
  ends running tools with an error.

`pipeline` is the JSON that `Pipeline.to_json()` of the `mapviewer` package writes. All its
outputs are delivered. If they are of different kinds, `format` counts for those it
fits, and the others get their usual format.

### Geometry editing

Only for vector layers. Geometries are GeoJSON in **EPSG:3857**, complete and
not simplified (unlike tiles), and are transformed to and from the layer's own
coordinate system. The transformation can move vertices of saved features by a
tiny amount, far below a millimetre. Layers with M values or of the type
`GeometryCollection` return **400**.

| Method | Path | Description |
| ------ | ---- | ----------- |
| POST   | `/api/layers/{id}/features/query` | Geometries by `{bbox}` or `{fids}` (exactly one): `{features: [{fid, hash, geometry}], truncated}`. With more than `MAX_EDIT_FEATURES` matches, `truncated` is `true` and `features` is empty. |
| POST   | `/api/layers/{id}/features/save`  | Save the changes of an edit session in one transaction. Returns `{layer, saved: [{id, fid, hash}]}`. |
| POST   | `/api/geometry/offset`            | Offset a line, or grow or shrink a polygon: `{geometry, distance, join}`. `distance` is in EPSG:3857 units, positive to the left of a line and outwards from a polygon. `join` is `round`, `mitre` or `bevel`. Saves nothing. |

Body of `/features/save` (every list is optional):

```json
{
  "added": [{ "id": -1, "geometry": {}, "values": { "name": "A" }, "copy_from": 7 }],
  "updated": [{ "fid": 7, "geometry": {}, "hash": "9e10..." }],
  "deleted": [{ "fid": 8, "hash": "4a8a..." }],
  "overwrite": false,
  "allow_invalid": false
}
```

- `id` is a negative number chosen by the client; `saved` returns it with the
  new `fid`. `copy_from` copies the attributes of an existing feature, and
  `values` are set on top of them.
- `hash` is the value from `/features/query`. If the stored geometry has
  changed since, nothing is saved, unless `overwrite` is `true`. An updated
  feature that someone else deleted is then created again with its `fid` and
  empty attributes.
- Geometries are converted to the single or multi type and the dimension of
  the layer.

When particular features are the problem, the error also has a `reason` and
their `ids`:

| Code | `reason`   | Meaning |
| ---- | ---------- | ------- |
| 409  | `changed`  | Changed or deleted by someone else. Send `overwrite` to save anyway. |
| 400  | `invalid`  | Invalid geometry, such as a polygon that crosses itself. Send `allow_invalid` to save anyway. |
| 400  | `rejected` | The geometry or a value does not fit the layer. |

### Tiles

| Method | Path                                    | Description |
| ------ | --------------------------------------- | ----------- |
| GET    | `/tiles/vector/{id}/{z}/{x}/{y}.pbf`    | Mapbox Vector Tile (source layer name `layer`); **204** when the tile is empty. |
| GET    | `/tiles/raster/{id}/{z}/{x}/{y}.png`    | PNG rendered from the COG; transparent outside the data. Optional `?colormap=` applies a colour ramp to single-band rasters without a palette. |

`colormap` is one of `gray`, `viridis`, `magma`, `inferno`, `plasma`,
`cividis`, `turbo`, `terrain`, `gist_earth`, `spectral`, `rdylgn`, `rdylbu`,
`coolwarm`, `blues`, `greens`, `reds`, `ylorrd`; anything else returns **422**.

Tiles are sent with `Cache-Control: public, max-age=86400`, and nginx caches
them in production. Add `?v=<data_version>` to tile URLs so that changed
data is not hidden by a cache. Coordinates outside the zoom level's range return 400.

### Health

`GET /health` returns `{"status": "ok"}`.

## Status codes and errors

Errors are JSON: `{"detail": "..."}`. Saving geometries can add `reason` and
`ids`, see [Geometry editing](#geometry-editing).

| Code | When |
| ---- | ---- |
| 400  | Unsupported file type; tile index out of range; invalid expression or field; request not available for this kind of layer. |
| 404  | Unknown layer, job, tool, run or layer data. |
| 409  | A field with that name exists, a feature was changed by someone else, or the layer is busy with another change. |
| 413  | Upload larger than `MAX_UPLOAD_SIZE_BYTES` (512 MiB by default). |
| 422  | Invalid `layer_name` or request validation error. |
| 429  | Rate limited by nginx (production). |
| 503  | Database unavailable, or too many tools waiting. |

## Supported formats

- **Vector:** `.geojson`, `.json`, `.gpkg`, `.kml`, `.kmz`, `.gml`, `.gpx`,
  `.dxf`, `.fgb`, and `.zip` (e.g. a zipped Shapefile). Only the first layer
  of a multi-layer source is imported. A bare `.shp` cannot work without its
  sidecar files, so upload Shapefiles as a zip.
- **Raster:** `.tif`, `.tiff`, `.geotiff`, `.img`, `.jp2`.
- **Table:** `.csv`, `.xlsx`, `.ods`, `.dbf`, see [Plain tables](#plain-tables).

A file is only opened as the format its name says. Virtual datasets, which can refer to
other files, are not accepted, and addresses inside a file are never loaded.

The import tools read more: any layer of a file, OpenStreetMap files (`.osm`, `.pbf`),
Esri ASCII grids and pictures with a world file, and files and services on the web. For the
web they take the address as a setting. Only `http` and `https` addresses of public servers
work, also after a redirect, and at most `MAX_UPLOAD_SIZE_BYTES` are loaded.

## Authentication and rate limiting

There is no authentication: anyone who can open the app can upload and delete
layers and change their attributes and geometries. Do not expose the app to untrusted users without
putting authentication in front of it (for example in the host nginx).

In production, the frontend nginx limits each client IP to 10 requests/s on
`/api/` (burst 20; uploads burst 5), and to the same again for the state of tool runs. See
[nginx configuration](../infrastructure/nginx-config.md).
