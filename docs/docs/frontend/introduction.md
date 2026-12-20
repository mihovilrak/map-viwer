# Frontend Documentation

The frontend is a small [Preact](https://preactjs.com/) + TypeScript + Vite
application that renders layers with [MapLibre GL JS](https://maplibre.org/).
Preact keeps the app bundle at about 31 kB gzipped; MapLibre ships as its own
chunk (~263 kB gzipped) so it stays cached across app releases.

## Structure

| Path | Purpose |
| --- | --- |
| `src/main.tsx` | Entry point: renders `<App />` and `<Toaster />` |
| `src/App.tsx` | Map, layer list, zoom-to-layer, delete |
| `src/components/UploadDialog.tsx` | Validated upload with progress and job polling |
| `src/api.ts` | Typed axios client and tile URL helpers |
| `src/toast.tsx` | Minimal toast notifications (no third-party dependency) |

See the [TypeScript API reference](/docs/frontend/api-reference) for the
generated TypeDoc pages.

## Layer metadata

`LayerMetadata` (exported from `src/api.ts`) mirrors the backend `LayerOut`
schema returned by `GET /api/layers` and embedded in completed upload jobs.

```typescript
export type BBox = [number, number, number, number];

export type LayerMetadata = {
  id: string; // UUID
  name: string; // display name
  source: string; // original upload file name
  provider: "postgis" | "cog"; // how tiles are served
  geom_type: string | null; // e.g. MULTIPOLYGON; null for rasters
  srid: number; // always 3857 (normalised at ingest)
  bbox: BBox | null; // EPSG:3857 extent
  bbox_lonlat: BBox | null; // EPSG:4326 extent [w, s, e, n]
  created_at: string; // ISO 8601
};
```

### Providers

- **`postgis`** – vector data stored in `layer_data.vec_<id>`; tiles come from
  `/tiles/vector/{id}/{z}/{x}/{y}.pbf` (PostGIS `ST_AsMVT`, source-layer `layer`).
- **`cog`** – raster converted to a Cloud Optimized GeoTIFF; tiles come from
  `/tiles/raster/{id}/{z}/{x}/{y}.png` (rio-tiler).

Use `vectorTileUrl(id)` / `rasterTileUrl(id)` from `src/api.ts` instead of
building URLs by hand. MapLibre expects `bbox_lonlat` for `fitBounds` and
source `bounds`.

### Example

```json
{
  "id": "11111111-1111-1111-1111-111111111111",
  "name": "roads",
  "source": "roads.gpkg",
  "provider": "postgis",
  "geom_type": "MULTILINESTRING",
  "srid": 3857,
  "bbox": [1712000.0, 5732000.0, 1780000.0, 5800000.0],
  "bbox_lonlat": [15.38, 45.69, 15.99, 46.12],
  "created_at": "2026-01-01T00:00:00Z"
}
```

## Development

```bash
cd frontend
npm ci
npm run dev          # http://localhost:5173, proxies /api and /tiles to :8000
```

## Checks

```bash
npm run typecheck
npm run lint
npm run format:check
npm run test:coverage   # Vitest + Testing Library, 60% coverage floor
npm run build           # minified, hashed bundles in dist/
```
