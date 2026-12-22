# Frontend Documentation

The frontend is a [Preact](https://preactjs.com/) + TypeScript + Vite
application with a desktop-GIS layout built on
[OpenLayers](https://openlayers.org/). OpenLayers ships as its own chunk
(about 112 kB gzipped) so it stays cached across app releases; the app code
is about 44 kB gzipped.

## Features

- **Layers panel** in the style of QGIS: visibility checkboxes, drag-and-drop
  draw order, a symbol swatch per layer, expandable raster legends (palette
  classes or a colour ramp), a right-click menu (zoom to, properties, move to
  top/bottom, remove) and a basemap group.
- **Basemaps:** OpenStreetMap, Esri Light/Dark Gray canvas, OpenTopoMap, Esri
  World Imagery, or none. All work without an API key.
- **Layer properties:** fill, stroke, stroke width, point size, opacity,
  raster colour ramp, labels from an attribute, layer information.
- **Attribute table** for vector layers (`F6`, the layer menu or the layer
  toolbar): sorting; selecting by click or
  [expression](../backend/expressions.md); invert, move selection to top, show
  only selected, zoom to selection; a row filter; adding, renaming and
  deleting fields; a field calculator; and CSV export of the rows in the table
  or the selected ones. With **Edit cells** on, click a cell (or press `F2`) to
  change it: `Enter`, `Tab` or leaving the cell saves, `Esc` cancels. Selected features are yellow on the map. The filter
  affects the table only. Field changes are saved in the database for everyone
  and cannot be undone.
- **Map tools:** pan, zoom in/out by box, full extent, previous/next extent,
  identify (vector attributes and raster pixel values with class names),
  measure length and area.
- **Status bar:** pointer coordinates (decimal or DMS), editable scale, zoom
  level and CRS; scale line and overview map on the map.
- The view is constrained to the Web Mercator world extent. Layer order,
  styles, basemap and view are saved in `localStorage`.

## Structure

| Path | Purpose |
| --- | --- |
| `src/main.tsx` | Entry point: renders `<App />` and `<Toaster />` |
| `src/App.tsx` | Layout, layer state, identify, upload and delete |
| `src/map/MapController.ts` | OpenLayers map: tile layers, tools, view history |
| `src/map/basemaps.ts` | Basemap definitions |
| `src/map/vectorStyle.ts`, `symbology.ts` | Layer styles and saved state |
| `src/map/measure.ts` | Length, area, scale and coordinate formatting |
| `src/components/LayerTree.tsx` | Layers panel, legends, context menu, basemaps |
| `src/components/LayerProperties.tsx` | Layer properties dialog |
| `src/components/AttributeTable.tsx` | Attribute table: rows loaded while scrolling, selection |
| `src/components/ExpressionEditor.tsx`, `FieldDialogs.tsx` | Select, filter, add/rename/delete field and calculator dialogs |
| `src/components/CellEditor.tsx`, `ExportDialog.tsx` | Editor for a single cell, CSV export dialog |
| `src/components/Modal.tsx`, `ToolButton.tsx` | Shared dialog frame and toolbar button |
| `src/components/MapToolbar.tsx`, `StatusBar.tsx`, `IdentifyPanel.tsx` | Map tools, status bar, identify results |
| `src/components/Swatch.tsx` | Symbol swatches and raster legend rows |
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
  data_version: number; // increases when attribute data changes
};
```

### Providers

- **`postgis`** – vector data stored in `layer_data.vec_<id>`; tiles come from
  `/tiles/vector/{id}/{z}/{x}/{y}.pbf` (PostGIS `ST_AsMVT`, source-layer `layer`).
- **`cog`** – raster converted to a Cloud Optimized GeoTIFF; tiles come from
  `/tiles/raster/{id}/{z}/{x}/{y}.png` (rio-tiler).

Use `vectorTileUrl(id, dataVersion)` / `rasterTileUrl(id, colormap)` from `src/api.ts`
instead of building URLs by hand. The map zooms to `bbox` (EPSG:3857, the map
projection); `bbox_lonlat` is used for quick point-in-extent checks.

Raster legends come from `getLegend(id, colormap)` and identify on a raster
calls `getPixelValues(id, lon, lat)`.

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
  "created_at": "2026-01-01T00:00:00Z",
  "data_version": 1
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
npm run e2e             # Playwright against a running stack
```
