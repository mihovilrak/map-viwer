# Frontend Documentation

The frontend is a [Preact](https://preactjs.com/) + TypeScript + Vite
application with a desktop-GIS layout built on
[OpenLayers](https://openlayers.org/). OpenLayers ships as its own chunk
(about 112 kB gzipped) so it stays cached across app releases; the app code
is about 78 kB gzipped.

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
- **Tools** (`T`): a panel with all GIS and table tools, see [below](#tools).
- **Tables** without geometry (`.csv`, `.xlsx`, `.ods`, `.dbf`) are listed with a
  table icon. They are not on the map; double-click one to open its rows.
- **Geometry editing** for vector layers, see [below](#editing-geometries).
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
| `src/edit/session.ts` | Edit session: local changes, undo, redo, what to save |
| `src/edit/EditController.ts`, `useEditing.ts` | Editing on the map; its connection to the user interface |
| `src/edit/FeatureLoader.ts`, `SnapLayers.ts` | Load the stored geometries in view |
| `src/edit/geometryOps.ts`, `shapeOps.ts`, `overlayOps.ts`, `arrangement.ts`, `validity.ts`, `topology.ts` | Geometry changes, without a map |
| `src/edit/snapping.ts`, `construction.ts` | Snapping; exact distances, angles and coordinates |
| `src/components/EditToolbar.tsx`, `EditToolOptions.tsx`, `ConstructionPanel.tsx` | Editing toolbar, typed values, construction panel |
| `src/components/SnappingDialog.tsx`, `EditDialogs.tsx`, `NewLayerDialog.tsx` | Snapping settings, dialogs while editing, new empty layer |
| `src/components/Modal.tsx`, `ToolButton.tsx` | Shared dialog frame and toolbar button |
| `src/components/MapToolbar.tsx`, `StatusBar.tsx`, `IdentifyPanel.tsx` | Map tools, status bar, identify results |
| `src/components/Swatch.tsx` | Symbol swatches and raster legend rows |
| `src/components/UploadDialog.tsx` | Validated upload with progress and job polling |
| `src/components/ToolsPanel.tsx` | Tools panel: tree, search, recently used tools, runs |
| `src/components/ToolDialog.tsx`, `ToolInputs.tsx`, `ToolParams.tsx` | Dialog of a tool, made from its description |
| `src/components/ToolRunView.tsx`, `ToolReport.tsx`, `ToolHelp.tsx` | Progress, log and results; tables and charts of reports; help |
| `src/tools/useTools.ts`, `runs.ts` | State of the panel, the dialog and the runs; polling |
| `src/tools/form.ts`, `catalogue.ts`, `chart.ts` | Defaults, checks and requests; tree and search; chart axes, without a user interface |
| `src/toolsApi.ts` | Typed client for the tools |
| `src/fileTypes.ts` | File types and the size limit for uploads |
| `src/api.ts` | Typed axios client and tile URL helpers |
| `src/toast.tsx` | Minimal toast notifications (no third-party dependency) |

## Editing geometries

Select a vector layer and press the pencil in the layer toolbar, or choose
**Edit Geometry** in its menu. **New Layer** creates an empty layer and starts
editing it. Changes stay in the browser until **Save**, which stores all of
them or none. **Stop Editing** asks what to do with unsaved changes.

| Tools | Notes |
| --- | --- |
| Select, add, vertex tool, move, copy, delete | A form asks for the attributes of a new feature. |
| Rotate, scale | With the mouse, or by typing an angle or a factor. |
| Split, reshape, merge | The largest piece keeps the feature; the others are new features with the same attributes. Merging asks whose attributes to keep. |
| Add, fill and delete ring; add and delete part | Holes in polygons, parts of multi-geometries. |
| Offset, simplify | Distances are metres on the ground. |

**Snapping** goes to vertices, midpoints, intersections and segments of all
visible vector layers, in that order. The settings choose the types and the
tolerance (pixels or metres), for all layers together or for each layer. With
**topological editing**, moving or deleting a vertex that neighbouring
features share changes all of them.

The **construction panel** places points exactly. Lock a distance (metres on
the ground), an angle (degrees counter-clockwise from east, or relative to the
previous segment), a longitude (X) or a latitude (Y), or draw parallel or
perpendicular to a line that you click. `Enter` in a field locks its value,
and places the point as soon as the locks define it.

| Key | Action |
| --- | --- |
| `Ctrl+Z` | Undo; while drawing, remove the last point |
| `Ctrl+Shift+Z`, `Ctrl+Y` | Redo |
| `Ctrl+S` | Save |
| `Enter`, `Esc` | Finish or cancel the drawing |
| `Delete` | Delete the selected features, or the vertex under the pointer |
| `S` | Snapping on or off |
| `D`, `A`, `X`, `Y` | While drawing: distance, angle, X or Y in the construction panel |

Good to know:

- Saving clears the undo history. Attribute table changes are saved at once
  and are not part of it.
- If someone else changed the same feature, saving asks whether to overwrite.
- With more than `MAX_EDIT_FEATURES` features in view, zoom in to edit or snap.
- New vertices in 3D layers get the height 0.

## Tools

The **Tools** button in the header, or `T`, opens the tools panel. It lists the tools of
the [catalogue](../backend/tools.md) by category and group. The search looks at names,
descriptions and categories. Tools that are planned but cannot run yet are hidden; turn
off **Available only** to see them. In the tree, use the arrow keys to move and to open
or close a row, and `Enter` to open a tool.

The dialog of a tool is generated from its description, so a new tool needs no change in
the frontend:

| Section | Contents |
| --- | --- |
| Settings | Inputs: a layer, only its selected features, or a file from the computer, which is sent to the server for this purpose only. One control for each kind of setting. What to do with the result. |
| Results | New or changed layers, files, reports with tables and charts, and the items of a batch. Only shown once there are any. |
| Log | Messages of the run, with a time and a level |
| Help | What the tool does, its inputs, settings and results, and the software behind it |

- **Save as a new layer**, **Change the input layer** or **Export to this computer**:
  each tool offers what makes sense for it. Changing the input layer asks first, because
  it cannot be undone. It is not possible for files, for selected features only, or while
  the layer's geometry is being edited.
- **Run as batch** runs the tool with the same settings for each chosen layer or file. An
  item that fails does not stop the others.
- A run goes on when its dialog is closed; a message tells when it is done. All runs since
  the page was opened are listed at the bottom of the panel. Click one to see its log and
  results, or to run it again with other settings.
- Extents are in EPSG:3857, like the map. **Use map view** and **Use layer** fill them in.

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
  provider: "postgis" | "cog" | "table"; // how it is stored and drawn
  geom_type: string | null; // e.g. MULTIPOLYGON; null for tables
  srid: number | null; // EPSG code of the stored data
  bbox: BBox | null; // EPSG:3857 extent
  bbox_lonlat: BBox | null; // EPSG:4326 extent [w, s, e, n]
  created_at: string; // ISO 8601
  data_version: number; // increases when the data changes
};
```

### Providers

- **`postgis`** – vector data stored in `layer_data.vec_<id>`; tiles come from
  `/tiles/vector/{id}/{z}/{x}/{y}.pbf` (PostGIS `ST_AsMVT`, source-layer `layer`).
- **`cog`** – raster converted to a Cloud Optimized GeoTIFF; tiles come from
  `/tiles/raster/{id}/{z}/{x}/{y}.png` (rio-tiler).
- **`table`** – rows without geometry in `layer_data.vec_<id>`. It has no tiles and
  no extent, and the map ignores it.

Use `vectorTileUrl(id, dataVersion)` / `rasterTileUrl(id, colormap, dataVersion)` from `src/api.ts`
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
  "srid": 3765,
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
