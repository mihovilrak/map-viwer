# Map Viewer frontend

A [Preact](https://preactjs.com/) and TypeScript desktop-GIS style viewer
built on [OpenLayers](https://openlayers.org/). It shows the backend's layers
as vector (MVT) and raster (PNG) tiles over a choice of basemaps and uploads
files while tracking each ingestion job.

## Features

- **Layers panel (QGIS-like):** visibility checkboxes, drag-and-drop draw
  order, symbol swatches per layer, expandable raster legends (palette
  classes or a colour ramp), right-click menu (zoom to, properties, move to
  top/bottom, remove) and a panel toolbar.
- **Basemaps:** OpenStreetMap, Esri Light/Dark Gray canvas, OpenTopoMap, Esri
  World Imagery, or none. All keyless.
- **Layer properties:** symbology (fill, stroke, width, point size, opacity),
  raster colour ramps, labels from an attribute, layer information.
- **Map tools:** pan, zoom in/out by box, full extent, previous/next extent,
  identify (vector attributes and raster pixel values, with class names),
  measure length and area, clear.
- **Status bar:** cursor coordinates (decimal or DMS), editable scale, zoom
  level, CRS. Scale line and overview map on the map.
- The view is limited to the Web Mercator world (no endless horizontal
  wrapping). Layer order, styles, basemap and view are kept in
  `localStorage`.

Vite minifies and content-hashes every output file. OpenLayers is a
separate cacheable chunk (about 112 kB gzipped; the app itself is about
44 kB). nginx serves `/assets/*` with a one-year `immutable` cache and gzip.

## Layout

```text
src/
├── main.tsx              # mounts <App/> and <Toaster/>
├── App.tsx               # layout, layer state, identify, upload/delete
├── api.ts                # typed client: layers, legends, pixel values, jobs
├── map/
│   ├── MapController.ts  # OpenLayers map, layers, tools, view history
│   ├── basemaps.ts       # basemap definitions
│   ├── vectorStyle.ts    # OpenLayers styles from a LayerStyle
│   ├── symbology.ts      # default styles, saved state
│   └── measure.ts        # length/area/scale/coordinate formatting
├── components/
│   ├── LayerTree.tsx     # layers panel, legends, context menu, basemaps
│   ├── LayerProperties.tsx
│   ├── MapToolbar.tsx, StatusBar.tsx, IdentifyPanel.tsx
│   ├── Swatch.tsx        # symbol swatches and raster legend rows
│   ├── Icons.tsx         # inline SVG icon set
│   └── UploadDialog.tsx  # drag & drop upload with job progress
├── toast.tsx             # tiny toast store + <Toaster/> (no dependency)
├── index.ts              # public exports (TypeDoc entry point)
├── styles.css            # theme variables and layout
└── test/                 # Vitest setup and mocks
e2e/                      # Playwright: upload, legend, identify, remove
nginx.conf                # production server (static + API proxy, CSP)
```

## Development

You need Node 26 and npm. The backend must be running on `:8000`; see
[../backend/README.md](../backend/README.md), or run `make up` from the repo
root.

```bash
npm ci
npm run dev        # http://localhost:5173
```

The Vite dev server forwards `/api`, `/tiles`, `/health`, `/docs`, `/redoc` and
`/openapi.json` to `BACKEND_URL` (default `http://localhost:8000`). The app
therefore calls the API on its own origin and needs no CORS. To call another
origin directly, set `VITE_API_BASE_URL` when you build.

| Script                            | Purpose                                           |
| --------------------------------- | ------------------------------------------------- |
| `npm run dev`                     | Vite dev server with HMR                          |
| `npm run build`                   | Production build to `dist/`                       |
| `npm run preview`                 | Serve the production build                        |
| `npm run typecheck`               | `tsc` for the app and the Node config files       |
| `npm run lint` / `lint:fix`       | ESLint (typescript-eslint, react-hooks rules)     |
| `npm run format` / `format:check` | Prettier                                          |
| `npm test`                        | Vitest (jsdom, @testing-library/preact)           |
| `npm run test:coverage`           | With coverage; fails under 60%                    |
| `npm run e2e`                     | Playwright against `E2E_BASE_URL` (default :5173) |
| `npm run docs:typedoc`            | Markdown API docs into the Docusaurus site        |

## Conventions

- Import hooks from `preact/hooks` and use `class`, `for` and `onInput`.
  Preact needs no `preact/compat`.
- TypeScript is pinned to `~6.0` until typescript-eslint and TypeDoc
  support 7.
- Document exported symbols with TSDoc comments, which TypeDoc reads.
- To show a notification, use `toast.success`, `toast.error` or
  `toast.loading` from `./toast`. Call `toast.dismiss(id)` to remove one.

## Production image

`Dockerfile` builds the app with `node:26-alpine` and serves `dist/` from
`nginxinc/nginx-unprivileged:1.31-alpine`, which runs nginx as a non-root
user on port 8080 (published as `HTTP_PORT`, default 80). nginx proxies `/api`, `/tiles` and `/health` to the
`backend` service and caches tiles in `/var/cache/nginx/tiles`. It also
rate-limits the API and sends a strict CSP. You can review the full config in
[`nginx.conf`](nginx.conf).
