# Map Viewer frontend

This is a small [Preact](https://preactjs.com/) and TypeScript app that uses
[MapLibre GL JS](https://maplibre.org/). It lists layers from the backend,
draws vector (MVT) and raster (PNG) tiles on an OpenStreetMap basemap, and
uploads files while tracking each ingestion job.

Preact keeps the app code at about **31 kB gzipped**. MapLibre is built as a
separate, cacheable chunk (about 263 kB gzipped). Vite minifies and
content-hashes everything it outputs, and nginx serves `/assets/*` with a
one-year `immutable` cache and gzip.

## Layout

```text
src/
├── main.tsx                    # mounts <App/> and <Toaster/>
├── App.tsx                     # map, sidebar, layer list, zoom-to-extent
├── api.ts                      # typed client for /api/layers and job polling
├── toast.tsx                   # tiny toast store + <Toaster/> (no dependency)
├── components/UploadDialog.tsx # drag & drop upload with job progress
├── index.ts                    # public exports (TypeDoc entry point)
├── styles.css
└── test/                       # Vitest setup and MapLibre mocks
e2e/                            # Playwright smoke test
nginx.conf                      # production server (static + API proxy, CSP)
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
