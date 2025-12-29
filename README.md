# Map Viewer: Vector & Raster Ingest → Tileserver

FastAPI ingests vector and raster data, stores vectors in PostGIS, converts rasters to COGs, and exposes metadata plus raster XYZ. Vector tiles are served by Tegola (proxy via backend). A minimal React + Vite + TypeScript frontend lists layers and zooms to their extents.

## Quick Start

### Option 1: One-Command Start (Recommended)

**Unix/Mac:**

```bash
bash scripts/start-local.sh
```

**Windows (PowerShell):**

```powershell
.\scripts\start-local.ps1
```

**Or using Make:**

```bash
make start
```

### Option 2: Manual Docker Compose

1. Copy `.env.example` to `.env` and update values if needed:

   ```bash
   cp .env.example .env
   ```

2. Start all services:

   ```bash
   docker compose -f infra/docker-compose.dev.yml up --build
   ```

3. Access services:
   - **Backend API**: <http://localhost:8000/docs>
   - **Frontend**: <http://localhost:5173>
   - **Tegola**: <http://localhost:8080>

### Production Deployment

For production deployment:

```bash
docker compose -f infra/docker-compose.prod.yml up -d
```

This starts all services with nginx embedded in the frontend container serving on port 80. The frontend container handles static file serving and API/tile proxying.

## Key Components

- `backend/`: FastAPI app with upload, ingest, metadata, raster XYZ; PostGIS repository for layers. Python deps managed with `uv`; lint/format via `ruff`; type-check via `ty` (pyright wrapper).
- `infra/`: Infrastructure configuration
  - `docker-compose.dev.yml`: Development environment (PostGIS + Tegola + backend + frontend)
  - `docker-compose.prod.yml`: Production environment (all services with nginx)
  - `docker-compose.docs.yml`: Documentation generation (PostGIS + backend)
  - `docker-compose.test.yml`: Backend testing (PostGIS + test runner)
  - `tegola-config.toml`: Tegola vector tile server configuration
  - See `infra/README.md` for details
- `frontend/`: Vite React TypeScript client (MapLibre) to view vector and raster tiles.
- `PROJECT_STATUS.md`: Progress log and checkpoints.

## Environment Configuration

Copy `.env.example` to `.env` and configure:

- **Required**: `DATABASE_URL` (PostgreSQL connection string)
- **Optional**: Storage directories, CORS origins, upload limits, Tegola config path
- **Frontend**: `VITE_API_BASE_URL` (defaults to `http://localhost:8000`)

See `.env.example` for all available options with descriptions.

## Local Development

### Backend (Python via uv)

```bash
cd backend
uv sync                    # Install dependencies
uv run uvicorn app.main:app --reload  # Start dev server
uv run ruff check .        # Lint
uv run ruff format .       # Format
uv run ty check app/      # Type check
uv run pytest              # Run tests
```

### Frontend (Node.js)

```bash
cd frontend
npm install                # Install dependencies
npm run dev                # Start dev server
npm run lint               # Lint
npm run format             # Format
npm run typecheck          # Type check
npm test                   # Run tests
```

## Testing

### Backend Tests

```bash
cd backend
uv run pytest --cov=app --cov-report=term
```

Coverage threshold: 70% (enforced in CI)

### Frontend Tests

```bash
cd frontend
npm run test:coverage
```

Coverage threshold: 60% (enforced in CI)

### End-to-End Tests

```bash
cd frontend
npm run e2e
```

Requires running application. Set `E2E_BASE_URL` environment variable if needed.

### Run All Tests

```bash
make test
```

## Documentation

- **Backend API**: <http://localhost:8000/docs> (Swagger UI)
- **Frontend Components**: `cd frontend && npm run ladle` (Ladle interactive docs)
- **Backend Python Docs**: `cd backend && uv run sphinx-build -b html docs/source docs/build`

## CI/CD

GitHub Actions workflow (`.github/workflows/ci.yml`) runs on push/PR to `main`/`develop`:

- **Backend**: Format check (ruff), lint (ruff), type check (ty), tests (pytest with 70% coverage), docs (Sphinx), Docker build
- **Frontend**: Type check (TypeScript), lint (ESLint), format check (Prettier), tests (Vitest with 60% coverage), docs (Ladle), Docker build

## Style & Quality

- **Python**: Google Python Style Guide + docstrings; formatted with Ruff; type-checked with `ty` (pyright wrapper)
- **TypeScript**: Google style via ESLint + Prettier; strict TS config
- **CI**: Automated checks via GitHub Actions

## Useful Commands

```bash
make start      # Start all services
make stop       # Stop all services
make logs       # View service logs
make test       # Run all tests
make clean      # Stop services and remove volumes
make help       # Show all commands
```

## Troubleshooting

- **Services not starting**: Check Docker is running and ports 5432, 8000, 8080, 5173 are available
- **Database connection errors**: Verify `DATABASE_URL` in `.env` matches docker-compose settings
- **Frontend can't connect to backend**: Check `VITE_API_BASE_URL` and CORS settings
- **See logs**: `docker compose -f infra/docker-compose.dev.yml logs -f [service-name]`

For more details, see:

- `backend/README.md` - Backend-specific documentation
- `frontend/README.md` - Frontend-specific documentation
- `PROJECT_STATUS.md` - Project status and milestones
