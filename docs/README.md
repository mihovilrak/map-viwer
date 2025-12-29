# Documentation Site

This directory contains the Docusaurus documentation site that unifies all generated documentation artifacts.

## Quick Start

### Prerequisites

- Node.js 18+ and npm
- Docker and Docker Compose (for backend services)
- Python with `uv` (for backend dependencies)

### Running Locally (Development Mode)

1. **Start the backend services** (required for OpenAPI/Redoc generation):

   ```powershell
   docker compose -f infra/docker-compose.docs.yml up -d
   ```

   Wait for services to be healthy (check with `docker compose -f infra/docker-compose.docs.yml ps`).

2. **Install Docusaurus dependencies**:

   ```powershell
   cd docs
   npm install
   cd ..
   ```

3. **Generate documentation artifacts** (optional, but recommended):

   ```powershell
   # On Windows
   .\scripts\build-docs.ps1
   
   # On Linux/Mac
   ./scripts/build-docs.sh
   ```

   This generates:
   - TypeDoc (TypeScript API reference)
   - Ladle (component stories)
   - Redoc (OpenAPI documentation)
   - ER diagrams (if database is accessible)

4. **Start Docusaurus in development mode**:

   ```powershell
   cd docs
   npm start
   ```

   The site will be available at `http://localhost:3000` with hot-reload enabled.

### Building for Production

```powershell
# Generate all artifacts and build static site
.\scripts\build-docs.ps1  # or ./scripts/build-docs.sh on Linux/Mac

# The built site is in docs/build/
# Serve it locally to test:
cd docs
npm run serve
```

## Documentation Structure

- **Frontend Docs**: Component stories (Ladle), TypeScript API (TypeDoc)
- **Backend Docs**: OpenAPI/Redoc, Python library docs (Sphinx)
- **Database Docs**: Schema diagrams, migration changelog, PostGIS reference
- **Infrastructure Docs**: Architecture diagrams, runbooks, Nginx configs

## Generated Artifacts

All generated documentation is placed in `docs/_generated/`:

- `typedoc/` - TypeScript API reference (Markdown)
- `redoc.html` - OpenAPI documentation (bundled HTML)
- `er_diagram.png` - Database ER diagram (if generated)
- `ladle/` - Component stories (built static site)

These are then integrated into the Docusaurus site via static files and Markdown imports.

## Troubleshooting

### Backend not running

If the backend services aren't running, some documentation generation steps will be skipped. Make sure `docker compose -f infra/docker-compose.docs.yml up -d` is running.

### Port conflicts

- Docusaurus dev server: `http://localhost:3000`
- Backend API: `http://localhost:8000`
- PostGIS: `localhost:5432`

If ports are in use, modify `docker-compose.docs.yml` or Docusaurus config.

### Missing dependencies

Run `npm install` in the `docs/` directory to install Docusaurus dependencies.
