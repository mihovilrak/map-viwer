# Quick Start: Running Documentation Locally

Follow these steps to run the complete documentation site locally.

## Step 1: Start Backend Services

The documentation generation requires the backend API to be running for OpenAPI/Redoc generation.

```powershell
# Start PostGIS + FastAPI backend
docker compose -f infra/docker-compose.docs.yml up -d

# Wait for services to be healthy (check status)
docker compose -f docker-compose.docs.yml ps

# Check backend health
curl http://localhost:8000/health
```

## Step 2: Install Dependencies

```powershell
# Install Docusaurus dependencies
cd docs
npm install
cd ..
```

## Step 3: Generate Documentation Artifacts (Optional)

This step generates all the documentation artifacts (TypeDoc, Ladle, Redoc, etc.):

```powershell
# On Windows
.\scripts\build-docs.ps1

# On Linux/Mac
./scripts/build-docs.sh
```

**Note**: If the backend isn't running, some steps will be skipped with warnings. This is fine for development.

## Step 4: Start Docusaurus Development Server

```powershell
cd docs
npm start
```

The documentation site will open at **<http://localhost:3000>** with hot-reload enabled.

## What You'll See

- **Frontend Documentation**: Component stories (Ladle), TypeScript API reference (TypeDoc)
- **Backend Documentation**: OpenAPI/Redoc interactive API docs
- **Database Documentation**: Schema diagrams, migration changelog, PostGIS reference
- **Infrastructure Documentation**: Architecture diagrams, runbooks, Nginx configs

## Troubleshooting

### Backend not accessible

- Ensure Docker is running
- Check `docker compose -f docker-compose.docs.yml ps` shows services as healthy
- Verify `http://localhost:8000/health` returns 200 OK

### Port conflicts

- Docusaurus: `http://localhost:3000` (change in `docs/docusaurus.config.ts`)
- Backend: `http://localhost:8000` (change in `docker-compose.docs.yml`)

### Missing generated artifacts

- Run `.\scripts\build-docs.ps1` to regenerate
- Some artifacts require the backend to be running (Redoc, OpenAPI)

## Building for Production

```powershell
# Generate all artifacts and build static site
.\scripts\build-docs.ps1

# The built site is in docs/build/
# Test the production build:
cd docs
npm run serve
```
