# Releases

## Version History

### v0.1.0 (Current)

#### Initial Release

- Vector data ingestion with EPSG:3857 transformation
- Raster data ingestion with COG conversion
- Vector tile serving via Tegola
- Raster tile serving via rio-tiler
- Interactive map viewer with MapLibre GL
- Layer management API
- Automated Tegola configuration
- Database migrations with Alembic
- Comprehensive test coverage

**Breaking Changes**: None (initial release)

**Migration Notes**:

- Run database migrations: `cd backend && uv run alembic upgrade head`
- Set up environment variables in `.env`

## Upgrade Guide

### From Previous Versions

1. Pull latest code
2. Update dependencies:

   ```bash
   cd backend && uv sync
   cd frontend && npm install
   ```

3. Run database migrations:

   ```bash
   cd backend && uv run alembic upgrade head
   ```

4. Restart services:

   ```bash
   cd infra && docker-compose restart
   ```

## Changelog

See [GitHub Releases](https://github.com/your-org/map-viewer/releases) for detailed changelog.
