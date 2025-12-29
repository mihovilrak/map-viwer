# Backend Documentation

The backend is built with FastAPI (Python).

## API Documentation

- [OpenAPI/Swagger UI](http://localhost:8000/docs) - Interactive API documentation
- [Redoc API Reference](/docs/backend/api) - Static API documentation

## Service Documentation

The backend services are documented in the source code:

- **Ingestion Services**: Vector and raster ingestion logic in `app/services/`
- **Repository Pattern**: Database layer abstraction in `app/db/`

## Python Documentation

Python library documentation is generated using Sphinx:

- [Sphinx API Documentation](/backend/sphinx/index.html) - Complete Python API reference

The Sphinx documentation includes:

- **Modules**: All Python modules and packages
- **Classes**: Class definitions and methods
- **Functions**: Function signatures and documentation
- **Types**: Type hints and annotations

To regenerate the Sphinx documentation:

```bash
cd backend
uv run sphinx-build docs/source docs/build/html
```

## Development

```bash
cd backend
uv sync
uv run uvicorn app.main:app --reload
```

## Testing

```bash
uv run pytest
uv run pytest --cov=app
```

## Database Migrations

```bash
uv run alembic upgrade head
uv run alembic revision -m "description"
```
