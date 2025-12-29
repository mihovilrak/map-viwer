# Infrastructure Configuration

This directory contains all Docker Compose configurations and infrastructure-related files.

## Docker Compose Files

All docker-compose files are located here for consistency and easy management:

- **`docker-compose.dev.yml`** - Development environment
  - PostGIS, Tegola, Backend, Frontend (dev server)
  - Hot reload enabled for development
  - Use: `docker compose -f infra/docker-compose.dev.yml up`

- **`docker-compose.prod.yml`** - Production environment
  - All services with nginx embedded in frontend container
  - Persistent volumes for data
  - Health checks and restart policies
  - Use: `docker compose -f infra/docker-compose.prod.yml up -d`

- **`docker-compose.docs.yml`** - Documentation generation
  - PostGIS + Backend for generating API documentation
  - Used by documentation build scripts
  - Use: `docker compose -f infra/docker-compose.docs.yml up -d`

- **`docker-compose.test.yml`** - Backend testing
  - PostGIS test database + test runner container
  - Used for integration tests requiring Docker
  - Use: `docker compose -f infra/docker-compose.test.yml up`

## Other Files

- **`tegola-config.toml`** - Tegola vector tile server configuration
- **`nginx.conf.example`** - Example nginx configuration (for manual setups)
- **`docs/`** - Infrastructure documentation
- **`playbooks/`** - Operational runbooks and troubleshooting guides

## Quick Reference

```bash
# Development
docker compose -f infra/docker-compose.dev.yml up

# Production
docker compose -f infra/docker-compose.prod.yml up -d

# Documentation
docker compose -f infra/docker-compose.docs.yml up -d

# Tests
docker compose -f infra/docker-compose.test.yml up
```
