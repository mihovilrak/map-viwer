# syntax=docker/dockerfile:1.7
# ---------------------------------------------------------------------------
# Build stage: resolve and install dependencies into /app/.venv with uv.
# ---------------------------------------------------------------------------
FROM python:3.15-slim-trixie AS builder

COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# A C++ compiler for dependencies without prebuilt wheels for this Python
# (numexpr, via rio-tiler, has no cp315 wheels yet). Builder-only: the runtime
# image copies just the virtualenv.
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

# Dependencies first (cached unless pyproject.toml / uv.lock change).
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --frozen --no-dev --no-install-project

COPY pyproject.toml uv.lock README.md ./
COPY app ./app
COPY packages ./packages
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

# ---------------------------------------------------------------------------
# Base: GDAL command line tools + non-root user, shared by test and runtime.
# ---------------------------------------------------------------------------
FROM python:3.15-slim-trixie AS base

# gdal-bin provides ogr2ogr/gdalwarp used by ingestion; rasterio wheels bundle
# their own GDAL for tile rendering.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gdal-bin \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app \
    && useradd --system --gid app --home-dir /app --no-create-home app \
    && mkdir -p /data/uploads /data/cog \
    && chown -R app:app /data

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# ---------------------------------------------------------------------------
# Test stage: all dependency groups; the source tree is bind-mounted at /src.
#   docker compose -f infra/docker-compose.test.yml run --rm --build test-runner
# ---------------------------------------------------------------------------
FROM base AS test

COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/opt/venv/bin:$PATH" \
    COVERAGE_FILE=/tmp/.coverage

WORKDIR /src
# g++ is only needed while building sdists (see builder) and is purged after.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    apt-get update \
    && apt-get install -y --no-install-recommends g++ \
    && uv sync --frozen --all-groups --no-install-project \
    && apt-get purge -y --auto-remove g++ \
    && rm -rf /var/lib/apt/lists/*

USER app
CMD ["pytest", "-p", "no:cacheprovider"]

# ---------------------------------------------------------------------------
# Runtime stage (default target): the virtualenv from the builder, non-root.
# ---------------------------------------------------------------------------
FROM base AS runtime

ENV PATH="/app/.venv/bin:$PATH" \
    STORAGE_DIR=/data/uploads \
    RASTER_CACHE_DIR=/data/cog

WORKDIR /app
COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --chown=app:app alembic.ini ./
COPY --chown=app:app alembic ./alembic
COPY --chown=app:app docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

USER app
EXPOSE 8000
VOLUME ["/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
