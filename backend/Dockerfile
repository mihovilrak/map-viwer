# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        gdal-bin \
        libgdal-dev \
        curl \
        postgresql-client \
        gcc \
        g++ \
        python3-dev \
        libpq-dev \
    && rm -rf /var/lib/apt/lists/*

ENV CPLUS_INCLUDE_PATH=/usr/include/gdal
ENV C_INCLUDE_PATH=/usr/include/gdal

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock ./
COPY requirements.txt ./

RUN uv pip install --system -r requirements.txt \
   && uv pip install --system pytest pytest-cov pytest-asyncio testcontainers[postgres]

COPY app ./app
COPY tests ./tests
COPY conftest.py ./
COPY sample-data ./sample-data
COPY alembic.ini ./
COPY alembic ./alembic

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

