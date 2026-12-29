"""Shared pytest fixtures.

Unit tests run without a database: the API uses an in-memory repository and
a placeholder pool, and ingestion functions are replaced by fakes. Tests marked
``integration`` start a disposable PostGIS container via testcontainers (needs
Docker), migrate it with Alembic and use the real repository and GDAL tools.
Set ``TEST_DATABASE_URL`` to run them against an existing PostGIS database
instead (it is migrated, and only rows created by the tests are removed).
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

import psycopg
import pytest
from fastapi.testclient import TestClient
from mapviewer import RunContext, Table, Vector
from mapviewer.postgis import Workspace
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict
from psycopg_pool import ConnectionPool

from app import main
from app.api import deps
from app.core import config
from app.db.database import InMemoryLayerRepository, PostgresLayerRepository
from app.db.models import LayerMetadata
from app.services import ingest_raster, ingest_vector

BACKEND_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = BACKEND_DIR / "sample-data"
TESTDATA_DIR = SAMPLE_DIR / "testdata"

HAS_GDAL = all(shutil.which(t) for t in ("gdalwarp", "ogr2ogr", "ogrinfo"))
requires_gdal = pytest.mark.skipif(not HAS_GDAL, reason="GDAL CLI tools not found")

WORLD_3857 = (-20037508.34, -20037508.34, 20037508.34, 20037508.34)
POSTGIS_IMAGE = "postgis/postgis:19-3.7"


@pytest.fixture
def settings(tmp_path: Path) -> config.Settings:
    """Settings isolated to a temporary directory (ignores ``.env``)."""
    s = config.Settings(
        _env_file=None,
        storage_dir=tmp_path / "storage",
        raster_cache_dir=tmp_path / "cog",
        allow_origins=["http://testserver"],
    )
    s.ensure_directories()
    return s


@pytest.fixture
def repo() -> InMemoryLayerRepository:
    """Empty in-memory layer repository."""
    return InMemoryLayerRepository()


@pytest.fixture
def fake_pool() -> object:
    """Opaque stand-in for the connection pool (never queried in unit tests)."""
    return object()


@pytest.fixture
def make_layer() -> Callable[..., LayerMetadata]:
    """Factory for :class:`LayerMetadata` with sensible defaults."""

    def _make(**overrides: Any) -> LayerMetadata:
        fields: dict[str, Any] = {
            "id": "layer1",
            "name": "Layer 1",
            "source": "layer1.geojson",
            "provider": "postgis",
            "table_name": "vec_layer1",
            "geom_type": "MultiPoint",
            "srid": 3857,
            "bbox": WORLD_3857,
        }
        fields.update(overrides)
        return LayerMetadata(**fields)

    return _make


@pytest.fixture
def fake_ingest(
    monkeypatch: pytest.MonkeyPatch, settings: config.Settings
) -> list[dict[str, Any]]:
    """Replace GDAL-based ingestion with fakes; returns the recorded calls."""
    calls: list[dict[str, Any]] = []

    def _vector(source: str, **kwargs: Any) -> LayerMetadata:
        calls.append({"kind": "vector", "source": source, **kwargs})
        return LayerMetadata(
            id=kwargs["layer_id"],
            name=kwargs["layer_name"],
            source=kwargs["original_filename"],
            provider="postgis",
            table_name=ingest_vector.table_name_for(kwargs["layer_id"]),
            geom_type="MultiPoint",
            srid=3857,
            bbox=WORLD_3857,
        )

    def _raster(source: str, **kwargs: Any) -> LayerMetadata:
        calls.append({"kind": "raster", "source": source, **kwargs})
        cog = settings.raster_cache_dir / f"{kwargs['layer_id']}.tif"
        cog.write_bytes(b"cog")
        return LayerMetadata(
            id=kwargs["layer_id"],
            name=kwargs["layer_name"],
            source=kwargs["original_filename"],
            provider="cog",
            geom_type="raster",
            srid=3857,
            bbox=WORLD_3857,
            local_path=str(cog),
        )

    monkeypatch.setattr(ingest_vector, "ingest_vector", _vector)
    monkeypatch.setattr(ingest_raster, "ingest_raster", _raster)
    return calls


@pytest.fixture
def client(
    settings: config.Settings,
    repo: InMemoryLayerRepository,
    fake_pool: object,
) -> Iterator[TestClient]:
    """Test client with settings, repository and pool overridden.

    The lifespan is not run, so no database connection is attempted.
    Background tasks run synchronously before the response is returned.
    """
    app = main.create_app()
    app.dependency_overrides[config.get_settings] = lambda: settings
    app.dependency_overrides[deps.get_pool] = lambda: fake_pool
    app.dependency_overrides[deps.get_repo] = lambda: repo
    yield TestClient(app)
    app.dependency_overrides.clear()


# --- integration (PostGIS) ---------------------------------------------------


def _migrate(url: str) -> None:
    """Run Alembic migrations up to ``head`` against ``url``."""
    from alembic.config import Config

    from alembic import command

    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    cfg.set_main_option("sqlalchemy.url", url)
    command.upgrade(cfg, "head")


@contextmanager
def _own_database(url: str) -> Generator[str]:
    """Give each process of ``pytest -n`` a database of its own.

    Tests check that nothing is left behind, so they cannot share one. Containers are
    started for each process anyway.
    """
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if worker is None:
        yield url
        return
    name = f"{conninfo_to_dict(url)['dbname']}_{worker}"
    drop = sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(
        sql.Identifier(name)
    )
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(drop)
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        yield urlsplit(url)._replace(path=f"/{name}").geturl()
        conn.execute(drop)


@pytest.fixture(scope="session")
def postgis_url() -> Iterator[str]:
    """Yield a migrated PostGIS URL (``TEST_DATABASE_URL`` or a container)."""
    if not HAS_GDAL:
        pytest.skip("GDAL CLI tools not found")
    if external := os.environ.get("TEST_DATABASE_URL"):
        with _own_database(external) as url:
            _migrate(url)
            yield url
        return
    try:
        from testcontainers.community.postgres import PostgresContainer
    except ImportError:  # pragma: no cover - older testcontainers layout
        from testcontainers.postgres import PostgresContainer

    container = PostgresContainer(POSTGIS_IMAGE, driver=None)
    try:
        container.start()
    except Exception as exc:  # Docker missing or not running
        pytest.skip(f"Could not start PostGIS container: {exc}")
    try:
        url = container.get_connection_url()
        _migrate(url)
        yield url
    finally:
        container.stop()


@pytest.fixture(scope="session")
def pg_pool(postgis_url: str) -> Iterator[ConnectionPool]:
    """Connection pool to the integration database."""
    pool = ConnectionPool(postgis_url, min_size=1, max_size=4, open=True)
    try:
        yield pool
    finally:
        pool.close()


@pytest.fixture
def pg_settings(settings: config.Settings, postgis_url: str) -> config.Settings:
    """Temporary-directory settings pointing at the integration database."""
    return settings.model_copy(update={"database_url": postgis_url})


@pytest.fixture
def pg_repo(pg_pool: ConnectionPool) -> Iterator[PostgresLayerRepository]:
    """Postgres repository; layers created by the test are removed afterwards."""
    repo = PostgresLayerRepository(pg_pool)
    existing = {layer.id for layer in repo.all()}
    yield repo
    for layer in repo.all():
        if layer.id in existing:
            continue
        repo.delete(layer.id)
        if layer.table_name:
            ingest_vector.drop_table(pg_pool, layer.table_name)


@pytest.fixture
def pg_client(
    pg_settings: config.Settings, pg_pool: ConnectionPool, pg_repo: object
) -> Iterator[TestClient]:
    """Test client wired to the real database (lifespan not run)."""
    app = main.create_app()
    app.state.pool = pg_pool
    app.dependency_overrides[config.get_settings] = lambda: pg_settings
    yield TestClient(app)
    app.dependency_overrides.clear()


# --- tools -------------------------------------------------------------------


@pytest.fixture
def workspace(pg_pool: ConnectionPool, tmp_path: Path) -> Iterator[Workspace]:
    """Workspace of the GIS tools; its tables are removed after the test."""
    ws = Workspace(pg_pool, tmp_path)
    yield ws
    ws.cleanup()


@pytest.fixture
def context(workspace: Workspace) -> RunContext:
    """Context to run tools in: ``tools.buffer(layer, distance=1, context=context)``."""
    return RunContext(resources={"workspace": workspace})


@pytest.fixture
def make_vector(workspace: Workspace) -> Callable[..., Vector]:
    """Create a layer from WKT, with the fields ``name`` (f1, f2...) and ``value``."""

    def _make(*wkt: str, srid: int = 3765, name: str = "layer") -> Vector:
        rows = sql.SQL(", ").join(
            sql.SQL("({}, {}, {}::double precision)").format(
                sql.Literal(text), sql.Literal(f"f{i}"), sql.Literal(i)
            )
            for i, text in enumerate(wkt, 1)
        )
        return workspace.create_vector(
            sql.SQL(
                "SELECT ST_GeomFromText(w, {}) AS geom, n AS name, v AS value"
                " FROM (VALUES {}) AS s(w, n, v)"
            ).format(sql.Literal(srid), rows),
            srid=srid,
            name=name,
        )

    return _make


def read_rows(ws: Workspace, data: Table, columns: str) -> list[tuple[Any, ...]]:
    """Read columns or SQL expressions of a tool's result, ordered by ``fid``."""
    query: Any = "SELECT {} FROM {} AS t ORDER BY t.fid"
    with ws.connection() as conn:
        return conn.execute(
            sql.SQL(query).format(sql.SQL(cast(Any, columns)), ws.relation(data))
        ).fetchall()


def approx(rows: list[tuple[Any, ...]]) -> list[Any]:
    """Expect these rows, with small differences allowed in the numbers."""
    return [
        tuple(
            pytest.approx(value, abs=1e-6, rel=1e-6)
            if isinstance(value, float | int) and not isinstance(value, bool)
            else value
            for value in row
        )
        for row in rows
    ]
