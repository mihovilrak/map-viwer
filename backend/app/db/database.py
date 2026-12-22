"""Layer metadata persistence (repository pattern) and connection pooling.

The schema is owned by Alembic (``backend/alembic``); nothing here creates
tables at runtime.
"""

from __future__ import annotations

import threading
from typing import Any, Protocol

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.core.config import Settings
from app.db.models import LayerMetadata

_COLUMNS = (
    "id",
    "name",
    "source",
    "provider",
    "table_name",
    "geom_type",
    "srid",
    "bbox_minx",
    "bbox_miny",
    "bbox_maxx",
    "bbox_maxy",
    "local_path",
    "created_at",
    "data_version",
)
_SELECT_SQL = f"SELECT {', '.join(_COLUMNS)} FROM layers"  # noqa: S608 - constant
_UPSERT_SQL = f"""
INSERT INTO layers ({", ".join(_COLUMNS)})
VALUES ({", ".join(f"%({c})s" for c in _COLUMNS)})
ON CONFLICT (id) DO UPDATE SET
    {", ".join(f"{c} = EXCLUDED.{c}" for c in _COLUMNS if c != "id")}
"""  # noqa: S608 - constant


class LayerRepository(Protocol):
    """Storage interface for :class:`LayerMetadata`."""

    def add(self, layer: LayerMetadata) -> None:
        """Insert or replace a layer."""
        ...

    def get(self, layer_id: str) -> LayerMetadata | None:
        """Return a layer by id, or ``None``."""
        ...

    def all(self) -> list[LayerMetadata]:
        """Return all layers, oldest first."""
        ...

    def delete(self, layer_id: str) -> bool:
        """Delete a layer; return ``True`` if it existed."""
        ...


class InMemoryLayerRepository:
    """Thread-safe in-memory repository, used by tests."""

    def __init__(self) -> None:
        """Create an empty repository."""
        self._layers: dict[str, LayerMetadata] = {}
        self._lock = threading.Lock()

    def add(self, layer: LayerMetadata) -> None:
        """Insert or replace a layer."""
        with self._lock:
            self._layers[layer.id] = layer

    def get(self, layer_id: str) -> LayerMetadata | None:
        """Return a layer by id, or ``None``."""
        return self._layers.get(layer_id)

    def all(self) -> list[LayerMetadata]:
        """Return all layers, oldest first."""
        with self._lock:
            return sorted(self._layers.values(), key=lambda la: la.created_at)

    def delete(self, layer_id: str) -> bool:
        """Delete a layer; return ``True`` if it existed."""
        with self._lock:
            return self._layers.pop(layer_id, None) is not None


class PostgresLayerRepository:
    """Repository backed by the ``layers`` table."""

    def __init__(self, pool: ConnectionPool) -> None:
        """Bind the repository to a connection pool."""
        self._pool = pool

    def add(self, layer: LayerMetadata) -> None:
        """Insert or replace a layer."""
        with self._pool.connection() as conn:
            conn.execute(_UPSERT_SQL, _to_row(layer))

    def get(self, layer_id: str) -> LayerMetadata | None:
        """Return a layer by id, or ``None``."""
        with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=dict_row) as cur,
        ):
            cur.execute(f"{_SELECT_SQL} WHERE id = %s", (layer_id,))
            row = cur.fetchone()
        return _from_row(row) if row else None

    def all(self) -> list[LayerMetadata]:
        """Return all layers, oldest first."""
        with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=dict_row) as cur,
        ):
            cur.execute(f"{_SELECT_SQL} ORDER BY created_at, id")
            rows = cur.fetchall()
        return [_from_row(r) for r in rows]

    def delete(self, layer_id: str) -> bool:
        """Delete a layer; return ``True`` if it existed."""
        with self._pool.connection() as conn:
            cur = conn.execute("DELETE FROM layers WHERE id = %s", (layer_id,))
            return cur.rowcount > 0


def _to_row(layer: LayerMetadata) -> dict[str, Any]:
    minx, miny, maxx, maxy = layer.bbox or (None, None, None, None)
    return {
        "id": layer.id,
        "name": layer.name,
        "source": layer.source,
        "provider": layer.provider,
        "table_name": layer.table_name,
        "geom_type": layer.geom_type,
        "srid": layer.srid,
        "bbox_minx": minx,
        "bbox_miny": miny,
        "bbox_maxx": maxx,
        "bbox_maxy": maxy,
        "local_path": layer.local_path,
        "created_at": layer.created_at,
        "data_version": layer.data_version,
    }


def _from_row(row: dict[str, Any]) -> LayerMetadata:
    corners = (row["bbox_minx"], row["bbox_miny"], row["bbox_maxx"], row["bbox_maxy"])
    bbox = None
    if all(c is not None for c in corners):
        bbox = (
            float(corners[0]),
            float(corners[1]),
            float(corners[2]),
            float(corners[3]),
        )
    return LayerMetadata(
        id=row["id"],
        name=row["name"],
        source=row["source"],
        provider=row["provider"],
        table_name=row["table_name"],
        geom_type=row["geom_type"],
        srid=row["srid"],
        bbox=bbox,
        local_path=row["local_path"],
        created_at=row["created_at"],
        data_version=row["data_version"],
    )


def create_pool(settings: Settings) -> ConnectionPool:
    """Create (but do not open) a connection pool.

    Args:
        settings: Application settings with the database URL and pool sizes.

    Returns:
        An unopened :class:`ConnectionPool`; call ``open()`` on startup.
    """
    options = f"-c statement_timeout={settings.db_statement_timeout_ms}"
    return ConnectionPool(
        settings.database_url,
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        kwargs={"options": options},
        open=False,
        name="map-viewer",
    )
