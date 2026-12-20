import datetime as dt
from unittest import mock

from app.core.config import Settings
from app.db import database
from app.db.models import LayerMetadata


def test_in_memory_crud(repo, make_layer) -> None:
    layer = make_layer()
    repo.add(layer)
    assert repo.get("layer1") == layer
    assert repo.all() == [layer]
    assert repo.delete("layer1") is True
    assert repo.delete("layer1") is False
    assert repo.get("layer1") is None


def test_in_memory_orders_by_created_at(repo, make_layer) -> None:
    t0 = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
    late = make_layer(id="b", created_at=t0 + dt.timedelta(hours=1))
    early = make_layer(id="a", created_at=t0)
    repo.add(late)
    repo.add(early)
    assert [la.id for la in repo.all()] == ["a", "b"]


def test_row_roundtrip(make_layer) -> None:
    layer = make_layer()
    assert database._from_row(database._to_row(layer)) == layer


def test_row_roundtrip_without_bbox() -> None:
    layer = LayerMetadata(id="x", name="X", source="x.tif", provider="cog")
    row = database._to_row(layer)
    assert row["bbox_minx"] is None
    assert database._from_row(row).bbox is None


def test_upsert_sql_uses_named_parameters() -> None:
    assert "%(id)s" in database._UPSERT_SQL
    assert "ON CONFLICT (id) DO UPDATE" in database._UPSERT_SQL


def test_create_pool_is_not_opened(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        database_url="postgresql://u:p@localhost:1/db",
        db_statement_timeout_ms=1234,
    )
    with mock.patch.object(database, "ConnectionPool") as pool_cls:
        database.create_pool(settings)
    kwargs = pool_cls.call_args.kwargs
    assert kwargs["open"] is False
    assert kwargs["kwargs"] == {"options": "-c statement_timeout=1234"}
