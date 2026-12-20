"""Tests for vector ingestion helpers that do not need a database."""

from __future__ import annotations

from typing import Any

import pytest

from app.core.config import Settings
from app.services import ingest_vector
from app.services.ingest_vector import (
    first_vector_layer,
    ogr_pg_target,
    table_name_for,
)
from app.utils.gdal_helpers import CommandError
from conftest import TESTDATA_DIR, requires_gdal


def test_table_name_for() -> None:
    assert table_name_for("abc123") == "vec_abc123"


def test_ogr_pg_target_hides_password() -> None:
    target, env = ogr_pg_target("postgresql://user:s3cret@db:5432/gis")
    assert target.startswith("PG:")
    assert "s3cret" not in target
    assert "host=db" in target
    assert "dbname=gis" in target
    assert "user=user" in target
    assert env == {"PGPASSWORD": "s3cret"}


def test_ogr_pg_target_without_password() -> None:
    target, env = ogr_pg_target("host=localhost dbname=gis user=me")
    assert target.startswith("PG:")
    assert set(target[3:].split()) == {"host=localhost", "dbname=gis", "user=me"}
    assert env == {}


@requires_gdal
def test_first_vector_layer_geojson() -> None:
    assert first_vector_layer(str(TESTDATA_DIR / "sample.geojson")) == "sample_points"


@requires_gdal
def test_first_vector_layer_gpkg() -> None:
    assert first_vector_layer(str(TESTDATA_DIR / "sample.gpkg")) == "us_cities"


@requires_gdal
def test_first_vector_layer_vsizip() -> None:
    source = f"/vsizip/{TESTDATA_DIR / 'sample_shapefile.zip'}/sample_points.shp"
    assert first_vector_layer(source) == "sample_points"


@requires_gdal
def test_first_vector_layer_unreadable(tmp_path: Any) -> None:
    bad = tmp_path / "bad.geojson"
    bad.write_text("not json")
    with pytest.raises(CommandError, match="ogrinfo failed"):
        first_vector_layer(str(bad))


def test_ingest_vector_drops_table_on_failure(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    dropped: list[str] = []
    monkeypatch.setattr(ingest_vector, "first_vector_layer", lambda *_a, **_k: "l")

    def _fail(*_a: Any, **_k: Any) -> str:
        raise CommandError(["ogr2ogr"], 1, "ERROR 1: boom")

    monkeypatch.setattr(ingest_vector, "run_command", _fail)
    monkeypatch.setattr(ingest_vector, "drop_table", lambda _p, t: dropped.append(t))
    with pytest.raises(CommandError):
        ingest_vector.ingest_vector(
            "x.geojson",
            layer_id="abc",
            layer_name="X",
            original_filename="x.geojson",
            settings=settings,
            pool=object(),  # ty: ignore[invalid-argument-type]
        )
    assert dropped == ["vec_abc"]


def test_ingest_vector_empty_dataset(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    dropped: list[str] = []
    captured: dict[str, Any] = {}
    monkeypatch.setattr(ingest_vector, "first_vector_layer", lambda *_a, **_k: "l")

    def _run(cmd: list[str], **kwargs: Any) -> str:
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env")
        return ""

    monkeypatch.setattr(ingest_vector, "run_command", _run)
    monkeypatch.setattr(
        ingest_vector, "fetch_table_metadata", lambda *_a: ("MultiPoint", None)
    )
    monkeypatch.setattr(ingest_vector, "drop_table", lambda _p, t: dropped.append(t))
    with pytest.raises(ValueError, match="no features"):
        ingest_vector.ingest_vector(
            "x.geojson",
            layer_id="abc",
            layer_name="X",
            original_filename="x.geojson",
            settings=settings,
            pool=object(),  # ty: ignore[invalid-argument-type]
        )
    assert dropped == ["vec_abc"]
    cmd = captured["cmd"]
    assert cmd[cmd.index("-nln") + 1] == "layer_data.vec_abc"
    assert cmd[cmd.index("-t_srs") + 1] == "EPSG:3857"
    assert "PROMOTE_TO_MULTI" in cmd
    assert all("password" not in part.lower() for part in cmd)
