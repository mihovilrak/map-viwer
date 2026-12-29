"""Tests for the layer metadata API."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.db.database import InMemoryLayerRepository
from app.db.models import LayerMetadata
from app.services import ingest_vector


def test_list_empty(client: TestClient) -> None:
    resp = client.get("/api/layers")
    assert resp.status_code == 200
    assert resp.json() == []


def test_list_and_get(
    client: TestClient,
    repo: InMemoryLayerRepository,
    make_layer: Callable[..., LayerMetadata],
) -> None:
    repo.add(make_layer(id="a", name="A"))
    repo.add(make_layer(id="b", name="B", table_name="vec_b"))

    listed = client.get("/api/layers").json()
    assert {item["id"] for item in listed} == {"a", "b"}
    assert all("table_name" not in item for item in listed)

    one = client.get("/api/layers/a").json()
    assert one["name"] == "A"
    assert one["provider"] == "postgis"
    assert one["srid"] == 3857
    lon_min, lat_min, lon_max, lat_max = one["bbox_lonlat"]
    assert lon_min == pytest.approx(-180, abs=1e-6)
    assert lon_max == pytest.approx(180, abs=1e-6)
    assert -86 < lat_min < lat_max < 86


def test_get_missing(client: TestClient) -> None:
    resp = client.get("/api/layers/nope")
    assert resp.status_code == 404
    assert resp.json()["detail"] == "Layer not found"


def test_bbox(
    client: TestClient,
    repo: InMemoryLayerRepository,
    make_layer: Callable[..., LayerMetadata],
) -> None:
    repo.add(make_layer(id="a", bbox=(0.0, 0.0, 111319.49, 111325.14)))
    body = client.get("/api/layers/a/bbox").json()
    assert body["bbox"] == [0.0, 0.0, 111319.49, 111325.14]
    assert body["bbox_lonlat"] == pytest.approx([0.0, 0.0, 1.0, 1.0], abs=1e-4)
    assert client.get("/api/layers/zzz/bbox").status_code == 404


def test_bbox_absent(
    client: TestClient,
    repo: InMemoryLayerRepository,
    make_layer: Callable[..., LayerMetadata],
) -> None:
    repo.add(make_layer(id="a", bbox=None))
    assert client.get("/api/layers/a/bbox").json() == {
        "bbox": None,
        "bbox_lonlat": None,
    }


def test_delete_vector_layer_drops_table(
    client: TestClient,
    repo: InMemoryLayerRepository,
    make_layer: Callable[..., LayerMetadata],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dropped: list[str] = []
    monkeypatch.setattr(ingest_vector, "drop_table", lambda _p, t: dropped.append(t))
    repo.add(make_layer(id="a", table_name="vec_a"))

    assert client.delete("/api/layers/a").status_code == 204
    assert repo.get("a") is None
    assert dropped == ["vec_a"]
    assert client.delete("/api/layers/a").status_code == 404


def test_delete_table_drops_it(
    client: TestClient,
    repo: InMemoryLayerRepository,
    make_layer: Callable[..., LayerMetadata],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dropped: list[str] = []
    monkeypatch.setattr(ingest_vector, "drop_table", lambda _p, t: dropped.append(t))
    repo.add(make_layer(id="a", provider="table", table_name="vec_a", bbox=None))
    assert client.get("/api/layers/a/legend").status_code == 400
    assert client.delete("/api/layers/a").status_code == 204
    assert dropped == ["vec_a"]


def test_delete_raster_layer_removes_cog(
    client: TestClient,
    repo: InMemoryLayerRepository,
    make_layer: Callable[..., LayerMetadata],
    tmp_path: Path,
) -> None:
    cog = tmp_path / "a.tif"
    cog.write_bytes(b"cog")
    repo.add(make_layer(id="a", provider="cog", table_name=None, local_path=str(cog)))
    assert client.delete("/api/layers/a").status_code == 204
    assert not cog.exists()


def test_delete_raster_layer_missing_file(
    client: TestClient,
    repo: InMemoryLayerRepository,
    make_layer: Callable[..., LayerMetadata],
    tmp_path: Path,
) -> None:
    repo.add(
        make_layer(
            id="a",
            provider="cog",
            table_name=None,
            local_path=str(tmp_path / "gone.tif"),
        )
    )
    assert client.delete("/api/layers/a").status_code == 204
