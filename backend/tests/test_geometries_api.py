"""Geometry editing API: request checks, without a database."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from app.core import config
from app.db.database import InMemoryLayerRepository
from app.db.models import LayerMetadata
from app.services import geometries

BASE = "/api/layers/layer1/features"
POINT = {"type": "Point", "coordinates": [0, 0]}


@pytest.mark.parametrize(
    ("path", "body"), [("/query", {"fids": [1]}), ("/save", {"added": []})]
)
def test_missing_and_raster_layers(
    client: TestClient,
    repo: InMemoryLayerRepository,
    make_layer: Callable[..., LayerMetadata],
    path: str,
    body: dict,
) -> None:
    assert client.post(BASE + path, json=body).status_code == 404
    repo.add(make_layer(provider="cog", table_name=None))
    assert client.post(BASE + path, json=body).status_code == 400


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/query", {}),
        ("/query", {"bbox": [0, 0, 1, 1], "fids": [1]}),
        ("/query", {"bbox": [0, 0, 1]}),
        ("/save", {"added": [{"id": 1, "geometry": POINT}]}),
        ("/save", {"added": [{"id": -1, "geometry": POINT}] * 2}),
        ("/save", {"deleted": [{"fid": 1}]}),
        (
            "/save",
            {
                "updated": [{"fid": 1, "geometry": POINT, "hash": "x"}],
                "deleted": [{"fid": 1, "hash": "x"}],
            },
        ),
    ],
)
def test_rejected_requests(client: TestClient, path: str, body: dict) -> None:
    assert client.post(BASE + path, json=body).status_code == 422


@pytest.mark.parametrize(
    "geometry",
    [
        {"type": "GeometryCollection", "geometries": []},
        {"type": "Point", "coordinates": []},
        {"type": "Point", "coordinates": [0, "nan"]},
        {"type": "LineString", "coordinates": [[0, 0]]},
        {"type": "MultiPolygon", "coordinates": []},
        {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [0, 0]]]},
        {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1]]]},
    ],
)
def test_malformed_geometries(client: TestClient, geometry: dict) -> None:
    body = {"added": [{"id": -1, "geometry": geometry}]}
    assert client.post(f"{BASE}/save", json=body).status_code == 422


def test_limits(
    client: TestClient,
    repo: InMemoryLayerRepository,
    make_layer: Callable[..., LayerMetadata],
    settings: config.Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo.add(make_layer())
    monkeypatch.setattr(settings, "max_edit_features", 1)
    added = [{"id": -i, "geometry": POINT} for i in (1, 2)]
    for path, body in (("/query", {"fids": [1, 2]}), ("/save", {"added": added})):
        resp = client.post(BASE + path, json=body)
        assert resp.status_code == 400
        assert resp.json() == {"detail": "At most 1 features at once"}


@pytest.mark.parametrize(
    ("error", "status", "reason"),
    [
        (geometries.FeaturesChangedError("a", [1]), 409, "changed"),
        (geometries.InvalidGeometryError("a", [1]), 400, "invalid"),
        (geometries.FeatureError("a", [1]), 400, "rejected"),
    ],
)
def test_save_problems(
    client: TestClient,
    repo: InMemoryLayerRepository,
    make_layer: Callable[..., LayerMetadata],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    status: int,
    reason: str,
) -> None:
    repo.add(make_layer())

    def _fail(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(geometries, "save_features", _fail)
    resp = client.post(f"{BASE}/save", json={})
    assert resp.status_code == status
    assert resp.json() == {"detail": "a", "reason": reason, "ids": [1]}


@pytest.mark.parametrize(
    "body",
    [
        {"name": " ", "geometry_type": "Point"},
        {"name": "a", "geometry_type": "MultiPoint"},
        {"name": "a", "geometry_type": "Point", "fields": [{"name": "a"}]},
    ],
)
def test_rejected_layers(client: TestClient, body: dict) -> None:
    assert client.post("/api/layers", json=body).status_code == 422
