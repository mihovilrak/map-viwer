"""Attribute table API: request checks, without a database."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from app.api.attributes import _attachment
from app.core import config
from app.db.database import InMemoryLayerRepository
from app.db.models import LayerMetadata
from app.services import attributes, layer_tables
from app.services.expressions import ExpressionError

BASE = "/api/layers/layer1"
REQUESTS = [
    ("/rows", {}),
    ("/select", {}),
    ("/selection/bbox", {"fids": [1]}),
    ("/fields", {"name": "a", "type": "text"}),
    ("/fields/delete", {"names": ["a"]}),
    ("/fields/rename", {"name": "a", "new_name": "b"}),
    ("/cell", {"fid": 1, "field": "a", "value": None}),
    ("/export", {}),
    ("/calculate", {"field": "a", "expression": "1"}),
]


@pytest.mark.parametrize(("path", "body"), REQUESTS)
def test_missing_and_raster_layers(
    client: TestClient,
    repo: InMemoryLayerRepository,
    make_layer: Callable[..., LayerMetadata],
    path: str,
    body: dict,
) -> None:
    assert client.post(BASE + path, json=body).status_code == 404
    repo.add(make_layer(provider="cog", table_name=None))
    resp = client.post(BASE + path, json=body)
    assert resp.status_code == 400
    assert resp.json()["detail"].startswith("Only available for vector layers")


def test_tables_have_no_extent(
    client: TestClient,
    repo: InMemoryLayerRepository,
    make_layer: Callable[..., LayerMetadata],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo.add(make_layer(provider="table", geom_type=None, srid=None, bbox=None))
    monkeypatch.setattr(attributes, "select_fids", lambda *_a, **_k: [1])
    assert client.post(f"{BASE}/select", json={}).json() == {"fids": [1]}
    resp = client.post(f"{BASE}/selection/bbox", json={"fids": [1]})
    assert resp.status_code == 400
    assert client.get("/tiles/vector/layer1/0/0/0.pbf").status_code == 404


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (layer_tables.LayerDataNotFoundError("gone"), 404),
        (layer_tables.ConflictError("busy"), 409),
        (layer_tables.AttributeTableError("bad"), 400),
        (ExpressionError("bad", 3), 400),
    ],
)
def test_service_errors(
    client: TestClient,
    repo: InMemoryLayerRepository,
    make_layer: Callable[..., LayerMetadata],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    status: int,
) -> None:
    repo.add(make_layer())

    def _fail(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(attributes, "add_field", _fail)
    resp = client.post(f"{BASE}/fields", json={"name": "a", "type": "text"})
    assert resp.status_code == status
    assert resp.json() == {"detail": str(error)}


def test_limits(
    client: TestClient,
    repo: InMemoryLayerRepository,
    make_layer: Callable[..., LayerMetadata],
    settings: config.Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo.add(make_layer())
    monkeypatch.setattr(settings, "max_selected_features", 2)
    resp = client.post(f"{BASE}/rows", json={"limit": 501})
    assert resp.status_code == 400
    assert "500 rows" in resp.json()["detail"]
    resp = client.post(f"{BASE}/selection/bbox", json={"fids": [1, 2, 3]})
    assert resp.status_code == 400
    assert "At most 2 features" in resp.json()["detail"]
    for body in ({"offset": -1}, {"limit": 0}, {"selected": [2**63]}):
        assert client.post(f"{BASE}/rows", json=body).status_code == 422
    resp = client.post(f"{BASE}/fields", json={"name": "a", "type": "geometry"})
    assert resp.status_code == 422
    # A forgotten value must not clear the cell.
    resp = client.post(f"{BASE}/cell", json={"fid": 1, "field": "a"})
    assert resp.status_code == 422


@pytest.mark.parametrize(
    ("name", "header"),
    [
        ("towns", "filename=\"towns.csv\"; filename*=UTF-8''towns.csv"),
        (
            'a/b"\r\nX: š',
            "filename=\"a_b___X_ _.csv\"; filename*=UTF-8''a_b___X_%20%C5%A1.csv",
        ),
        ("...", "filename=\"layer.csv\"; filename*=UTF-8''layer.csv"),
    ],
)
def test_attachment_name(name: str, header: str) -> None:
    assert _attachment(name) == f"attachment; {header}"
