"""Geometry editing against a real PostGIS."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, LiteralString

import pytest
from fastapi.testclient import TestClient
from psycopg_pool import ConnectionPool

from app.db.database import PostgresLayerRepository
from app.db.models import LayerMetadata
from app.services import geometries

pytestmark = pytest.mark.integration

TABLE = "vec_geomtest"
ID = "geomtest"
BASE = f"/api/layers/{ID}"
# Real coordinates have more digits than a truncating parser would keep.
X, Y = 1779065.1234567891, 5748213.987654321


def _square(x: float, y: float, size: float = 10) -> list[list[list[float]]]:
    corners = [(0, 0), (size, 0), (size, size), (0, size), (0, 0)]
    return [[[x + dx, y + dy] for dx, dy in corners]]


def _polygon(x: float, y: float, size: float = 10) -> dict[str, Any]:
    return {"type": "Polygon", "coordinates": _square(x, y, size)}


BOW_TIE = {
    "type": "Polygon",
    "coordinates": [[[0, 0], [10, 10], [10, 0], [0, 10], [0, 0]]],
}


@pytest.fixture
def make_table(
    pg_pool: ConnectionPool, pg_repo: PostgresLayerRepository
) -> Callable[[LiteralString], None]:
    """Create the layer with a given geometry column type."""

    def _make(column: LiteralString) -> None:
        with pg_pool.connection() as conn:
            conn.execute(f"DROP TABLE IF EXISTS layer_data.{TABLE}")
            conn.execute(
                f"CREATE TABLE layer_data.{TABLE} (fid serial PRIMARY KEY,"
                f' geom geometry({column}, 3857), name varchar(5), "a ""b" integer,'
                " tags json)"
            )
        pg_repo.add(
            LayerMetadata(
                id=ID, name="T", source="t", provider="postgis", table_name=TABLE
            )
        )

    return _make


@pytest.fixture
def layer(
    make_table: Callable[[LiteralString], None], pg_client: TestClient
) -> dict[int, str]:
    """Two squares that share an edge; returns their hashes."""
    make_table("MultiPolygon")
    result = _save(
        pg_client,
        added=[
            _new(-1, _polygon(X, Y), {"name": "west", 'a "b': "1"}),
            _new(-2, _polygon(X + 10, Y), {"name": "east"}),
        ],
    )
    return {s["fid"]: s["hash"] for s in result["saved"]}


def _new(
    id_: int, geometry: dict, values: dict | None = None, copy_from: int | None = None
) -> dict[str, Any]:
    return {
        "id": id_,
        "geometry": geometry,
        "values": values or {},
        "copy_from": copy_from,
    }


def _post(client: TestClient, path: str, status: int = 200, **body: Any) -> Any:
    resp = client.post(BASE + path, json=body)
    assert resp.status_code == status, resp.text
    return resp.json()


def _save(client: TestClient, status: int = 200, **body: Any) -> Any:
    return _post(client, "/features/save", status, **body)


def _query(client: TestClient, **body: Any) -> dict[int, Any]:
    page = _post(client, "/features/query", **body)
    assert page["truncated"] is False
    return {f["fid"]: f for f in page["features"]}


def _values(client: TestClient) -> dict[int, list[Any]]:
    return {r["fid"]: r["values"] for r in _post(client, "/rows")["rows"]}


class TestQuery:
    """Loading full geometries."""

    def test_by_extent_and_id(
        self, pg_client: TestClient, layer: dict[int, str]
    ) -> None:
        features = _query(pg_client, bbox=[X - 5, Y, X + 5, Y + 5])
        assert features == {
            1: {
                "fid": 1,
                "hash": layer[1],
                "geometry": {"type": "MultiPolygon", "coordinates": [_square(X, Y)]},
            }
        }
        assert list(_query(pg_client, fids=[2, 1, 99])) == [1, 2]
        assert _query(pg_client, bbox=[0, 0, 1, 1]) == {}
        assert _query(pg_client, fids=[]) == {}

    @pytest.mark.usefixtures("layer")
    def test_too_many(
        self,
        pg_client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        pg_pool: ConnectionPool,
    ) -> None:
        bbox = (X, Y, X + 20, Y + 10)
        assert geometries.query_features(pg_pool, TABLE, limit=1, bbox=bbox) is None
        monkeypatch.setattr(geometries, "MAX_VERTICES", 9)
        page = _post(pg_client, "/features/query", bbox=bbox)
        assert page == {"features": [], "truncated": True}

    @pytest.mark.parametrize(
        "column", ["MultiPointM", "PointZM", "GeometryCollection", "MultiSurface"]
    )
    def test_unsupported_columns(
        self,
        pg_client: TestClient,
        make_table: Callable[[LiteralString], None],
        column: LiteralString,
    ) -> None:
        make_table(column)
        detail = _post(pg_client, "/features/query", 400, fids=[1])["detail"]
        assert "cannot be edited" in detail
        point = {"type": "Point", "coordinates": [0, 0]}
        _save(pg_client, 400, added=[_new(-1, point)])

    def test_mixed_column(
        self,
        pg_client: TestClient,
        make_table: Callable[[LiteralString], None],
        pg_pool: ConnectionPool,
    ) -> None:
        make_table("Geometry")
        _save(
            pg_client,
            added=[
                _new(-1, _polygon(0, 0)),
                _new(-2, {"type": "Point", "coordinates": [1, 1]}),
            ],
        )
        with pg_pool.connection() as conn:
            conn.execute(
                f"INSERT INTO layer_data.{TABLE} (geom) VALUES (NULL),"  # noqa: S608
                " ('SRID=3857;GEOMETRYCOLLECTION(POINT(1 1))'),"
                " ('SRID=3857;CIRCULARSTRING(0 0, 1 1, 2 0)')"
            )
        found = _query(pg_client, bbox=[0, 0, 9, 9])
        types = [f["geometry"]["type"] for f in found.values()]
        assert types == ["MultiPolygon", "MultiPoint"]


class TestSave:
    """Saving an edit session."""

    def test_all_kinds(self, pg_client: TestClient, layer: dict[int, str]) -> None:
        before = pg_client.get(BASE).json()
        assert before["bbox"] == [X, Y, X + 20, Y + 10]
        result = _save(
            pg_client,
            added=[_new(-7, _polygon(X + 50, Y), {"name": "new", 'a "b': None})],
            updated=[{"fid": 1, "geometry": _polygon(X - 5, Y), "hash": layer[1]}],
            deleted=[{"fid": 2, "hash": layer[2]}],
        )
        assert [(s["id"], s["fid"]) for s in result["saved"]] == [(-7, 3), (1, 1)]
        after = pg_client.get(BASE).json()
        assert after == result["layer"]
        assert after["bbox"] == [X - 5, Y, X + 60, Y + 10]
        assert after["data_version"] == before["data_version"] + 1
        assert _values(pg_client) == {1: ["west", 1, None], 3: ["new", None, None]}
        # The returned hashes are the ones of the next save.
        features = _query(pg_client, fids=[1, 3])
        assert {s["fid"]: s["hash"] for s in result["saved"]} == {
            fid: f["hash"] for fid, f in features.items()
        }

    def test_empty_layer_has_no_extent(
        self, pg_client: TestClient, layer: dict[int, str]
    ) -> None:
        deleted = [{"fid": fid, "hash": hash_} for fid, hash_ in layer.items()]
        assert _save(pg_client, deleted=deleted)["layer"]["bbox"] is None

    def test_copy_attributes(
        self, pg_client: TestClient, layer: dict[int, str]
    ) -> None:
        _save(
            pg_client,
            added=[
                _new(-1, _polygon(0, 0), copy_from=1),
                _new(-2, _polygon(0, 0), {"name": "x"}, copy_from=1),
            ],
            deleted=[{"fid": 1, "hash": layer[1]}],
        )
        values = _values(pg_client)
        assert values[3] == ["west", 1, None]
        assert values[4] == ["x", 1, None]
        assert 1 not in values

    def test_conflicts(self, pg_client: TestClient, layer: dict[int, str]) -> None:
        # Attribute edits are not conflicts.
        _post(pg_client, "/cell", fid=1, field="name", value="w")
        moved = {"fid": 1, "geometry": _polygon(X, Y + 1), "hash": layer[1]}
        _save(pg_client, updated=[moved], deleted=[{"fid": 2, "hash": layer[2]}])

        stale: dict[str, Any] = {
            "added": [_new(-1, _polygon(0, 0), copy_from=2)],
            "updated": [
                moved,
                {"fid": 2, "geometry": _polygon(X, Y), "hash": layer[2]},
            ],
        }
        problem = _save(pg_client, 409, **stale)
        assert (problem["reason"], problem["ids"]) == ("changed", [1, 2])
        assert "features 1, 2" in problem["detail"]
        assert list(_values(pg_client)) == [1]

        result = _save(pg_client, **stale, overwrite=True)
        assert {s["id"]: s["fid"] for s in result["saved"]} == {-1: 3, 1: 1, 2: 2}
        assert _values(pg_client)[2] == [None, None, None]

    @pytest.mark.usefixtures("layer")
    def test_deleted_source(self, pg_client: TestClient) -> None:
        problem = _save(pg_client, 409, added=[_new(-1, _polygon(0, 0), copy_from=9)])
        assert problem["ids"] == [9]

    def test_nothing_is_saved_on_error(
        self, pg_client: TestClient, layer: dict[int, str]
    ) -> None:
        version = pg_client.get(BASE).json()["data_version"]
        deleted = [{"fid": 1, "hash": layer[1]}]
        for values in (
            {"name": "too long"},
            {'a "b': "x"},
            {"tags": "[]"},
            {"nope": "x"},
        ):
            added = [_new(-1, _polygon(0, 0), values)]
            _save(pg_client, 400, added=added, deleted=deleted)
        assert list(_values(pg_client)) == [1, 2]
        assert pg_client.get(BASE).json()["data_version"] == version

    @pytest.mark.usefixtures("layer")
    def test_invalid_and_wrong_geometry(self, pg_client: TestClient) -> None:
        added = [_new(-1, BOW_TIE)]
        problem = _save(pg_client, 400, added=added)
        assert (problem["reason"], problem["ids"]) == ("invalid", [-1])
        assert "1 new feature: Self-intersection" in problem["detail"]
        _save(pg_client, added=added, allow_invalid=True)

        point = {"type": "Point", "coordinates": [0, 0]}
        problem = _save(pg_client, 400, added=[_new(-1, point)])
        assert problem["reason"] == "rejected"
        assert "MultiPolygon" in problem["detail"]

    def test_z_and_single_columns(
        self, pg_client: TestClient, make_table: Callable[[LiteralString], None]
    ) -> None:
        make_table("LineStringZ")
        line = {"type": "LineString", "coordinates": [[0, 0, 5], [1, 1, 6]]}
        flat = {"type": "LineString", "coordinates": [[0, 0], [1, 1]]}
        _save(pg_client, added=[_new(-1, line), _new(-2, flat)])
        features = _query(pg_client, fids=[1, 2])
        assert features[1]["geometry"] == line
        assert features[2]["geometry"]["coordinates"] == [[0, 0, 0], [1, 1, 0]]


class TestCreateLayer:
    """Empty layers."""

    def test_create_draw_delete(self, pg_client: TestClient) -> None:
        body = {
            "name": " Parcels ",
            "geometry_type": "Polygon",
            "fields": [
                {"name": "Owner", "type": "text"},
                {"name": "since", "type": "date"},
            ],
        }
        resp = pg_client.post("/api/layers", json=body)
        assert resp.status_code == 201, resp.text
        layer = resp.json()
        assert (layer["name"], layer["geom_type"]) == ("Parcels", "MultiPolygon")
        assert (layer["bbox"], layer["data_version"]) == (None, 1)
        base = f"/api/layers/{layer['id']}"
        assert layer in pg_client.get("/api/layers").json()
        assert pg_client.get(f"/tiles/vector/{layer['id']}/0/0/0.pbf").is_success

        values = {"Owner": "Ana", "since": "2020-01-02"}
        resp = pg_client.post(
            f"{base}/features/save",
            json={"added": [_new(-1, _polygon(X, Y), values)]},
        )
        assert resp.json()["layer"]["bbox"] == [X, Y, X + 10, Y + 10]
        rows = pg_client.post(f"{base}/rows", json={}).json()["rows"]
        assert rows == [{"fid": 1, "values": ["Ana", "2020-01-02"]}]
        assert pg_client.delete(base).status_code == 204

    @pytest.mark.parametrize(("name", "status"), [("fid", 400), ("a", 409)])
    def test_bad_fields(
        self, pg_client: TestClient, pg_pool: ConnectionPool, name: str, status: int
    ) -> None:
        def _tables() -> int:
            with pg_pool.connection() as conn:
                row = conn.execute(
                    "SELECT count(*) FROM pg_tables WHERE schemaname = 'layer_data'"
                ).fetchone()
            assert row is not None
            return row[0]

        before = _tables()
        fields = [{"name": "a", "type": "text"}, {"name": name, "type": "text"}]
        resp = pg_client.post(
            "/api/layers",
            json={"name": "x", "geometry_type": "Point", "fields": fields},
        )
        assert resp.status_code == status
        assert _tables() == before


class TestOffset:
    """Offsetting without storing."""

    def _offset(self, client: TestClient, status: int = 200, **body: Any) -> Any:
        resp = client.post("/api/geometry/offset", json=body)
        assert resp.status_code == status, resp.text
        return resp.json()

    def test_offset(self, pg_client: TestClient) -> None:
        line = {"type": "LineString", "coordinates": [[X, Y], [X + 10, Y]]}
        moved = self._offset(pg_client, geometry=line, distance=5)
        assert moved["type"] == "LineString"
        assert moved["coordinates"][0] == pytest.approx([X, Y + 5])

        grown = self._offset(
            pg_client, geometry=_polygon(X, Y), distance=2, join="mitre"
        )
        xs = [x for x, _ in grown["coordinates"][0]]
        assert (min(xs), max(xs), len(xs)) == pytest.approx((X - 2, X + 12, 5))

    def test_nothing_left(self, pg_client: TestClient) -> None:
        self._offset(pg_client, 400, geometry=_polygon(X, Y), distance=-6)
        point = {"type": "Point", "coordinates": [0, 0]}
        self._offset(pg_client, 400, geometry=point, distance=1)
