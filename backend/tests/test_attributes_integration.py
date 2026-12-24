"""Attribute table against a real PostGIS."""

from __future__ import annotations

import csv
import io
from typing import Any

import morecantile
import pytest
from fastapi.testclient import TestClient
from psycopg_pool import ConnectionPool

from app.db.database import PostgresLayerRepository
from app.db.models import LayerMetadata
from app.services import attributes, layer_tables

pytestmark = pytest.mark.integration

TMS = morecantile.tms.get("WebMercatorQuad")
TABLE = "vec_attrtest"
ID = "attrtest"
BASE = f"/api/layers/{ID}"


@pytest.fixture
def layer(pg_pool: ConnectionPool, pg_repo: PostgresLayerRepository) -> str:
    """Four towns: ``pop`` has a tie and a NULL."""
    with pg_pool.connection() as conn:
        conn.execute(f"DROP TABLE IF EXISTS layer_data.{TABLE}")
        conn.execute(
            f"""CREATE TABLE layer_data.{TABLE} (
                fid serial PRIMARY KEY, geom geometry(MultiPoint, 3857),
                name varchar(20), pop integer, founded date, tags json,
                "50% ""x"" y" double precision)"""
        )
        conn.execute(
            f"""INSERT INTO layer_data.{TABLE}
                (geom, name, pop, founded, tags, "50%% ""x"" y")
                SELECT ST_Multi(ST_Transform(ST_Point(x, y, 4326), 3857)),
                       n, p, d::date, '[1]', 0.5
                FROM (VALUES (15.98, 45.81, 'Zagreb', 767131, '1094-01-01'),
                             (16.44, 43.51, 'Split', 160577, '0305-01-01'),
                             (14.44, 45.33, 'Rijeka', 160577, NULL),
                             (18.09, 42.65, NULL, NULL, NULL)) AS v(x, y, n, p, d)
                WHERE %s""",  # noqa: S608
            (True,),
        )
    pg_repo.add(
        LayerMetadata(id=ID, name="T", source="t", provider="postgis", table_name=TABLE)
    )
    return ID


def _rows(client: TestClient, **body: Any) -> dict[str, Any]:
    resp = client.post(f"{BASE}/rows", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


def _fids(client: TestClient, **body: Any) -> list[int]:
    return [row["fid"] for row in _rows(client, **body)["rows"]]


def _post(client: TestClient, path: str, status: int = 200, **body: Any) -> Any:
    resp = client.post(BASE + path, json=body)
    assert resp.status_code == status, resp.text
    return resp.json()


@pytest.mark.usefixtures("layer")
class TestQueries:
    """Reading rows and selecting features."""

    def test_rows(self, pg_client: TestClient) -> None:
        page = _rows(pg_client, limit=1)
        assert (page["total"], page["matched"]) == (4, 4)
        assert [(f["name"], f["kind"]) for f in page["fields"]] == [
            ("name", "text"),
            ("pop", "number"),
            ("founded", "date"),
            ("tags", "other"),
            ('50% "x" y', "number"),
        ]
        assert page["rows"] == [
            {"fid": 1, "values": ["Zagreb", 767131, "1094-01-01", [1], 0.5]}
        ]
        assert pg_client.get(f"{BASE}/fields").json() == page["fields"]

    def test_sort_and_paging(self, pg_client: TestClient) -> None:
        assert _fids(pg_client, sort="pop") == [2, 3, 1, 4]
        assert _fids(pg_client, sort="pop", descending=True) == [1, 2, 3, 4]
        assert _fids(pg_client, sort="pop", offset=1, limit=2) == [3, 1]
        assert _fids(pg_client, sort="fid", descending=True) == [4, 3, 2, 1]
        assert _fids(pg_client, sort='50% "x" y') == [1, 2, 3, 4]
        assert _fids(pg_client, sort="tags") == [1, 2, 3, 4]
        _post(pg_client, "/rows", 400, sort="nope")

    def test_filter_and_selection(self, pg_client: TestClient) -> None:
        page = _rows(pg_client, filter="pop > 200000 OR name LIKE 'S%'")
        assert (page["total"], page["matched"]) == (4, 2)
        assert _fids(pg_client, selected=[3], selected_first=True) == [3, 1, 2, 4]
        assert _fids(pg_client, selected=[3, 9], only_selected=True) == [3]
        assert _fids(pg_client, only_selected=True) == []
        assert _fids(pg_client, filter="  ") == [1, 2, 3, 4]

    @pytest.mark.parametrize(
        ("expression", "fids"),
        [
            ('"pop" > 200000', [1]),
            ("NOT pop > 200000", [2, 3]),
            ("pop IS NULL", [4]),
            ("pop / 0 IS NULL", [1, 2, 3, 4]),
            ("pop % 2 = 1 AND $id < 3", [1, 2]),
            ("founded < '1000-01-01'", [2]),
            ("founded BETWEEN '1000-01-01' AND now()", [1]),
            ("year(founded) = 1094 AND month(founded) = 1", [1]),
            ("$y < 43 AND $x > 18", [4]),
            ("$area = 0 AND $length = 0", [1, 2, 3, 4]),
            ("coalesce(name, '?') IN ('?', 'Split')", [2, 4]),
            ("length(name || pop) > 10", [1, 2, 3]),
            ("concat(name, 'x') = 'x'", [4]),
            ('"50% ""x"" y" + 0.5 = 1', [1, 2, 3, 4]),
            ("to_string(tags) = '[1]'", [1, 2, 3, 4]),
            ("max(pop, 200000) = 200000", [2, 3, 4]),
            ("substr(replace(lower(name), 'z', 'y'), 1, 2) = 'ya'", [1]),
            ("round(pop / 1000, 1) = 767.1", [1]),
            ("to_int('2') + to_real(' 1.5 ') = 3.5", [1, 2, 3, 4]),
            ("floor(1.5) + ceil(1.5) + abs(-1) + sqrt(4) = 6", [1, 2, 3, 4]),
            ("to_date('2020-01-02') - 1 = '2020-01-01'", [1, 2, 3, 4]),
            ("now() - 1 < now() AND upper(trim(name)) = 'SPLIT'", [2]),
            ("if(pop > 200000, 'big', NULL) = 'big'", [1]),
            ("NULL", []),
        ],
    )
    def test_select(
        self, pg_client: TestClient, expression: str, fids: list[int]
    ) -> None:
        assert _post(pg_client, "/select", expression=expression)["fids"] == fids

    def test_select_with_filter_and_invert(self, pg_client: TestClient) -> None:
        body: dict[str, Any] = {
            "filter": "pop = 160577",
            "expression": "name = 'Split'",
        }
        assert _post(pg_client, "/select", **body)["fids"] == [2]
        # Only filtered rows are flipped; feature 1 stays selected.
        body = {"filter": "pop = 160577", "invert": [1, 2]}
        assert _post(pg_client, "/select", **body)["fids"] == [1, 3]
        assert _post(pg_client, "/select", invert=[1, 2])["fids"] == [3, 4]

    def test_errors(self, pg_client: TestClient) -> None:
        error = _post(pg_client, "/select", 400, expression="pop >")
        assert "incomplete" in error["detail"]
        error = _post(pg_client, "/select", 400, expression="to_int(name) = 1")
        assert "Invalid input syntax" in error["detail"]

    def test_too_many_selected(self, pg_pool: ConnectionPool) -> None:
        with pytest.raises(layer_tables.AttributeTableError, match="At most 3"):
            attributes.select_fids(pg_pool, TABLE, limit=3)

    def test_bbox(self, pg_client: TestClient) -> None:
        out = _post(pg_client, "/selection/bbox", fids=[1])
        assert out["bbox_lonlat"][:2] == pytest.approx([15.98, 45.81])
        assert _post(pg_client, "/selection/bbox", fids=[])["bbox"] is None


@pytest.mark.usefixtures("layer")
class TestExport:
    """CSV files."""

    @staticmethod
    def _csv(client: TestClient, **body: Any) -> list[list[str]]:
        resp = client.post(f"{BASE}/export", json=body)
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"] == "text/csv; charset=utf-8"
        assert int(resp.headers["content-length"]) == len(resp.content)
        assert resp.content.startswith(b"\xef\xbb\xbf")
        return list(csv.reader(io.StringIO(resp.content.decode("utf-8-sig"))))

    def test_all_rows(self, pg_client: TestClient) -> None:
        _post(pg_client, "/cell", fid=3, field="name", value='Š, "x"\ny')
        _post(pg_client, "/fields", name="ok", type="boolean")
        _post(pg_client, "/cell", fid=1, field="ok", value="false")
        header, *rows = self._csv(pg_client)
        assert header == ["fid", "name", "pop", "founded", "tags", '50% "x" y', "ok"]
        assert rows[0] == ["1", "Zagreb", "767131", "1094-01-01", "[1]", "0.5", "false"]
        assert rows[2][1] == 'Š, "x"\ny'
        assert rows[3] == ["4", "", "", "", "[1]", "0.5", ""]

    def test_follows_the_query(self, pg_client: TestClient) -> None:
        rows = self._csv(
            pg_client, filter="name LIKE '%i%'", sort="name", descending=True
        )
        assert [r[1] for r in rows[1:]] == ["Split", "Rijeka"]
        rows = self._csv(pg_client, selected=[4, 1], only_selected=True)
        assert [r[0] for r in rows[1:]] == ["1", "4"]
        rows = self._csv(pg_client, selected=[3], selected_first=True)
        assert [r[0] for r in rows[1:]] == ["3", "1", "2", "4"]
        assert len(self._csv(pg_client, filter="FALSE")) == 1

    def test_errors(self, pg_client: TestClient) -> None:
        _post(pg_client, "/export", 400, filter="nope = 1")
        _post(pg_client, "/export", 400, sort="nope")


@pytest.mark.usefixtures("layer")
class TestChanges:
    """Adding, deleting and calculating fields."""

    def test_add_and_delete(self, pg_client: TestClient) -> None:
        for number, type_ in enumerate(
            ("text", "integer", "decimal", "boolean", "date", "datetime")
        ):
            name = f'{type_} 1% "q" š'
            out = _post(pg_client, "/fields", name=name, type=type_)
            assert out["data_version"] == number + 2
        names = [f["name"] for f in pg_client.get(f"{BASE}/fields").json()]
        assert names[-1] == 'datetime 1% "q" š'
        assert _rows(pg_client)["rows"][0]["values"][5:] == [None] * 6
        out = _post(pg_client, "/fields/delete", names=names[1:])
        assert out["data_version"] == 8
        assert pg_client.get(BASE).json()["data_version"] == 8
        assert [f["name"] for f in pg_client.get(f"{BASE}/fields").json()] == ["name"]

    def test_invalid_changes_leave_nothing_behind(self, pg_client: TestClient) -> None:
        for name in ("", " a", "fid", "GEOM", "a\nb", "š" * 32):
            _post(pg_client, "/fields", 400, name=name, type="text")
        _post(pg_client, "/fields", 409, name="pop", type="text")
        _post(pg_client, "/fields", 409, name="xmin", type="text")
        for bad in ("fid", "geom", "nope"):
            _post(pg_client, "/fields/delete", 400, names=["pop", bad])
        # Fails while writing, after the new field was created.
        body: dict[str, Any] = {
            "field": "new",
            "new_type": "integer",
            "expression": "to_int(name)",
        }
        _post(pg_client, "/calculate", 400, **body)
        body = {"field": "name", "expression": "name || 'xxxxxxxxxxxxxxxxxxxx'"}
        assert "too long" in _post(pg_client, "/calculate", 400, **body)["detail"]
        _post(pg_client, "/calculate", 400, field="fid", expression="1")
        _post(pg_client, "/calculate", 400, field="tags", expression="'1'")
        assert len(pg_client.get(f"{BASE}/fields").json()) == 5
        assert pg_client.get(BASE).json()["data_version"] == 1

    def test_calculate(self, pg_client: TestClient) -> None:
        body: dict[str, Any] = {
            "field": "k %",
            "new_type": "integer",
            "expression": "pop / 1000",
        }
        out = _post(pg_client, "/calculate", preview=True, **body)
        assert (out["preview_fid"], out["preview_value"]) == (1, 767)
        assert out["layer"]["data_version"] == 1
        out = _post(pg_client, "/calculate", preview=True, fids=[], **body)
        assert out["preview_fid"] is None

        out = _post(pg_client, "/calculate", fids=[1, 2], **body)
        assert (out["updated"], out["layer"]["data_version"]) == (2, 2)
        values = [r["values"][-1] for r in _rows(pg_client)["rows"]]
        assert values == [767, 161, None, None]

        body = {"field": "k %", "expression": 'coalesce("k %", 0) + 1'}
        assert _post(pg_client, "/calculate", **body)["updated"] == 4
        values = [r["values"][-1] for r in _rows(pg_client)["rows"]]
        assert values == [768, 162, 1, 1]

    def test_rename(self, pg_client: TestClient) -> None:
        new = 'people % "x" š'
        out = _post(pg_client, "/fields/rename", name="pop", new_name=new)
        assert out["data_version"] == 2
        page = _rows(pg_client, sort=new)
        assert [f["name"] for f in page["fields"]][1] == new
        assert page["rows"][0]["values"][1] == 160577
        # Only the case differs: a different name for PostgreSQL.
        _post(pg_client, "/fields/rename", name="name", new_name="Name")

        for old, name, status in (
            ("nope", "a", 400),
            ("fid", "a", 400),
            ("geom", "a", 400),
            ("Name", "geom", 400),
            ("Name", " a", 400),
            ("Name", "founded", 409),
            ("Name", "xmin", 409),
        ):
            _post(pg_client, "/fields/rename", status, name=old, new_name=name)
        assert pg_client.get(BASE).json()["data_version"] == 3

    def test_edit_cell(self, pg_client: TestClient) -> None:
        percent = '50% "x" y'
        for version, (field, value, stored) in enumerate(
            (
                ("name", "Zagreb's %s", "Zagreb's %s"),
                ("name", "", ""),
                ("name", None, None),
                ("pop", "42", 42),
                (percent, "1.25", 1.25),
                ("founded", "2026-04-03", "2026-04-03"),
            ),
            start=2,
        ):
            out = _post(pg_client, "/cell", fid=1, field=field, value=value)
            assert out["value"] == stored
            assert out["layer"]["data_version"] == version
        rows = _rows(pg_client)["rows"]
        assert rows[0]["values"] == [None, 42, "2026-04-03", [1], 1.25]
        assert rows[1]["values"][:2] == ["Split", 160577]

    def test_edit_cell_datetime_and_boolean(self, pg_client: TestClient) -> None:
        _post(pg_client, "/fields", name="seen", type="datetime")
        _post(pg_client, "/fields", name="ok", type="boolean")
        # As shown in the table, and as people type it.
        for value in ("2026-04-03T10:20:30", "2026-04-03 10:20:30"):
            out = _post(pg_client, "/cell", fid=2, field="seen", value=value)
            assert out["value"] == "2026-04-03T10:20:30"
        out = _post(pg_client, "/cell", fid=2, field="ok", value="true")
        assert out["value"] is True

    def test_invalid_cells_change_nothing(self, pg_client: TestClient) -> None:
        for field, value in (
            ("fid", "9"),
            ("geom", None),
            ("nope", "1"),
            ("tags", "[]"),
            ("pop", "many"),
            ("pop", "99999999999"),
            ("name", "x" * 21),
            ("founded", "3.4.2026"),
            ("founded", "2026-13-01"),
        ):
            _post(pg_client, "/cell", 400, fid=1, field=field, value=value)
        out = _post(pg_client, "/cell", 404, fid=99, field="pop", value="1")
        assert out["detail"] == "Feature 99 not found"
        assert pg_client.get(BASE).json()["data_version"] == 1

    def test_new_value_is_in_the_tile(self, pg_client: TestClient) -> None:
        _post(
            pg_client,
            "/calculate",
            field="label",
            new_type="text",
            expression="'town ' || name",
        )
        tile = TMS.tile(15.98, 45.81, 8)
        resp = pg_client.get(f"/tiles/vector/{ID}/{tile.z}/{tile.x}/{tile.y}.pbf")
        assert b"town Zagreb" in resp.content

    def test_busy_layer(
        self,
        pg_client: TestClient,
        pg_pool: ConnectionPool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(layer_tables, "LOCK_TIMEOUT", "50ms")
        with pg_pool.connection() as conn:
            conn.execute("SELECT 1 FROM layers WHERE id = %s FOR UPDATE", (ID,))
            _post(pg_client, "/fields", 409, name="a", type="text")

    def test_missing_table(
        self, pg_client: TestClient, pg_pool: ConnectionPool
    ) -> None:
        with pg_pool.connection() as conn:
            conn.execute(f"DROP TABLE layer_data.{TABLE}")
        _post(pg_client, "/rows", 404)
        _post(pg_client, "/selection/bbox", 404, fids=[1])
        _post(pg_client, "/fields", 404, name="a", type="text")
