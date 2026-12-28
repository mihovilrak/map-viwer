"""Integration: the workspace of the tools, and the tools, in PostGIS."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from mapviewer import RunContext, ToolError, Vector, expand, library, run_batch, tools
from mapviewer.postgis import Workspace
from psycopg import sql
from psycopg_pool import ConnectionPool

pytestmark = pytest.mark.integration
library.load()

MakeLayer = Callable[..., Vector]


@pytest.fixture
def workspace(pg_pool: ConnectionPool, tmp_path: Path) -> Iterator[Workspace]:
    """A workspace whose tables are removed after the test."""
    ws = Workspace(pg_pool, tmp_path)
    yield ws
    ws.cleanup()


@pytest.fixture
def context(workspace: Workspace) -> RunContext:
    return RunContext(resources={"workspace": workspace})


@pytest.fixture
def make(workspace: Workspace) -> MakeLayer:
    """Create a layer from WKT, with the fields ``name`` and ``value``."""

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


def rows(ws: Workspace, data: Any, columns: str) -> list[tuple[Any, ...]]:
    """Read columns or expressions of a result, ordered by id."""
    with ws.connection() as conn:
        return conn.execute(
            sql.SQL("SELECT {} FROM {} AS t ORDER BY fid").format(
                sql.SQL(columns),  # ty: ignore[invalid-argument-type]
                ws.relation(data),
            )
        ).fetchall()


class TestWorkspace:
    def test_geometry_types(self, workspace: Workspace, make: MakeLayer) -> None:
        assert make("POINT(0 0)").geom_type == "MultiPoint"
        assert make("POINT(0 0)", "LINESTRING(0 0, 1 1)").geom_type == "Geometry"
        layer = make("POINT Z (0 0 5)", "MULTIPOINT Z ((1 1 6))")
        assert rows(workspace, layer, "ST_ZMax(geom)") == [(5.0,), (6.0,)]

    def test_empty_results(self, workspace: Workspace, make: MakeLayer) -> None:
        layer = make("POINT(0 0)", "POINT EMPTY")
        assert rows(workspace, layer, "name") == [("f1",)]

    def test_ids_count_on(self, workspace: Workspace, make: MakeLayer) -> None:
        layer = make("POINT(0 0)", "POINT(1 1)")
        copy = workspace.create_vector(
            sql.SQL("SELECT fid + 10 AS fid, geom FROM {} AS a").format(
                workspace.relation(layer)
            ),
            srid=3765,
        )
        with workspace.connection() as conn:
            conn.execute(
                sql.SQL("INSERT INTO {} (geom) SELECT geom FROM {} LIMIT 1").format(
                    workspace.relation(copy), workspace.relation(copy)
                )
            )
        assert rows(workspace, copy, "fid") == [(11,), (12,), (13,)]

    def test_awkward_field_names_and_values(
        self, workspace: Workspace, make: MakeLayer
    ) -> None:
        layer = make("POINT(0 0)")
        with workspace.connection() as conn:
            conn.execute(
                sql.SQL('ALTER TABLE {} RENAME name TO "50% ""x"""').format(
                    workspace.relation(layer)
                )
            )
        attributes, names = workspace.attributes(layer, "t")
        assert names == ['50% "x"', "value"]
        found = workspace.condition(layer, """ "50% ""x""" = 'f1' AND 5 % 2 = 1 """)
        copy = workspace.create_like(
            layer,
            sql.SQL("SELECT t.fid {} {} FROM {} AS t WHERE {}").format(
                workspace.geometry(layer, "t"),
                attributes,
                workspace.relation(layer),
                found.sql,
            ),
            found.params,
        )
        assert [c.name for c in workspace.columns(copy)] == names
        assert rows(workspace, copy, "value") == [(1.0,)]

    def test_wrong_expression(self, workspace: Workspace, make: MakeLayer) -> None:
        with pytest.raises(ToolError):
            workspace.condition(make("POINT(0 0)"), '"missing" = 1')

    def test_repeated_ids_are_replaced(
        self, workspace: Workspace, make: MakeLayer
    ) -> None:
        layer = make("MULTIPOINT((0 0), (1 1))")
        parts = workspace.create_vector(
            sql.SQL("SELECT fid, (ST_Dump(geom)).geom FROM {} AS a").format(
                workspace.relation(layer)
            ),
            srid=3765,
        )
        assert rows(workspace, parts, "fid") == [(1,), (2,)]

    @pytest.mark.parametrize(
        ("srid", "wkt", "expected"),
        [
            (3765, "POINT(459000 5074000)", 3765),
            (4326, "POINT(15.98 45.81)", 32633),
            (3857, "POINT(1778000 5748000)", 32633),
            (4326, "POINT(-70 -33)", 32719),
        ],
    )
    def test_metric_srid(
        self,
        workspace: Workspace,
        make: MakeLayer,
        srid: int,
        wkt: str,
        expected: int,
    ) -> None:
        assert workspace.metric_srid(make(wkt, srid=srid)) == expected

    def test_too_wide_to_measure(self, workspace: Workspace, make: MakeLayer) -> None:
        with pytest.raises(ToolError, match="too wide"):
            workspace.metric_srid(make("LINESTRING(-10 45, 30 45)", srid=4326))

    def test_cleanup(self, workspace: Workspace, make: MakeLayer) -> None:
        kept, dropped = make("POINT(0 0)"), make("POINT(0 0)")
        workspace.keep(kept)
        workspace.cleanup()
        with workspace.connection() as conn:
            found = conn.execute(
                "SELECT to_regclass(%s) IS NOT NULL, to_regclass(%s) IS NOT NULL",
                (f"layer_data.{kept.table}", f"layer_data.{dropped.table}"),
            ).fetchone()
            conn.execute(
                sql.SQL("DROP TABLE {}").format(
                    sql.Identifier("layer_data", kept.table)
                )
            )
        assert found == (True, False)


class TestVectorGeometry:
    @pytest.mark.parametrize(
        ("srid", "wkt"),
        [
            (3765, "POINT(459000 5074000)"),
            (4326, "POINT(15.98 45.81)"),
            (3857, "POINT(1778000 5748000)"),
        ],
    )
    def test_buffer_is_in_true_metres(
        self,
        workspace: Workspace,
        make: MakeLayer,
        context: RunContext,
        srid: int,
        wkt: str,
    ) -> None:
        result = tools.buffer(
            make(wkt, srid=srid), distance=100, segments=50, context=context
        )
        [(area, name)] = rows(
            workspace, result, "ST_Area(ST_Transform(geom, 4326)::geography), name"
        )
        assert area == pytest.approx(31_416, rel=0.002)
        assert name == "f1"
        assert result.srid == srid
        assert result.geom_type == "MultiPolygon"

    def test_buffer_of_selected_features(
        self, workspace: Workspace, make: MakeLayer, context: RunContext
    ) -> None:
        import dataclasses

        layer = make("POINT(0 0)", "POINT(1000 0)", "POINT(1010 0)")
        selected = dataclasses.replace(layer, fids=(2, 3))
        result = tools.buffer(selected, distance=10, dissolve=True, context=context)
        assert rows(workspace, result, "ST_NumGeometries(geom)") == [(1,)]

    def test_batch_and_pipe(
        self, workspace: Workspace, make: MakeLayer, context: RunContext
    ) -> None:
        pipe = tools.buffer.step(distance=10) | tools.centroids.step()
        results = run_batch(
            pipe,
            expand(layer=[make("POINT(5 5)"), make("POINT(7 7)")]),
            workers=2,
            context=context,
        )
        assert [r.error for r in results] == [None, None]
        xs = [
            rows(workspace, r.outputs["result"], "ST_X(ST_GeometryN(geom, 1))")
            for r in results
        ]
        assert xs == [[(pytest.approx(5),)], [(pytest.approx(7),)]]
