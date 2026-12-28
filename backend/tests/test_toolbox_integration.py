"""Integration: the workspace of the tools, and the tools, in PostGIS."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import pytest
from mapviewer import RunContext, ToolError, Vector, expand, library, run_batch, tools
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]


class TestWorkspace:
    def test_geometry_types(
        self, workspace: Workspace, make_vector: MakeVector
    ) -> None:
        assert make_vector("POINT(0 0)").geom_type == "MultiPoint"
        assert make_vector("POINT(0 0)", "LINESTRING(0 0, 1 1)").geom_type == "Geometry"
        assert make_vector("LINESTRING M (0 0 1, 1 1 2)").geom_type == "MultiLineString"
        layer = make_vector("POINT Z (0 0 5)", "MULTIPOINT Z ((1 1 6))")
        assert read_rows(workspace, layer, "ST_ZMax(geom)") == [(5.0,), (6.0,)]

    def test_empty_results(self, workspace: Workspace, make_vector: MakeVector) -> None:
        layer = make_vector("POINT(0 0)", "POINT EMPTY")
        assert read_rows(workspace, layer, "name") == [("f1",)]

    def test_ids_count_on(self, workspace: Workspace, make_vector: MakeVector) -> None:
        layer = make_vector("POINT(0 0)", "POINT(1 1)")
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
        assert read_rows(workspace, copy, "fid") == [(11,), (12,), (13,)]

    def test_awkward_field_names_and_values(
        self, workspace: Workspace, make_vector: MakeVector
    ) -> None:
        layer = make_vector("POINT(0 0)")
        with workspace.connection() as conn:
            conn.execute(
                sql.SQL('ALTER TABLE {} RENAME name TO "50% ""x"""').format(
                    workspace.relation(layer)
                )
            )
        attributes, names = workspace.attributes(layer, "t")
        assert names == ['50% "x"', "value"]
        found = workspace.condition(layer, '"50% ""x"""' + " = 'f1' AND 5 % 2 = 1")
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
        assert read_rows(workspace, copy, "value") == [(1.0,)]

    def test_attribute_tools_keep_rows_without_geometry(
        self, workspace: Workspace, make_vector: MakeVector
    ) -> None:
        layer = make_vector("POINT(0 0)", "POINT(1 1)")
        with workspace.connection() as conn:
            conn.execute(
                sql.SQL("UPDATE {} SET geom = NULL WHERE fid = 1").format(
                    workspace.relation(layer)
                )
            )
        query = sql.SQL("SELECT t.fid {}, t.name FROM {} AS t").format(
            workspace.geometry(layer, "t"), workspace.relation(layer)
        )
        copy = workspace.create_like(layer, query)
        assert read_rows(workspace, copy, "geom IS NULL, name") == [
            (True, "f1"),
            (False, "f2"),
        ]
        assert isinstance(copy, Vector)
        assert copy.geom_type == "MultiPoint"
        shapes = workspace.create_vector(query, srid=3765)
        assert read_rows(workspace, shapes, "name") == [("f2",)]

    def test_wrong_expression(
        self, workspace: Workspace, make_vector: MakeVector
    ) -> None:
        with pytest.raises(ToolError):
            workspace.condition(make_vector("POINT(0 0)"), '"missing" = 1')

    def test_repeated_ids_are_replaced(
        self, workspace: Workspace, make_vector: MakeVector
    ) -> None:
        layer = make_vector("MULTIPOINT((0 0), (1 1))")
        parts = workspace.create_vector(
            sql.SQL("SELECT fid, (ST_Dump(geom)).geom FROM {} AS a").format(
                workspace.relation(layer)
            ),
            srid=3765,
        )
        assert read_rows(workspace, parts, "fid") == [(1,), (2,)]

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
        make_vector: MakeVector,
        srid: int,
        wkt: str,
        expected: int,
    ) -> None:
        assert workspace.metric_srid(make_vector(wkt, srid=srid)) == expected

    def test_too_wide_to_measure(
        self, workspace: Workspace, make_vector: MakeVector
    ) -> None:
        with pytest.raises(ToolError, match="too wide"):
            workspace.metric_srid(make_vector("LINESTRING(-10 45, 30 45)", srid=4326))

    def test_cleanup(self, workspace: Workspace, make_vector: MakeVector) -> None:
        kept, dropped = make_vector("POINT(0 0)"), make_vector("POINT(0 0)")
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
        make_vector: MakeVector,
        context: RunContext,
        srid: int,
        wkt: str,
    ) -> None:
        result = tools.buffer(
            make_vector(wkt, srid=srid), distance=100, segments=50, context=context
        )
        [(area, name)] = read_rows(
            workspace, result, "ST_Area(ST_Transform(geom, 4326)::geography), name"
        )
        assert area == pytest.approx(31_416, rel=0.002)
        assert name == "f1"
        assert result.srid == srid
        assert result.geom_type == "MultiPolygon"

    def test_buffer_of_selected_features(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector("POINT(0 0)", "POINT(1000 0)", "POINT(1010 0)")
        selected = dataclasses.replace(layer, fids=(2, 3))
        result = tools.buffer(selected, distance=10, dissolve=True, context=context)
        assert read_rows(workspace, result, "ST_NumGeometries(geom)") == [(1,)]

    def test_batch_and_pipe(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        pipe = tools.buffer.step(distance=10) | tools.centroids.step()
        results = run_batch(
            pipe,
            expand(layer=[make_vector("POINT(5 5)"), make_vector("POINT(7 7)")]),
            workers=2,
            context=context,
        )
        assert [r.error for r in results] == [None, None]
        xs = [
            read_rows(workspace, r.outputs["result"], "ST_X(ST_GeometryN(geom, 1))")
            for r in results
        ]
        assert xs == [[(pytest.approx(5),)], [(pytest.approx(7),)]]
