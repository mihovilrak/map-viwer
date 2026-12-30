"""Integration: the workspace of the tools, and the tools, in PostGIS."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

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

    @pytest.mark.parametrize(
        ("expression", "message"),
        [
            ("1e308::float8 * 10", "too large to calculate with"),
            ("2147483647 + 1", "too large to calculate with"),
            ("1 / 0", "divides by zero"),
            ("date '2026-01-01' + interval '300000 years'", "years 1 to 9999"),
            ("regexp_replace('a', '(', '')", "not a valid regular expression: paren"),
            ("ST_GeomFromText('POINT(')", "not a valid geometry"),
            (
                "ST_Transform('SRID=4326;POINT(0 99)'::geometry, 3857)",
                "outside of the area",
            ),
            ("ST_GeoHash('POINT(999 0)'::geometry)", "outside of the area"),
            (
                "ST_Union('POLYGON((0 0,9 9,9 0,0 9,0 0))'::geometry,"
                " 'POLYGON((1 0,8 0,8 7,1 0))'::geometry, 0.1)",
                "Fix geometries",
            ),
        ],
    )
    def test_messages_for_users(
        self, workspace: Workspace, expression: str, message: str
    ) -> None:
        query: Any = f"SELECT {expression} AS x"
        with pytest.raises(ToolError, match=message):
            workspace.create_table(sql.SQL(query))

    def test_dates_that_python_cannot_read(self, workspace: Workspace) -> None:
        with (
            pytest.raises(ToolError, match="years 1 to 9999"),
            workspace.connection() as conn,
        ):
            conn.execute("SELECT timestamp '10000-01-01'").fetchall()

    def test_infinite_coordinates_are_refused(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        with pytest.raises(ToolError, match="too large"):
            tools.affine_transform(make_vector("POINT(9 9)"), a=1e308, context=context)

    def test_lost_heights_are_in_the_log(
        self, workspace: Workspace, context: RunContext
    ) -> None:
        layer = workspace.create_vector(
            sql.SQL(
                "SELECT 'SRID=3765;POINT(0 0)'::geometry AS geom"
                " UNION ALL SELECT 'SRID=3765;POINT Z (1 1 5)'::geometry"
            ),
            srid=3765,
            context=context,
        )
        assert read_rows(workspace, layer, "ST_NDims(geom)") == [(2,), (2,)]
        assert "Heights" in context.entries[-1].message

    @pytest.mark.parametrize(
        ("shapes", "expected"),
        [
            # An unknown height is found between its neighbours.
            (
                ["LINESTRING Z (0 0 1, 1 0 NaN, 4 0 5)"],
                ["LINESTRING Z (0 0 1,1 0 2,4 0 5)"],
            ),
            (["POINT ZM (1 1 5 6)"], ["POINT ZM (1 1 5 6)"]),
            # A feature without any height: all are left out.
            (["POINT Z (1 1 NaN)", "POINT Z (2 2 3)"], ["POINT(1 1)", "POINT(2 2)"]),
        ],
    )
    def test_unknown_heights(
        self,
        workspace: Workspace,
        context: RunContext,
        shapes: list[str],
        expected: list[str],
    ) -> None:
        layer = workspace.create_vector(
            sql.SQL(
                "SELECT ST_GeomFromText(w, 3765) AS geom, i AS n"
                " FROM unnest(%(shapes)s::text[]) WITH ORDINALITY AS s(w, i)"
            ),
            {"shapes": shapes},
            srid=3765,
            context=context,
        )
        rows = read_rows(workspace, layer, "ST_AsText(ST_GeometryN(geom, 1))")
        assert [row[0] for row in rows] == expected

    def test_message_of_a_program(
        self, workspace: Workspace, context: RunContext
    ) -> None:
        with pytest.raises(
            ToolError, match=r"^GDAL stopped with an error \(gdalinfo\)"
        ):
            workspace.run_program(["gdalinfo", "/no such file"], context)
        with pytest.raises(ToolError, match="cannot write files of the type Nope"):
            workspace.run_program(
                ["gdal_translate", "-of", "Nope", "/dev/null", "/dev/null"], context
            )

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
