"""Integration: the overlay tools, with areas and lengths that add up."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]


def box(x: int, y: int, width: int, height: int) -> str:
    """Rectangle as WKT."""
    right, top = x + width, y + height
    return f"POLYGON(({x} {y}, {right} {y}, {right} {top}, {x} {top}, {x} {y}))"


def areas(ws: Workspace, layer: Vector) -> list[float]:
    return sorted(row[0] for row in read_rows(ws, layer, "ST_Area(geom)"))


SQUARE = box(0, 0, 10, 10)
WITH_HOLE = "POLYGON((0 0,10 0,10 10,0 10,0 0),(2 2,4 2,4 4,2 4,2 2))"
# Two overlapping rectangles that cover the right half of the square twice in
# part, and reach 5 units out of it.
OVERLAPPING = (box(5, 0, 10, 6), box(5, 4, 10, 6))


class TestCut:
    def test_clip_counts_overlapping_overlays_once(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(SQUARE, box(20, 20, 2, 2))
        result = tools.clip(layer, make_vector(*OVERLAPPING), context=context)
        assert read_rows(workspace, result, "fid, name, ST_Area(geom)") == [
            (1, "f1", pytest.approx(50))
        ]
        assert result.geom_type == "MultiPolygon"
        assert result.srid == layer.srid

    def test_clip_leaves_out_what_only_touches(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(
            box(10, 0, 5, 5), "LINESTRING(-5 5, 5 5)", "POINT(1 1)", "POINT(50 1)"
        )
        result = tools.clip(layer, make_vector(SQUARE), context=context)
        rows = read_rows(workspace, result, "name, GeometryType(geom), ST_Length(geom)")
        assert [(name, kind.removeprefix("MULTI")) for name, kind, _ in rows] == [
            ("f2", "LINESTRING"),
            ("f3", "POINT"),
        ]
        assert rows[0][2] == pytest.approx(5)

    def test_clip_with_another_coordinate_system(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector("POINT(459000 5074000)", "POINT(300000 5000000)")
        overlay = make_vector("POLYGON((15 45,17 45,17 47,15 47,15 45))", srid=4326)
        result = tools.clip(layer, overlay, context=context)
        assert read_rows(workspace, result, "name") == [("f1",)]
        assert result.srid == 3765

    def test_clip_uses_only_selected_features(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(SQUARE, box(2, 2, 4, 4))
        overlay = make_vector(box(0, 0, 5, 10), box(5, 0, 5, 10))
        result = tools.clip(
            dataclasses.replace(layer, fids=(2,)),
            dataclasses.replace(overlay, fids=(1,)),
            context=context,
        )
        assert read_rows(workspace, result, "fid, ST_Area(geom)") == [
            (2, pytest.approx(12))
        ]

    def test_overlay_has_to_be_polygons(
        self, make_vector: MakeVector, context: RunContext
    ) -> None:
        with pytest.raises(ToolError, match="expected polygons"):
            tools.clip(make_vector(SQUARE), make_vector("POINT(1 1)"), context=context)

    def test_invalid_overlay_is_repaired(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        bow_tie = make_vector("POLYGON((0 0, 10 10, 10 0, 0 10, 0 0))")
        result = tools.clip(make_vector(SQUARE), bow_tie, context=context)
        assert areas(workspace, result) == [pytest.approx(50)]
        assert any("repaired" in entry.message for entry in context.entries)

    def test_nothing_inside(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        result = tools.clip(
            make_vector(SQUARE), make_vector(box(50, 50, 1, 1)), context=context
        )
        assert read_rows(workspace, result, "fid") == []

    def test_clip_by_extent(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(SQUARE, box(20, 0, 5, 5), srid=3857)
        result = tools.clip_by_extent(layer, extent=(-90, 2, 4, 90), context=context)
        assert read_rows(workspace, result, "fid, ST_Area(geom)") == [
            (1, pytest.approx(32))
        ]
        with pytest.raises(ToolError, match="no features"):
            tools.clip_by_extent(layer, extent=(90, 90, 99, 99), context=context)

    def test_clip_by_extent_in_another_system(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector("LINESTRING(10 45, 20 45)", srid=4326)
        world = 20_037_508.0
        result = tools.clip_by_extent(
            layer, extent=(1_669_792.36, -world, world, world), context=context
        )
        [(start, end)] = read_rows(workspace, result, "ST_XMin(geom), ST_XMax(geom)")
        assert (start, end) == (pytest.approx(15, abs=1e-6), pytest.approx(20))

    def test_difference(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(WITH_HOLE, box(20, 0, 3, 3), box(6, 1, 2, 2))
        result = tools.difference(layer, make_vector(*OVERLAPPING), context=context)
        assert read_rows(workspace, result, "fid, name, ST_Area(geom)") == [
            (1, "f1", pytest.approx(46)),
            (2, "f2", pytest.approx(9)),
        ]

    def test_multiple_difference(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layers = [make_vector(SQUARE), make_vector(box(0, 0, 5, 5))]
        layers.append(make_vector(box(0, 5, 10, 5)))
        result = tools.multiple_difference(layers, context=context)
        assert areas(workspace, result) == [pytest.approx(25)]
        with pytest.raises(ToolError, match="at least two"):
            tools.multiple_difference(layers[:1], context=context)

    def test_erase_inside_buffer(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(box(-10, -10, 20, 20), box(50, 50, 1, 1))
        result = tools.erase_inside_buffer(
            layer, make_vector("POINT(0 0)"), distance=5, context=context
        )
        rows = read_rows(workspace, result, "fid, ST_Area(geom)")
        assert rows[0] == (1, pytest.approx(400 - 3.1416 * 25, rel=0.02))
        assert rows[1] == (2, pytest.approx(1))

    def test_erase_measures_in_metres(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector("LINESTRING(16 45, 16.1 45)", srid=4326)
        near = make_vector("POINT(16 45)", srid=4326)
        result = tools.erase_inside_buffer(layer, near, distance=1000, context=context)
        [(length,)] = read_rows(workspace, result, "ST_Length(geom::geography)")
        [(whole,)] = read_rows(workspace, layer, "ST_Length(geom::geography)")
        assert whole - length == pytest.approx(1000, abs=5)


class TestCombine:
    def test_intersection_has_a_feature_for_each_pair(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        result = tools.intersection(
            make_vector(SQUARE, box(-5, 0, 5, 5)),
            make_vector(*OVERLAPPING),
            context=context,
        )
        rows = read_rows(workspace, result, "name, name_2, value_2, ST_Area(geom)")
        assert sorted(rows) == [
            ("f1", "f1", 1.0, pytest.approx(30)),
            ("f1", "f2", 2.0, pytest.approx(30)),
        ]

    def test_intersection_of_lines_and_polygons(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        lines = make_vector("LINESTRING(5 5, 25 5)")
        for pair in ((lines, make_vector(SQUARE)), (make_vector(SQUARE), lines)):
            result = tools.intersection(*pair, context=context)
            assert result.geom_type == "MultiLineString"
            assert read_rows(workspace, result, "ST_Length(geom)") == [
                (pytest.approx(5),)
            ]

    def test_union_adds_up(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(SQUARE)
        result = tools.union(layer, make_vector(*OVERLAPPING), context=context)
        rows = read_rows(workspace, result, "name, name_2, ST_Area(geom)")
        assert sorted(rows, key=str) == [
            ("f1", "f1", pytest.approx(30)),
            ("f1", "f2", pytest.approx(30)),
            ("f1", None, pytest.approx(50)),
            (None, "f1", pytest.approx(30)),
            (None, "f2", pytest.approx(30)),
        ]

    def test_identity(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        result = tools.identity(
            make_vector(SQUARE), make_vector(box(5, 0, 10, 10)), context=context
        )
        rows = read_rows(workspace, result, "name, name_2, ST_Area(geom)")
        assert sorted(rows, key=str) == [
            ("f1", "f1", pytest.approx(50)),
            ("f1", None, pytest.approx(50)),
        ]

    def test_symmetrical_difference(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        result = tools.symmetrical_difference(
            make_vector(SQUARE), make_vector(box(5, 0, 10, 10)), context=context
        )
        rows = read_rows(workspace, result, "name, name_2, ST_Area(geom)")
        assert sorted(rows, key=str) == [
            ("f1", None, pytest.approx(50)),
            (None, "f1", pytest.approx(50)),
        ]

    def test_update_combines_fields(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        result = tools.update(
            make_vector(SQUARE), make_vector(box(5, 0, 10, 10)), context=context
        )
        assert [c.name for c in workspace.columns(result)] == ["name", "value"]
        assert areas(workspace, result) == [pytest.approx(50), pytest.approx(100)]

    def test_several_layers(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layers = [make_vector(box(x, 0, 10, 10)) for x in (0, 2, 4)]
        shared = tools.multiple_intersection(layers, context=context)
        assert read_rows(workspace, shared, "name, name_2, name_3, ST_Area(geom)") == [
            ("f1", "f1", "f1", pytest.approx(60))
        ]
        everything = tools.multiple_union(layers, context=context)
        assert areas(workspace, everything) == [
            pytest.approx(v) for v in (20,) * 4 + (60,)
        ]


class TestSplit:
    def test_polygons_and_lines(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        blade = make_vector("LINESTRING(3 -5, 3 15)")
        polygons = tools.split_with_lines(
            make_vector(SQUARE, box(20, 0, 2, 2)), blade, context=context
        )
        assert areas(workspace, polygons) == [pytest.approx(v) for v in (4, 30, 70)]
        lines = tools.split_with_lines(
            make_vector("LINESTRING(0 0, 10 0)"), blade, context=context
        )
        rows = read_rows(workspace, lines, "ST_Length(geom), name")
        assert sorted(rows) == [(pytest.approx(3), "f1"), (pytest.approx(7), "f1")]

    def test_line_crossed_twice_and_shared(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        # Shared from 4 to 6, and crossed at 8.
        result = tools.split_with_lines(
            make_vector("LINESTRING(0 0, 10 0)", "LINESTRING(0 50, 10 50)"),
            make_vector("LINESTRING(4 0, 6 0)", "LINESTRING(8 -1, 8 1)"),
            context=context,
        )
        lengths = sorted(read_rows(workspace, result, "name, ST_Length(geom)"))
        assert lengths == [
            *(("f1", pytest.approx(v)) for v in (2, 2, 2, 4)),
            ("f2", pytest.approx(10)),
        ]

    def test_line_along_the_cutting_line(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        result = tools.split_with_lines(
            make_vector("LINESTRING(0 0, 10 0)"),
            make_vector("LINESTRING(4 0, 6 0)"),
            context=context,
        )
        lengths = read_rows(workspace, result, "ST_Length(geom)")
        assert sorted(lengths) == [(pytest.approx(v),) for v in (2, 4, 4)]

    def test_polygon_boundaries(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        result = tools.split_with_polygon_boundaries(
            make_vector(SQUARE), make_vector(box(2, 2, 3, 3)), context=context
        )
        assert areas(workspace, result) == [pytest.approx(9), pytest.approx(91)]

    def test_pieces_keep_the_heights_of_the_layer(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        # A slope, on which each point is as high as its x. The small square inside
        # has only corners that the layer does not have.
        slope = "POLYGON Z((0 0 0,10 0 10,10 10 10,0 10 0,0 0 0))"
        blade = make_vector("LINESTRING(4 -5, 4 15)", box(6, 4, 2, 2))
        lines = make_vector("LINESTRING(4 -5, 4 15)")
        corners = "(SELECT array_agg(DISTINCT ARRAY[ST_X(p.geom), ST_Z(p.geom)])"
        corners += " FROM ST_DumpPoints(t.geom) AS p)"
        for make in (
            lambda: tools.split_with_lines(make_vector(slope), lines, context=context),
            lambda: tools.split_with_lines(
                make_vector("LINESTRING Z(0 0 0, 10 0 10)"), lines, context=context
            ),
        ):
            rows = read_rows(workspace, make(), corners)
            assert sorted(sorted(row[0]) for row in rows) == [
                [[0, 0], [4, pytest.approx(4)]],
                [[4, pytest.approx(4)], [10, 10]],
            ]
        inside = tools.split_with_polygon_boundaries(
            make_vector(slope), blade, context=context
        )
        rows = read_rows(
            workspace, inside, "ST_Area(geom), ST_ZMin(geom), ST_NDims(geom)"
        )
        assert sorted(row[0] for row in rows) == [pytest.approx(4), pytest.approx(96)]
        assert all(0 <= row[1] <= 10 and row[2] == 3 for row in rows)
        both = tools.self_union(
            make_vector(slope, "POLYGON Z((5 0 5,15 0 15,15 10 15,5 10 5,5 0 5))"),
            context=context,
        )
        rows = read_rows(workspace, both, corners)
        assert sorted(sorted(row[0]) for row in rows) == [
            [[0, 0], [5, pytest.approx(5)]],
            [[5, pytest.approx(5)], [10, pytest.approx(10)]],
            [[5, pytest.approx(5)], [10, pytest.approx(10)]],
            [[10, pytest.approx(10)], [15, 15]],
        ]

    def test_self_union(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(SQUARE, box(6, 0, 10, 10), box(16, 0, 1, 1))
        result = tools.self_union(layer, context=context)
        rows = read_rows(workspace, result, "name, ST_Area(geom)")
        assert sorted(rows) == [
            ("f1", pytest.approx(40)),
            ("f1", pytest.approx(60)),
            ("f2", pytest.approx(40)),
            ("f2", pytest.approx(60)),
            ("f3", pytest.approx(1)),
        ]

    @pytest.mark.parametrize(
        ("wins", "expected"), [("highest", [60, 100]), ("lowest", [100, 60])]
    )
    def test_flatten(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        wins: str,
        expected: list[float],
    ) -> None:
        result = tools.flatten_overlaps_by_priority(
            make_vector(SQUARE, box(6, 0, 10, 10)),
            priority_field="value",
            wins=wins,
            context=context,
        )
        assert read_rows(workspace, result, "fid, ST_Area(geom)") == [
            (1, pytest.approx(expected[0])),
            (2, pytest.approx(expected[1])),
        ]


class TestMeasure:
    def test_line_intersections(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        lines = make_vector(
            "LINESTRING(0 5, 10 5)", "LINESTRING(3 0, 3 10)", "LINESTRING(7 0, 7 10)"
        )
        result = tools.line_intersections(lines, lines, context=context)
        rows = read_rows(
            workspace,
            result,
            "name, name_2, ST_X(ST_Centroid(geom)), ST_Y(ST_Centroid(geom))",
        )
        assert sorted(rows) == [("f1", "f2", 3.0, 5.0), ("f1", "f3", 7.0, 5.0)]

    def test_overlap_analysis(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        overlays = [
            make_vector(*OVERLAPPING, name="water"),
            make_vector(box(50, 50, 1, 1), name="50% x"),
        ]
        result = tools.overlap_analysis(make_vector(SQUARE), overlays, context=context)
        assert [c.name for c in workspace.columns(result)][2:] == [
            "water_area",
            "water_percent",
            "50% x_area",
            "50% x_percent",
        ]
        assert read_rows(workspace, result, '"water_area", "water_percent"') == [
            (pytest.approx(50), pytest.approx(50))
        ]

    def test_overlap_in_degrees_is_in_square_metres(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        square = "POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))"
        layer = make_vector(square, srid=4326)
        overlay = make_vector(square, srid=4326, name="o")
        result = tools.overlap_analysis(layer, [overlay], context=context)
        [(area, percent)] = read_rows(workspace, result, "o_area, o_percent")
        assert area == pytest.approx(12_308_778_361, rel=0.01)
        assert percent == pytest.approx(100)

    def test_tabulate_intersection(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        result = tools.tabulate_intersection(
            make_vector(SQUARE),
            make_vector(*OVERLAPPING),
            zone_field="name",
            context=context,
        )
        assert read_rows(workspace, result, "zone, class, area, percent") == [
            ("f1", 1, pytest.approx(30), pytest.approx(30)),
            ("f1", 2, pytest.approx(30), pytest.approx(30)),
        ]

    def test_areal_interpolation(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        source = make_vector(box(0, 0, 10, 10), box(10, 0, 10, 10))
        result = tools.areal_interpolation(
            make_vector(box(5, 0, 10, 10), box(90, 0, 1, 1)),
            source,
            source_fields="value",
            context=context,
        )
        assert read_rows(workspace, result, "value_2") == [
            (pytest.approx(0.5 * 1 + 0.5 * 2),),
            (None,),
        ]
