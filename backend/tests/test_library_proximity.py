"""Integration: distances, nearest features and joins by location."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library import proximity
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]


def box(x: int, y: int, width: int, height: int) -> str:
    """Rectangle as WKT."""
    right, top = x + width, y + height
    return f"POLYGON(({x} {y}, {right} {y}, {right} {top}, {x} {top}, {x} {y}))"


def points(*xy: tuple[int, int]) -> list[str]:
    return [f"POINT({x} {y})" for x, y in xy]


def near(value: float) -> Any:
    return pytest.approx(value, abs=1e-6)


def run(ws: Workspace, statement: str, layer: Vector) -> None:
    """Change a test layer; ``{}`` is its table."""
    text: Any = statement
    with ws.connection() as conn:
        conn.execute(sql.SQL(text).format(ws.relation(layer)))


class TestDistances:
    def test_nearest(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(*points((0, 0), (10, 0), (100, 0)))
        other = make_vector("LINESTRING(3 -9, 3 9)", box(10, -1, 5, 2))
        result = tools.distance_to_nearest_feature(
            layer, other, maximum_distance=50, context=context
        )
        assert read_rows(workspace, result, "name, distance, nearest_id") == [
            ("f1", near(3), 1),
            ("f2", near(0), 2),
            ("f3", None, None),
        ]

    def test_nearest_in_the_same_layer(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(*points((0, 0), (3, 4), (3, 5)))
        result = tools.distance_to_nearest_feature(layer, layer, context=context)
        assert read_rows(workspace, result, "distance, nearest_id") == [
            (near(5), 2),
            (near(1), 3),
            (near(1), 2),
        ]

    def test_missing_geometries_have_no_nearest(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        other = make_vector(*points((1, 1), (2, 2)))
        run(workspace, "UPDATE {} SET geom = NULL WHERE fid = 1", other)
        result = tools.k_nearest_neighbours(
            make_vector("POINT(1 1)"), other, context=context
        )
        assert read_rows(workspace, result, "near_id") == [(2,)]

    def test_nearest_in_metres_is_not_nearest_in_degrees(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        # At 60 degrees north, a degree of longitude is only half as long.
        layer = make_vector("POINT(10 60)", srid=4326)
        other = make_vector("POINT(10 63)", "POINT(14 60)", srid=4326)
        result = tools.distance_to_nearest_feature(layer, other, context=context)
        [(distance, nearest)] = read_rows(workspace, result, "distance, nearest_id")
        assert nearest == 2
        assert distance == pytest.approx(223_000, rel=0.005)

    def test_layers_in_different_systems(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector("POINT(16 45)", srid=4326)
        with workspace.connection() as conn:
            row = conn.execute(
                "SELECT ST_AsText(ST_Transform("
                "ST_GeomFromText('POINT(16.001 45)', 4326), 3765))"
            ).fetchone()
        assert row
        other = make_vector(row[0])
        expected = pytest.approx(78.85, abs=0.1)
        for pair in ((layer, other), (other, layer)):
            table = tools.near_table(*pair, distance=100, context=context)
            assert read_rows(workspace, table, "distance") == [(expected,)]
            table = tools.near_table(*pair, distance=70, context=context)
            assert read_rows(workspace, table, "distance") == []

    def test_k_nearest(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(*points((0, 0), (0, 9)))
        other = make_vector(*points((0, 1), (0, 3), (0, 7), (0, 90)))
        result = tools.k_nearest_neighbours(layer, other, neighbours=2, context=context)
        columns = "feature_id, near_id, rank, distance"
        assert read_rows(workspace, result, columns) == [
            (1, 1, 1, near(1)),
            (1, 2, 2, near(3)),
            (2, 3, 1, near(2)),
            (2, 2, 2, near(6)),
        ]

    def test_matrix_and_near_table(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        layer = make_vector(*points((0, 0), (0, 2), (0, 9)))
        matrix = tools.distance_matrix(layer, layer, context=context)
        rows = read_rows(workspace, matrix, "feature_id, near_id, distance")
        assert len(rows) == 6
        assert (1, 3, near(9)) in rows
        close = tools.near_table(layer, layer, distance=2, context=context)
        assert read_rows(workspace, close, "feature_id, near_id, distance") == [
            (1, 2, near(2)),
            (2, 1, near(2)),
        ]
        monkeypatch.setattr(proximity, "MAX_PAIRS", 8)
        with pytest.raises(ToolError, match="9 pairs"):
            tools.distance_matrix(layer, layer, context=context)

    @pytest.mark.parametrize(
        ("target", "bearing"),
        [
            ("POINT(0 1)", 0),
            ("POINT(1 0)", 90),
            ("POINT(0 -1)", 180),
            ("POINT(-1 0)", 270),
        ],
    )
    def test_bearing(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        target: str,
        bearing: float,
    ) -> None:
        result = tools.bearing_to_nearest_feature(
            make_vector("POINT(0 0)", srid=4326),
            make_vector(target, srid=4326),
            context=context,
        )
        [(found, distance)] = read_rows(workspace, result, "bearing, distance")
        assert (found - bearing + 180) % 360 - 180 == pytest.approx(0, abs=0.01)
        assert distance == pytest.approx(111_000, rel=0.01)


class TestConnections:
    def test_shortest_lines(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(*points((0, 0), (20, 0)))
        other = make_vector(box(4, -5, 3, 10), "POINT(20 0)")
        result = tools.shortest_lines_between_features(
            layer, other, neighbours=2, maximum_distance=18, context=context
        )
        columns = "feature_id, nearest_id, name_2, distance, ST_Length(geom)"
        # The second point touches its nearest feature, so that has no line.
        assert sorted(read_rows(workspace, result, columns)) == [
            (1, 1, "f1", near(4), near(4)),
            (2, 1, "f1", near(13), near(13)),
        ]

    def test_lines_to_nearest_hub(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        result = tools.lines_to_nearest_hub(
            make_vector(*points((0, 0), (8, 0))),
            make_vector(*points((10, 0), (0, 3))),
            context=context,
        )
        rows = read_rows(workspace, result, "name, nearest_id, distance")
        assert sorted(rows) == [("f1", 2, near(3)), ("f2", 1, near(2))]
        assert result.geom_type == "MultiLineString"

    def test_line_in_degrees_ends_at_the_hub(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        result = tools.lines_to_nearest_hub(
            make_vector("POINT(16 45)", srid=4326),
            make_vector("POINT(17 46)", srid=4326),
            context=context,
        )
        assert result.srid == 4326
        [(x, y)] = read_rows(
            workspace,
            result,
            "ST_X(ST_EndPoint((ST_Dump(geom)).geom)),"
            " ST_Y(ST_EndPoint((ST_Dump(geom)).geom))",
        )
        assert (x, y) == (near(17), near(46))

    def test_closest_points(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        result = tools.closest_points(
            make_vector("POINT(5 5)"),
            make_vector("LINESTRING(0 0, 10 0)"),
            context=context,
        )
        columns = "ST_X(ST_Centroid(geom)), ST_Y(ST_Centroid(geom)), distance"
        assert read_rows(workspace, result, columns) == [(near(5), near(0), near(5))]

    def test_hub_lines(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(*points((0, 0), (0, 5), (0, 9)))
        run(workspace, "UPDATE {} SET value = CASE WHEN fid < 3 THEN 1 END", layer)
        result = tools.hub_lines(
            layer,
            make_vector(*points((7, 0), (0, 50))),
            layer_field="value",
            hub_field="value",
            context=context,
        )
        rows = read_rows(workspace, result, "name, name_2, distance")
        assert sorted(rows) == [
            ("f1", "f1", near(7)),
            ("f2", "f1", near(74**0.5)),
        ]


class TestSnap:
    @pytest.mark.parametrize("srid", [3765, 3857, 4326])
    def test_snap_to_layer(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        srid: int,
    ) -> None:
        layer = make_vector(*points((0, 0), (40, 0)), srid=srid)
        target = make_vector("LINESTRING(1 0, 9 0)", srid=srid)
        distance = 150_000 if srid == 4326 else 2
        result = tools.snap_to_layer(layer, target, distance=distance, context=context)
        assert read_rows(workspace, result, "fid, ST_X(ST_Centroid(geom))") == [
            (1, near(1)),
            (2, near(40)),
        ]

    def test_snap_points_to_lines(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector("MULTIPOINT((2 3), (30 3))", "POINT(4 90)")
        result = tools.snap_points_to_lines(
            layer,
            make_vector("LINESTRING(0 0, 10 0)", "LINESTRING(0 10, 10 10)"),
            maximum_distance=5,
            context=context,
        )
        rows = read_rows(workspace, result, "fid, ST_AsText(geom)")
        assert [
            (fid, text.replace("(", "").replace(")", "")) for fid, text in rows
        ] == [
            (1, "MULTIPOINT2 0,30 3"),
            (2, "MULTIPOINT4 90"),
        ]


def test_service_areas_do_not_overlap(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(*points((0, 0), (10, 0), (100, 0)))
    result = tools.service_areas_by_straight_distance(
        layer, distance=8, context=context
    )
    rows = read_rows(workspace, result, "fid, ST_Area(geom), ST_XMax(geom)")
    assert [row[0] for row in rows] == [1, 2, 3]
    assert rows[0][2] == near(5)
    # A circle of 201.06 without the segment beyond the line halfway.
    assert rows[0][1] == pytest.approx(201.06 - 26.05, rel=0.01)
    assert rows[1][1] == pytest.approx(rows[0][1])
    assert rows[2][1] == pytest.approx(201.06, rel=0.01)
    alone = tools.service_areas_by_straight_distance(
        make_vector("POINT(0 0)"), distance=8, context=context
    )
    [(area,)] = read_rows(workspace, alone, "ST_Area(geom)")
    assert area == pytest.approx(201.06, rel=0.01)


class TestJoins:
    @pytest.mark.parametrize(
        ("relation", "expected"),
        [
            ("intersects", ["f1", "f2", "f3"]),
            ("contains", ["f2"]),
            ("touches", ["f1"]),
            ("overlaps", ["f3"]),
            ("within", []),
            ("equals", []),
            ("crosses", []),
        ],
    )
    def test_relations(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        relation: str,
        expected: list[str],
    ) -> None:
        other = make_vector(box(10, 0, 5, 5), box(2, 2, 2, 2), box(8, 8, 5, 5))
        result = tools.join_by_location(
            make_vector(box(0, 0, 10, 10)),
            other,
            relation=relation,
            matches="all",
            join_fields="name",
            prefix="other_",
            keep_unmatched=False,
            context=context,
        )
        assert [c.name for c in workspace.columns(result)] == [
            "name",
            "value",
            "other_name",
        ]
        rows = read_rows(workspace, result, "other_name")
        assert sorted(rows) == [(name,) for name in expected]

    def test_first_match_and_no_match(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        result = tools.join_by_location(
            make_vector(*points((1, 1), (99, 99))),
            make_vector(box(0, 0, 5, 5), box(0, 0, 9, 9)),
            context=context,
        )
        assert read_rows(workspace, result, "fid, name_2") == [(1, "f1"), (2, None)]

    def test_summary(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        polygons = make_vector(box(0, 0, 9, 9), box(50, 50, 1, 1))
        other = make_vector(*points((1, 1), (2, 2), (3, 3), (4, 4)))
        run(workspace, "UPDATE {} SET value = NULL WHERE fid = 4", other)
        result = tools.join_by_location_summary(
            polygons,
            other,
            join_fields="value, name",
            statistics="distinct, maximum",
            context=context,
        )
        columns = "count, value_distinct, value_maximum, name_distinct, name_maximum"
        assert read_rows(workspace, result, columns) == [
            (4, 3, 3.0, 4, "f4"),
            (0, 0, None, 0, None),
        ]
        result = tools.join_by_location_summary(
            polygons,
            other,
            join_fields="value",
            statistics="sum, mean, median, minimum, standard deviation",
            keep_unmatched=False,
            context=context,
        )
        columns = (
            "value_sum, value_mean, value_median, value_minimum,"
            " value_standard_deviation"
        )
        assert read_rows(workspace, result, columns) == [(6.0, 2.0, 2.0, 1.0, 1.0)]

    def test_summary_refuses_what_makes_no_sense(
        self, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector("POINT(0 0)")
        with pytest.raises(ToolError, match="does not hold numbers"):
            tools.join_by_location_summary(
                layer, layer, join_fields="name", context=context
            )
        with pytest.raises(ToolError, match="Unknown statistic"):
            tools.join_by_location_summary(
                layer, layer, statistics="mode", context=context
            )

    def test_nearest(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        result = tools.join_by_nearest(
            make_vector(*points((0, 0), (90, 0))),
            make_vector(*points((0, 1), (0, 2))),
            neighbours=2,
            maximum_distance=10,
            join_fields="name",
            context=context,
        )
        rows = read_rows(workspace, result, "name, name_2, distance")
        assert sorted(rows, key=str) == [
            ("f1", "f1", near(1)),
            ("f1", "f2", near(2)),
            ("f2", None, None),
        ]

    def test_largest_overlap(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        other = make_vector(box(-7, 0, 10, 10), box(3, 0, 10, 10), box(10, 0, 9, 9))
        layer = make_vector(box(0, 0, 10, 10), box(50, 50, 1, 1))
        result = tools.join_by_largest_overlap(layer, other, context=context)
        assert read_rows(workspace, result, "fid, name_2, overlap") == [
            (1, "f2", near(70)),
            (2, None, None),
        ]
        lines = make_vector("LINESTRING(1 5, 20 5)")
        result = tools.join_by_largest_overlap(lines, other, context=context)
        assert read_rows(workspace, result, "name_2, overlap") == [("f2", near(10))]


class TestInPolygons:
    def test_count_points(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        polygons = make_vector(box(0, 0, 5, 5), box(5, 0, 5, 5), box(50, 0, 1, 1))
        dots = make_vector(*points((1, 1), (5, 1), (6, 1), (7, 1)))
        result = tools.count_points_in_polygons(
            polygons, dots, weight_field="value", context=context
        )
        assert read_rows(workspace, result, "point_count, point_sum") == [
            (1, 1.0),
            (2, 7.0),
            (0, 0.0),
        ]

    def test_line_lengths(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        result = tools.sum_line_lengths_in_polygons(
            make_vector(box(0, 0, 5, 5), box(5, 0, 5, 5)),
            make_vector("LINESTRING(1 1, 8 1)", "LINESTRING(5 2, 9 2)"),
            context=context,
        )
        assert read_rows(workspace, result, "line_length, line_count") == [
            (near(4), 1),
            (near(7), 2),
        ]

    def test_areas(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        result = tools.sum_areas_in_polygons(
            make_vector(box(0, 0, 10, 10), box(50, 0, 1, 1)),
            make_vector(box(5, 0, 9, 6), box(5, 4, 9, 6), box(-5, 0, 5, 5)),
            context=context,
        )
        assert read_rows(workspace, result, "covered_area, area_count") == [
            (near(50), 2),
            (near(0), 0),
        ]

    @pytest.mark.parametrize(
        ("repeat", "expected"), [(False, "1 / 2"), (True, "1 / 1 / 2")]
    )
    def test_collect_values(
        self,
        workspace: Workspace,
        make_vector: MakeVector,
        context: RunContext,
        repeat: bool,
        expected: str,
    ) -> None:
        dots = make_vector(*points((1, 1), (2, 2), (3, 3), (4, 4)))
        run(
            workspace,
            "UPDATE {} SET value = CASE fid WHEN 2 THEN 2 WHEN 4 THEN NULL ELSE 1 END",
            dots,
        )
        result = tools.collect_values_in_polygons(
            make_vector(box(0, 0, 9, 9), box(50, 50, 1, 1)),
            dots,
            value_field="value",
            separator=" / ",
            repeat=repeat,
            context=context,
        )
        assert read_rows(workspace, result, "value_values") == [(expected,), (None,)]

    def test_neighbours(
        self, workspace: Workspace, make_vector: MakeVector, context: RunContext
    ) -> None:
        layer = make_vector(
            box(0, 0, 5, 5), box(5, 2, 5, 5), box(10, 7, 2, 2), box(90, 0, 1, 1)
        )
        result = tools.polygon_neighbours(layer, name_field="name", context=context)
        columns = "feature_id, neighbour_id, neighbour_name, border_length"
        assert read_rows(workspace, result, columns) == [
            (1, 2, "f2", near(3)),
            (2, 1, "f1", near(3)),
            (2, 3, "f3", near(0)),
            (3, 2, "f2", near(0)),
        ]
        result = tools.polygon_neighbours(layer, corners=False, context=context)
        assert read_rows(workspace, result, "feature_id") == [(1,), (2,)]


def test_snap_polygons_with_heights(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POLYGON Z ((0 0 1, 0 10 2, 10 10 3, 10 0 4, 0 0 1))")
    target = make_vector("POINT Z (11 11 9)")
    result = tools.snap_to_layer(layer, target, distance=2, context=context)
    assert read_rows(workspace, result, "ST_XMax(geom), ST_NDims(geom)") == [(11, 2)]
    away = make_vector("POINT(500 500)")
    result = tools.snap_to_layer(layer, away, distance=2, context=context)
    assert read_rows(workspace, result, "ST_ZMax(geom)") == [(4,)]


@pytest.mark.parametrize("srid", [4326, 3857, 3765])
def test_borders_side_by_side(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, srid: int
) -> None:
    """On the globe, PostGIS says that such polygons touch."""

    def layer(west: float, east: float, south: float, north: float) -> Vector:
        corners = ((west, south), (west, north), (east, north), (east, south))
        ring = ", ".join(f"{500_000 + x} {5_000_000 + y}" for x, y in corners)
        first = f"{500_000 + west} {5_000_000 + south}"
        plane = make_vector(f"POLYGON(({ring}, {first}))", srid=3765)
        if srid == 3765:
            return plane
        return tools.reproject_vector(plane, crs=srid, context=context)

    one, other = layer(80, 130, 20, 60), layer(131, 231, 17, 117)
    distance = pytest.approx(1, abs=0.001)
    result = tools.distance_matrix(one, other, context=context)
    assert read_rows(workspace, result, "distance") == [(distance,)]
    result = tools.distance_to_nearest_feature(one, other, context=context)
    assert read_rows(workspace, result, "distance") == [(distance,)]
    for limit, count in ((0.5, 0), (0.99, 0), (1.01, 1), (30, 1)):
        result = tools.near_table(one, other, distance=limit, context=context)
        assert len(read_rows(workspace, result, "fid")) == count
        found = tools.select_within_distance(
            one, other, distance=limit, context=context
        )
        assert len(found.fids) == count
