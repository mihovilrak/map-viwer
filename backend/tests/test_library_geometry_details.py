"""Integration: spikes, empty shapes, parts, labels and coordinates."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library.geometry_details import expected_area, without_spikes
from mapviewer.postgis import Workspace

from conftest import approx, read_rows

library.load()

MakeVector = Callable[..., Vector]

# A square with a spike of 20 m that is 0.4 m wide, and a notch like it.
SPIKE = "POLYGON((0 0,10 0,10 4.8,30 5,10 5.2,10 10,0 10,0 0))"
NOTCH = "POLYGON((0 0,30 0,30 4.8,10 5,30 5.2,30 10,0 10,0 0))"
SHARP = 2 * math.degrees(math.atan2(0.2, 20))


# --- spikes


@pytest.mark.integration
def test_check_small_angles(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        SPIKE,
        NOTCH,
        "MULTILINESTRING((90 0,99 0),(0 0,50 0,20 0.5))",
        "POLYGON((0 0,30 0,30 30,0 30,0 0),(5 5,25 5,5 5.2,5 5))",
    )
    result = tools.check_small_angles(layer, context=context)
    columns = "feature_id, problem, part, ring, vertex, angle, ST_AsText(geom)"
    assert read_rows(workspace, result, columns) == approx(
        [
            (1, "Spike", 1, 1, 4, SHARP, "MULTIPOINT((30 5))"),
            (2, "Narrow notch", 1, 1, 4, SHARP, "MULTIPOINT((10 5))"),
            (
                *(3, "Line turns back", 2, None, 2),
                *(math.degrees(math.atan2(0.5, 30)), "MULTIPOINT((50 0))"),
            ),
            (
                *(4, "Narrow notch", 1, 2, 2),
                *(math.degrees(math.atan2(0.2, 20)), "MULTIPOINT((25 5))"),
            ),
        ]
    )
    strict = tools.check_small_angles(layer, angle=1, context=context)
    assert read_rows(workspace, strict, "feature_id") == [(3,), (4,)]


@pytest.mark.integration
def test_remove_spikes(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        SPIKE,
        NOTCH,
        "MULTILINESTRING((90 0,99 0),(0 0,50 0,20 0.5))",
        "POLYGON((0 0,30 0,30 30,0 30,0 0),(5 5,25 5,5 5.2,5 5))",
        "POLYGON((0 0,30 0,0 0.1,0 0))",  # nothing but a spike
        "GEOMETRYCOLLECTION(POINT(3 3),LINESTRING(0 0,9 9))",
    )
    result = tools.remove_spikes(layer, context=context)
    assert read_rows(workspace, result, "name, ST_AsText(geom)") == [
        ("f1", "POLYGON((0 0,10 0,10 4.8,10 5.2,10 10,0 10,0 0))"),
        ("f2", "POLYGON((0 0,30 0,30 4.8,30 5.2,30 10,0 10,0 0))"),
        ("f3", "MULTILINESTRING((90 0,99 0),(0 0,20 0.5))"),
        ("f4", "POLYGON((0 0,30 0,30 30,0 30,0 0))"),
        ("f6", "GEOMETRYCOLLECTION(POINT(3 3),LINESTRING(0 0,9 9))"),
    ]
    left = tools.check_small_angles(result, context=context)
    assert read_rows(workspace, left, "fid") == []
    same = tools.remove_spikes(layer, angle=0.1, context=context)
    points = "ST_NPoints(geom)"
    assert read_rows(workspace, same, points) == read_rows(workspace, layer, points)


def test_without_spikes() -> None:
    def left(
        *places: tuple[float, float], angle: float = 5, closed: bool = True
    ) -> Any:
        return without_spikes(np.array(places, float), angle, closed).tolist()

    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert left(*square) == [0, 1, 2, 3]
    # A spike on a spike: when the tip is gone, the next vertex turns back too.
    double = (*square[:2], (10, 5), (30, 5), (20, 5.1), (10, 5.2), *square[2:])
    assert left(*double) == [0, 1, 2, 5, 6, 7]
    # The first vertex of a ring can be one, too.
    assert left((-90, 0.1), (0, 0), (10, 0), (10, 10), (0, 10), (0, 0.2)) == [
        1,
        2,
        3,
        4,
        5,
    ]
    # A line keeps its ends, whatever its shape is.
    assert left((0, 0), (50, 0), (0, 0.1), closed=False) == [0, 2]
    assert left((0, 0), (5, 0), (5, 0), (9, 0), closed=False) == [0, 1, 3]
    # Exactly back is an angle of 0, which is not less than 0.
    assert left((0, 0), (50, 0), (20, 0), closed=False, angle=0) == [0, 1, 2]


@pytest.mark.integration
def test_spikes_in_degrees(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """At 60 degrees north a triangle looks twice as wide in degrees as it is."""
    layer = make_vector("LINESTRING(16 60,16.01 60.1,16.02 60)", srid=4326)
    # 557 m to each side and 11.1 km high: 2 * atan(0.05) = 5.7 degrees
    for angle, count in ((5.4, 3), (6.0, 2)):
        result = tools.remove_spikes(layer, angle=angle, context=context)
        assert read_rows(workspace, result, "ST_NPoints(geom)") == [(count,)]
        found = tools.check_small_angles(layer, angle=angle, context=context)
        assert len(read_rows(workspace, found, "fid")) == 3 - count


# --- polygons and parts


@pytest.mark.integration
def test_check_degenerate_polygons(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "POLYGON((0 0,50 0,90 0,0 0))",
        "POLYGON((5 5,5 5,5 5,5 5))",
        "POLYGON((0 0,9 0,9 0.001,0 0))",  # thin, but it has an area
        "MULTIPOLYGON(((0 0,9 0,9 9,0 0)),((20 0,90 0,90 90,20 0),"
        "(70 10,80 20,75 15,70 10)))",
        "POLYGON((500000.1 5000000.1,500010.2 5000020.3,500020.3 5000040.5,"
        "500000.1 5000000.1))",
        "POINT(0 0)",
    )
    result = tools.check_degenerate_polygons(layer, context=context)
    columns = "feature_id, problem, part, ring, ST_AsText(geom)"
    assert read_rows(workspace, result, columns) == [
        (1, "Polygon without area", 1, 1, "MULTIPOINT((0 0))"),
        (2, "Polygon without area", 1, 1, "MULTIPOINT((5 5))"),
        (4, "Hole without area", 2, 2, "MULTIPOINT((70 10))"),
        (5, "Polygon without area", 1, 1, "MULTIPOINT((500000.1 5000000.1))"),
    ]


@pytest.mark.integration
def test_check_multipart_features(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "POINT(0 0)", "MULTIPOINT((0 0),(1 1))", "MULTIPOINT((0 0),(1 1),(2 2))"
    )
    result = tools.check_multipart_features(layer, context=context)
    columns = "feature_id, problem, parts, ST_NumGeometries(geom)"
    assert read_rows(workspace, result, columns) == [
        (2, "Has 2 parts", 2, 2),
        (3, "Has 3 parts", 3, 3),
    ]
    many = tools.check_multipart_features(layer, minimum_parts=3, context=context)
    assert read_rows(workspace, many, "feature_id") == [(3,)]


@pytest.mark.integration
def test_check_polygon_has_one_label_point(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    def box(x: int) -> str:
        return f"POLYGON(({x} 0,{x + 10} 0,{x + 10} 10,{x} 10,{x} 0))"

    layer = make_vector(box(0), box(10), box(20), box(30), "LINESTRING(0 0,1 1)")
    # one in the first; two in the second, of which one on the border to the third
    points = make_vector("POINT(5 5)", "MULTIPOINT((15 5),(20 5))", "POINT(500 5)")
    result = tools.check_polygon_has_one_label_point(layer, points, context=context)
    columns = "feature_id, problem, points, ST_XMin(geom)"
    assert read_rows(workspace, result, columns) == [
        (2, "2 points", 2, 10),
        (4, "No point", 0, 30),
    ]


# --- coordinates


@pytest.mark.integration
def test_check_coordinates_in_range(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """EPSG:3765 is made for Croatia: about 200 to 850 km and 4600 to 5170 km."""
    layer = make_vector(
        "POINT(460000 5074000)",
        "POINT(46000 5074000)",
        "LINESTRING(460000 5074000,4600000 507400)",
        "POINT(5074000 460000)",
    )
    result = tools.check_coordinates_in_range(layer, context=context)
    columns = "feature_id, problem, x_minimum, y_minimum, x_maximum, y_maximum"
    assert read_rows(workspace, result, columns) == [
        (2, "too far west", 46000, 5074000, 46000, 5074000),
        (3, "too far east and too far south", 460000, 507400, 4600000, 5074000),
        (4, "too far east and too far south", 5074000, 460000, 5074000, 460000),
    ]


@pytest.mark.integration
def test_check_coordinates_in_an_extent(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """The extent is that of the map; 16 to 17 and 45 to 46 degrees."""
    extent = (1781111.85, 5621521.49, 1892431.34, 5780349.22)
    layer = make_vector(
        *("POINT(16.5 45.5)", "POINT(15.99 45.5)", "POINT(16.5 46.01)"), srid=4326
    )
    result = tools.check_coordinates_in_range(layer, extent=extent, context=context)
    assert read_rows(workspace, result, "feature_id, problem") == [
        (2, "too far west"),
        (3, "too far north"),
    ]
    whole = tools.check_coordinates_in_range(layer, context=context)
    assert read_rows(workspace, whole, "fid") == []
    assert context.entries[-1].message == "No problems found"


def test_expected_area() -> None:
    assert expected_area(4326, None) == (-180, -90, 180, 90)
    assert expected_area(3857, (1, 2, 3, 4)) == (1, 2, 3, 4)
    west, south, east, north = expected_area(3765, None)
    assert 150_000 < west < 300_000 < 700_000 < east < 900_000
    assert 4_500_000 < south < 4_700_000 < 5_100_000 < north < 5_200_000
    # The system of Fiji lies on both sides of the date line.
    west, _, east, _ = expected_area(3460, None)
    assert west < 2_000_000 < east


@pytest.mark.integration
def test_wrong_use(make_vector: MakeVector, context: RunContext) -> None:
    dot, line = make_vector("POINT(0 0)"), make_vector("LINESTRING(0 0,1 1)")
    for tool in ("check_small_angles", "remove_spikes"):
        with pytest.raises(ToolError, match="not a line or a polygon layer"):
            tools[tool](dot, context=context)
    with pytest.raises(ToolError, match="expected polygons"):
        tools.check_degenerate_polygons(line, context=context)
    with pytest.raises(ToolError, match="expected polygons"):
        tools.check_polygon_has_one_label_point(line, dot, context=context)
    square = make_vector("POLYGON((0 0,9 0,9 9,0 0))")
    with pytest.raises(ToolError, match="expected points"):
        tools.check_polygon_has_one_label_point(square, line, context=context)
    with pytest.raises(ToolError, match="at least 2"):
        tools.check_multipart_features(dot, minimum_parts=1, context=context)
