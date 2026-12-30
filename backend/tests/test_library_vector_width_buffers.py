"""Integration: buffers of lines whose width changes along the line."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]


def tapered(length: float, r1: float, r2: float) -> float:
    """Return the area around two circles: two trapezoids and two sectors."""
    lean = math.asin((r2 - r1) / length)
    sides = (r1 + r2) * length * math.cos(lean)
    return sides + r1**2 * (math.pi / 2 - lean) + r2**2 * (math.pi / 2 + lean)


@pytest.mark.parametrize(
    ("tool", "shape", "settings", "area"),
    [
        (
            "tapered_buffer",
            "LINESTRING(0 0,100 0)",
            {"start_width": 10, "end_width": 40},
            tapered(100, 5, 20),
        ),
        (
            "tapered_buffer",
            "LINESTRING(0 0,100 0)",
            {"start_width": 40, "end_width": 10},
            tapered(100, 5, 20),
        ),
        ("tapered_buffer", "LINESTRING(0 0,100 0)", {}, tapered(100, 0, 5)),
        # a vertex in the middle changes nothing
        ("tapered_buffer", "LINESTRING(0 0,30 0,100 0)", {}, tapered(100, 0, 5)),
        # each part starts again
        (
            "tapered_buffer",
            "MULTILINESTRING((0 0,100 0),(0 50,100 50))",
            {},
            2 * tapered(100, 0, 5),
        ),
        (
            "variable_width_buffer_by_m",
            "LINESTRING M (0 0 10,100 0 40)",
            {},
            tapered(100, 5, 20),
        ),
        (
            "variable_width_buffer_by_m",
            "LINESTRING ZM (0 0 7 1,100 0 7 4)",
            {"factor": 10},
            tapered(100, 5, 20),
        ),
        # wide in the middle, pointed at both ends; less than zero is zero
        (
            "variable_width_buffer_by_m",
            "LINESTRING M (0 0 -9,100 0 20,200 0 0)",
            {},
            2 * tapered(100, 0, 10) - math.pi * 10**2,  # both have the disc
        ),
    ],
)
def test_area(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    tool: str,
    shape: str,
    settings: dict[str, Any],
    area: float,
) -> None:
    layer = make_vector(shape)
    result = tools[tool](layer, segments=50, context=context, **settings)
    columns = "fid, name, ST_Area(geom), ST_IsValid(geom), ST_NDims(geom)"
    [(fid, name, found, valid, dimensions)] = read_rows(workspace, result, columns)
    assert (fid, name, valid, dimensions) == (1, "f1", True, 2)
    assert found == pytest.approx(area, rel=1e-3)
    assert result.geom_type == "MultiPolygon"


def test_width_along_a_bent_line(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """The width follows the length along the line, not the straight distance."""
    layer = make_vector("LINESTRING(0 0,100 0,100 100)")
    result = tools.tapered_buffer(
        layer, start_width=0, end_width=40, segments=50, context=context
    )
    across = "ST_Length(ST_Intersection(geom, ST_SetSRID('{}'::geometry, 3765)))"
    [(first, second)] = read_rows(
        workspace,
        result,
        ", ".join(
            across.format(line)
            for line in ("LINESTRING(50 -90,50 90)", "LINESTRING(10 50,190 50)")
        ),
    )
    # The sides lean, so a cut at a right angle to the line is a little longer.
    lean = 1 / math.cos(math.asin(0.1))
    assert first == pytest.approx(10 * lean, rel=2e-3)
    assert second == pytest.approx(30 * lean, rel=2e-3)


def test_segments(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("LINESTRING(0 0,100 0)")
    counts = []
    for segments in (1, 8):
        result = tools.tapered_buffer(
            layer, start_width=10, end_width=10, segments=segments, context=context
        )
        counts += read_rows(workspace, result, "ST_NPoints(geom)")
    # Half a circle at both ends, and the first vertex again.
    assert counts == [(7,), (35,)]


@pytest.mark.parametrize("srid", [4326, 3857])
def test_widths_are_true_metres(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, srid: int
) -> None:
    flat = make_vector("LINESTRING M (500000 5000000 10,500100 5000000 40)")
    layer = workspace.create_vector(
        sql.SQL("SELECT ST_Transform(geom, {}) AS geom FROM {}").format(
            sql.Literal(srid), workspace.relation(flat)
        ),
        srid=srid,
    )
    for result in (
        tools.variable_width_buffer_by_m(layer, segments=50, context=context),
        tools.tapered_buffer(
            layer, start_width=10, end_width=40, segments=50, context=context
        ),
    ):
        globe = "ST_Area(ST_Transform(geom, 4326)::geography)"
        [(area,)] = read_rows(workspace, result, globe)
        assert area == pytest.approx(tapered(100, 5, 20), rel=2e-3)


def test_lines_without_an_area_are_left_out(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "LINESTRING M (0 0 0,9 0 -5)",
        "LINESTRING M (0 0 2,9 0 2)",
        "GEOMETRYCOLLECTION M (POINT M (50 50 9),LINESTRING M (0 0 2,9 0 2))",
    )
    result = tools.variable_width_buffer_by_m(layer, context=context)
    rows = read_rows(workspace, result, "name, ST_XMax(geom)")
    assert [name for name, _ in rows] == ["f2", "f3"]
    assert rows[1][1] == pytest.approx(10)
    # A line that stays at one place has no length to change the width along.
    dot = tools.tapered_buffer(make_vector("LINESTRING(1 1,1 1)"), context=context)
    assert read_rows(workspace, dot, "fid") == []


@pytest.mark.parametrize(
    ("tool", "shape", "settings", "message"),
    [
        ("tapered_buffer", "POINT(1 1)", {}, "not a line layer"),
        (
            "tapered_buffer",
            "LINESTRING(0 0,1 1)",
            {"start_width": 0, "end_width": 0},
            "Enter a width",
        ),
        ("tapered_buffer", "LINESTRING(0 0,1 1)", {"end_width": -1}, "at least 0"),
        ("variable_width_buffer_by_m", "LINESTRING(0 0,1 1)", {}, "no M values"),
        ("variable_width_buffer_by_m", "POINT M (0 0 1)", {}, "not a line layer"),
    ],
)
def test_wrong_use(
    make_vector: MakeVector,
    context: RunContext,
    tool: str,
    shape: str,
    settings: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ToolError, match=message):
        tools[tool](make_vector(shape), context=context, **settings)
