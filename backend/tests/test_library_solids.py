"""Integration: blocks, surfaces and solids, checked with shapes of known size."""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from image_files import log
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library import _solids as solids
from mapviewer.library.solids import block, hull
from mapviewer.postgis import Workspace

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
X, Y = 500_000, 5_000_000
Corners = list[tuple[float, float, float]]


def ring(*corners: tuple[float, ...]) -> str:
    """Return a closed ring, seen from a corner of the area."""
    return (
        "("
        + ",".join(
            " ".join(map(repr, (X + c[0], Y + c[1], *map(float, c[2:]))))
            for c in (*corners, corners[0])
        )
        + ")"
    )


def polygon(*rings: str) -> str:
    return f"POLYGON({','.join(rings)})"


def surface(*faces: str) -> str:
    """Return several faces, each with one ring, as one feature."""
    return f"MULTIPOLYGON Z({','.join(f'({face})' for face in faces)})"


SQUARE = polygon(ring((0, 0), (10, 0), (10, 10), (0, 10)))
LEVEL = polygon(ring((0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)))
"""The same, with heights."""
YARD = polygon(
    ring((0, 0), (10, 0), (10, 10), (0, 10)), ring((3, 3), (7, 3), (7, 6), (3, 6))
)
ANGLE = polygon(ring((0, 0), (30, 0), (30, 10), (10, 10), (10, 30), (0, 30)))
SHED = polygon(ring((0, 0, 0), (10, 0, 0), (10, 10, 10), (0, 10, 10)))
"""A roof of 45 degrees."""
WALL = polygon(
    ring((0, 0, 0), (6, 8, 0), (6, 8, 5), (0, 0, 5)),
    ring((1.5, 2, 1), (3, 4, 1), (3, 4, 3), (1.5, 2, 3)),
)
"""An upright wall of 10 by 5 m with a window of 2.5 by 2 m."""


def pyramid(turned: tuple[int, ...] = (), missing: int | None = None) -> str:
    """Return a pyramid of 10 by 10 by 6 m, with some faces turned."""
    a, b, c, d = (0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)
    top = (5, 5, 6)
    faces: list[tuple[Any, ...]] = [(a, d, c, b)]
    faces += [(p, q, top) for p, q in itertools.pairwise((a, b, c, d, a))]
    return surface(
        *(
            ring(*(face[::-1] if number in turned else face))
            for number, face in enumerate(faces)
            if number != missing
        )
    )


def box(low: float, high: float, bottom: float, top: float) -> list[solids.Face]:
    """Return an upright block with a square plan."""
    corners = [(low, low), (high, low), (high, high), (low, high), (low, low)]
    outline = np.array([(x, y, 0) for x, y in corners], float)
    return block([outline], bottom, top)


# --- the calculations


def test_a_block_fits_together() -> None:
    outline = [np.array([(0, 0, 9), (0, 5, 9), (4, 5, 9), (4, 0, 9), (0, 0, 9.0)])]
    outline.append(np.array([(1, 1, 9), (2, 1, 9), (2, 2, 9), (1, 1, 9.0)]))
    faces = block(outline, 2, 5)
    assert len(faces) == 2 + 4 + 3
    assert solids.open_edges(faces) == 0
    assert solids.signed_volume(faces) == pytest.approx((20 - 0.5) * 3)
    assert solids.open_edges(faces[1:]) == 7


def test_hollow_spaces_are_kept() -> None:
    """A box in a box whose faces look into the hollow space."""
    outer, inner = box(0, 10, 0, 10), box(2, 5, 1, 4)
    hollow = [face[0][::-1] for face in inner]
    faces = [*outer, *([ring] for ring in hollow)]
    found = solids.as_solid(faces)
    assert found is not None
    assert solids.signed_volume(found) == pytest.approx(1000 - 27)
    # Everything turned inside out is the same solid.
    turned = [[ring[::-1] for ring in face] for face in faces]
    found = solids.as_solid(turned)
    assert found is not None
    assert solids.signed_volume(found) == pytest.approx(1000 - 27)


def test_solids_that_touch() -> None:
    """Four faces meet at an edge; two boxes that touch are still closed."""
    faces = [*box(0, 1, 0, 1), *box(1, 3, 0, 1)]
    found = solids.as_solid(faces)
    assert found is not None
    assert solids.signed_volume(found) == pytest.approx(1 + 4)


def test_deviation_from_a_plane() -> None:
    """One corner of a square is raised: all are a quarter of it from the plane."""
    flat = np.array([(0, 0, 0), (9, 0, 0), (9, 9, 0), (0, 9, 0), (0, 0, 0)], float)
    assert solids.deviation([flat]) == 0
    bent = flat.copy()
    bent[2, 2] = 0.04
    assert solids.deviation([bent]) == pytest.approx(0.01, rel=1e-4)
    assert solids.deviation([flat[[0, 1, 2, 0]]]) == 0


def test_hull_of_a_box_and_of_a_ball() -> None:
    rng = np.random.default_rng(1)
    corners = np.array(list(itertools.product((0, 2), (0, 3), (1e6, 1e6 + 4))), float)
    inside = rng.uniform((0, 0, 1e6), (2, 3, 1e6 + 4), (50, 3))
    faces = hull(np.concatenate([corners, inside, corners]))
    assert faces is not None
    assert len(faces) == 12
    assert solids.open_edges(faces) == 0
    assert solids.signed_volume(faces) == pytest.approx(24)
    assert hull(corners[corners[:, 0] == 0]) is None
    assert hull(corners[:3]) is None
    ball = rng.normal(size=(4000, 3))
    ball *= 5 / np.linalg.norm(ball, axis=1)[:, None]
    faces = hull(ball)
    assert faces is not None
    volume = solids.signed_volume(faces)
    assert volume == pytest.approx(4 / 3 * math.pi * 125, rel=0.01)


# --- blocks


class TestExtrude:
    def test_known_volumes(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        layer = make_vector(SQUARE, YARD, ANGLE)
        blocks = tools.extrude(layer, height=6, context=context)
        assert blocks.geom_type == "MultiPolygon"
        rows = read_rows(
            workspace,
            tools.volume(tools["3d_area"](blocks, context=context), context=context),
            "name, volume, area_3d, ST_ZMin(geom), ST_ZMax(geom),"
            " ST_NumGeometries(geom)",
        )
        assert rows == approx(
            [
                ("f1", 600, 2 * 100 + 40 * 6, 0, 6, 6),
                ("f2", 88 * 6, 2 * 88 + (40 + 14) * 6, 0, 6, 10),
                ("f3", 500 * 6, 2 * 500 + 120 * 6, 0, 6, 8),
            ]
        )

    def test_heights_from_fields(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        layer = make_vector(SQUARE, SQUARE, SQUARE)
        table = tools.field_calculator(
            layer,
            field_name="top",
            expression="value * 2 - 4",
            context=context,
        )
        result = tools.extrude(
            table, height_field="top", base_field="value", context=context
        )
        # -2 goes down from 1; 0 has no block; 2 goes up from 3.
        assert read_rows(workspace, result, "value, ST_ZMin(geom), ST_ZMax(geom)") == [
            (1, -1, 1),
            (3, 3, 5),
        ]
        assert "1 polygons without a height" in log(context)
        rows = read_rows(workspace, tools.volume(result, context=context), "volume")
        assert rows == approx([(200,), (200,)])
        result = tools.extrude(table, height=-3, base=7, context=context)
        assert read_rows(workspace, result, "ST_ZMin(geom), ST_ZMax(geom)")[0] == (4, 7)

    def test_begins_at_the_height_of_the_polygon(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        layer = make_vector(polygon(ring((0, 0, 50), (9, 0, 52), (9, 9, 51))))
        result = tools.extrude(layer, context=context)
        assert read_rows(workspace, result, "ST_ZMin(geom), ST_ZMax(geom)") == [
            (50, 60)
        ]

    def test_in_degrees_and_with_odd_input(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        crossed = polygon(ring((0, 0), (10, 10), (10, 0), (0, 10)))
        parts = SQUARE.replace("POLYGON", "MULTIPOLYGON(") + ")"
        layer = make_vector(crossed, parts, "POLYGON EMPTY", f"POINT({X} {Y})")
        for given in (
            layer,
            tools.reproject_vector(layer, crs=4326, context=context),
        ):
            result = tools.volume(
                tools.extrude(given, height=2, context=context), context=context
            )
            assert result.srid == given.srid
            rows = read_rows(workspace, result, "name, volume")
            assert rows == [
                ("f1", pytest.approx(100, rel=1e-3)),
                ("f2", pytest.approx(200, rel=1e-3)),
            ]

    def test_wrong_use(self, make_vector: MakeVector, context: RunContext) -> None:
        with pytest.raises(ToolError, match="expected polygons"):
            tools.extrude(make_vector(f"POINT({X} {Y})"), context=context)
        with pytest.raises(ToolError, match="No polygon has a height"):
            tools.extrude(make_vector(SQUARE), height_field="name", context=context)
        with pytest.raises(ToolError, match="No polygon has a height"):
            tools.extrude(make_vector(SQUARE), height=0, context=context)


# --- measures


def test_area_in_space(
    make_vector: MakeVector, context: RunContext, workspace: Workspace
) -> None:
    layer = make_vector(SHED, WALL)
    flat = make_vector(YARD)
    result = tools["3d_area"](layer, context=context)
    assert read_rows(workspace, result, "area_3d") == approx(
        [(100 * math.sqrt(2),), (45,)]
    )
    assert read_rows(
        workspace, tools["3d_area"](flat, context=context), "area_3d, value"
    ) == approx([(88, 1)])
    bent = make_vector(polygon(ring((0, 0, 0), (10, 0, 0), (10, 10, 10), (0, 10, 0))))
    [(area,)] = read_rows(workspace, tools["3d_area"](bent, context=context), "area_3d")
    # Two triangles with a common edge; which one depends on the division.
    one = 50 * math.sqrt(1) + 50 * math.sqrt(1 + 2)
    other = 2 * 50 * math.sqrt(2)
    assert area == pytest.approx(one) or area == pytest.approx(other)


def test_volume(
    make_vector: MakeVector, context: RunContext, workspace: Workspace
) -> None:
    layer = make_vector(
        pyramid(),
        pyramid(turned=(0, 2)),
        pyramid(turned=(0, 1, 2, 3, 4)),
        pyramid(missing=0),
        LEVEL,
    )
    result = tools.volume(layer, context=context)
    assert read_rows(workspace, result, "volume") == [
        *[(pytest.approx(200),)] * 3,
        (None,),
        (None,),
    ]
    assert "2 features are no closed solids" in log(context)


def test_make_solid(
    make_vector: MakeVector, context: RunContext, workspace: Workspace
) -> None:
    layer = make_vector(pyramid(turned=(0, 3)), pyramid(missing=2), LEVEL)
    result = tools.make_solid(layer, context=context)
    assert read_rows(workspace, result, "closed, open_edges, value") == [
        (True, 0, 1),
        (False, 3, 2),
        (False, 4, 3),
    ]
    assert "1 of 3 features are closed solids" in log(context)
    [body, *_] = solids.read_bodies(workspace, result, layer.srid)
    middle = np.array([X + 5, Y + 5, 2.0])
    for face in body.faces:
        looks = solids.face_vector(face)
        assert looks @ (face[0][0] - middle) > 0


def test_check_planar(
    make_vector: MakeVector, context: RunContext, workspace: Workspace
) -> None:
    bent = polygon(ring((0, 0, 0), (10, 0, 0), (10, 10, 0.2), (0, 10, 0)))
    layer = make_vector(SHED, WALL, bent, LEVEL, pyramid())
    result = tools.check_planar(layer, context=context)
    rows = read_rows(workspace, result, "planar, deviation")
    assert [row[0] for row in rows] == [True, True, False, True, True]
    assert rows[2][1] == pytest.approx(0.05, rel=1e-3)
    loose = tools.check_planar(layer, tolerance=0.06, context=context)
    assert read_rows(workspace, loose, "planar")[2] == (True,)
    strict = tools.check_planar(layer, tolerance=0, context=context)
    assert read_rows(workspace, strict, "planar")[0] == (True,)


# --- triangles


@pytest.mark.parametrize(
    ("shape", "count", "area"),
    [
        (SQUARE, 2, 100),
        (YARD, 8, 88),
        (ANGLE, 4, 500),
        (SHED, 2, 100 * math.sqrt(2)),
        (WALL, 8, 45),
        (pyramid(), 6, 100 + 4 * 5 * math.hypot(5, 6)),
    ],
)
def test_triangles(
    make_vector: MakeVector,
    context: RunContext,
    workspace: Workspace,
    shape: str,
    count: int,
    area: float,
) -> None:
    layer = make_vector(shape)
    separate = "one feature for each triangle"
    result = tools.triangulate_surface(layer, output=separate, context=context)
    rows = read_rows(
        workspace, result, "triangle_area, ST_NPoints(geom), name, ST_3DPerimeter(geom)"
    )
    assert len(rows) == count
    assert sum(row[0] for row in rows) == pytest.approx(area)
    assert {row[1:3] for row in rows} == {(4, "f1")}
    together = tools.triangulate_surface(layer, context=context)
    assert read_rows(workspace, together, "ST_NumGeometries(geom)") == [(count,)]
    # They look to the same side as before.
    [before] = solids.read_bodies(workspace, layer, layer.srid)
    [after] = solids.read_bodies(workspace, together, layer.srid)
    sides = [
        np.sum([solids.face_vector(face) for face in body.faces], axis=0)
        for body in (before, after)
    ]
    np.testing.assert_allclose(sides[0], sides[1], atol=1e-6)


def test_faces_that_cannot_be_divided(
    make_vector: MakeVector, context: RunContext
) -> None:
    crossed = polygon(ring((0, 0, 0), (10, 0, 0), (10, 0, 5), (4, 0, -5), (0, 0, 8)))
    with pytest.raises(ToolError, match="Feature 1 has a face that crosses itself"):
        tools.triangulate_surface(make_vector(crossed), context=context)


# --- hull


def test_hulls(
    make_vector: MakeVector, context: RunContext, workspace: Workspace
) -> None:
    corners = [(0, 0, 0), (6, 0, 0), (0, 6, 0), (0, 0, 6), (1, 1, 1)]
    points = "MULTIPOINT Z(" + ring(*corners)[1:]
    line = f"LINESTRING Z{ring((0, 0, 0), (6, 0, 0), (0, 6, 0))}"
    layer = make_vector(points, line, pyramid())
    result = tools["3d_convex_hull"](layer, context=context)
    result = tools.volume(result, context=context)
    # A corner of a cube: 6³ / 6.
    assert read_rows(workspace, result, "name, volume") == approx(
        [("f1", 36), ("f3", 200)]
    )
    assert "1 features were left out" in log(context)
    whole = tools["3d_convex_hull"](layer, whole_layer=True, context=context)
    whole = tools.volume(whole, context=context)
    [(count, volume)] = read_rows(workspace, whole, "count, volume")
    assert count == 3
    assert volume > 200
    flat = dataclasses.replace(layer, fids=(2,))
    for settings in ({}, {"whole_layer": True}):
        with pytest.raises(ToolError, match="not all in one plane"):
            tools["3d_convex_hull"](flat, context=context, **settings)
