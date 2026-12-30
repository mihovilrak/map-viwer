"""Integration: union, intersection and difference of solids, checked by volume."""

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
from mapviewer.library import _solid_overlay as so
from mapviewer.library import _solids as solids
from mapviewer.library.solids import block, hull
from mapviewer.postgis import Workspace
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection
from test_library_solids import LEVEL, X, Y

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
Box = tuple[float, float, float, float, float, float]


def box(
    west: float, south: float, low: float, east: float, north: float, high: float
) -> list[solids.Face]:
    """Return an upright block between two corners."""
    corners = [
        (west, south),
        (east, south),
        (east, north),
        (west, north),
        (west, south),
    ]
    return block([np.array([(x, y, 0) for x, y in corners], float)], low, high)


def overlay(
    ws: Workspace, one: list[solids.Face], two: list[solids.Face], kind: Any
) -> tuple[float, float]:
    """Return volume and surface of a result, which has to be closed."""
    faces = so.combine(ws, so.Solid.of(ws, one, "A"), so.Solid.of(ws, two, "B"), kind)
    if not faces:
        return 0, 0
    assert solids.open_edges(faces) == 0
    area = sum(float(np.linalg.norm(solids.face_vector(face))) for face in faces)
    return solids.signed_volume(faces), area


UNIT = box(0, 0, 0, 2, 2, 2)


@pytest.mark.parametrize(
    ("other", "shared", "surfaces"),
    [
        # In a corner: 1 of 8. Surfaces of the union, the shared part, the difference.
        (box(1, 1, 1, 3, 3, 3), 1, (24 + 24 - 6, 6, 24)),
        # The same faces on two sides, half of the block.
        (box(1, 0, 0, 3, 2, 2), 4, (2 * (6 + 6 + 4), 16, 16)),
        # A side in common, or a part of it.
        (box(2, 0, 0, 4, 2, 2), 0, (40, 0, 24)),
        (box(2, 0.5, 0.5, 3, 1.5, 1.5), 0, (24 + 4, 0, 24)),
        # Inside, with and without a face in common.
        (box(0.5, 0.5, 0.5, 1.5, 1.5, 1.5), 1, (24, 6, 30)),
        (box(0.5, 0.5, 1, 1.5, 1.5, 2), 1, (24, 6, 24 + 4)),
        # The same solid, and one through the middle.
        (UNIT, 8, (24, 24, 0)),
        (box(0.5, 0.5, -1, 1.5, 1.5, 3), 2, (24 + 8, 10, 24 - 2 + 8)),
        # Apart, and with a common edge or corner only.
        (box(5, 5, 5, 6, 6, 6), 0, (30, 0, 24)),
        (box(2, 2, 0, 3, 3, 2), 0, (24 + 10, 0, 24)),
        (box(2, 2, 2, 3, 3, 3), 0, (30, 0, 24)),
    ],
)
def test_blocks(
    workspace: Workspace,
    other: list[solids.Face],
    shared: float,
    surfaces: tuple[float, float, float],
) -> None:
    size = solids.signed_volume(other)
    volumes = (8 + size - shared, shared, 8 - shared)
    kinds = ("union", "intersection", "difference")
    for kind, volume, area in zip(kinds, volumes, surfaces, strict=True):
        found = overlay(workspace, UNIT, other, kind)
        assert found == (pytest.approx(volume, abs=1e-9), pytest.approx(area, abs=1e-9))


def turned(faces: list[solids.Face], rng: Any) -> list[solids.Face]:
    """Turn a solid at random and move it a little."""
    turn, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(turn) < 0:
        turn = -turn
    middle = np.mean([face[0][0] for face in faces], axis=0)
    move = middle + rng.normal(scale=0.5, size=3)
    return [[(ring - middle) @ turn + move for ring in face] for face in faces]


def shared_volume(one: list[solids.Face], two: list[solids.Face]) -> float:
    """Return the common volume of two solids without dents, from their planes."""
    planes = []
    for face in (*one, *two):
        normal = solids.face_vector(face)
        normal = normal / np.linalg.norm(normal)
        planes.append([*normal, -normal @ face[0][0]])
    # The middle of the largest ball that fits in.
    rows = np.array(planes)
    ball = linprog(
        [0, 0, 0, -1],
        A_ub=np.column_stack([rows[:, :3], np.ones(len(rows))]),
        b_ub=-rows[:, 3],
        bounds=[(None, None)] * 3 + [(0, None)],
    )
    found = HalfspaceIntersection(rows, ball.x[:3])
    return float(ConvexHull(found.intersections).volume)


@pytest.mark.parametrize("seed", range(12))
def test_solids_at_any_angle(workspace: Workspace, seed: int) -> None:
    rng = np.random.default_rng(seed)
    one = turned(box(0, 0, 0, 4, 5, 6), rng)
    two = turned(box(1, 2, 2, 9, 4, 4), rng)
    if seed % 2:
        ball = rng.normal(size=(30, 3))
        found = hull(3 * ball / np.linalg.norm(ball, axis=1)[:, None] + (2, 2, 3))
        assert found is not None
        two = found
    shared = shared_volume(one, two)
    size = solids.signed_volume(two)
    assert shared > 0.1
    for kind, volume in (
        ("union", 120 + size - shared),
        ("intersection", shared),
        ("difference", 120 - shared),
    ):
        assert overlay(workspace, one, two, kind)[0] == pytest.approx(volume, rel=1e-7)


@pytest.mark.parametrize("seed", range(8))
def test_common_faces_at_any_angle(workspace: Workspace, seed: int) -> None:
    """Blocks with sides in one plane, turned together, so that nothing is exact."""
    rng = np.random.default_rng(seed)
    turn, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(turn) < 0:
        turn = -turn
    other = ((1, 0, 0, 3, 2, 2), (2, 0, 0, 4, 2, 2), (0.5, 0, 0.5, 1.5, 2, 2))[seed % 3]
    move = rng.uniform(-50, 50, 3)
    one, two = (
        [[ring @ turn + move for ring in face] for face in faces]
        for faces in (UNIT, box(*other))
    )
    shared = (4, 0, 3)[seed % 3]
    size = solids.signed_volume(two)
    for kind, volume in (
        ("union", 8 + size - shared),
        ("intersection", shared),
        ("difference", 8 - shared),
    ):
        found, _ = overlay(workspace, one, two, kind)
        assert found == pytest.approx(volume, rel=1e-5)


def test_shapes_with_holes(workspace: Workspace) -> None:
    """A tower with a yard, cut by a slab that is in the yard as well."""

    def ring(low: float, high: float) -> np.ndarray:
        corners = [(low, low), (high, low), (high, high), (low, high), (low, low)]
        return np.array([(x, y, 0) for x, y in corners], float)

    tower = block([ring(0, 10), ring(3, 7)], 0, 10)
    slab = box(-1, 4, 2, 11, 6, 5)
    # The slab is 2 m wide and 3 m high, and goes through 10 m less the yard of 4 m.
    shared = 6 * 2 * 3
    whole, own = 84 * 10, 12 * 2 * 3
    assert overlay(workspace, tower, slab, "intersection")[0] == pytest.approx(shared)
    assert overlay(workspace, tower, slab, "union")[0] == pytest.approx(
        whole + own - shared
    )
    assert overlay(workspace, tower, slab, "difference")[0] == pytest.approx(
        whole - shared
    )


def test_many_steps_in_a_row(workspace: Workspace) -> None:
    """Cutting 27 small blocks out of a large one, some with common faces."""
    solid = so.Solid.of(workspace, box(0, 0, 0, 9, 9, 9), "A")
    for x, y, z in itertools.product((0, 3, 7), repeat=3):
        part = so.Solid.of(workspace, box(x, y, z, x + 2, y + 2, z + 2), "B")
        solid = so.Solid.of(
            workspace, so.combine(workspace, solid, part, "difference"), "A"
        )
    assert solids.signed_volume(solid.faces) == pytest.approx(9**3 - 27 * 8)
    assert solids.open_edges(solid.faces) == 0


def test_inside_or_outside() -> None:
    faces = box(0, 0, 0, 1, 1, 1)
    triangles = np.concatenate(
        [[[f[0][0], f[0][1], f[0][2]], [f[0][0], f[0][2], f[0][3]]] for f in faces]
    )
    places = np.array(
        [(0.5, 0.5, 0.5), (0.999, 0.001, 0.3), (1.001, 0.5, 0.5), (9, 9, 9)]
    )
    np.testing.assert_allclose(so.winding(places, triangles), [1, 1, 0, 0], atol=1e-9)


# --- the tools


def solid_text(faces: list[solids.Face]) -> str:
    parts = [
        "("
        + ",".join(
            f"({','.join(f'{X + x} {Y + y} {z}' for x, y, z in ring.tolist())})"
            for ring in face
        )
        + ")"
        for face in faces
    ]
    return f"MULTIPOLYGON Z({','.join(parts)})"


@pytest.fixture
def layers(make_vector: MakeVector) -> tuple[Vector, Vector]:
    """Two blocks next to each other and one far away; and two that lie over them."""
    one = make_vector(
        solid_text(box(0, 0, 0, 10, 10, 10)),
        solid_text(box(10, 0, 0, 20, 10, 5)),
        solid_text(box(100, 0, 0, 110, 10, 10)),
        LEVEL,
    )
    two = make_vector(
        solid_text(box(5, 0, 4, 15, 10, 6)), solid_text(box(99, -1, -1, 111, 11, 11))
    )
    return one, two


def volumes(
    context: RunContext, ws: Workspace, layer: Vector, columns: str
) -> list[tuple[Any, ...]]:
    return read_rows(ws, tools.volume(layer, context=context), f"{columns}, volume")


def test_intersection(
    layers: tuple[Vector, Vector], context: RunContext, workspace: Workspace
) -> None:
    result = tools["3d_intersection"](*layers, context=context)
    assert volumes(context, workspace, result, "name, overlay_name") == approx(
        [("f1", "f1", 5 * 10 * 2), ("f2", "f1", 5 * 10 * 1), ("f3", "f2", 1000)]
    )
    assert "1 features are no closed solids" in log(context)
    one, _ = layers
    pair = dataclasses.replace(one, fids=(1, 2))
    with pytest.raises(ToolError, match="No solids overlap"):
        tools["3d_intersection"](pair, pair, context=context)


def test_overlaps_within_a_layer(
    make_vector: MakeVector, context: RunContext, workspace: Workspace
) -> None:
    layer = make_vector(*(solid_text(box(i, 0, 0, i + 2, 1, 1)) for i in (0, 1, 2, 9)))
    result = tools["3d_intersection"](layer, layer, context=context)
    assert volumes(context, workspace, result, "name, overlay_name") == approx(
        [("f1", "f2", 1), ("f2", "f3", 1)]
    )


def test_difference(
    layers: tuple[Vector, Vector], context: RunContext, workspace: Workspace
) -> None:
    result = tools["3d_difference"](*layers, context=context)
    assert volumes(context, workspace, result, "name, value") == approx(
        [("f1", 1, 900), ("f2", 2, 450)]
    )
    assert "Nothing is left of 1 features" in log(context)
    one, two = layers
    with pytest.raises(ToolError, match="Nothing is left"):
        tools["3d_difference"](
            dataclasses.replace(one, fids=(3,)), two, context=context
        )
    with pytest.raises(ToolError, match="two different layers"):
        tools["3d_difference"](one, one, context=context)


def test_union(
    layers: tuple[Vector, Vector], context: RunContext, workspace: Workspace
) -> None:
    one, two = layers
    alone = tools["3d_union"](one, context=context)
    assert volumes(context, workspace, alone, "count") == approx([(2, 1500), (1, 1000)])
    # The wall between both blocks is gone: 5 m by 10 m, on both sides.
    area = tools["3d_area"](alone, context=context)
    assert (
        read_rows(workspace, area, "area_3d")[0] == approx([(600 + 400 - 2 * 50,)])[0]
    )
    both = tools["3d_union"](one, two, context=context)
    assert volumes(context, workspace, both, "count") == approx(
        [(3, 1500 + 200 - 150), (2, 12**3)]
    )
    assert "5 solids were joined to 2" in log(context)


def test_union_in_any_order(
    make_vector: MakeVector, context: RunContext, workspace: Workspace
) -> None:
    """A chain whose middle comes last, and a block at a corner of another one."""
    layer = make_vector(
        solid_text(box(0, 0, 0, 1, 1, 1)),
        solid_text(box(2, 0, 0, 3, 1, 1)),
        solid_text(box(1, 1, 1, 2, 2, 2)),
        solid_text(box(1, 0, 0, 2, 1, 1)),
        solid_text(box(1.5, 5, 0, 1.6, 6, 1)),
    )
    result = tools["3d_union"](layer, context=context)
    assert volumes(context, workspace, result, "count") == approx([(4, 4), (1, 0.1)])


def test_in_degrees(
    layers: tuple[Vector, Vector], context: RunContext, workspace: Workspace
) -> None:
    one, _ = layers
    degrees = [tools.reproject_vector(v, crs=4326, context=context) for v in layers]
    result = tools["3d_difference"](*degrees, context=context)
    assert result.srid == 4326
    found = [row[1] for row in volumes(context, workspace, result, "name")]
    # Common faces are not quite in one plane after the conversion.
    assert found == pytest.approx([900, 450], rel=2e-3)
    mixed = tools["3d_intersection"](one, degrees[1], context=context)
    total = sum(row[1] for row in volumes(context, workspace, mixed, "name"))
    assert total == pytest.approx(1150, rel=2e-3)


def test_no_solids(make_vector: MakeVector, context: RunContext) -> None:
    flat = make_vector(
        LEVEL, solid_text([[ring * (1, 1, 0) for ring in f] for f in UNIT])
    )
    for tool in ("3d_union", "3d_intersection"):
        with pytest.raises(ToolError, match="has no closed solids"):
            tools[tool](flat, make_vector(LEVEL), context=context)
    assert math.isclose(solids.signed_volume(UNIT), 8)
