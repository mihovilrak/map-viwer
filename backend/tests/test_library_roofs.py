"""Hipped roofs, checked with another way to calculate their height."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import rasterio.features
from image_files import log
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library import solids as solid_tools
from mapviewer.library._roofs import hipped_roof
from mapviewer.library._solid_overlay import _inside
from mapviewer.postgis import Workspace
from test_library_solids import ANGLE, SQUARE, YARD, X, Y, polygon, ring

from conftest import approx, read_rows

library.load()

MakeVector = Callable[..., Vector]


def closed(*corners: tuple[float, float]) -> np.ndarray:
    return np.array([*corners, corners[0]], float)


def plan_area(face: np.ndarray) -> float:
    x, y = face[:, 0], face[:, 1]
    return float((x[:-1] * y[1:] - x[1:] * y[:-1]).sum()) / 2


def height_at(faces: list[np.ndarray], x: float, y: float) -> float:
    """Return the height of a roof at a place that is not on an edge."""
    for face in faces:
        moved = face - face[0]
        normal = np.cross(moved[:-1], moved[1:]).sum(axis=0)
        flat = face * (1, 1, 0)
        if _inside([flat], np.array([0, 0, 1.0]), np.array([x, y, 0])):
            away = np.array([x, y]) - face[0, :2]
            return float(face[0, 2] - normal[:2] @ away / normal[2])
    raise AssertionError((x, y))


def check(rings: list[np.ndarray], faces: list[np.ndarray] | None) -> list[np.ndarray]:
    """Check what holds for all roofs: flat sides of 45 degrees that cover all."""
    assert faces is not None
    whole = sum(plan_area(ring) for ring in rings)
    assert sum(plan_area(face) for face in faces) == pytest.approx(whole)
    for face in faces:
        moved = face - face[0]
        normal = np.cross(moved[:-1], moved[1:]).sum(axis=0)
        normal = normal / np.linalg.norm(normal)
        np.testing.assert_allclose(moved @ normal, 0, atol=1e-6)
        assert normal[2] == pytest.approx(math.sqrt(0.5))
    return faces


def test_shapes_by_hand() -> None:
    long = [closed((0, 0), (10, 0), (10, 6), (0, 6))]
    faces = check(long, hipped_roof(long))
    assert len(faces) == 4
    ridge = {tuple(p) for face in faces for p in face.round(9).tolist() if p[2] > 0}
    assert ridge == {(3, 3, 3), (7, 3, 3)}
    tent = [closed((0, 0), (4, 0), (4, 4), (0, 4))]
    faces = check(tent, hipped_roof(tent))
    assert [len(face) for face in faces] == [4] * 4
    # The ridge is at the middle of the circle inside of a triangle: 3, 4 and 5 m.
    three = [closed((0, 0), (4, 0), (0, 3))]
    faces = check(three, hipped_roof(three))
    top = max((tuple(p) for face in faces for p in face.tolist()), key=lambda p: p[2])
    assert top == pytest.approx((1, 1, 1))


def test_needless_corners() -> None:
    """Points on straight edges and points that repeat change nothing."""
    rings = [closed((0, 0), (3, 0), (3, 0), (7, 0), (10, 0), (10, 6), (0, 6))]
    faces = check(rings, hipped_roof(rings))
    assert len(faces) == 4
    assert hipped_roof([closed((0, 0), (1, 0), (2, 0))]) is None


def shape_of_squares(seed: int) -> tuple[np.ndarray, list[np.ndarray]] | None:
    """Return a random shape of unit squares and its rings; it can have yards."""
    rng = np.random.default_rng(seed)
    mask = np.zeros((16, 16), bool)
    for _ in range(6):
        r, c = rng.integers(1, 9, 2)
        h, w = rng.integers(2, 7, 2)
        mask[r : r + h, c : c + w] = True
    if seed % 2:
        r, c = rng.integers(4, 8, 2)
        mask[r : r + 2, c : c + 1 + seed % 3] = False
    corners = mask[:-1, :-1].astype(int) + mask[1:, 1:] - mask[:-1, 1:] - mask[1:, :-1]
    shapes = list(rasterio.features.shapes(mask.astype("uint8"), mask=mask))
    if len(shapes) != 1 or (np.abs(corners) == 2).any():
        return None  # several shapes, or two parts that touch at a corner
    rings = []
    for number, points in enumerate(shapes[0][0]["coordinates"]):
        found = np.array(points, float)
        if (plan_area(found) > 0) != (number == 0):
            found = found[::-1]
        rings.append(found)
    return mask, rings


@pytest.mark.parametrize("seed", range(60))
def test_shapes_with_right_angles(seed: int) -> None:
    """The height is the half size of the largest square around a place that fits in."""
    made = shape_of_squares(seed)
    if made is None:
        return
    mask, rings = made
    faces = check(rings, hipped_roof(rings))
    row, column = np.nonzero(~np.pad(mask, 4))
    rng = np.random.default_rng(seed)
    for x, y in rng.uniform(0, 16, (60, 2)).tolist():
        if not mask[int(y), int(x)]:
            continue
        across = np.maximum(np.maximum(column - 4 - x, x - (column - 3)), 0)
        down = np.maximum(np.maximum(row - 4 - y, y - (row - 3)), 0)
        expected = float(np.maximum(across, down).min())
        assert height_at(faces, x, y) == pytest.approx(expected, abs=1e-6), (x, y)


@pytest.mark.parametrize("seed", range(40))
def test_shapes_with_any_angle(seed: int) -> None:
    """Stars with random corners, some with a hole in the middle."""
    rng = np.random.default_rng(seed)
    turn = np.sort(rng.uniform(0, math.tau, rng.integers(4, 14)))
    if np.diff(turn, append=turn[0] + math.tau).max() > 2.5:
        return
    size = rng.uniform(5, 20, len(turn))
    rings = [closed(*zip(size * np.cos(turn), size * np.sin(turn), strict=True))]
    if seed % 3 == 0:
        rings.append(closed((0.5, 0.2), (-0.1, 0.7), (-0.4, -0.5)))
        rings[-1] = rings[-1] if plan_area(rings[-1]) < 0 else rings[-1][::-1]
    faces = check(rings, hipped_roof(rings))
    # Near the outline, the height is the distance to it.
    a, b = rings[0][0], rings[0][1]
    way = (b - a) / np.linalg.norm(b - a)
    x, y = (a + b) / 2 + 1e-3 * np.array([-way[1], way[0]])
    assert height_at(faces, x, y) == pytest.approx(1e-3, rel=1e-3)


@pytest.mark.parametrize("error", [1e-9, 1e-7, 1e-5, 1e-3])
def test_right_angles_that_are_not_exact(error: float) -> None:
    """Several edges vanish at nearly the same time."""
    rng = np.random.default_rng(1)
    for seed in range(0, 40, 4):
        made = shape_of_squares(seed)
        if made is None:
            continue
        rings = []
        for corners in made[1]:
            moved = corners[:-1] + rng.normal(0, error, (len(corners) - 1, 2))
            rings.append(np.concatenate([moved, moved[:1]]))
        faces, exact = hipped_roof(rings), hipped_roof(made[1])
        assert faces is not None
        assert exact is not None
        tops = [max(face[:, 2].max() for face in f) for f in (faces, exact)]
        assert tops[0] == pytest.approx(tops[1], abs=10 * error)


# --- the tool


@pytest.mark.integration
class TestExtrudeWithRoof:
    COLUMNS = "name, volume, roof_height, ST_ZMin(geom), ST_ZMax(geom)"

    def test_known_volumes(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        layer = make_vector(SQUARE, polygon(ring((0, 0), (10, 0), (10, 6), (0, 6))))
        result = tools.extrude_with_roof(layer, height=5, slope=45, context=context)
        rows = read_rows(workspace, tools.volume(result, context=context), self.COLUMNS)
        # A pyramid; and a ridge of 4 m between two halves of a pyramid.
        assert rows == approx(
            [
                ("f1", 500 + 100 * 5 / 3, 5, 0, 10),
                ("f2", 300 + 36 * 3 / 3 + 4 * 6 * 3 / 2, 3, 0, 8),
            ]
        )
        area = read_rows(
            workspace, tools["3d_area"](result, context=context), "area_3d"
        )
        assert area[0] == approx([(100 + 200 + 100 * math.sqrt(2),)])[0]

    def test_settings(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        layer = make_vector(ANGLE, YARD)
        result = tools.extrude_with_roof(
            layer,
            height_field="value",
            base=100,
            slope=math.degrees(math.atan(0.5)),
            context=context,
        )
        measured = tools.volume(result, context=context)
        rows = read_rows(workspace, measured, self.COLUMNS)
        # Wings of 5 m on each side of the ridge, and of 2 m: the yard leaves 4 m in the
        # north, and 3 m elsewhere.
        assert [row[2:] for row in rows] == approx([(2.5, 100, 103.5), (1, 100, 103)])
        assert all(row[1] is not None for row in rows)
        base = tools.extrude_with_roof(layer, base_field="value", context=context)
        assert read_rows(workspace, base, "ST_ZMin(geom)") == [(1,), (2,)]

    def test_outlines_without_a_roof(
        self,
        make_vector: MakeVector,
        context: RunContext,
        workspace: Workspace,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(solid_tools, "hipped_roof", lambda _rings: None)
        layer = make_vector(SQUARE)
        result = tools.extrude_with_roof(layer, context=context)
        rows = read_rows(workspace, tools.volume(result, context=context), self.COLUMNS)
        assert rows == approx([("f1", 1000, 0, 0, 10)])
        assert "1 outlines are too complicated" in log(context)
        for height in (0, -5):
            with pytest.raises(ToolError, match="No polygon has a height"):
                tools.extrude_with_roof(layer, height=height, context=context)

    def test_in_degrees(
        self, make_vector: MakeVector, context: RunContext, workspace: Workspace
    ) -> None:
        """Corners are no longer exactly at right angles."""
        layer = make_vector(ANGLE, YARD, SQUARE)
        found: list[Any] = []
        for data in (layer, tools.reproject_vector(layer, crs=4326, context=context)):
            result = tools.extrude_with_roof(data, slope=30, context=context)
            found.append(
                read_rows(
                    workspace,
                    tools.volume(result, context=context),
                    "volume, roof_height",
                )
            )
        np.testing.assert_allclose(found[0], found[1], rtol=2e-3)
        assert "too complicated" not in log(context)
        assert (X, Y) == (500_000, 5_000_000)
