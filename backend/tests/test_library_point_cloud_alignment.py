"""Point clouds: fitting, comparing and unrolling."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import pytest
from cloud_files import (
    Numbers,
    coordinates,
    field,
    file_context,
    save_cloud,
    warnings_of,
)
from mapviewer import RunContext, ToolError, library, tools
from mapviewer.library import _point_clouds as pc
from mapviewer.library import _point_math as pm
from mapviewer.library import point_cloud_alignment as alignment
from mapviewer.postgis import Workspace
from psycopg import sql

library.load()

CORNER = np.array([500_000, 5_000_000, 200])
FINE: Any = {"scales": (0.0001,) * 3, "offsets": tuple(CORNER)}


@pytest.fixture
def ctx(tmp_path: Path) -> RunContext:
    """A run without a database."""
    return file_context(tmp_path)


def turned(points: Numbers, degrees: float, shift: Any, around: Any) -> Numbers:
    """Turn points around a vertical axis and move them."""
    a = math.radians(degrees)
    matrix = np.array(
        [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
    )
    return (points - around) @ matrix.T + around + shift


def house(seed: int, count: int = 4000) -> Numbers:
    """Return points on the ground, two walls and a roof; others for each seed."""
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(0, 1, (2, count))
    kind = rng.integers(0, 4, count)
    x = np.select(
        [kind == 0, kind == 1, kind == 2],
        [a * 40, 10 + a * 12, 10 + 0 * a],
        10 + a * 12,
    )
    y = np.select(
        [kind == 0, kind == 1, kind == 2], [b * 30, 8 + 0 * a, 8 + a * 9], 8 + b * 9
    )
    z = np.select([kind == 0, kind == 1, kind == 2], [0 * a, b * 6, b * 6], 6 + b * 3)
    return np.column_stack([x, y, z]) + CORNER


def move_in_log(context: RunContext) -> list[float]:
    """Return the matrix that the tool gives in its log."""
    [text] = [e.message for e in context.entries if e.message.startswith("Matrix for")]
    return [float(v) for v in text.split(": ")[1].split(",")]


# --- ICP


def test_icp_with_surfaces(ctx: RunContext, tmp_path: Path) -> None:
    """Two scans of the same house do not hit the same places."""
    middle = CORNER + np.array([16, 12, 0])
    truth = house(1)
    shift = np.array([0.8, -0.5, 0.4])
    moving = save_cloud(tmp_path / "a.laz", turned(truth, 2, shift, middle), **FINE)
    fixed = save_cloud(tmp_path / "b.laz", house(2), **FINE)
    result = tools.align_point_clouds_icp(moving, fixed, context=ctx)
    assert result.name == "a aligned.laz"
    assert np.abs(coordinates(result) - truth).max() < 0.03
    # The matrix in the log does the same.
    matrix = ", ".join(map(repr, move_in_log(ctx)))
    again = tools.transform_point_cloud(moving, matrix=matrix, context=ctx)
    np.testing.assert_allclose(coordinates(again), coordinates(result), atol=0.001)


def test_icp_with_points(ctx: RunContext, tmp_path: Path) -> None:
    """With the same points, the move is found exactly."""
    truth = np.random.default_rng(0).uniform(0, 30, (2000, 3)) + CORNER
    middle = truth.mean(axis=0)
    wrong = turned(truth, 1, [0.3, 0.2, -0.3], middle)
    fixed = save_cloud(tmp_path / "b.laz", truth, **FINE)
    moving = save_cloud(tmp_path / "a.laz", wrong, **FINE)
    result = tools.align_point_clouds_icp(moving, fixed, compare="points", context=ctx)
    np.testing.assert_allclose(coordinates(result), truth, atol=0.0002)
    text = " ".join(e.message for e in ctx.entries)
    assert "100% of the points have a partner; their distance is 0.0001 m" in text
    assert "0.300 m to the east" in text.replace("-0.300", "0.300")
    assert "turned by 1.0000 degrees" in text
    shifted = tools.align_point_clouds_icp(
        moving, fixed, compare="points", only_shift=True, context=ctx
    )
    change = coordinates(shifted) - coordinates(moving)
    assert np.ptp(change, axis=0).max() < 0.0002


def test_icp_start_and_distance(ctx: RunContext, tmp_path: Path) -> None:
    truth = house(1)
    fixed = save_cloud(tmp_path / "b.laz", truth, **FINE)
    far = save_cloud(tmp_path / "a.laz", truth + np.array([300, 40, 9]), **FINE)
    align = tools.align_point_clouds_icp
    with pytest.raises(ToolError, match="Too few points have a partner"):
        align(far, fixed, context=ctx)
    result = align(far, fixed, start="middle on middle", context=ctx)
    np.testing.assert_allclose(coordinates(result), truth, atol=0.001)
    # Only the part that both clouds have is compared.
    half = truth[truth[:, 0] < CORNER[0] + 25]
    moving = save_cloud(tmp_path / "c.laz", half + np.array([0.2, 0.1, 0.1]), **FINE)
    wide = np.vstack([truth, truth[:50] + np.array([0, 0, 2])])
    fixed = save_cloud(tmp_path / "d.laz", wide, **FINE)
    result = align(moving, fixed, maximum_distance=0.5, context=ctx)
    np.testing.assert_allclose(coordinates(result), half, atol=0.01)
    align(moving, fixed, iterations=1, context=ctx)
    assert "still moving after 1 steps" in warnings_of(ctx)


def test_icp_on_flat_ground(ctx: RunContext, tmp_path: Path) -> None:
    """A plane only says how high the cloud has to be, so nothing else changes."""
    x, y = (a.ravel() for a in np.mgrid[0:30.0, 0:30.0])
    flat = np.column_stack([x, y, 0 * x])
    fixed = save_cloud(tmp_path / "b.laz", flat)
    moving = save_cloud(tmp_path / "a.laz", flat + np.array([0.2, 0.3, 1]))
    result = tools.align_point_clouds_icp(moving, fixed, context=ctx)
    np.testing.assert_allclose(
        coordinates(result), flat + np.array([0.2, 0.3, 0]), atol=1e-6
    )


def test_clouds_in_two_systems(ctx: RunContext, tmp_path: Path) -> None:
    truth = house(1)
    x, y = pyproj.Transformer.from_crs(32633, 3765, always_xy=True).transform(
        truth[:, 0], truth[:, 1]
    )
    fixed = save_cloud(
        tmp_path / "b.laz",
        np.column_stack([x, y, truth[:, 2]]),
        crs=3765,
        scales=(0.0001,) * 3,
        offsets=(round(x[0]), round(y[0]), 0),
    )
    moving = save_cloud(tmp_path / "a.laz", truth + np.array([0.5, 0, 0.5]), **FINE)
    for tool in (tools.align_point_clouds_icp, tools.align_point_clouds_cpd):
        result = tool(moving, fixed, context=ctx)
        assert np.abs(coordinates(result) - truth).max() < 0.05
        assert pc.open_cloud(result).system == pyproj.CRS(32633)
    unknown = save_cloud(tmp_path / "c.laz", truth, crs=None, **FINE)
    with pytest.raises(ToolError, match=r"c\.laz does not say which"):
        tools.align_point_clouds_icp(moving, unknown, context=ctx)
    degrees = save_cloud(tmp_path / "d.laz", [[15, 45, i] for i in range(20)], crs=4326)
    with pytest.raises(ToolError, match="reproject it first"):
        tools.align_point_clouds_icp(degrees, degrees, context=ctx)
    noise = save_cloud(tmp_path / "e.laz", truth, classification=7, **FINE)
    with pytest.raises(ToolError, match="All points are noise"):
        tools.align_point_clouds_icp(noise, fixed, context=ctx)


def test_aligning_in_feet(ctx: RunContext, tmp_path: Path) -> None:
    truth = (house(1) - CORNER) * 3937 / 1200
    fixed = save_cloud(tmp_path / "b.laz", truth, crs=2272, scales=(0.001,) * 3)
    moving = save_cloud(
        tmp_path / "a.laz",
        truth + np.array([3.28, 0, 3.28]),
        crs=2272,
        scales=(0.001,) * 3,
    )
    result = tools.align_point_clouds_icp(moving, fixed, context=ctx)
    np.testing.assert_allclose(coordinates(result), truth, atol=0.02)
    assert any(
        "1.000 m to the east" in e.message.replace("-1", "1") for e in ctx.entries
    )


# --- CPD


def test_cpd_finds_a_large_turn(ctx: RunContext, tmp_path: Path) -> None:
    truth = house(1)
    middle = truth.mean(axis=0)
    fixed = save_cloud(tmp_path / "b.laz", truth, **FINE)
    moving = save_cloud(
        tmp_path / "a.laz", turned(truth, 50, [30, 5, 2], middle), **FINE
    )
    result = tools.align_point_clouds_cpd(moving, fixed, points=300, context=ctx)
    assert pm.rms(np.linalg.norm(coordinates(result) - truth, axis=1)) < 0.3
    with pytest.raises(ToolError, match="Too few"):
        tools.align_point_clouds_icp(moving, fixed, maximum_distance=0.001, context=ctx)
    assert any(
        "turned by 50" in e.message or "turned by 49" in e.message for e in ctx.entries
    )


def test_cpd_scales(ctx: RunContext, tmp_path: Path) -> None:
    truth = house(1)
    middle = truth.mean(axis=0)
    fixed = save_cloud(tmp_path / "b.laz", truth, **FINE)
    small = turned(truth, 10, [5, 0, 0], middle) * 0.5 + middle * 0.5
    moving = save_cloud(tmp_path / "a.laz", small, **FINE)
    settings: Any = {"change": "move, turn and scale", "points": 300, "context": ctx}
    result = tools.align_point_clouds_cpd(moving, fixed, **settings)
    assert np.linalg.norm(coordinates(result) - truth, axis=1).mean() < 0.5
    [text] = [e.message for e in ctx.entries if "scaled by" in e.message]
    assert float(text.split()[-1]) == pytest.approx(2, rel=0.02)
    # Without scaling, the size stays.
    same = coordinates(
        tools.align_point_clouds_cpd(moving, fixed, points=100, context=ctx)
    )
    apart = [np.linalg.norm(p[0] - p[1:9], axis=1) for p in (same, small)]
    np.testing.assert_allclose(apart[0], apart[1], atol=0.001)


def test_cpd_deforms(ctx: RunContext, tmp_path: Path) -> None:
    """A bent strip becomes straight again."""
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 40, 1500), rng.uniform(0, 8, 1500)
    truth = np.column_stack([x, y, 3 * np.sin(x / 4)])
    bent = truth + np.column_stack([0 * x, 0.004 * (x - 20) ** 2, 0 * x])
    fixed = save_cloud(tmp_path / "b.laz", truth, scales=(0.001,) * 3)
    moving = save_cloud(tmp_path / "a.laz", bent, scales=(0.001,) * 3)

    def fitted(**settings: Any) -> Numbers:
        settings = {"points": 400, **settings}
        return coordinates(
            tools.align_point_clouds_cpd(moving, fixed, **settings, context=ctx)
        )

    def error(points: Numbers) -> float:
        return pm.rms(np.linalg.norm(points - truth, axis=1))

    def bend(points: Numbers) -> float:
        """Return how far the points are from a turned copy of the first ones."""
        return error(truth + points - pm.moved(bent, pm.best_move(bent, points)))

    rigid, soft = fitted(iterations=30), fitted(change="deform", iterations=70)
    assert error(rigid) > 0.4
    assert error(soft) < 0.15
    assert bend(rigid) < 0.001 < 0.2 < bend(soft)
    # After few steps, a stiff cloud has bent less, and one whose points move alone
    # has not found its shape.
    few: Any = {"change": "deform", "iterations": 5, "points": 150}
    usual = bend(fitted(**few))
    assert bend(fitted(**few, stiffness=1000)) < 0.5 * usual
    assert bend(fitted(**few, reach=0.05)) != pytest.approx(usual, rel=0.1)


def test_cpd_with_wrong_points(ctx: RunContext, tmp_path: Path) -> None:
    """Points without a partner matter less if they are expected."""
    truth = house(1, 1500)
    rng = np.random.default_rng(0)
    extra = rng.uniform(0, 6, (600, 3)) + CORNER + np.array([38, 28, 0])
    fixed = save_cloud(tmp_path / "b.laz", np.vstack([truth, extra]), **FINE)
    moving = save_cloud(tmp_path / "a.laz", truth + np.array([1, 1, 0]), **FINE)
    errors = []
    for outliers in (0, 0.5):
        result = tools.align_point_clouds_cpd(
            moving, fixed, points=300, outliers=outliers, context=ctx
        )
        errors.append(np.abs(coordinates(result) - truth).mean())
    assert errors[1] < 0.5 * errors[0]
    one = save_cloud(tmp_path / "c.laz", [CORNER] * 5, **FINE)
    with pytest.raises(ToolError, match="at the same place"):
        tools.align_point_clouds_cpd(one, fixed, context=ctx)


def test_even_choice_of_points() -> None:
    points = np.random.default_rng(0).uniform(0, 1, (5000, 3))
    some = alignment._even(points, 50)
    assert len(some) == 50
    assert pm.cKDTree(some).query(points)[0].max() < 0.45
    assert alignment._even(points[:5], 50).tolist() == points[:5].tolist()


# --- comparing


def test_compare_nearest(ctx: RunContext, tmp_path: Path) -> None:
    one = save_cloud(tmp_path / "a.laz", [[0, 0, 0], [3, 4, 0], [0, 0, 20]])
    two = save_cloud(
        tmp_path / "b.laz", [[0, 0, 0], [0, 0, 2], [3, 4, 0]], classification=[1, 1, 7]
    )
    compare = tools.compare_point_clouds
    result = compare(one, two, context=ctx)
    assert field(result, "change") == [0, 5, 18]
    near = field(compare(one, two, maximum_distance=5, context=ctx), "change")
    assert near[:2] == [0, 5]
    assert math.isnan(near[2])
    assert "1 points have no value" in warnings_of(ctx)
    feet = [
        save_cloud(tmp_path / f"{i}.laz", [[0, 0, z]], crs=2272)
        for i, z in enumerate((0, 3937))
    ]
    assert field(compare(*feet, context=ctx), "change") == [1200]


def test_compare_heights(ctx: RunContext, tmp_path: Path) -> None:
    corners = [[0, 0, 0], [10, 0, 10], [0, 10, 0], [10, 10, 10]]
    old = save_cloud(tmp_path / "b.laz", corners)
    new = save_cloud(tmp_path / "a.laz", [[4, 3, 5], [8, 8, 6], [50, 5, 0]])
    compare = tools.compare_point_clouds
    change = field(compare(new, old, method="height difference", context=ctx), "change")
    assert change[:2] == [1, -2]
    assert math.isnan(change[2])
    some = compare(
        new, old, method="height difference", maximum_distance=1.5, context=ctx
    )
    assert np.isnan(field(some, "change")).tolist() == [False, True, True]
    away = save_cloud(tmp_path / "c.laz", [[99, 99, 0]])
    with pytest.raises(ToolError, match="No point is over the surface"):
        compare(away, old, method="height difference", context=ctx)


# --- along a line


@pytest.mark.integration
def test_straighten(workspace: Workspace, context: RunContext, tmp_path: Path) -> None:
    line = workspace.create_vector(
        sql.SQL(
            "SELECT fid, ST_GeomFromText(w, 32633) AS geom FROM (VALUES"
            " (1, 'LINESTRING(500000 0, 500100 0, 500100 50)'),"
            " (2, 'LINESTRING(500000 0, 500000 9)')) AS t(fid, w)"
        ),
        srid=32633,
    )
    one = dataclasses.replace(line, fids=(1,))
    x0 = 500_000
    xyz = [[x0 + 10, 2, 5], [x0 + 95, 20, 6], [x0 + 104, 30, 7], [x0 - 5, 0, 8]]
    file = save_cloud(tmp_path / "a.laz", xyz, intensity=[1, 2, 3, 4])
    straighten = tools.straighten_along_line
    result = straighten(file, one, context=context)
    np.testing.assert_allclose(
        coordinates(result), [[10, 2, 5], [120, 5, 6], [130, -4, 7]], atol=0.0006
    )
    assert field(result, "intensity") == [1, 2, 3]
    assert pc.open_cloud(result).system is None
    narrow = straighten(file, one, width=9, context=context)
    assert field(narrow, "intensity") == [1, 3]
    with pytest.raises(ToolError, match="2 lines, but one is needed"):
        straighten(file, line, context=context)
    with pytest.raises(ToolError, match="No point is beside the line"):
        straighten(file, one, width=0.5, context=context)
