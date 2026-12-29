"""Integration: density of points, and home ranges."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest
from mapviewer import Raster, RunContext, ToolError, Vector, library, tools
from mapviewer.library import _raster, density
from mapviewer.postgis import Workspace
from psycopg import sql
from scipy.stats import chi2, gaussian_kde

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakePoints = Callable[..., Vector]
UTM = 32633
X, Y = 500_000, 5_000_000


@pytest.fixture
def make_points(workspace: Workspace) -> MakePoints:
    """Create points with a weight in ``w`` and an animal in ``The "animal" %``."""

    def _make(
        spots: Sequence[Sequence[float]],
        weights: Sequence[float | None] | None = None,
        animals: Sequence[str | None] | None = None,
        srid: int = UTM,
    ) -> Vector:
        east, north = (X, Y) if srid == UTM else (0, 0)
        rows = [
            (float(x) + east, float(y) + north, w, a)
            for (x, y), w, a in zip(
                spots,
                weights or [1.0] * len(spots),
                animals or ["a"] * len(spots),
                strict=True,
            )
        ]
        return workspace.create_vector(
            sql.SQL(
                "SELECT ST_SetSRID(ST_MakePoint(x, y), {}) AS geom, w,"
                ' a AS "The ""animal"" %%" FROM (VALUES {}) AS v(x, y, w, a)'
            ).format(
                sql.Literal(srid),
                sql.SQL(", ").join(
                    sql.SQL("({}, {}, {}::float8, {}::text)").format(
                        *map(sql.Literal, row)
                    )
                    for row in rows
                ),
            ),
            srid=srid,
            name="deer",
        )

    return _make


ANIMAL = 'The "animal" %'


def cells(raster: Raster) -> np.ndarray:
    with _raster.open_raster(raster) as reader:
        return reader.read_all(1).astype(float)


def centres(raster: Raster) -> tuple[np.ndarray, np.ndarray]:
    """Return the coordinates of all cell centres, from ``X`` and ``Y``."""
    with _raster.open_raster(raster) as reader:
        rows, columns = np.indices((reader.grid.height, reader.grid.width))
        xs, ys = reader.grid.centres(rows, columns)
    return xs - X, ys - Y


def log_of(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


class TestPointDensity:
    @pytest.mark.parametrize("window", ["circle", "square"])
    @pytest.mark.parametrize("weighted", [False, True])
    def test_against_counting(
        self, context: RunContext, make_points: MakePoints, window: str, weighted: bool
    ) -> None:
        random = np.random.default_rng(1)
        spots = random.uniform(0, 300, (25, 2)).round(1)
        # Two points at the same place both count.
        spots[1] = spots[0]
        weights = random.integers(0, 5, 25).astype(float)
        result = tools.point_density(
            make_points(spots.tolist(), weights.tolist()),
            radius=55,
            window=window,
            cell_size=10,
            weight_field="w" if weighted else None,
            context=context,
        )
        xs, ys = centres(result)
        expected = np.zeros(xs.shape)
        for (x, y), weight in zip(spots.tolist(), weights.tolist(), strict=True):
            east, north = np.abs(xs - x), np.abs(ys - y)
            near = (
                np.hypot(east, north) <= 55
                if window == "circle"
                else np.maximum(east, north) <= 55
            )
            expected += near * (weight if weighted else 1)
        area = math.pi * 55**2 if window == "circle" else 110**2
        np.testing.assert_allclose(cells(result), expected / area * 1e6, rtol=1e-5)
        assert cells(result)[0, 0] == 0

    def test_one_point(self, context: RunContext, make_points: MakePoints) -> None:
        # The point is at a cell centre, and cells exactly on the edge count.
        result = tools.point_density(
            make_points([(5, 5)]), radius=20, cell_size=10, context=context
        )
        inside = cells(result) > 0
        assert inside.sum() == 13
        assert cells(result)[inside] == pytest.approx(1e6 / (math.pi * 400))

    def test_in_degrees(self, context: RunContext, make_points: MakePoints) -> None:
        result = tools.point_density(
            make_points([(15, 45)], srid=4326),
            radius=1000,
            cell_size=100,
            context=context,
        )
        # One point spread over its circle, which is about 3.14 square kilometres.
        found = cells(result)
        assert found.max() == pytest.approx(1 / math.pi, rel=1e-5)
        assert found.sum() * 0.01 == pytest.approx(1, rel=0.02)

    def test_wrong_use(self, context: RunContext, make_points: MakePoints) -> None:
        layer = make_points([(0, 0), (50, 50)], [-1, 0])
        options = {"cell_size": 10, "context": context}
        with pytest.raises(ToolError, match="at least as large"):
            tools.point_density(layer, radius=9, **options)
        with pytest.raises(ToolError, match="not be negative"):
            tools.point_density(layer, radius=50, weight_field="w", **options)
        with pytest.raises(ToolError, match="All weights are 0"):
            tools.point_density(
                dataclasses.replace(layer, fids=(2,)),
                radius=50,
                weight_field="w",
                **options,
            )
        with pytest.raises(ToolError, match="no single points"):
            tools.point_density(
                make_points([(0, 0)], [None]), radius=50, weight_field="w", **options
            )


class TestKernelDensityEstimate:
    @pytest.mark.parametrize("weighted", [False, True])
    def test_against_scipy(
        self,
        context: RunContext,
        make_points: MakePoints,
        weighted: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Block by block, with a last one that is not full.
        monkeypatch.setattr(density, "_BLOCK", 7)
        random = np.random.default_rng(2)
        # A long cloud from south-west to north-east.
        spots = random.normal(0, 1, (40, 2)) @ [[300, 200], [0, 80]]
        weights = random.uniform(0, 3, 40)
        result = tools.kernel_density_estimate(
            make_points(spots.tolist(), weights.tolist()),
            cell_size=100,
            weight_field="w" if weighted else None,
            context=context,
        )
        true = gaussian_kde(spots.T, weights=weights if weighted else None)
        xs, ys = centres(result)
        expected = true(np.stack([xs.ravel(), ys.ravel()])).reshape(xs.shape)
        total = weights.sum() if weighted else 40
        np.testing.assert_allclose(
            cells(result), expected * total * 1e6, rtol=1e-4, atol=1e-6
        )
        # Nearly everything is on the raster.
        assert cells(result).sum() * 0.01 == pytest.approx(total, rel=0.01)

    def test_factor(self, context: RunContext, make_points: MakePoints) -> None:
        layer = make_points([(0, 0), (1000, 0), (0, 1000), (900, 800)])
        found = [
            cells(
                tools.kernel_density_estimate(
                    layer, factor=factor, cell_size=50, context=context
                )
            )
            for factor in (0.3, 1)
        ]
        assert found[0].max() > 2 * found[1].max()
        assert found[0].size < found[1].size
        assert "Width of the bell curve: " in log_of(context)

    @pytest.mark.parametrize(
        ("spots", "weights"),
        [
            ([(0, 0)], None),
            ([(0, 0), (9, 9)], None),
            ([(0, 0), (9, 9), (20, 20)], None),
            ([(5, 5)] * 4, None),
            # Only one point has a weight.
            ([(0, 0), (9, 0), (0, 9)], [1, 0, 0]),
        ],
    )
    def test_no_area(
        self,
        context: RunContext,
        make_points: MakePoints,
        spots: list[tuple[float, float]],
        weights: list[float] | None,
    ) -> None:
        with pytest.raises(ToolError, match="not on one line"):
            tools.kernel_density_estimate(
                make_points(spots, weights), weight_field="w", context=context
            )

    def test_too_many_cells(self, context: RunContext, make_points: MakePoints) -> None:
        layer = make_points([(0, 0), (9000, 0), (0, 9000)])
        with pytest.raises(ToolError, match="Choose larger cells"):
            tools.kernel_density_estimate(layer, cell_size=0.1, context=context)


class TestDensityContours:
    def test_one_point(
        self, workspace: Workspace, context: RunContext, make_points: MakePoints
    ) -> None:
        # The kernel is (1 - d2 / r2) squared, so the line at a share s of the top is a
        # circle with the radius r * sqrt(1 - sqrt(s)).
        result = tools.density_contours(
            make_points([(0, 0)]), radius=1000, cell_size=20, levels=3, context=context
        )
        rows = read_rows(
            workspace,
            result,
            "density, ST_Length(geom), ST_MaxDistance(geom,"
            f" ST_SetSRID(ST_MakePoint({X}, {Y}), 32633)), ST_IsClosed(geom)",
        )
        top = 3 / math.pi  # per square kilometre
        for (value, length, away, closed), share in zip(
            sorted(rows), (0.25, 0.5, 0.75), strict=True
        ):
            reach = 1000 * math.sqrt(1 - math.sqrt(share))
            assert value == pytest.approx(top * share, rel=2e-3)
            assert away == pytest.approx(reach, abs=5)
            assert length == pytest.approx(2 * math.pi * reach, rel=0.02)
            assert closed

    def test_weights_and_degrees(
        self, workspace: Workspace, context: RunContext, make_points: MakePoints
    ) -> None:
        layer = make_points([(15, 45), (15.1, 45)], [1, 3], srid=4326)
        options = {"radius": 1000, "cell_size": 50, "levels": 1, "context": context}
        both = tools.density_contours(layer, **options)
        assert both.srid == 4326
        # One line at half of the top: around both points, or around the heavy one.
        assert len(read_rows(workspace, both, "density")) == 2
        [(value, x)] = read_rows(
            workspace,
            tools.density_contours(layer, weight_field="w", **options),
            "density, ST_X(ST_Centroid(geom))",
        )
        assert value == pytest.approx(1.5 * 3 / math.pi, rel=0.01)
        assert x == pytest.approx(15.1, abs=1e-3)
        light = dataclasses.replace(make_points([(0, 0)], [0]))
        with pytest.raises(ToolError, match="0 everywhere"):
            tools.density_contours(light, weight_field="w", context=context)


class TestConvexRange:
    def test_shares(
        self, workspace: Workspace, context: RunContext, make_points: MakePoints
    ) -> None:
        # Four corners, some places inside, and a trip far away.
        spots = [(0, 0), (100, 0), (100, 100), (0, 100), (40, 50), (60, 50)]
        spots += [(50, 40), (50, 60), (50, 50), (900, 900)]
        layer = make_points(spots)
        columns = "points, used, area, ST_Area(geom)"
        for share, used, area in ((90, 9, 1e4), (100, 10, 1e4 + 0.5 * 2 * 100 * 800)):
            result = tools.home_range_convex_polygon(
                layer, share=share, context=context
            )
            assert read_rows(workspace, result, columns) == approx(
                [(10, used, area, area)]
            )
        # 85 per cent of 10 points are 9 points; 11 per cent are too few.
        result = tools.home_range_convex_polygon(layer, share=85, context=context)
        assert read_rows(workspace, result, "used") == [(9,)]
        with pytest.raises(ToolError, match="At least three points"):
            tools.home_range_convex_polygon(layer, share=11, context=context)

    def test_groups(
        self, workspace: Workspace, context: RunContext, make_points: MakePoints
    ) -> None:
        spots = [
            (0, 0),
            (10, 0),
            (0, 10),
            (500, 0),
            (520, 0),
            (500, 20),
            (9, 9),
            (8, 8),
        ]
        animals = ["Šime", "Šime", "Šime", None, None, None, "b", "b"]
        result = tools.home_range_convex_polygon(
            make_points(spots, animals=animals),
            group_field=ANIMAL,
            share=100,
            context=context,
        )
        rows = read_rows(workspace, result, '"The ""animal"" %", points, area')
        assert rows == approx([("Šime", 3, 50), (None, 3, 200)])
        assert "1 animals have too few points" in log_of(context)

    def test_in_degrees(
        self, workspace: Workspace, context: RunContext, make_points: MakePoints
    ) -> None:
        layer = make_points([(15, 45), (15.01, 45), (15, 45.01)], srid=4326)
        result = tools.home_range_convex_polygon(layer, share=100, context=context)
        [(area, true_area)] = read_rows(
            workspace, result, "area, ST_Area(geom::geography)"
        )
        assert result.srid == 4326
        assert area == pytest.approx(true_area, rel=2e-3)
        with pytest.raises(ToolError, match="expected points"):
            tools.home_range_convex_polygon(result, context=context)
        with pytest.raises(ToolError, match="at most 100"):
            tools.home_range_convex_polygon(layer, share=101, context=context)


class TestKernelRange:
    def test_one_place(
        self, workspace: Workspace, context: RunContext, make_points: MakePoints
    ) -> None:
        # A single bell curve: the share is known from the chi-squared distribution.
        result = tools.home_range_kernel(
            make_points([(0, 0)]),
            shares="50, 95, 50",
            width=100,
            cell_size=10,
            context=context,
        )
        rows = read_rows(workspace, result, "share, points, width, area, ST_Area(geom)")
        assert [row[0] for row in rows] == [95, 50]
        for share, points, width, area, true_area in rows:
            assert (points, width) == (1, 100)
            assert area == pytest.approx(true_area)
            reach = chi2.ppf(share / 100, 2) * 100**2
            assert area == pytest.approx(math.pi * reach, rel=0.01)

    def test_automatic_width(
        self, workspace: Workspace, context: RunContext, make_points: MakePoints
    ) -> None:
        random = np.random.default_rng(3)
        spots = random.normal(0, 500, (60, 2))
        result = tools.home_range_kernel(
            make_points(spots.tolist()), shares="80", cell_size=20, context=context
        )
        width = math.sqrt(spots.var(axis=0, ddof=1).mean()) * 60 ** (-1 / 6)
        columns = (
            "width, area, (SELECT array_agg(ST_Intersects(t.geom, ST_SetSRID("
            "ST_MakePoint(500000 + x * 40, 5000000 + y * 40), 32633)) ORDER BY x, y)"
            " FROM generate_series(-50, 50) AS x, generate_series(-50, 50) AS y)"
        )
        [(found, area, inside)] = read_rows(workspace, result, columns)
        assert found == pytest.approx(width)
        # The probability inside, by a sum over a raster of another size.
        x, y = np.indices((101, 101)).reshape(2, -1) * 40 - 2000
        values = sum(
            np.exp(-((x - a) ** 2 + (y - b) ** 2) / (2 * width**2)) for a, b in spots
        )
        assert values[np.array(inside)].sum() / values.sum() == pytest.approx(
            0.8, abs=0.01
        )
        assert area == pytest.approx(np.sum(inside) * 1600, rel=0.02)

    def test_animals(
        self, workspace: Workspace, context: RunContext, make_points: MakePoints
    ) -> None:
        spots = [(0, 0), (3000, 0), (5000, 5000), (5000, 5000), (0, 5000), (200, 5000)]
        animals = ["two centres", "two centres", "still", "still", None, None]
        layer = make_points(spots, animals=animals)
        options = {"group_field": ANIMAL, "shares": "50", "context": context}
        result = tools.home_range_kernel(layer, width=100, cell_size=20, **options)
        columns = '"The ""animal"" %", points, ST_NumGeometries(geom)'
        assert read_rows(workspace, result, columns) == [
            ("still", 2, 1),
            ("two centres", 2, 2),
            (None, 2, 1),
        ]
        # Without a width, the animal that did not move has no range.
        result = tools.home_range_kernel(layer, cell_size=20, **options)
        assert read_rows(workspace, result, columns)[0][0] == "two centres"
        assert "No range for still" in log_of(context)

    def test_in_degrees(
        self, workspace: Workspace, context: RunContext, make_points: MakePoints
    ) -> None:
        result = tools.home_range_kernel(
            make_points([(15, 45)], srid=4326),
            shares="50",
            width=1000,
            cell_size=100,
            context=context,
        )
        assert result.srid == 4326
        [(area, true_area)] = read_rows(
            workspace, result, "area, ST_Area(geom::geography)"
        )
        assert area == pytest.approx(true_area, rel=2e-3)
        assert area == pytest.approx(math.pi * chi2.ppf(0.5, 2) * 1e6, rel=0.02)
        columns = [c.name for c in workspace.columns(result)]
        assert columns == ["share", "points", "width", "area"]

    @pytest.mark.parametrize(
        ("settings", "message"),
        [
            ({"shares": "0"}, "above 0 and below 100"),
            ({"shares": "100"}, "above 0 and below 100"),
            ({"shares": "x"}, "numbers separated"),
            ({"width": 5}, "less than a cell"),
            ({"width": None}, "give a width"),
            ({"group_field": "x"}, "no field"),
            ({"cell_size": 0.01}, "Choose larger cells"),
        ],
    )
    def test_wrong_use(
        self,
        context: RunContext,
        make_points: MakePoints,
        settings: dict[str, Any],
        message: str,
    ) -> None:
        options = {"width": 100, "cell_size": 10, **settings}
        with pytest.raises(ToolError, match=message):
            tools.home_range_kernel(make_points([(0, 0)]), context=context, **options)

    def test_too_many_groups(
        self,
        context: RunContext,
        make_points: MakePoints,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(density, "_GROUPS", 1)
        layer = make_points([(0, 0), (9, 9)], animals=["a", "b"])
        with pytest.raises(ToolError, match="2 different values"):
            tools.home_range_kernel(
                layer, group_field=ANIMAL, width=100, context=context
            )


def test_home_range_of_points_with_measures(
    workspace: Workspace, make_vector: Callable[..., Vector], context: RunContext
) -> None:
    """PostGIS calls them POINTM, so they were not found."""
    layer = make_vector("POINT M (0 0 1)", "POINT M (100 0 2)", "POINT M (0 100 3)")
    result = tools.home_range_convex_polygon(layer, share=100, context=context)
    assert read_rows(workspace, result, "points, area") == [(3, 5000)]
