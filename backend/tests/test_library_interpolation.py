"""Integration: rasters interpolated between points."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from mapviewer import Raster, RunContext, ToolError, Vector, library, tools
from mapviewer.library import _kriging as kr
from mapviewer.library import _raster, interpolation_surfaces, kriging
from mapviewer.postgis import Workspace
from psycopg import sql
from rasterio import Affine
from rasterio.crs import CRS  # ty: ignore[import-not-found]

pytestmark = pytest.mark.integration
library.load()

UTM = 32633
X, Y = 500_000, 5_000_000
FIELD = 'Höhe "%"'
MakeSites = Callable[..., Vector]

# At the centres of cells of 10 metres; no four of them on a circle or a line.
SPOTS = [(5, 5), (95, 15), (15, 85), (85, 95), (45, 55), (65, 25)]
VALUES = [10.0, 20, 5, 12, 30, 17]


@pytest.fixture
def make_sites(workspace: Workspace) -> MakeSites:
    """Create points with a number in the field :data:`FIELD`."""

    def _make(
        spots: Sequence[Sequence[float]], values: Sequence[Any], srid: int = UTM
    ) -> Vector:
        shift = (X, Y) if srid == UTM else (0, 0)
        rows = sql.SQL(", ").join(
            sql.SQL("({}::float8, {}::float8, {}::float8)").format(
                sql.Literal(float(x) + shift[0]),
                sql.Literal(float(y) + shift[1]),
                sql.Literal(None if v is None else float(v)),
            )
            for (x, y), v in zip(spots, values, strict=True)
        )
        return workspace.create_vector(
            sql.SQL(
                "SELECT ST_SetSRID(ST_MakePoint(x, y), {}) AS geom,"
                ' v AS "Höhe ""%%""", \'a\' AS name FROM (VALUES {}) AS v(x, y, v)'
            ).format(sql.Literal(srid), rows),
            srid=srid,
            name="wells",
        )

    return _make


@pytest.fixture
def places(make_sites: MakeSites) -> Vector:
    return make_sites(SPOTS, VALUES)


def cells(raster: Raster, band: int = 1) -> np.ndarray:
    with _raster.open_raster(raster) as reader:
        return reader.read_all(band).astype(float)


def at(raster: Raster, spots: Sequence[Sequence[float]], band: int = 1) -> np.ndarray:
    """Read the cells at places given from ``X`` and ``Y``."""
    with _raster.open_raster(raster) as reader:
        xs, ys = np.array(spots, float).T
        return reader.at(band, xs + X, ys + Y, smooth=False)


def degrees_of(raster: Raster) -> tuple[np.ndarray, np.ndarray]:
    """Return the longitude and latitude of all cell centres."""
    with _raster.open_raster(raster) as reader:
        rows, columns = np.indices((reader.grid.height, reader.grid.width))
        xs, ys = reader.grid.centres(rows.ravel(), columns.ravel())
        lon, lat = _raster.move_points(reader.grid.crs, CRS.from_epsg(4326), xs, ys)
    return lon.reshape(rows.shape), lat.reshape(rows.shape)


def log_of(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


SURFACES: list[tuple[str, dict[str, Any]]] = [
    ("thin_plate_spline", {}),
    ("radial_basis_functions", {}),
    ("cubic_interpolation", {}),
    ("natural_neighbour", {}),
    ("ordinary_kriging", {}),
    ("universal_kriging", {}),
]
WITH_MARGIN = {
    "thin_plate_spline",
    "radial_basis_functions",
    "ordinary_kriging",
    "universal_kriging",
}


class TestAllMethods:
    """What all surfaces through points have in common."""

    @pytest.mark.parametrize(("tool", "settings"), SURFACES)
    def test_exact_at_the_points(
        self, context: RunContext, places: Vector, tool: str, settings: dict[str, Any]
    ) -> None:
        result = tools[tool](
            places, field=FIELD, cell_size=10, context=context, **settings
        )
        assert at(result, SPOTS) == pytest.approx(VALUES, abs=1e-4)
        with rasterio.open(result.path) as file:
            assert file.crs.to_epsg() == UTM
            assert file.bounds == (X, Y, X + 100, Y + 100)
            assert file.dtypes[0] == "float32"
        assert result.name.startswith(f"wells {FIELD}")

    @pytest.mark.parametrize(("tool", "settings"), SURFACES)
    def test_points_at_the_same_place(
        self,
        context: RunContext,
        make_sites: MakeSites,
        tool: str,
        settings: dict[str, Any],
    ) -> None:
        # Two different values at the first place, and points without a value.
        layer = make_sites(
            [*SPOTS, SPOTS[0], (50, 50), (20, 20)], [*VALUES, 14, None, math.nan]
        )
        result = tools[tool](
            layer, field=FIELD, cell_size=10, context=context, **settings
        )
        assert at(result, SPOTS) == pytest.approx([12, *VALUES[1:]], abs=1e-4)
        assert "1 points share a place" in log_of(context)
        assert "2 features were left out" in log_of(context)

    @pytest.mark.parametrize(("tool", "settings"), SURFACES)
    @pytest.mark.parametrize(
        ("spots", "values", "message"),
        [
            ([(0, 0), (9, 9)], [1, 2], "different places|One line|points and neigh"),
            ([(0, 0)] * 9, [1] * 9, "different places"),
            ([(5, 5), (55, 5), (95, 5), (155, 5), (175, 5)], [1, 2, 3, 5, 4], "line"),
        ],
    )
    def test_too_few_points(
        self,
        context: RunContext,
        make_sites: MakeSites,
        tool: str,
        settings: dict[str, Any],
        spots: list[Any],
        values: list[Any],
        message: str,
    ) -> None:
        layer = make_sites(spots, values)
        options = {"field": FIELD, "cell_size": 10, "context": context, **settings}
        if tool == "ordinary_kriging" and message == "line":
            # The only method that does not need an area.
            assert at(tools[tool](layer, **options), [(55, 5)]) == pytest.approx([2])
            return
        with pytest.raises(ToolError, match=message):
            tools[tool](layer, **options)

    @pytest.mark.parametrize(("tool", "settings"), SURFACES)
    def test_equal_values(
        self,
        context: RunContext,
        make_sites: MakeSites,
        tool: str,
        settings: dict[str, Any],
    ) -> None:
        layer = make_sites(SPOTS, [0.1] * 6)
        options = {"field": FIELD, "cell_size": 10, "context": context, **settings}
        if "kriging" in tool:
            with pytest.raises(ToolError, match="All values are the same"):
                tools[tool](layer, **options)
            return
        found = cells(tools[tool](layer, **options))
        assert np.isfinite(found).any()
        assert found[np.isfinite(found)] == pytest.approx(0.1)

    @pytest.mark.parametrize(("tool", "settings"), SURFACES)
    def test_in_degrees(
        self,
        context: RunContext,
        make_sites: MakeSites,
        tool: str,
        settings: dict[str, Any],
    ) -> None:
        spots = [(15 + x / 1000, 45 + y / 1000) for x, y in SPOTS]
        layer = make_sites(spots, VALUES, srid=4326)
        result = tools[tool](
            layer, field=FIELD, cell_size=500, context=context, **settings
        )
        with _raster.open_raster(result) as reader:
            assert reader.grid.crs.to_epsg() == UTM
            # 0.09 degrees are 7.1 and 10 kilometres.
            assert (reader.grid.width, reader.grid.height) == (15, 21)
        # The value of the point in the middle; the cell centre is up to 350 m away.
        lon, lat = degrees_of(result)
        middle = np.hypot((lon - 15.045) * 0.7, lat - 45.055).argmin()
        assert cells(result).ravel()[middle] == pytest.approx(30, abs=2)

    @pytest.mark.parametrize("tool", sorted(WITH_MARGIN))
    def test_margin(self, context: RunContext, places: Vector, tool: str) -> None:
        result = tools[tool](
            places, field=FIELD, cell_size=10, margin=25, context=context
        )
        found = cells(result)
        assert found.shape == (14, 14)
        assert np.isfinite(found).all()

    @pytest.mark.parametrize(("tool", "settings"), SURFACES)
    def test_wrong_fields_and_selection(
        self, context: RunContext, places: Vector, tool: str, settings: dict[str, Any]
    ) -> None:
        options = {"cell_size": 10, "context": context, **settings}
        with pytest.raises(ToolError, match="does not hold numbers"):
            tools[tool](places, field="name", **options)
        with pytest.raises(ToolError, match="no field"):
            tools[tool](places, field="x", **options)
        with pytest.raises(ToolError, match="Choose larger cells"):
            tools[tool](
                places, field=FIELD, cell_size=0.001, context=context, **settings
            )
        some = dataclasses.replace(places, fids=(1, 2, 3, 4, 5))
        result = tools[tool](some, field=FIELD, **options)
        assert abs(at(result, SPOTS[-1:])[0] - VALUES[-1]) > 0.1

    @pytest.mark.parametrize(
        "tool",
        [
            "thin_plate_spline",
            "cubic_interpolation",
            "natural_neighbour",
            "universal_kriging",
        ],
    )
    def test_blocks(
        self, context: RunContext, make_sites: MakeSites, tool: str
    ) -> None:
        # Larger than one block; a plane must stay a plane everywhere.
        random = np.random.default_rng(1)
        spots = random.uniform(0, 3000, (40, 2)).tolist()
        layer = make_sites(spots, [x * 0.01 - y * 0.02 for x, y in spots])
        settings: dict[str, Any] = {"neighbours": 8} if "kriging" in tool else {}
        found = tools[tool](
            layer, field=FIELD, cell_size=10, context=context, **settings
        )
        with _raster.open_raster(found) as reader:
            values = reader.read_all(1)
            rows, columns = np.indices(values.shape)
            xs, ys = reader.grid.centres(rows, columns)
        inside = np.isfinite(values)
        assert inside.sum() > 60_000
        plane = (xs - X) * 0.01 - (ys - Y) * 0.02
        assert np.abs(values - plane)[inside].max() < 1e-3


class TestSplines:
    def test_neighbours_and_smoothing(
        self, context: RunContext, make_sites: MakeSites
    ) -> None:
        random = np.random.default_rng(2)
        spots = (np.argwhere(random.random((20, 20)) < 0.2) * 10 + 5).tolist()
        values = random.normal(size=len(spots)).tolist()
        layer = make_sites(spots, values)
        for tool in (tools.thin_plate_spline, tools.radial_basis_functions):
            options = {"field": FIELD, "cell_size": 10, "context": context}
            all_points = tool(layer, neighbours=1000, **options)
            some = tool(layer, neighbours=10, **options)
            smooth = tool(layer, smoothing=5, **options)
            assert at(all_points, spots) == pytest.approx(values, abs=1e-4)
            assert at(some, spots) == pytest.approx(values, abs=1e-4)
            assert not np.allclose(cells(all_points), cells(some))
            assert np.abs(at(smooth, spots) - values).mean() > 0.1

    def test_kernels(self, context: RunContext, places: Vector) -> None:
        found = {}
        for param in tools.radial_basis_functions.params:
            if param.name != "kernel":
                continue
            for kernel in param.choices:
                result = tools.radial_basis_functions(
                    places, field=FIELD, cell_size=10, kernel=kernel, context=context
                )
                assert at(result, SPOTS) == pytest.approx(VALUES, abs=1e-3)
                found[kernel] = cells(result)
        assert len(found) == 8
        kinds = list(found.values())
        assert not any(
            np.allclose(a, b) for i, a in enumerate(kinds) for b in kinds[:i]
        )
        plate = tools.thin_plate_spline(
            places, field=FIELD, cell_size=10, context=context
        )
        np.testing.assert_allclose(cells(plate), found["thin plate"])
        wide = tools.radial_basis_functions(
            places, field=FIELD, cell_size=10, width=2, context=context
        )
        assert not np.allclose(cells(wide), found["multiquadric"])

    def test_too_much_work(
        self, context: RunContext, places: Vector, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(interpolation_surfaces, "_WORK", 500)
        with pytest.raises(ToolError, match="too long"):
            tools.thin_plate_spline(places, field=FIELD, cell_size=10, context=context)

    def test_triangles(self, context: RunContext, make_sites: MakeSites) -> None:
        # x * x on a line of triangles: smooth between the points, empty outside.
        spots = [(x, y) for x in range(5, 100, 10) for y in (5, 95)]
        layer = make_sites([*spots, (50, 200)], [*(x * x for x, _ in spots), 0])
        found = tools.cubic_interpolation(
            layer, field=FIELD, cell_size=5, context=context
        )
        assert at(found, [(52.5, 5.1)]) == pytest.approx([52.5**2], rel=0.02)
        assert np.isnan(at(found, [(5, 190), (99, 190)])).all()

    def test_bivariate_spline(self, context: RunContext, make_sites: MakeSites) -> None:
        random = np.random.default_rng(3)
        spots = random.uniform(0, 1000, (200, 2))
        x, y = spots.T / 1000
        true = 100 + 20 * x**2 - 10 * x * y + 5 * y**3
        layer = make_sites(spots.tolist(), true.tolist())
        result = tools.bivariate_spline(
            layer, field=FIELD, cell_size=50, error=0.001, context=context
        )
        # A polynomial of degree 3 is found again exactly.
        checks = [(275, 325), (725, 575), (525, 875)]
        wanted = [
            100 + 20 * a**2 - 10 * a * b + 5 * b**3 for a, b in np.array(checks) / 1000
        ]
        assert at(result, checks) == pytest.approx(wanted, abs=0.01)
        assert np.isfinite(cells(result)).all()
        # With degree 1 and a large error it is a plane: no curves are left.
        noisy = make_sites(spots.tolist(), (true + random.normal(size=200)).tolist())
        rough = tools.bivariate_spline(
            noisy, field=FIELD, cell_size=50, error=50, degree=1, context=context
        )
        # Bilinear in both directions, so second differences are 0.
        assert np.abs(np.diff(cells(rough), 2, axis=1)).max() < 1e-3
        assert "away from the points on average" in log_of(context)
        fine = tools.bivariate_spline(
            noisy, field=FIELD, cell_size=50, error=0.9, context=context
        )
        assert not np.allclose(cells(fine), cells(rough), atol=0.1)

    def test_bivariate_spline_needs_points(
        self, context: RunContext, places: Vector, make_sites: MakeSites
    ) -> None:
        with pytest.raises(ToolError, match="16 or more"):
            tools.bivariate_spline(places, field=FIELD, context=context)
        result = tools.bivariate_spline(
            places, field=FIELD, degree=1, error=100, cell_size=10, context=context
        )
        assert np.isfinite(cells(result)).all()
        line = make_sites([(i, 2 * i) for i in range(20)], range(20))
        with pytest.raises(ToolError, match="one line"):
            tools.bivariate_spline(line, field=FIELD, context=context)


class TestEllipses:
    @pytest.mark.parametrize(
        ("settings", "expected"),
        [
            # From the cell at (45, 55): points within 60 metres.
            ({"radius": 60}, lambda v, near: v[near].mean()),
            ({"radius": 1000}, lambda v, near: v.mean()),
        ],
    )
    def test_moving_average(
        self,
        context: RunContext,
        places: Vector,
        settings: dict[str, Any],
        expected: Callable[..., float],
    ) -> None:
        result = tools.moving_average_interpolation(
            places, field=FIELD, cell_size=10, context=context, **settings
        )
        values, spots = np.array(VALUES), np.array(SPOTS, float)
        near = np.hypot(*(spots - [45, 55]).T) <= 60
        assert 1 < near.sum() < 6
        assert at(result, [(45, 55)]) == pytest.approx([expected(values, near)])

    def test_shape_of_the_ellipse(
        self, context: RunContext, make_sites: MakeSites
    ) -> None:
        # One point east and one north-east of the middle.
        layer = make_sites([(5, 5), (55, 5), (45, 45)], [1, 2, 4])
        options = {"field": FIELD, "cell_size": 10, "context": context}
        for settings, expected in (
            ({"radius": 60}, 7 / 3),
            ({"radius": 60, "second_radius": 10}, 1.5),
            ({"radius": 60, "second_radius": 10, "angle": 45}, 2.5),
            ({"radius": 60, "second_radius": 10, "angle": 90}, 1),
        ):
            result = tools.moving_average_interpolation(layer, **options, **settings)
            assert at(result, [(5, 5)]) == pytest.approx([expected])
        result = tools.moving_average_interpolation(
            layer, radius=45, minimum_points=2, margin=30, **options
        )
        # (55, 5) and (45, 45) are 41 metres apart, (5, 5) has no neighbour.
        assert np.isnan(at(result, [(5, 5)]))[0]
        assert at(result, [(55, 5)]) == pytest.approx([3])
        with pytest.raises(ToolError, match="No cell got a value"):
            tools.moving_average_interpolation(
                layer, radius=10, minimum_points=3, **options
            )

    @pytest.mark.parametrize(
        ("metric", "expected"),
        [
            ("count", 3),
            ("minimum", 1),
            ("maximum", 4),
            ("range", 3),
            ("mean distance", (0 + 50 + math.hypot(40, 40)) / 3),
            (
                "mean distance between points",
                (50 + math.hypot(40, 40) + math.hypot(10, 40)) / 3,
            ),
        ],
    )
    def test_metrics(
        self,
        context: RunContext,
        make_sites: MakeSites,
        metric: str,
        expected: float,
    ) -> None:
        layer = make_sites([(5, 5), (55, 5), (45, 45), (900, 900)], [1, 2, 4, 9])
        options = {"field": FIELD, "cell_size": 10, "context": context}
        result = tools.data_metrics_grid(layer, metric=metric, radius=60, **options)
        assert at(result, [(5, 5)]) == pytest.approx([expected], rel=1e-6)
        # Nothing near, and only one point.
        assert np.isnan(at(result, [(500, 500)]))[0]
        alone = at(result, [(895, 895)])[0]
        assert np.isnan(alone) == (metric == "mean distance between points")

    def test_metrics_settings(self, context: RunContext, make_sites: MakeSites) -> None:
        layer = make_sites([(5, 5), (55, 5), (45, 45)], [1, 2, 4])
        options = {"field": FIELD, "cell_size": 10, "context": context, "radius": 60}
        result = tools.data_metrics_grid(
            layer, second_radius=10, angle=45, margin=100, **options
        )
        assert at(result, [(5, 5)]) == pytest.approx([2])
        assert cells(result).shape == (25, 26)
        result = tools.data_metrics_grid(layer, minimum_points=3, **options)
        assert np.nanmin(cells(result)) == 3
        assert np.isnan(cells(result)).any() or cells(result).min() == 3


class TestContours:
    @pytest.fixture
    def slope(self, workspace: Workspace) -> Vector:
        """Contours of a slope that rises 1 metre in 10 to the east."""
        rows = [
            f"('LINESTRING({X + x} {Y}, {X + x} {Y + 200})', {x / 10}::float8)"
            for x in (0, 50, 100, 200)
        ]
        rows += [
            "('LINESTRING EMPTY', 5)",
            f"('LINESTRING({X} {Y}, {X + 9} {Y})', NULL)",
        ]
        text: Any = ", ".join(rows)
        return workspace.create_vector(
            sql.SQL(
                "SELECT ST_GeomFromText(w, 32633) AS geom, h"
                " FROM (VALUES {}) AS v(w, h)"
            ).format(sql.SQL(text)),
            srid=UTM,
            name="contours",
        )

    @pytest.mark.parametrize("method", ["straight", "smooth"])
    def test_slope(self, context: RunContext, slope: Vector, method: str) -> None:
        result = tools.topographic_surface_from_contours(
            slope, field="h", cell_size=10, method=method, context=context
        )
        found = cells(result)
        assert found.shape == (20, 20)
        np.testing.assert_allclose(
            found, np.tile((np.arange(20) + 0.5), (20, 1)), atol=1e-4
        )
        assert "1 features were left out" in log_of(context)

    def test_hilltop(self, workspace: Workspace, context: RunContext) -> None:
        # Circles of 100 and 50 metres around a hill.
        query: Any = (
            "SELECT ST_ExteriorRing(ST_Buffer(ST_SetSRID(ST_MakePoint({}, {}), 32633),"
            " r, 32)) AS geom, h FROM (VALUES (100, 10), (50, 20)) AS v(r, h)"
        )
        hill = workspace.create_vector(
            sql.SQL(query).format(sql.Literal(X), sql.Literal(Y)), srid=UTM
        )
        tops = []
        for method in ("straight", "smooth"):
            result = tools.topographic_surface_from_contours(
                hill, field="h", cell_size=5, method=method, context=context
            )
            assert at(result, [(52.5, 52.5)])[0] == pytest.approx(15, abs=0.7)
            assert np.isnan(at(result, [(97, 97)]))[0]
            tops.append(at(result, [(2, 2)])[0])
        assert tops[0] == pytest.approx(20)
        assert 20.5 < tops[1] < 32

    def test_wrong_input(
        self,
        context: RunContext,
        slope: Vector,
        places: Vector,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        tool = tools.topographic_surface_from_contours
        with pytest.raises(ToolError, match="expected lines"):
            tool(places, field=FIELD, context=context)
        last = dataclasses.replace(slope, fids=(6,))
        with pytest.raises(ToolError, match="No line has a height"):
            tool(last, field="h", context=context)
        one = dataclasses.replace(slope, fids=(1,))
        with pytest.raises(ToolError, match="one line"):
            tool(one, field="h", context=context)
        monkeypatch.setattr(interpolation_surfaces, "MAX_POINTS", 30)
        with pytest.raises(ToolError, match="choose larger"):
            tool(slope, field="h", cell_size=1, context=context)


GIVEN = {"model": "spherical", "nugget": 1, "sill": 50, "range": 80}


class TestKriging:
    def test_given_variogram(self, context: RunContext, places: Vector) -> None:
        result = tools.ordinary_kriging(
            places, field=FIELD, cell_size=10, context=context, **GIVEN
        )
        spots = [(55, 35), (25, 25), (95, 95)]
        value, error = kr.Kriging(
            np.array(SPOTS, float),
            np.array(VALUES),
            kr.Variogram("spherical", 1, 50, 80),
            6,
        )(np.array(spots, float))
        assert at(result, spots) == pytest.approx(value, rel=1e-5)
        assert at(result, spots, 2) == pytest.approx(error, rel=1e-5)
        assert at(result, SPOTS, 2) == pytest.approx([0] * 6, abs=1e-3)
        with rasterio.open(result.path) as file:
            assert file.descriptions == ("Estimate", "Standard error")
        assert "spherical, nugget 1, sill 50, range 80 m" in log_of(context)
        single = tools.ordinary_kriging(
            places, field=FIELD, cell_size=10, errors=False, context=context, **GIVEN
        )
        with rasterio.open(single.path) as file:
            assert file.count == 1
        np.testing.assert_array_equal(cells(single), cells(result))

    @pytest.mark.parametrize(
        "change",
        [
            {"model": "exponential"},
            {"model": "gaussian"},
            {"nugget": 20},
            {"range": 30},
            {"neighbours": 3},
        ],
    )
    def test_settings_matter(
        self, context: RunContext, places: Vector, change: dict[str, Any]
    ) -> None:
        options = {"field": FIELD, "cell_size": 10, "context": context}
        first = tools.ordinary_kriging(places, **options, **GIVEN)
        other = tools.ordinary_kriging(places, **options, **{**GIVEN, **change})
        assert not np.allclose(cells(first), cells(other), atol=0.01)
        assert at(other, SPOTS) == pytest.approx(VALUES, abs=1e-3)

    def test_sill_only_changes_the_error(
        self, context: RunContext, places: Vector
    ) -> None:
        options = {"field": FIELD, "cell_size": 10, "context": context}
        settings = {**GIVEN, "nugget": 0}
        first = tools.ordinary_kriging(places, **options, **settings)
        other = tools.ordinary_kriging(places, **options, **{**settings, "sill": 200})
        np.testing.assert_allclose(cells(first), cells(other), rtol=1e-5)
        np.testing.assert_allclose(2 * cells(first, 2), cells(other, 2), rtol=1e-4)

    def test_wrong_settings(self, context: RunContext, places: Vector) -> None:
        options = {"field": FIELD, "cell_size": 10, "context": context}
        with pytest.raises(ToolError, match="nugget must not be above"):
            tools.ordinary_kriging(places, nugget=5, sill=4, **options)
        with pytest.raises(ToolError, match="sill must be above 0"):
            tools.ordinary_kriging(places, sill=0, **options)
        with pytest.raises(ToolError, match="at least 0"):
            tools.ordinary_kriging(places, nugget=-1, **options)

    def test_too_much_work(
        self, context: RunContext, places: Vector, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(kriging, "_WORK", 500)
        with pytest.raises(ToolError, match="too long"):
            tools.ordinary_kriging(places, field=FIELD, cell_size=10, context=context)

    @pytest.mark.parametrize("trend", ["plane", "curved"])
    def test_universal(
        self, context: RunContext, make_sites: MakeSites, trend: str
    ) -> None:
        random = np.random.default_rng(5)
        spots = random.uniform(0, 1000, (40, 2))
        x, y = spots.T / 1000
        values = 50 + 30 * x - 20 * y + (0 if trend == "plane" else 40 * x * y)
        layer = make_sites(spots.tolist(), values.tolist())
        result = tools.universal_kriging(
            layer, field=FIELD, cell_size=50, margin=500, trend=trend, context=context
        )
        assert "The trend goes through all points" in log_of(context)
        # Far outside, the trend goes on.
        far = [(-425, -425), (1425, 1425), (525, 475)]
        a, b = np.array(far).T / 1000
        wanted = 50 + 30 * a - 20 * b + (0 if trend == "plane" else 40 * a * b)
        assert at(result, far) == pytest.approx(wanted, abs=0.05)

        noisy = make_sites(spots.tolist(), (values + random.normal(size=40)).tolist())
        options = {"field": FIELD, "cell_size": 50, "context": context}
        settings = {"model": "exponential", "nugget": 0.1, "sill": 1, "range": 300}
        result = tools.universal_kriging(noisy, trend=trend, **options, **settings)
        shape = kr.Variogram("exponential", 0.1, 1, 300)
        middle = (spots.min(axis=0) + spots.max(axis=0)) / 2
        true = kr.Kriging(
            spots - middle,
            read_values(context, noisy),
            shape,
            24,
            kr.trend(1 if trend == "plane" else 2, 500),
        )
        spot = np.array([[525.0, 475]])
        assert at(result, spot.tolist()) == pytest.approx(
            true(spot - middle)[0], rel=1e-4
        )

    def test_universal_needs_points(self, context: RunContext, places: Vector) -> None:
        options = {"field": FIELD, "cell_size": 10, "context": context}
        with pytest.raises(ToolError, match="8 or more"):
            tools.universal_kriging(places, trend="curved", **options)
        with pytest.raises(ToolError, match="points and neighbours are needed"):
            tools.universal_kriging(places, neighbours=3, **options)

    def test_indicator(self, context: RunContext, make_sites: MakeSites) -> None:
        # High values in the east; one of them is huge.
        spots = [(x, y) for x in range(5, 200, 20) for y in (5, 47, 95)]
        values = [1e9 if s == (185, 47) else float(s[0]) for s in spots]
        layer = make_sites(spots, values)
        options = {"field": FIELD, "cell_size": 10, "context": context}
        result = tools.indicator_kriging(layer, limit=105, **options)
        found = cells(result)
        # Exactly the limit is not above it.
        assert at(result, [(105, 5), (125, 5), (5, 5), (185, 95)]) == pytest.approx(
            [0, 1, 0, 1], abs=1e-5
        )
        assert found.min() >= 0
        assert found.max() <= 1
        middle = at(result, [(115, 25)])[0]
        assert 0.2 < middle < 0.8
        given = {"model": "spherical", "nugget": 0.05, "sill": 0.25, "range": 60}
        result = tools.indicator_kriging(layer, limit=105, **options, **given)
        value, _ = kr.Kriging(
            np.array(spots, float),
            (np.array(values) > 105).astype(float),
            kr.Variogram("spherical", 0.05, 0.25, 60),
            24,
        )(np.array([[115.0, 25]]))
        assert at(result, [(115, 25)]) == pytest.approx(value.clip(0, 1), abs=1e-5)
        with pytest.raises(ToolError, match="above 1;"):
            tools.indicator_kriging(layer, limit=1, **options)
        with pytest.raises(ToolError, match=r"at or below 1e\+09"):
            tools.indicator_kriging(layer, limit=1e9, **options)


def read_values(context: RunContext, layer: Vector) -> np.ndarray:
    ws = Workspace.of(context)
    found = _raster.read_points(ws, context, layer, CRS.from_epsg(UTM), FIELD)
    return found.values


class TestRegressionKriging:
    @pytest.fixture
    def make_raster(self, tmp_path: Path) -> Callable[..., Raster]:
        """Write rasters of 100 by 100 metres above the points."""
        count = 0

        def _make(values: np.ndarray, size: float = 10, srid: int = UTM) -> Raster:
            nonlocal count
            count += 1
            path = tmp_path / f"predictor{count}.tif"
            corner = (X, Y + 100) if srid == UTM else (15, 45.1)
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                count=1,
                height=values.shape[0],
                width=values.shape[1],
                dtype="float32",
                crs=CRS.from_epsg(srid),
                transform=Affine(size, 0, corner[0], 0, -size, corner[1]),
                nodata=-1,
            ) as file:
                file.write(values.astype("float32"), 1)
            return Raster(path, f"p{count}")

        return _make

    def test_the_rasters_explain_everything(
        self,
        context: RunContext,
        make_sites: MakeSites,
        make_raster: Callable[..., Raster],
    ) -> None:
        random = np.random.default_rng(6)
        one, two = random.uniform(0, 50, (2, 10, 10)).round(1)
        rows = [(9 - (y - 5) // 10, (x - 5) // 10) for x, y in SPOTS]
        values = [100 + 2 * one[at_] - 3 * two[at_] for at_ in rows]
        one[0, 0] = -1
        layer = make_sites(SPOTS, values)
        result = tools.regression_kriging(
            layer, [make_raster(one), make_raster(two)], field=FIELD, context=context
        )
        expected = np.where(one == -1, np.nan, 100 + 2 * one - 3 * two)
        np.testing.assert_allclose(cells(result), expected, atol=1e-3)
        assert np.isnan(cells(result, 2)[0, 0])
        assert "100 + 2 * p1 - 3 * p2; this explains 100%" in log_of(context)

    def test_the_rest_is_kriged(
        self,
        context: RunContext,
        make_sites: MakeSites,
        make_raster: Callable[..., Raster],
    ) -> None:
        heights = np.random.default_rng(7).uniform(0, 50, (10, 10)).round(1)
        layer = make_sites(SPOTS, VALUES)
        options = {"field": FIELD, "context": context, **GIVEN}
        result = tools.regression_kriging(layer, [make_raster(heights)], **options)
        assert at(result, SPOTS) == pytest.approx(VALUES, abs=1e-3)
        known = np.array([heights[9 - (y - 5) // 10, (x - 5) // 10] for x, y in SPOTS])
        slope, base = np.polyfit(known, VALUES, 1)
        rest, error = kr.Kriging(
            np.array(SPOTS, float),
            np.array(VALUES) - base - slope * known,
            kr.Variogram("spherical", 1, 50, 80),
            6,
        )(np.array([[25.0, 25]]))
        expected = base + slope * heights[7, 2] + rest
        assert at(result, [(25, 25)]) == pytest.approx(expected, rel=1e-5)
        assert at(result, [(25, 25)], 2) == pytest.approx(error, rel=1e-5)
        single = tools.regression_kriging(
            layer, [make_raster(heights)], errors=False, **options
        )
        with rasterio.open(single.path) as file:
            assert file.count == 1

    def test_wrong_rasters(
        self,
        context: RunContext,
        make_sites: MakeSites,
        make_raster: Callable[..., Raster],
    ) -> None:
        layer = make_sites([*SPOTS, (500, 500)], [*VALUES, 3])
        random = np.random.default_rng(8).uniform(0, 50, (10, 10))
        good, flat = make_raster(random), make_raster(np.full((10, 10), 0.1))

        def fails(message: str, *rasters: Raster, **settings: Any) -> None:
            with pytest.raises(ToolError, match=message):
                tools.regression_kriging(
                    layer, list(rasters), field=FIELD, context=context, **settings
                )

        fails("p2 has the same value", good, flat)
        fails("say the same", good, make_raster(2 * random + 1))
        fails("no band 2", good, band=2)
        fails("7 or more|At least 7", good, make_raster(random[:, ::-1]), flat, flat)
        fails("At least 4 points on all", make_raster(random[:3]))
        assert "points are on empty cells or outside" in log_of(context)

    def test_in_degrees(
        self,
        context: RunContext,
        make_sites: MakeSites,
        make_raster: Callable[..., Raster],
    ) -> None:
        # A raster of 0.1 degrees, and a value that is its value plus one.
        _, across = np.indices((20, 20))
        raster = make_raster(across, 0.005, 4326)
        spots = [(15.0 + x / 1000, 45 + y / 1000) for x, y in SPOTS]
        layer = make_sites(spots, [(x - 2.5) / 5 + 1 for x, _ in SPOTS], srid=4326)
        result = tools.regression_kriging(layer, [raster], field=FIELD, context=context)
        with _raster.open_raster(result) as reader:
            assert reader.grid.crs.to_epsg() == UTM
        lon, _ = degrees_of(result)
        found = cells(result)
        # Cells at the edge of the raster have no neighbour to interpolate with.
        inside = np.isfinite(found) & (lon > 15.003) & (lon < 15.097)
        assert inside.sum() > 200
        expected = (lon - 15) / 0.005 - 0.5 + 1
        # GDAL converts positions with an error of up to 1/8 of a cell.
        np.testing.assert_allclose(found[inside], expected[inside], atol=0.2)


class TestReports:
    def test_variogram(self, context: RunContext, make_sites: MakeSites) -> None:
        layer = make_sites([(0, 0), (100, 0), (200, 0)], [0, 1, 4])
        report = tools.variogram(
            layer,
            field=FIELD,
            classes=3,
            model="spherical",
            nugget=1,
            sill=9,
            range=200,
            context=context,
        )
        assert report.values["Points"] == 3
        assert report.values["Pairs"] == 3
        assert report.values["Model"] == "spherical"
        assert report.values["Nugget / sill"] == pytest.approx(1 / 9)
        assert report.values["Range (m)"] == 200
        # Two pairs of 100 metres: halves of 1 and 9; the model is 1 + 8 * 0.6875.
        table = report.tables[0].rows
        assert table[0] == pytest.approx([100, 2, 2.5, 6.5])
        assert table[1] == pytest.approx([200, 1, 8, 9])
        error = math.sqrt((2 * 4**2 + 1) / 3)
        assert report.values["Mean error of the model"] == pytest.approx(error)
        [chart] = report.charts
        assert chart.x == pytest.approx([100, 200])
        assert chart.series["Measured"] == pytest.approx([2.5, 8])
        near = tools.variogram(
            layer, field=FIELD, maximum_distance=150, context=context
        )
        assert near.values["Pairs"] == 2
        assert near.values["Model"] in kr.MODELS
        with pytest.raises(ToolError, match="larger distance"):
            tools.variogram(layer, field=FIELD, maximum_distance=50, context=context)
        with pytest.raises(ToolError, match="3 or more"):
            tools.variogram(
                dataclasses.replace(layer, fids=(1, 2)), field=FIELD, context=context
            )

    def test_variogram_in_degrees(
        self, context: RunContext, make_sites: MakeSites
    ) -> None:
        layer = make_sites([(15, 45), (15.01, 45), (15.02, 45)], [0, 1, 4], srid=4326)
        report = tools.variogram(layer, field=FIELD, classes=3, context=context)
        assert report.tables[0].rows[0][0] == pytest.approx(788.5, rel=1e-3)

    def test_cross_validation_by_hand(
        self, context: RunContext, make_sites: MakeSites
    ) -> None:
        random = np.random.default_rng(9)
        spots = random.uniform(0, 1000, (30, 2)).round(1)
        values = random.normal(10, 3, 30).round(2)
        layer = make_sites(spots.tolist(), values.tolist())
        given = {"model": "exponential", "nugget": 1, "sill": 9, "range": 300}
        report = tools.interpolation_cross_validation(
            layer, field=FIELD, context=context, **given
        )
        rows = {row[0]: row for row in report.tables[0].rows}
        assert len(rows) == 7

        def errors(estimate: Callable[..., float]) -> np.ndarray:
            return np.array(
                [
                    estimate(np.delete(spots, i, 0), np.delete(values, i), spots[i])
                    - values[i]
                    for i in range(30)
                ]
            )

        def nearest(p: np.ndarray, v: np.ndarray, spot: np.ndarray) -> float:
            return v[np.hypot(*(p - spot).T).argmin()]

        def inverse(p: np.ndarray, v: np.ndarray, spot: np.ndarray) -> float:
            away = np.hypot(*(p - spot).T)
            near = np.argsort(away)[:12]
            return (v[near] / away[near] ** 2).sum() / (1 / away[near] ** 2).sum()

        def kriged(p: np.ndarray, v: np.ndarray, spot: np.ndarray) -> float:
            shape = kr.Variogram("exponential", 1, 9, 300)
            return kr.Kriging(p, v, shape, 24)(spot[None])[0][0]

        def plane(p: np.ndarray, v: np.ndarray, spot: np.ndarray) -> float:
            # The triangle whose circle holds no other point.
            for i in range(29):
                for j in range(i):
                    for k in range(j):
                        three = p[[i, j, k]]
                        matrix = np.column_stack([three, np.ones(3)])
                        share = np.linalg.solve(matrix.T, [*spot, 1])
                        if share.min() < 0:
                            continue
                        squares = -(three**2).sum(axis=1)
                        a, b, c = np.linalg.solve(matrix, squares)
                        inside = (p**2).sum(axis=1) + p @ [a, b] + c < -1e-3
                        if not inside.any():
                            return float(share @ v[[i, j, k]])
            return math.nan

        linear = errors(plane)
        fair = np.isfinite(linear)
        assert report.values["Points compared"] == fair.sum() < 30
        assert report.values["Points tested"] == 30
        assert rows["Linear (TIN)"][5] == fair.sum()
        for name, own in (
            ("Linear (TIN)", linear),
            ("Nearest neighbour", errors(nearest)),
            ("Inverse distance weighting", errors(inverse)),
            ("Ordinary kriging", errors(kriged)),
        ):
            own = own[fair]
            assert rows[name][1:5] == pytest.approx(
                [
                    math.sqrt((own**2).mean()),
                    np.abs(own).mean(),
                    own.mean(),
                    np.abs(own).max(),
                ],
                abs=1e-6,
            )
        order = [row[1] for row in report.tables[0].rows]
        assert order == sorted(order)
        assert report.values["Best method"] == report.tables[0].rows[0][0]
        assert report.charts[0].x[0] == report.values["Best method"]

    def test_cross_validation_of_a_plane(
        self, context: RunContext, make_sites: MakeSites
    ) -> None:
        spots = np.random.default_rng(10).uniform(0, 1000, (80, 2)).tolist()
        layer = make_sites(spots, [x + 2 * y for x, y in spots])
        report = tools.interpolation_cross_validation(
            layer, field=FIELD, sample=20, seed=1, context=context
        )
        rows = {row[0]: row[1] for row in report.tables[0].rows}
        for name in ("Linear (TIN)", "Cubic", "Natural neighbour", "Thin plate spline"):
            assert rows[name] < 1e-3
        assert rows["Nearest neighbour"] > 10
        assert report.values["Points tested"] == 20
        again = tools.interpolation_cross_validation(
            layer, field=FIELD, sample=20, seed=1, context=context
        )
        assert again == report
        tools.interpolation_cross_validation(
            layer, field=FIELD, sample=20, context=context
        )
        assert "Seed: " in log_of(context)

    def test_cross_validation_needs_an_inner_point(
        self, context: RunContext, make_sites: MakeSites
    ) -> None:
        angle = np.arange(6) / 6 * math.tau + 0.1
        ring = np.column_stack([np.cos(angle), np.sin(angle)]) * 100
        layer = make_sites(ring.tolist(), range(6))
        with pytest.raises(ToolError, match="outline"):
            tools.interpolation_cross_validation(layer, field=FIELD, context=context)
        few = dataclasses.replace(layer, fids=(1, 2, 3, 4))
        with pytest.raises(ToolError, match="5 or more"):
            tools.interpolation_cross_validation(few, field=FIELD, context=context)
