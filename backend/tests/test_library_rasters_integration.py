"""Integration: raster tools that read or make vector layers and tables."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from mapviewer import Raster, RunContext, ToolError, Vector, library, tools
from mapviewer.library import _raster
from mapviewer.postgis import Workspace
from psycopg import sql
from rasterio import Affine
from rasterio.crs import CRS  # ty: ignore[import-not-found]

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
MakeRaster = Callable[..., Raster]
NAN = math.nan
UTM = 32633
X, Y = 500_000, 5_000_000


@pytest.fixture
def make(tmp_path: Path) -> MakeRaster:
    """Write a raster whose north-west corner is at ``X``, ``Y``."""
    count = 0

    def _make(
        values: Any,
        dtype: str = "float32",
        *,
        nodata: float | None = None,
        srid: int = UTM,
        corner: tuple[float, float] = (X, Y),
        size: float = 10,
    ) -> Raster:
        nonlocal count
        count += 1
        data = np.asarray(values, dtype)
        path = tmp_path / f"source{count}.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            count=1,
            height=data.shape[0],
            width=data.shape[1],
            dtype=dtype,
            crs=CRS.from_epsg(srid),
            transform=Affine(size, 0, corner[0], 0, -size, corner[1]),
            nodata=nodata,
        ) as file:
            file.write(data, 1)
        return Raster(path, f"r{count}")

    return _make


@pytest.fixture
def layer(make_vector: MakeVector) -> MakeVector:
    """Create a layer in the system of the rasters."""

    def _layer(*wkt: str, srid: int = UTM) -> Vector:
        return make_vector(*wkt, srid=srid)

    return _layer


def box(x: float, y: float, width: float, height: float) -> str:
    """Return a rectangle; ``x`` and ``y`` are counted from the corner, south down."""
    west, north = X + x, Y - y
    east, south = west + width, north - height
    return (
        f"POLYGON(({west} {north}, {east} {north}, {east} {south}, {west} {south},"
        f" {west} {north}))"
    )


def point(x: float, y: float) -> str:
    return f"POINT({X + x} {Y - y})"


def line(*points: tuple[float, float]) -> str:
    return f"LINESTRING({', '.join(f'{X + x} {Y - y}' for x, y in points)})"


def cells(raster: Raster) -> np.ndarray:
    with _raster.open_raster(raster) as reader:
        return reader.read_all(1).astype(float)


def same(raster: Raster, expected: Any, **options: Any) -> None:
    np.testing.assert_allclose(cells(raster), expected, **options)


class TestVectorIntoRaster:
    def test_clip(
        self, make: MakeRaster, layer: MakeVector, context: RunContext
    ) -> None:
        raster = make(np.arange(1, 17).reshape(4, 4), "uint8")
        mask = layer(box(10, 10, 20, 20))
        same(
            tools.clip_raster_by_mask_layer(raster, mask, context=context),
            [[6, 7], [10, 11]],
        )
        result = tools.clip_raster_by_mask_layer(
            raster, mask, invert=True, context=context
        )
        assert np.isnan(cells(result)).sum() == 4
        outside = layer(box(5000, 0, 10, 10))
        with pytest.raises(ToolError, match="outside"):
            tools.clip_raster_by_mask_layer(raster, outside, context=context)

    def test_clip_with_a_mask_in_degrees(
        self, make: MakeRaster, make_vector: MakeVector, context: RunContext
    ) -> None:
        raster = make(np.ones((4, 4)))
        # The central meridian is the western border of the raster.
        mask = make_vector("POLYGON((14 40, 16 40, 16 50, 14 50, 14 40))", srid=4326)
        same(
            tools.clip_raster_by_mask_layer(raster, mask, context=context),
            np.ones((4, 4)),
        )

    def test_burn(
        self, make: MakeRaster, layer: MakeVector, context: RunContext
    ) -> None:
        raster = make([[7, 7, 7]], "uint8")
        shapes = layer(box(0, 0, 20, 10), box(10, 0, 10, 10))
        result = tools.burn_features_into_raster(
            raster, shapes, field="value", context=context
        )
        same(result, [[1, 2, 7]])
        result = tools.burn_features_into_raster(
            raster, shapes, value=300, context=context
        )
        same(result, [[300, 300, 7]])
        with pytest.raises(ToolError, match="numbers"):
            tools.burn_features_into_raster(
                raster, shapes, field="name", context=context
            )

    def test_rasterize(self, layer: MakeVector, context: RunContext) -> None:
        shapes = layer(box(0, 0, 20, 20), box(10, 10, 20, 10))
        result = tools.rasterize_vector(shapes, field="value", context=context)
        same(result, [[1, 1, NAN], [1, 2, 2]])
        selected = dataclasses.replace(shapes, fids=(2,))
        same(tools.rasterize_vector(selected, value=0.5, context=context), [[0.5, 0.5]])
        result = tools.rasterize_vector(shapes, fill=0, context=context)
        same(result, [[1, 1, 0], [1, 1, 1]])
        with pytest.raises(ToolError, match="larger cells"):
            tools.rasterize_vector(shapes, cell_size=0.0001, context=context)

    def test_constant(self, make_vector: MakeVector, context: RunContext) -> None:
        shapes = make_vector("LINESTRING(15 45, 15.01 45.01)", srid=4326)
        result = tools.constant_raster(shapes, value=2.5, context=context)
        with rasterio.open(result.path) as file:
            assert file.crs.to_epsg() == 32633
            assert (file.read(1) == 2.5).all()
            assert file.height == pytest.approx(111, abs=2)


class TestRasterIntoVector:
    def test_polygons(
        self, workspace: Workspace, make: MakeRaster, context: RunContext
    ) -> None:
        raster = make([[1, 1, 2], [0, 1, 2]], "uint8")
        result = tools.raster_to_polygons(raster, field="class", context=context)
        assert result.srid == UTM
        rows = read_rows(workspace, result, "class, ST_Area(geom)")
        assert sorted(rows) == [(0, 100), (1, 300), (2, 200)]
        result = tools.raster_to_polygons(raster, skip_zero=True, context=context)
        assert len(read_rows(workspace, result, "fid")) == 2

    def test_points(
        self, workspace: Workspace, make: MakeRaster, context: RunContext
    ) -> None:
        result = tools.raster_to_points(make([[1.5, 9]], nodata=9), context=context)
        rows = read_rows(workspace, result, "value, ST_AsText(ST_GeometryN(geom, 1))")
        assert rows == [(1.5, f"POINT({X + 5} {Y - 5})")]

    def test_outlines(
        self, workspace: Workspace, make: MakeRaster, context: RunContext
    ) -> None:
        raster = make([[1, 0], [1, 1]], "uint8", nodata=0)
        result = tools.raster_footprint(raster, context=context)
        assert read_rows(workspace, result, "ST_Area(geom), name") == [
            (300, raster.name)
        ]
        result = tools.raster_extent_to_polygon(raster, context=context)
        assert read_rows(workspace, result, "ST_Area(geom), columns") == [(400, 2)]

    def test_extract(
        self,
        workspace: Workspace,
        make: MakeRaster,
        layer: MakeVector,
        context: RunContext,
    ) -> None:
        raster = make([[1, 2, 3]])
        points = layer(point(5, 5), point(20, 5), point(900, 5))
        result = tools.extract_values_to_points(
            points, raster, method="bilinear", context=context
        )
        # The layer has a field "value" already.
        assert read_rows(workspace, result, "name, value_2") == [
            ("f1", 1),
            ("f2", 2.5),
            ("f3", None),
        ]
        result = tools.extract_values_from_several_rasters(
            points, [raster, make([[7, 8, 9]])], context=context
        )
        assert read_rows(workspace, result, "r1, r2")[0] == (1, 7)
        with pytest.raises(ToolError, match="no single points"):
            tools.extract_values_to_points(
                layer(line((0, 0), (5, 5))), raster, context=context
            )

    def test_profile(
        self,
        workspace: Workspace,
        make: MakeRaster,
        layer: MakeVector,
        context: RunContext,
    ) -> None:
        lines = layer(line((5, 5), (25, 5)))
        result = tools.raster_value_profile(lines, make([[1, 2, 3]]), context=context)
        rows = read_rows(workspace, result, "line, distance, value")
        assert [row[2] for row in rows] == [1, 2, 3]
        # The scale of the projection is 0.9996 at its central meridian.
        assert rows[-1][1] == pytest.approx(20 / 0.9996, rel=1e-5)


class TestZones:
    def test_statistics(
        self,
        workspace: Workspace,
        make: MakeRaster,
        layer: MakeVector,
        context: RunContext,
    ) -> None:
        raster = make([[1, 2, 2, 9], [5, 6, 2, 9]], "uint8", nodata=9)
        zones = layer(
            box(0, 0, 20, 20),
            box(10, 0, 20, 20),  # overlaps the first
            box(1, 1, 2, 2),  # smaller than a cell
            box(9000, 0, 10, 10),  # outside
        )
        names = "count, sum, median, majority, variety"
        result = tools.zonal_statistics(
            zones, raster, statistics=names, context=context
        )
        columns = "name, count, sum, median, majority, variety, area"
        assert read_rows(workspace, result, columns) == [
            ("f1", 4, 14, 3.5, 1, 4, 400),
            ("f2", 4, 12, 2, 2, 2, 400),
            ("f3", 1, 1, 1, 1, 1, 100),
            ("f4", 0, None, None, None, 0, 0),
        ]
        assert any("contain no centre" in entry.message for entry in context.entries)
        table = tools.zonal_statistics_as_table(
            zones, raster, prefix="r_", context=context
        )
        assert not isinstance(table, Vector)
        assert read_rows(workspace, table, "r_mean")[0] == (3.5,)
        with pytest.raises(ToolError, match="Unknown statistic"):
            tools.zonal_statistics(zones, raster, statistics="average", context=context)

    def test_hole_and_selection(
        self,
        workspace: Workspace,
        make: MakeRaster,
        layer: MakeVector,
        context: RunContext,
    ) -> None:
        west, north = X, Y
        ring = (
            f"POLYGON(({west} {north}, {west + 30} {north}, {west + 30} {north - 30},"
            f" {west} {north - 30}, {west} {north}), ({west + 10} {north - 10},"
            f" {west + 20} {north - 10}, {west + 20} {north - 20},"
            f" {west + 10} {north - 20}, {west + 10} {north - 10}))"
        )
        zones = dataclasses.replace(layer(box(0, 0, 10, 10), ring), fids=(2,))
        result = tools.zonal_statistics(zones, make(np.ones((3, 3))), context=context)
        assert read_rows(workspace, result, "name, count") == [("f2", 8)]

    def test_true_area_in_degrees(
        self,
        workspace: Workspace,
        make: MakeRaster,
        make_vector: MakeVector,
        context: RunContext,
    ) -> None:
        raster = make(np.ones((50, 50)), srid=4326, corner=(15, 45), size=0.001)
        zones = make_vector(
            "POLYGON((15 44.95, 15.05 44.95, 15.05 45, 15 45, 15 44.95))", srid=4326
        )
        result = tools.zonal_statistics(zones, raster, context=context)
        [(area, true)] = read_rows(workspace, result, "area, ST_Area(geom::geography)")
        assert area == pytest.approx(true, rel=1e-4)

    def test_majority_and_histogram(
        self,
        workspace: Workspace,
        make: MakeRaster,
        layer: MakeVector,
        context: RunContext,
    ) -> None:
        raster = make([[1, 2, 2], [1, 1, 2]], "uint8")
        zones = layer(box(0, 0, 20, 20), box(20, 0, 10, 20))
        result = tools.zonal_majority(zones, raster, context=context)
        rows = read_rows(workspace, result, "majority, majority_percent")
        assert rows == [(1, 75), (2, 100)]
        result = tools.zonal_histogram(zones, raster, context=context)
        assert read_rows(workspace, result, "class_1, class_2") == [(3, 1), (0, 2)]
        with pytest.raises(ToolError, match="not a polygon"):
            tools.zonal_majority(layer(point(5, 5)), raster, context=context)


class TestTables:
    def test_two_rasters(
        self, workspace: Workspace, make: MakeRaster, context: RunContext
    ) -> None:
        before = make([[1, 1, 2, 9]], "uint8", nodata=9)
        after = make([[1, 2, 2, 2]], "uint8")
        table = tools.cross_tabulate_rasters(before, after, context=context)
        rows = read_rows(workspace, table, "first, second, cells, area")
        assert rows == [(1, 1, 1, 100), (1, 2, 1, 100), (2, 2, 1, 100)]
        table = tools.change_matrix(before, after, unit="cells", context=context)
        rows = read_rows(workspace, table, "from_class, to_1, to_2, total")
        assert rows == [(1, 1, 1, 2), (2, 0, 1, 1)]

    def test_values_and_patches(
        self, workspace: Workspace, make: MakeRaster, context: RunContext
    ) -> None:
        raster = make([[1, 0, 1], [0, 0, 1]], "uint8")
        table = tools.unique_values_report(raster, context=context)
        rows = read_rows(workspace, table, "value, cells, area, percent")
        assert rows == [(0, 3, 300, 50), (1, 3, 300, 50)]
        table = tools.patch_area(raster, context=context)
        rows = read_rows(workspace, table, "patch, value, cells, area")
        assert rows == [(1, 1, 1, 100), (2, 1, 2, 200)]


class TestDistance:
    def test_distance_and_allocation(
        self, layer: MakeVector, context: RunContext
    ) -> None:
        points = layer(point(5, 5), point(45, 5))
        result = tools.euclidean_distance(points, margin=0, context=context)
        same(result, [[0, 10, 20, 10, 0]])
        result = tools.euclidean_distance(
            points, margin=0, maximum_distance=15, context=context
        )
        same(result, [[0, 10, NAN, 10, 0]])
        result = cells(tools.euclidean_allocation(points, margin=0, context=context))
        assert result[0, [0, 1, 3, 4]].tolist() == [1, 1, 2, 2]
        result = tools.euclidean_allocation(
            points, margin=0, field="value", context=context
        )
        assert cells(result)[0, 4] == 2

    def test_cost(
        self,
        workspace: Workspace,
        make: MakeRaster,
        layer: MakeVector,
        context: RunContext,
    ) -> None:
        cost = make([[1, 1, 1], [1, NAN, 1], [1, 1, 1]])
        result = tools.cost_distance(layer(point(5, 5)), cost, context=context)
        root = 10 * math.sqrt(2)
        same(
            result,
            [[0, 10, 20], [10, NAN, 10 + root], [20, 10 + root, 20 + root]],
            rtol=1e-6,
        )
        path = tools.least_cost_path(
            layer(point(5, 5), point(25, 25)), cost, context=context
        )
        columns = "from_point, to_point, cost, length, ST_Length(geom)"
        [row] = read_rows(workspace, path, columns)
        assert row[:2] == (1, 2)
        assert row[2:] == pytest.approx([20 + root] * 3)
        with pytest.raises(ToolError, match="above 0"):
            tools.cost_distance(layer(point(5, 5)), make([[0, 1]]), context=context)


class TestTerrain:
    def test_contours(
        self, workspace: Workspace, make: MakeRaster, context: RunContext
    ) -> None:
        heights = make(np.arange(20)[None, :] * np.ones((10, 1)))
        lines = tools.contour_lines(heights, interval=5, base=2.5, context=context)
        rows = read_rows(
            workspace, lines, f"height, ST_X(ST_Centroid(geom)) - {X}, ST_Length(geom)"
        )
        assert sorted(row[0] for row in rows) == [2.5, 7.5, 12.5, 17.5]
        for height, x, length in rows:
            assert x == pytest.approx(height * 10 + 5, abs=0.1)
            assert length == pytest.approx(100, abs=11)
        bands = tools.contour_polygons(heights, interval=10, context=context)
        rows = read_rows(workspace, bands, "lower, upper, ST_Area(geom)")
        assert sorted(row[:2] for row in rows) == [(0, 10), (10, 19)]
        assert sum(row[2] for row in rows) == pytest.approx(20_000, rel=0.01)
        with pytest.raises(ToolError, match="contours"):
            tools.contour_lines(heights, interval=0.0001, context=context)

    @pytest.mark.parametrize(
        ("low", "high", "expected"),
        [
            (3, 20, {(3, 10), (10, 20), (20, 20)}),  # the summit is on a limit
            (3, 25, {(3, 10), (10, 20), (20, 25)}),
            (-25, -5, {(-25, -20), (-20, -10), (-10, -5)}),
            (5, 5, {(5, 5)}),  # completely flat
        ],
    )
    def test_contour_polygons_of_a_flat_summit(
        self,
        workspace: Workspace,
        make: MakeRaster,
        context: RunContext,
        low: float,
        high: float,
        expected: set[tuple[float, float]],
    ) -> None:
        values = np.full((10, 20), low)
        values[3:7, 5:12] = high
        bands = tools.contour_polygons(make(values), interval=10, context=context)
        rows = read_rows(workspace, bands, "lower, upper, ST_Area(geom)")
        assert {row[:2] for row in rows} == expected
        assert sum(row[2] for row in rows) == pytest.approx(20_000, rel=1e-3)

    def test_profile_and_line_of_sight(
        self,
        workspace: Workspace,
        make: MakeRaster,
        layer: MakeVector,
        context: RunContext,
    ) -> None:
        wall = np.where(np.arange(20) == 5, 20.0, 0.0)[None, :] * np.ones((3, 1))
        heights = make(wall)
        lines = layer(line((5, 15), (195, 15)))
        report = tools.elevation_profile(lines, heights, context=context)
        row = report.tables[0].rows[0]
        assert row[2:4] == pytest.approx([0, 20], abs=0.5)
        assert row[5] == pytest.approx(row[6])
        result = tools.line_of_sight(lines, heights, context=context)
        rows = read_rows(workspace, result, "visible, target_visible, distance, length")
        assert [row[0] for row in rows] == [True, False]
        assert not rows[0][1]
        assert rows[1][2] == pytest.approx(50, abs=10)
        assert sum(row[3] for row in rows) == pytest.approx(190, rel=0.01)

    def test_viewshed(
        self, make: MakeRaster, layer: MakeVector, context: RunContext
    ) -> None:
        heights = np.zeros((41, 41))
        heights[:, 25] = 50  # a wall in the east
        heights[0, 0] = NAN
        points = layer(point(205, 205))
        result = cells(tools.viewshed(points, make(heights), context=context))
        assert result[20, 22] == 1
        assert result[20, 25] == 1
        assert result[20, 30:].sum() == 0
        assert np.isnan(result[0, 0])
        near = tools.viewshed(
            points, make(heights), maximum_distance=50, context=context
        )
        assert cells(near)[20, 22] == 1
        assert cells(near)[20, 5] == 0

    def test_flood(
        self,
        workspace: Workspace,
        make: MakeRaster,
        layer: MakeVector,
        context: RunContext,
    ) -> None:
        heights = make([[1, 1, 9, 1], [1, 2, 9, 1]])
        result = tools.flood_extent_by_water_level(
            heights, layer(point(5, 5)), level=3, context=context
        )
        columns = "ST_Area(geom), area, volume, greatest_depth"
        assert read_rows(workspace, result, columns) == [(400, 400, 700, 2)]
        with pytest.raises(ToolError, match="does not touch"):
            tools.flood_extent_by_water_level(
                heights, layer(point(25, 5)), level=3, context=context
            )


class TestHydrology:
    @pytest.fixture
    def direction(self, make: MakeRaster, context: RunContext) -> Raster:
        """All water runs to the middle column and then south."""
        row, column = np.indices((30, 21))
        heights = np.abs(column - 10) * 3.0 + (30 - row)
        return tools.flow_direction_d8(make(heights), context=context)

    def test_streams_and_watersheds(
        self,
        workspace: Workspace,
        layer: MakeVector,
        context: RunContext,
        direction: Raster,
    ) -> None:
        water = tools.flow_accumulation(direction, context=context)
        streams = tools.stream_network(water, limit=100, context=context)
        lines = tools.streams_to_lines(streams, direction, context=context)
        [(length, stored, south)] = read_rows(
            workspace,
            lines,
            "ST_Length(geom), length, ST_Y(ST_EndPoint(ST_GeometryN(geom, 1)))",
        )
        assert length == stored
        assert south == Y - 295  # lines point downstream
        points = layer(point(85, 295), point(105, 105), point(5000, 5))
        snapped = tools.snap_pour_points(points, water, distance=25, context=context)
        rows = read_rows(
            workspace,
            snapped,
            "name, moved, ST_X(ST_GeometryN(geom, 1)), accumulation",
        )
        assert rows[0][:3] == ("f1", 20, X + 105)
        assert rows[2] == ("f3", None, X + 5000, None)  # stays where it is
        areas = cells(tools.watershed_from_points(direction, snapped, context=context))
        upper, lower = (areas == 2).sum(), (areas == 1).sum()
        assert upper > 0
        assert upper + lower == rows[0][3]


class TestInterpolation:
    @pytest.fixture
    def points(self, layer: MakeVector) -> Vector:
        """Values 1 to 4 on the corners of a square of 100 m."""
        return layer(point(5, 5), point(95, 5), point(5, 95), point(95, 95))

    def test_surfaces(self, points: Vector, context: RunContext) -> None:
        options: dict[str, Any] = {
            "field": "value",
            "cell_size": 10,
            "context": context,
        }
        for tool in (
            tools.inverse_distance_weighting,
            tools.idw_with_search_radius,
            tools.nearest_neighbour_interpolation,
            tools.linear_interpolation_tin,
        ):
            result = cells(tool(points, **options))
            assert result.shape == (10, 10), tool.id
            # South is down: the third point is in the south-west.
            corners = [result[1, 1], result[1, 8], result[8, 1], result[8, 8]]
            assert np.argsort(corners).tolist() == [0, 1, 2, 3], tool.id
            assert np.nanmin(result) >= 0.9999, tool.id
            assert np.nanmax(result) <= 4.0001, tool.id
        near = tools.nearest_neighbour_interpolation(points, radius=20, **options)
        assert np.isnan(cells(near)[4, 4])
        plane = cells(tools.linear_interpolation_tin(points, **options))
        assert plane[4, 4] == pytest.approx(1 + 3 * 40 / 90, abs=0.01)

    def test_densities(
        self, layer: MakeVector, context: RunContext, points: Vector
    ) -> None:
        result = cells(
            tools.kernel_density_heatmap(points, radius=100, context=context)
        )
        assert result.sum() * 100 / 1e6 == pytest.approx(4, rel=0.01)
        result = cells(
            tools.kernel_density_heatmap(
                points, radius=100, weight_field="value", context=context
            )
        )
        assert result.sum() * 100 / 1e6 == pytest.approx(10, rel=0.01)
        lines = layer(line((0, 5), (1000, 5)))
        result = cells(tools.line_density(lines, radius=200, context=context))
        # 400 m of line in a circle with a radius of 200 m.
        middle = result[result.shape[0] // 2, result.shape[1] // 2]
        assert middle == pytest.approx(400 / (math.pi * 200**2) * 1000, rel=0.05)


def test_inputs_are_not_changed(
    workspace: Workspace, make: MakeRaster, layer: MakeVector, context: RunContext
) -> None:
    zones = layer(box(0, 0, 10, 10))
    before = [column.name for column in workspace.columns(zones)]
    raster = make([[1]])
    data = raster.path.read_bytes()
    tools.zonal_statistics(zones, raster, context=context)
    tools.burn_features_into_raster(raster, zones, context=context)
    assert [column.name for column in workspace.columns(zones)] == before
    assert raster.path.read_bytes() == data
    with workspace.connection() as conn:
        row = conn.execute(
            sql.SQL("SELECT count(*) FROM {} AS t").format(workspace.relation(zones))
        ).fetchone()
    assert row == (1,)


# --- mistakes that were made


def test_line_tools_skip_other_shapes(
    make: MakeRaster, layer: MakeVector, context: RunContext
) -> None:
    """A collection stopped them with an internal error."""
    raster = make(np.arange(16).reshape(4, 4))
    lines = layer(
        f"GEOMETRYCOLLECTION({point(5, 5)}, {line((0, 5), (40, 5))})",
        line((5, 5), (35, 5)),
    )
    table = tools.raster_value_profile(lines, raster, step=10, context=context)
    ws = Workspace.of(context)
    assert read_rows(ws, table, "value") == [(0,), (1,), (2,), (3,)]
    report = tools.elevation_profile(lines, raster, step=10, context=context)
    assert len(report.charts) == 1
    result = tools.line_of_sight(lines, raster, context=context)
    assert len(read_rows(ws, result, "fid")) > 0


def test_points_with_an_empty_part_are_sources(
    make: MakeRaster, layer: MakeVector, context: RunContext
) -> None:
    raster = make(np.ones((1, 4)))
    source = layer(f"MULTIPOINT(({X + 5} {Y - 5}), EMPTY)")
    same(tools.cost_distance(source, raster, context=context), [[0, 10, 20, 30]])


def test_names_that_are_reserved(make: MakeRaster, context: RunContext) -> None:
    raster = make([[1, 2]], "uint8")
    for name in ("geom", "fid", "", "x" * 64):
        with pytest.raises(ToolError, match=r"field name|reserved"):
            tools.raster_to_polygons(raster, field=name, context=context)


def test_points_on_one_line_make_no_triangles(
    layer: MakeVector, context: RunContext
) -> None:
    points = layer(point(0, 0), point(50, 50), point(100, 100))
    with pytest.raises(ToolError, match="do not form a triangle"):
        tools.linear_interpolation_tin(points, field="value", context=context)


def test_contours_with_a_base_far_away(make: MakeRaster, context: RunContext) -> None:
    """Counting from there never ended."""
    raster = make([[0, 10], [0, 10]])
    ws = Workspace.of(context)
    polygons = tools.contour_polygons(raster, interval=5, base=1e18, context=context)
    assert read_rows(ws, polygons, "lower") == [(0,), (5,), (10,)]
    lines = tools.contour_lines(raster, interval=6, base=1e18, context=context)
    assert 10**18 % 6 == 4
    assert set(read_rows(ws, lines, "height")) == {(4,), (10,)}


@pytest.mark.parametrize("place", [(5, 5), (25, 15), (45, 25)])
def test_everything_is_visible_on_a_plain(
    make: MakeRaster, layer: MakeVector, context: RunContext, place: tuple[int, int]
) -> None:
    """The program ran out of memory for large distances, and hid cells next to it."""
    raster = make(np.zeros((3, 5)))
    points = layer(point(*place))
    result = tools.viewshed(points, raster, maximum_distance=1e8, context=context)
    same(result, np.ones((3, 5)))
    result = tools.viewshed(points, raster, maximum_distance=10, context=context)
    assert 3 <= cells(result).sum() <= 5


class TestBeyond180Degrees:
    """Rasters from 0 to 360 degrees, as climate models have, and layers in the west."""

    @pytest.fixture
    def raster(self, make: MakeRaster) -> Raster:
        """Values are the longitudes of the cells, from 0.5 to 359.5."""
        cells = np.tile(np.arange(360) + 0.5, (4, 1))
        return make(cells, srid=4326, corner=(0, 2), size=1)

    def test_values_at_points(
        self, raster: Raster, make_vector: MakeVector, context: RunContext
    ) -> None:
        points = make_vector("POINT(-9.5 0.5)", "POINT(9.5 0.5)", srid=4326)
        result = tools.extract_values_to_points(points, raster, context=context)
        rows = read_rows(Workspace.of(context), result, "value_2")
        assert rows == [(350.5,), (9.5,)]

    def test_zones(
        self, raster: Raster, make_vector: MakeVector, context: RunContext
    ) -> None:
        zones = make_vector(
            "POLYGON((-10 0, -8 0, -8 1, -10 1, -10 0))",
            "POLYGON((-1 0, 2 0, 2 1, -1 1, -1 0))",  # on both ends of the raster
            srid=4326,
        )
        result = tools.zonal_statistics(
            zones, raster, statistics="count, minimum, maximum, sum", context=context
        )
        columns = "count, minimum, maximum, sum"
        assert read_rows(Workspace.of(context), result, columns) == [
            (2, 350.5, 351.5, 702),
            (3, 0.5, 359.5, 0.5 + 1.5 + 359.5),
        ]

    def test_clip_and_burn(
        self, raster: Raster, make_vector: MakeVector, context: RunContext
    ) -> None:
        box_ = make_vector("POLYGON((-10 0, -8 0, -8 1, -10 1, -10 0))", srid=4326)
        result = tools.clip_raster_by_mask_layer(raster, box_, context=context)
        same(result, [[350.5, 351.5]])
        result = tools.burn_features_into_raster(
            raster, box_, value=-7, context=context
        )
        assert np.argwhere(cells(result) == -7).tolist() == [[1, 350], [1, 351]]
        metres = 20037508.342789244 / 180
        extent = (-10 * metres, 0, -8 * metres, 1 * metres)
        result = tools.clip_raster_by_extent(raster, extent=extent, context=context)
        assert cells(result)[-1].tolist() == [350.5, 351.5]
        far = (-10 * metres, 9e6, -8 * metres, 9.1e6)
        with pytest.raises(ToolError, match="outside"):
            tools.clip_raster_by_extent(raster, extent=far, context=context)

    def test_on_the_map(
        self, raster: Raster, make_vector: MakeVector, context: RunContext
    ) -> None:
        zone = make_vector(
            "POLYGON((-1200000 0, -900000 0, -900000 90000, -1200000 90000,"
            " -1200000 0))",
            srid=3857,
        )
        result = tools.zonal_statistics(
            zone, raster, statistics="minimum, maximum", context=context
        )
        # 1,200 km are 10.78 degrees, 900 km are 8.08 degrees.
        columns = "minimum, maximum"
        assert read_rows(Workspace.of(context), result, columns) == [(349.5, 351.5)]
