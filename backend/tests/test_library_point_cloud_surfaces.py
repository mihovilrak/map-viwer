"""Point clouds: rasters, layers, tables and meshes, checked against plain loops."""

from __future__ import annotations

import collections
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import pytest
from cloud_files import (
    Numbers,
    file_context,
    read_raster,
    save_cloud,
    warnings_of,
)
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.library import _point_clouds as pc
from mapviewer.library import _point_math as pm
from mapviewer.library import point_cloud_surfaces as surfaces
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import approx, read_rows

library.load()

NAN = math.nan


@pytest.fixture
def ctx(tmp_path: Path) -> RunContext:
    """A run without a database."""
    return file_context(tmp_path)


def scattered(count: int = 600, seed: int = 0) -> Numbers:
    """Points with two decimals, some of them on the borders of cells."""
    rng = np.random.default_rng(seed)
    xyz = rng.uniform((-20, 30, 0), (25, 70, 50), (count, 3)).round(2)
    xyz[::7, :2] = np.round(xyz[::7, :2] / 5) * 5
    return xyz


def slowly(xyz: Any, values: Any, size: float) -> dict[tuple[int, int], list[float]]:
    """Collect the values of each cell by its lower left corner, in cells."""
    found = collections.defaultdict(list)
    for (x, y, _), value in zip(np.asarray(xyz).tolist(), values, strict=True):
        found[math.floor(x / size + 1e-9), math.floor(y / size + 1e-9)].append(value)
    return found


def check(raster: Any, wanted: dict[tuple[int, int], float], size: float) -> None:
    """Compare a raster with values by cell; all others have to be empty."""
    cells, (west, south, east, north) = read_raster(raster)
    columns = [c for c, _ in wanted]
    rows = [r for _, r in wanted]
    assert (west, south) == pytest.approx((min(columns) * size, min(rows) * size))
    assert (east, north) == pytest.approx(
        ((max(columns) + 1) * size, (max(rows) + 1) * size)
    )
    for (row, column), value in np.ndenumerate(cells):
        key = (round(west / size) + column, round(north / size) - 1 - row)
        expected = wanted.get(key, NAN)
        assert value == pytest.approx(expected, rel=1e-6, nan_ok=True), key


# --- rasters


@pytest.mark.parametrize("size", [5, 2.5, 0.7])
@pytest.mark.parametrize(
    ("method", "function"), [("mean", np.mean), ("lowest", min), ("highest", max)]
)
def test_terrain(
    ctx: RunContext, tmp_path: Path, method: str, function: Any, size: float
) -> None:
    xyz = scattered()
    classes = np.where(np.arange(600) % 3 == 0, 5, 2)
    file = save_cloud(tmp_path / "a.laz", xyz, classification=classes)
    result = tools.terrain_model_from_points(
        file, cell_size=size, method=method, fill_distance=0, context=ctx
    )
    used = xyz[classes == 2]
    wanted = {k: float(function(v)) for k, v in slowly(used, used[:, 2], size).items()}
    check(result, wanted, size)
    assert result.name == "a terrain"


def test_terrain_is_the_same_in_parts(
    ctx: RunContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = save_cloud(tmp_path / "a.laz", scattered(), intensity=np.arange(600))

    def results() -> list[Any]:
        settings: Any = {"cell_size": 5, "context": ctx}
        return [
            read_raster(raster)[0].tobytes()
            for raster in (
                tools.terrain_model_from_points(file, classes="0", **settings),
                tools.surface_model_from_points(file, **settings),
                tools.intensity_image(file, **settings),
                tools.point_density_raster(file, **settings),
                tools.triangulated_terrain_model(file, classes="0", **settings),
            )
        ]

    whole = results()
    monkeypatch.setattr(pc, "_CHUNK_BYTES", 13 * 30)
    assert results() == whole


def test_filling(ctx: RunContext, tmp_path: Path) -> None:
    """A plane with a hole is filled as a plane, but only near the points."""
    xyz = [
        [x + 0.5, y + 0.5, 100 + 2 * x - y]
        for x in range(12)
        for y in range(12)
        if not (3 <= x < 9 and 3 <= y < 9)
    ]
    file = save_cloud(tmp_path / "a.laz", xyz, classification=2)
    row, column = np.mgrid[0:12, 0:12]
    plane = 100.0 + 2 * column - (11 - row)
    terrain = tools.terrain_model_from_points
    cells, _ = read_raster(terrain(file, context=ctx))
    np.testing.assert_allclose(cells, plane, atol=1e-4)
    cells, _ = read_raster(terrain(file, fill_distance=1, context=ctx))
    assert np.isnan(cells).sum() == 16
    np.testing.assert_allclose(
        cells[~np.isnan(cells)], plane[~np.isnan(cells)], atol=1e-4
    )
    cells, _ = read_raster(terrain(file, fill_distance=0, context=ctx))
    assert np.isnan(cells).sum() == 36
    surface = tools.surface_model_from_points(file, fill_distance=2, context=ctx)
    assert np.isnan(read_raster(surface)[0]).sum() == 4


def test_surface(ctx: RunContext, tmp_path: Path) -> None:
    xyz = scattered()
    classes = np.full(600, 1)
    classes[:20], classes[20:40] = 7, 18
    withheld = np.arange(600) >= 590
    file = save_cloud(
        tmp_path / "a.laz", xyz, classification=classes, withheld=withheld
    )
    result = tools.surface_model_from_points(file, cell_size=5, context=ctx)
    used = xyz[40:590]
    check(result, {k: max(v) for k, v in slowly(used, used[:, 2], 5).items()}, 5)
    noise = tools.surface_model_from_points(file, cell_size=5, classes="7", context=ctx)
    used = xyz[:20]
    check(noise, {k: max(v) for k, v in slowly(used, used[:, 2], 5).items()}, 5)


def test_canopy_heights(ctx: RunContext, tmp_path: Path) -> None:
    xyz = [[x, y, 100.0 + x] for x in range(10) for y in range(10)]
    xyz += [[2.5, 2.5, 112.5], [2.2, 2.2, 104], [7.5, 3.5, 107]]
    file = save_cloud(tmp_path / "a.laz", xyz, classification=[2] * 100 + [5, 5, 1])
    result = tools.surface_model_from_points(
        file, heights="above the ground", context=ctx
    )
    cells, _ = read_raster(result)
    wanted = np.zeros((10, 10))
    wanted[7, 2] = 10
    np.testing.assert_allclose(cells, wanted, atol=1e-5)
    assert result.name == "a height above ground"
    bare = save_cloud(tmp_path / "b.laz", xyz)
    with pytest.raises(ToolError, match="no points of the class Ground"):
        tools.surface_model_from_points(bare, heights="above the ground", context=ctx)


def test_intensity(ctx: RunContext, tmp_path: Path) -> None:
    xyz = scattered()
    rng = np.random.default_rng(1)
    values = rng.integers(0, 65536, 600)
    returns = rng.integers(1, 3, 600)
    file = save_cloud(
        tmp_path / "a.laz",
        xyz,
        intensity=values,
        return_number=returns,
        number_of_returns=2,
    )
    for method, function in (("mean", np.mean), ("lowest", min), ("highest", max)):
        for which in ("first", "all"):
            used = returns <= (1 if which == "first" else 2)
            result = tools.intensity_image(
                file, cell_size=5, method=method, returns=which, context=ctx
            )
            found = slowly(xyz[used], values[used].tolist(), 5)
            check(result, {k: float(function(v)) for k, v in found.items()}, 5)
    result = tools.intensity_image(file, cell_size=0.5, fill_distance=99, context=ctx)
    assert not np.isnan(read_raster(result)[0]).any()


def test_density(ctx: RunContext, tmp_path: Path) -> None:
    xyz = scattered()
    file = save_cloud(tmp_path / "a.laz", xyz, classification=np.arange(600) % 2)
    result = tools.point_density_raster(file, cell_size=5, context=ctx)
    cells, _ = read_raster(result)
    assert not np.isnan(cells).any()
    assert cells.sum() * 25 == pytest.approx(600)
    counts = {k: len(v) / 25 for k, v in slowly(xyz, xyz[:, 2], 5).items()}
    found = {
        (column + round(-20 / 5), 13 - row): value
        for (row, column), value in np.ndenumerate(cells)
        if value
    }
    top = max(r for _, r in counts)
    assert found == pytest.approx(
        {(c, r - top + 13): v for (c, r), v in counts.items()}
    )
    each = tools.point_density_raster(
        file, cell_size=5, unit="points per cell", classes="1", context=ctx
    )
    assert read_raster(each)[0].sum() == 300


def test_cells_have_their_lower_borders(ctx: RunContext, tmp_path: Path) -> None:
    """A point on a corner is in one cell only, the one to the north and east."""
    xyz = [[0, 0, 1], [0.3, 0.3, 2], [0.6, 0, 3], [-0.3, -0.3, 4]]
    file = save_cloud(tmp_path / "a.laz", xyz)
    result = tools.surface_model_from_points(file, cell_size=0.3, context=ctx)
    cells, bounds = read_raster(result)
    np.testing.assert_array_equal(
        cells,
        [
            [NAN, NAN, 2, NAN],
            [NAN, 1, NAN, 3],
            [4, NAN, NAN, NAN],
        ],
    )
    assert bounds == pytest.approx((-0.3, -0.3, 0.9, 0.6))


def test_rasters_in_other_systems(ctx: RunContext, tmp_path: Path) -> None:
    """Cells are metres: 3.28 feet, and in the UTM zone for degrees."""
    feet = save_cloud(
        tmp_path / "a.laz",
        [[2_000_000, 300_000, 50], [2_000_033, 300_000, 51]],
        crs=2272,
    )
    result = tools.point_density_raster(feet, cell_size=10, context=ctx)
    cells, (west, _, east, _) = read_raster(result)
    assert cells.shape == (1, 2)
    assert (east - west) / 2 == pytest.approx(10 * 3937 / 1200)
    assert west / (10 * 3937 / 1200) == pytest.approx(60_960)
    np.testing.assert_allclose(cells, [[0.01, 0.01]])
    x, y = pyproj.Transformer.from_crs(32633, 4326, always_xy=True).transform(
        [499_995, 500_005, 500_005], [5_000_005, 5_000_005, 5_000_015]
    )
    degrees = save_cloud(
        tmp_path / "b.laz",
        np.column_stack([x, y, [1, 2, 3]]),
        crs=4326,
        scales=(1e-8, 1e-8, 0.01),
        offsets=(15, 45, 0),
    )
    result = tools.surface_model_from_points(degrees, cell_size=10, context=ctx)
    cells, bounds = read_raster(result)
    np.testing.assert_array_equal(cells, [[NAN, 3], [1, 2]])
    assert bounds == (499_990, 5_000_000, 500_010, 5_000_020)
    triangles = tools.triangulated_terrain_model(
        degrees, cell_size=10, classes="0", context=ctx
    )
    np.testing.assert_allclose(read_raster(triangles)[0][:, 1], [3, 2], atol=1e-3)


def test_triangles(ctx: RunContext, tmp_path: Path) -> None:
    """The corners of a plane are enough to know it everywhere."""
    corners = [[0, 0, 10], [20, 0, 30], [0, 20, 0], [20, 20, 20]]
    file = save_cloud(
        tmp_path / "a.laz", [*corners, [10, 10, 99]], classification=[2] * 4 + [6]
    )
    terrain = tools.triangulated_terrain_model
    cells, bounds = read_raster(terrain(file, cell_size=2, context=ctx))
    row, column = np.mgrid[0:11, 0:11]
    x, y = 2 * column + 1, 2 * (10 - row) + 1
    plane = np.where((x < 20) & (y < 20), 10 + x - y / 2, np.nan)
    np.testing.assert_allclose(cells, plane, atol=1e-5)
    assert bounds == (0, 0, 22, 22)
    # A diagonal is 28.3 m long, so both triangles go or stay together.
    long = terrain(file, cell_size=2, longest_edge=28.3, context=ctx)
    np.testing.assert_allclose(read_raster(long)[0], plane, atol=1e-5)
    with pytest.raises(ToolError, match="longer edges"):
        terrain(file, cell_size=2, longest_edge=28.2, context=ctx)
    line = save_cloud(
        tmp_path / "b.laz", [[i, i, 0] for i in range(9)], classification=2
    )
    with pytest.raises(ToolError, match="No cell has its centre in a triangle"):
        terrain(line, context=ctx)


def test_triangles_without_long_edges(ctx: RunContext, tmp_path: Path) -> None:
    """A lake without points stays empty, the rest does not."""
    xyz = [
        [x, y, 5]
        for x in range(20)
        for y in range(20)
        if not (5 < x < 14 and 5 < y < 14)
    ]
    file = save_cloud(tmp_path / "a.laz", xyz, classification=2)
    cells, _ = read_raster(
        tools.triangulated_terrain_model(file, longest_edge=1.5, context=ctx)
    )
    lake = np.zeros((20, 20), bool)
    lake[19 - 13 : 19 - 4, 5:14] = True
    lake[0], lake[:, 19] = True, True  # no centre is in a triangle there
    right = np.isnan(cells) == lake
    # The corners of the lake are exactly on an edge.
    right[np.ix_([6, 14], [5, 13])] = True
    assert right.all()


RASTERS: Any = {
    "terrain": tools.terrain_model_from_points,
    "surface": tools.surface_model_from_points,
    "intensity": tools.intensity_image,
    "density": tools.point_density_raster,
    "triangles": tools.triangulated_terrain_model,
}


@pytest.mark.parametrize("name", list(RASTERS))
def test_rasters_refuse(ctx: RunContext, tmp_path: Path, name: str) -> None:
    tool = RASTERS[name]
    far = save_cloud(
        tmp_path / "a.laz", [[0, 0, 0], [90_000, 90_000, 0]], classification=2
    )
    empty = save_cloud(tmp_path / "b.laz", [])
    unknown = save_cloud(tmp_path / "c.laz", [[0, 0, 0]], crs=None, classification=2)
    noise = save_cloud(tmp_path / "d.laz", [[0, 0, 0]], classification=7)
    for file, message in (
        (far, "too many for this tool.*tiles"),
        (empty, "no points"),
        (unknown, "does not say which coordinate system"),
        (noise, "no points of these classes"),
    ):
        with pytest.raises(ToolError, match=message):
            tool(file, context=ctx)


@pytest.mark.parametrize("name", ["terrain", "surface", "intensity", "density"])
def test_one_point_is_one_cell(ctx: RunContext, tmp_path: Path, name: str) -> None:
    file = save_cloud(
        tmp_path / "a.laz", [[7.5, -3.5, 2]] * 3, classification=2, intensity=2
    )
    cells, bounds = read_raster(RASTERS[name](file, context=ctx))
    assert cells.tolist() == [[3 if name == "density" else 2]]
    assert bounds == (7, -4, 8, -3)


# --- layers


def shape_of(ws: Workspace, layer: Vector) -> list[Any]:
    return read_rows(
        ws,
        layer,
        ", ".join(
            f"round({part}::numeric, 3)::float"
            for part in ("ST_Area(geom)", "ST_XMin(geom)", "ST_YMin(geom)")
        )
        + ", ST_NumInteriorRings(ST_GeometryN(geom, 1)), ST_IsValid(geom)",
    )


@pytest.mark.integration
def test_boundary(workspace: Workspace, context: RunContext, tmp_path: Path) -> None:
    ring = [[x, y, 0] for x in range(5, 60, 10) for y in range(5, 60, 10)]
    ring = [p for p in ring if p[:2] not in ([25, 25], [35, 35])]
    file = save_cloud(
        tmp_path / "a.laz",
        [*ring, [5, 5, 1], [205, 5, 0], [905, 5, 0]],
        classification=[1] * 36 + [7],
    )
    boundary = tools.point_cloud_boundary
    result = boundary(file, context=context)
    assert result.name == "a boundary"
    assert result.geom_type == "MultiPolygon"
    [(area, west, south, holes, valid)] = shape_of(workspace, result)
    assert (area, west, south, holes, valid) == (3500, 0, 0, 2, True)
    assert read_rows(workspace, result, "points, area_m2") == [(36, 3500)]
    twice = boundary(file, minimum_points=2, context=context)
    assert shape_of(workspace, twice)[0][:3] == (100, 0, 0)
    with pytest.raises(ToolError, match="No cell has 9 points"):
        boundary(file, minimum_points=9, context=context)
    fine = boundary(file, cell_size=5, context=context)
    assert shape_of(workspace, fine)[0][0] == 35 * 25


@pytest.mark.integration
def test_convex_hull(
    workspace: Workspace,
    context: RunContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(0)
    inner = rng.uniform(1, 9, (3000, 3)).round(2)
    xyz = np.vstack([inner, [[0, 0, 0], [10, 0, 0], [10, 20, 0], [0, 10, 0]]])
    monkeypatch.setattr(pc, "_CHUNK_BYTES", 1100 * 30)
    file = save_cloud(tmp_path / "a.laz", xyz)
    hull: Any = {"method": "convex hull", "context": context}
    result = tools.point_cloud_boundary(file, **hull)
    assert read_rows(workspace, result, "points, area_m2, ST_NPoints(geom)") == [
        (3004, 150, 5)
    ]
    assert shape_of(workspace, result)[0][0] == 150
    feet = save_cloud(
        tmp_path / "b.laz", np.array([[0, 0, 0], [3937, 0, 0], [0, 3937, 0]]), crs=2272
    )
    result = tools.point_cloud_boundary(feet, **hull)
    [(area,)] = read_rows(workspace, result, "area_m2")
    assert area == pytest.approx(1200 * 1200 / 2)
    line = save_cloud(tmp_path / "c.laz", [[i, i, 0] for i in range(5)])
    with pytest.raises(ToolError, match="all on one line"):
        tools.point_cloud_boundary(line, **hull)


@pytest.mark.integration
def test_points_to_layer(
    workspace: Workspace, context: RunContext, tmp_path: Path
) -> None:
    file = save_cloud(
        tmp_path / "a.laz",
        [[1.25, 2.5, 3.75], [4, 5, 6], [7, 8, 9], [1, 1, 1]],
        intensity=[10, 20, 30, 40],
        classification=[2, 5, 7, 2],
        withheld=[0, 0, 0, 1],
        extra={
            'h "č" %': np.array([0.5, np.nan, 1, 1]),
            "geom": np.arange(4, dtype="u1"),
        },
    )
    to_layer = tools.points_to_vector_layer
    xyz = ", ".join(f"ST_{axis}(ST_GeometryN(geom, 1))" for axis in "XYZ")
    result = to_layer(file, context=context)
    assert (result.srid, result.name) == (32633, "a points")
    assert read_rows(workspace, result, f"{xyz}, intensity, classification") == [
        (1.25, 2.5, 3.75, 10, 2),
        (4, 5, 6, 20, 5),
    ]
    result = to_layer(
        file,
        fields='"h ""č"" %"'.replace('""', '"'),
        classes="High vegetation, 7",
        context=context,
    )
    assert [c.name for c in workspace.columns(result)] == ['h "č" %']
    assert read_rows(workspace, result, '"h ""č"" %"') == [(None,), (1,)]
    result = to_layer(file, fields="geom, x", context=context)
    assert [c.name for c in workspace.columns(result)] == ["geom_2", "x"]
    assert not workspace.columns(to_layer(file, fields="", context=context))
    with pytest.raises(ToolError, match='no field "w"'):
        to_layer(file, fields="w", context=context)
    with pytest.raises(ToolError, match="no points of these classes"):
        to_layer(file, classes="9", context=context)


@pytest.mark.integration
def test_points_to_layer_limits(
    workspace: Workspace,
    context: RunContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file = save_cloud(tmp_path / "a.laz", [[0, 0, 0]] * 5)
    monkeypatch.setattr(surfaces, "_MOST_FEATURES", 4)
    with pytest.raises(ToolError, match="5 points are too many for a layer; at most 4"):
        tools.points_to_vector_layer(file, context=context)
    own = pyproj.CRS("+proj=tmerc +lon_0=16 +k=0.9 +x_0=1000 +ellps=GRS80 +units=m")
    file = save_cloud(tmp_path / "b.laz", [[1000, 5_000_000, 7]], crs=own)
    result = tools.points_to_vector_layer(file, context=context)
    [(lon, z)] = read_rows(
        workspace, result, "ST_X(ST_GeometryN(geom, 1)), ST_Z(ST_GeometryN(geom, 1))"
    )
    assert (result.srid, round(lon, 6), z) == (4326, 16, 7)


@pytest.mark.integration
def test_contours(workspace: Workspace, context: RunContext, tmp_path: Path) -> None:
    """On a slope to the east, contours go north at the right places."""
    xyz = [[x + 0.5, y + 0.5, 10 + x / 4] for x in range(40) for y in range(20)]
    file = save_cloud(tmp_path / "a.laz", xyz, classification=2, scales=(0.001,) * 3)
    result = tools.contours_from_points(file, interval=2, smoothing=0, context=context)
    assert result.name == "a contours"
    rows = sorted(read_rows(workspace, result, "height, ST_XMin(geom), ST_XMax(geom)"))
    assert [row[0] for row in rows] == [12, 14, 16, 18]
    for height, west, east in rows:
        assert west == pytest.approx(east, abs=0.02)
        assert west == pytest.approx((height - 10) * 4 + 0.5, abs=0.02)
    wide = tools.contours_from_points(
        file, interval=5, cell_size=4, smoothing=0, context=context
    )
    assert read_rows(workspace, wide, "height") == [(15,)]
    # Noise makes many small rings, which smoothing removes.
    rng = np.random.default_rng(0)
    rough = np.array(xyz) + rng.normal(0, [0, 0, 0.5], (800, 3))
    noisy = save_cloud(tmp_path / "b.laz", rough, classification=2)
    counts = [
        len(
            read_rows(
                workspace,
                tools.contours_from_points(
                    noisy, interval=2, smoothing=s, context=context
                ),
                "height",
            )
        )
        for s in (0, 3)
    ]
    assert counts[0] > 10 > counts[1] >= 4


# --- profiles


def test_beside_a_line() -> None:
    corners = np.array([[0, 0], [10, 0], [10, 10]], float)
    places = np.array(
        [
            [5, 1],
            [5, -1],
            [5, 2.1],
            [-0.1, 0],
            [10.5, -0.5],
            [9, 5],
            [10, 10],
            [10, 10.1],
            [9.5, 0.2],
        ],
        float,
    )
    along, beside = surfaces._beside(places, corners, 2)
    outer = math.hypot(0.5, 0.5)
    np.testing.assert_allclose(along, [5, 5, NAN, NAN, 10, 15, 20, NAN, 9.5])
    np.testing.assert_allclose(beside, [1, -1, NAN, NAN, -outer, 1, 0, NAN, 0.2])


@pytest.mark.integration
def test_profile(workspace: Workspace, context: RunContext, tmp_path: Path) -> None:
    lines = workspace.create_vector(
        sql.SQL(
            "SELECT * FROM (VALUES"
            " (7, ST_GeomFromText('LINESTRING(500000 0, 500100 0)', 32633)),"
            " (9, ST_GeomFromText('LINESTRING(500050 50, 500050 -50)', 32633)))"
            " AS t(fid, geom)"
        ),
        srid=32633,
    )
    x0 = 500_000
    xyz = [
        [x0 + x, y, z]
        for x, y, z in (
            (30, 0.4, 5),
            (10, -0.5, 6),
            (50, 0, 7),
            (20, 0.6, 8),
            (40, 0, 9),
        )
    ]
    file = save_cloud(
        tmp_path / "a.laz",
        xyz,
        classification=[2, 5, 1, 1, 7],
        extra={"z_m": np.arange(5.0), "line": np.arange(5, dtype="u1")},
    )
    profile = tools.point_cloud_profile
    result = profile(file, lines, context=context)
    assert result.name == "a profile"
    query = "line, distance_m, offset_m, z, classification"
    assert read_rows(workspace, result, query) == approx(
        [
            (7, 10, -0.5, 6, 5),
            (7, 30, 0.4, 5, 2),
            (7, 50, 0, 7, 1),
            (9, 50, 0, 7, 1),
        ]
    )
    wide = profile(file, lines, width=1.2, fields="line, z_m", context=context)
    assert [c.name for c in workspace.columns(wide)] == [
        *("line", "distance_m", "offset_m", "z", "line_2", "z_m"),
    ]
    assert len(read_rows(workspace, wide, "z")) == 5
    away = save_cloud(tmp_path / "b.laz", [[x0, 999, 0]])
    with pytest.raises(ToolError, match="No point is near a line"):
        profile(away, lines, context=context)
    # In degrees, distances are metres all the same.
    x, y = pyproj.Transformer.from_crs(32633, 4326, always_xy=True).transform(
        *np.array(xyz)[:, :2].T
    )
    degrees = save_cloud(
        tmp_path / "c.laz",
        np.column_stack([x, y, [5, 6, 7, 8, 9]]),
        crs=4326,
        scales=(1e-9, 1e-9, 0.01),
        offsets=(x[0], y[0], 0),
    )
    rows = read_rows(
        workspace, profile(degrees, lines, width=1.1, context=context), "distance_m"
    )
    np.testing.assert_allclose([r[0] for r in rows], [10, 30, 40, 50, 50], atol=0.03)


# --- buildings


@pytest.mark.integration
def test_footprints(workspace: Workspace, context: RunContext, tmp_path: Path) -> None:
    def roof(x0: float, y0: float, width: int, height: int) -> list[list[float]]:
        return [
            [x0 + i + 0.5, y0 + j + 0.5, 10 + i]
            for i in range(width)
            for j in range(height)
        ]

    xyz = roof(0, 0, 10, 6)
    del xyz[21]  # a chimney
    xyz += roof(20, 0, 3, 3)
    count = len(xyz)
    xyz += [[x + 0.5, -5, 0] for x in range(30)]
    file = save_cloud(tmp_path / "a.laz", xyz, classification=[6] * count + [2] * 30)
    footprints = tools.building_footprints_from_points
    result = footprints(file, context=context)
    assert result.name == "a buildings"
    assert shape_of(workspace, result) == [(60, 0, 0, 0, True)]
    assert read_rows(workspace, result, "points, z_min, z_max") == [(59, 10, 19)]
    small = footprints(file, minimum_area=9, context=context)
    assert sorted(row[0] for row in shape_of(workspace, small)) == [9, 60]
    for settings, message in (
        ({"minimum_area": 61}, "No building is large enough"),
        ({"classes": ""}, "Name the classes"),
        ({"classes": "9"}, "no points of these classes"),
    ):
        with pytest.raises(ToolError, match=message):
            footprints(file, **settings, context=context)


@pytest.mark.integration
def test_simple_footprints(
    workspace: Workspace, context: RunContext, tmp_path: Path
) -> None:
    """A roof at 45 degrees gets straight sides."""
    x, y = (a.ravel() + 0.5 for a in np.mgrid[0:40.0, 0:40.0])
    inside = np.abs(x - 20) + np.abs(y - 20) < 15
    xyz = np.column_stack([x, y, x * 0])[inside]
    file = save_cloud(tmp_path / "a.laz", xyz, classification=6)
    corners = [
        read_rows(
            workspace,
            tools.building_footprints_from_points(file, simplify=s, context=context),
            "ST_NPoints(geom), ST_Area(geom)",
        )[0]
        for s in (0, 1)
    ]
    assert corners[0][0] > 50
    assert corners[1][0] <= 12
    assert corners[1][1] == pytest.approx(450, rel=0.1)


# --- meshes


def read_mesh(path: Path) -> tuple[Numbers, Numbers]:
    """Return the corners and triangles in a mesh file, read by hand."""
    data = path.read_bytes()
    if path.suffix == ".obj":
        rows = [line.split() for line in data.decode().splitlines()]
        points = [list(map(float, r[1:])) for r in rows if r[0] == "v"]
        faces = [[int(v) - 1 for v in r[1:]] for r in rows if r[0] == "f"]
        return np.array(points), np.array(faces)
    if path.suffix == ".ply":
        head, body = data.split(b"end_header\n", 1)
        words = head.decode().split()
        count = int(words[words.index("vertex") + 1])
        amount = int(words[words.index("face") + 1])
        points = np.frombuffer(body, "<f4", count * 3).reshape(-1, 3)
        faces = [
            struct.unpack_from("<B3i", body, count * 12 + 13 * i) for i in range(amount)
        ]
        assert len(body) == count * 12 + 13 * amount
        assert {f[0] for f in faces} == {3}
        return points, np.array(faces)[:, 1:]
    amount = int.from_bytes(data[80:84], "little")
    assert len(data) == 84 + 50 * amount
    rows = np.array(
        [struct.unpack_from("<12f", data, 84 + 50 * i) for i in range(amount)]
    )
    corners = rows[:, 3:].reshape(-1, 3)
    normals = np.cross(corners[1::3] - corners[::3], corners[2::3] - corners[::3])
    np.testing.assert_allclose(
        rows[:, :3], normals / np.linalg.norm(normals, axis=1)[:, None], atol=1e-6
    )
    return corners, np.arange(len(corners)).reshape(-1, 3)


@pytest.mark.parametrize("format_", ["ply", "obj", "stl"])
def test_mesh(ctx: RunContext, tmp_path: Path, format_: str) -> None:
    corner = np.array([500_000, 5_000_000, 100])
    spots = [[0, 0, 0], [4, 0, 1], [4, 3, 2], [0, 3, 1], [2, 1, 5], [2, 1, 9]]
    xyz = np.array(spots) + corner
    file = save_cloud(tmp_path / "a.laz", xyz, classification=[1] * 5 + [7])
    result = tools.mesh_from_points(file, format=format_, context=ctx)
    assert result.name == f"a mesh.{format_}"
    points, faces = read_mesh(result.path)
    assert len(faces) == 4
    a, b, c = (points[faces[:, i]] for i in range(3))
    area = np.cross(b - a, c - a)[:, 2] / 2
    # All look up, and together they cover the rectangle.
    assert (area > 0).all()
    assert area.sum() == pytest.approx(12)
    wanted = sorted((xyz[:5] - corner).tolist())
    np.testing.assert_allclose(sorted(np.unique(points, axis=0).tolist()), wanted)
    assert "500000.000 5000000.000 100.000" in ctx.entries[-1].message


def test_mesh_settings(ctx: RunContext, tmp_path: Path) -> None:
    xyz = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [50, 50, 0]]
    file = save_cloud(tmp_path / "a.laz", xyz, classification=[2, 2, 2, 5])
    mesh = tools.mesh_from_points
    points, faces = read_mesh(mesh(file, longest_edge=2, context=ctx).path)
    assert (len(points), len(faces)) == (3, 1)
    assert len(read_mesh(mesh(file, context=ctx).path)[1]) > 1
    assert len(read_mesh(mesh(file, classes="Ground", context=ctx).path)[1]) == 1
    feet = save_cloud(tmp_path / "b.laz", np.array(xyz[:3]) * 3937, crs=2272)
    points, _ = read_mesh(mesh(feet, context=ctx).path)
    assert points.max() == pytest.approx(1200)
    line = save_cloud(tmp_path / "c.laz", [[i, i, 0] for i in range(4)])
    for other, settings, message in (
        (file, {"longest_edge": 0.5}, "No triangle has only short edges"),
        (file, {"classes": "9"}, "no points of these classes"),
        (line, {}, "all on one line"),
    ):
        with pytest.raises(ToolError, match=message):
            mesh(other, **settings, context=ctx)
    assert "does not say" not in warnings_of(ctx)
    assert pm.mesh_of(np.zeros((2, 2))) is None
