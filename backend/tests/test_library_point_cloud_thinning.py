"""Point clouds: choosing points and removing noise."""

from __future__ import annotations

import dataclasses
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
    save_raster,
)
from mapviewer import Raster, RunContext, ToolError, library, tools
from mapviewer.library import _point_clouds as pc
from mapviewer.library import _point_math as pm
from mapviewer.library import point_cloud_thinning
from mapviewer.postgis import Workspace
from psycopg import sql
from scipy.spatial.distance import cdist

library.load()


@pytest.fixture
def ctx(tmp_path: Path) -> RunContext:
    """A run without a database."""
    return file_context(tmp_path)


def xs(file: Any) -> list[float]:
    return coordinates(file)[:, 0].tolist()


def quiet(_: float) -> None:
    """Progress that nobody looks at."""


# --- by place


def slow_inside(rings: list[Numbers], x: float, y: float) -> bool:
    """Count crossings with every border, one at a time."""
    count = 0
    for ring in rings:
        for (x1, y1), (x2, y2) in zip(
            ring[:-1].tolist(), ring[1:].tolist(), strict=True
        ):
            if (y1 <= y < y2 or y2 <= y < y1) and x < x1 + (y - y1) / (y2 - y1) * (
                x2 - x1
            ):
                count += 1
    return count % 2 == 1


def test_inside_a_large_polygon() -> None:
    rng = np.random.default_rng(1)
    angle = np.linspace(0, 2 * np.pi, 400)
    radius = rng.uniform(5, 10, 400)
    ring = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
    ring[-1] = ring[0]
    hole = np.array([[-2, -2], [2, -2], [2, 2], [-2, 2], [-2, -2]], float)
    x, y = rng.uniform(-11, 11, (2, 1500))
    found = pm.inside([ring, hole], x, y)
    assert found.tolist() == [
        slow_inside([ring, hole], a, b) for a, b in zip(x, y, strict=True)
    ]
    assert 300 < found.sum() < 1200


def test_inside_on_a_shared_border() -> None:
    """A position on the border of two polygons is in exactly one."""
    left = np.array([[0, 0], [1, 0], [2, 3], [0, 3], [0, 0]], float)
    right = np.array([[1, 0], [3, 0], [3, 3], [2, 3], [1, 0]], float)
    y = np.linspace(0, 2.99, 50)
    x = 1 + y / 3
    both = pm.inside([left], x, y).astype(int) + pm.inside([right], x, y)
    assert both.tolist() == [1] * 50
    flat = np.array([[0, 1], [5, 1], [0, 1]], float)
    assert not pm.inside([flat], x, y).any()


@pytest.mark.integration
def test_clip_by_polygons(
    workspace: Workspace, context: RunContext, tmp_path: Path
) -> None:
    shapes = (
        "POLYGON((0 0,10 0,10 10,0 10,0 0),(4 4,6 4,6 6,4 6,4 4))",
        "MULTIPOLYGON(((20 0,22 0,22 2,20 2,20 0)),((8 8,12 8,12 12,8 12,8 8)))",
    )
    layer = workspace.create_vector(
        sql.SQL(
            "SELECT ST_GeomFromText(w, 32633) AS geom FROM unnest({}::text[]) AS w"
        ).format(sql.Literal(list(shapes))),
        srid=32633,
        name="Areas",
    )
    xyz = [
        [5, 5, 0],
        [1, 1, 0],
        [21, 1, 0],
        [11, 11, 0],
        [9, 9, 0],
        [15, 1, 0],
        [-1, 5, 0],
    ]
    file = save_cloud(tmp_path / "a.laz", xyz)
    clip = tools.clip_point_cloud
    result = clip(file, layer, context=context)
    assert result.name == "a clipped.laz"
    assert xs(result) == [1, 21, 11, 9]
    assert xs(clip(file, layer, invert=True, context=context)) == [5, 15, -1]
    one = dataclasses.replace(layer, fids=(1,))
    assert xs(clip(file, one, context=context)) == [1, 9]
    # The cloud in degrees and the layer in another system still fit.
    x, y = pyproj.Transformer.from_crs(32633, 4326, always_xy=True).transform(
        *np.array(xyz, float)[:, :2].T
    )
    degrees = save_cloud(
        tmp_path / "b.laz",
        np.column_stack([x, y, range(7)]),
        crs=4326,
        scales=(1e-9, 1e-9, 1),
        offsets=(x[0], y[0], 0),
    )
    found = coordinates(clip(degrees, layer, context=context))
    assert found[:, 2].tolist() == [1, 2, 3, 4]
    lines = workspace.create_vector(
        sql.SQL("SELECT ST_GeomFromText('LINESTRING(0 0,1 1)', 32633) AS geom"),
        srid=32633,
    )
    with pytest.raises(ToolError, match="has no polygons"):
        clip(file, lines, context=context)
    with pytest.raises(ToolError, match="does not say which coordinate system"):
        clip(save_cloud(tmp_path / "c.laz", xyz, crs=None), layer, context=context)


def test_clip_by_extent(ctx: RunContext, tmp_path: Path) -> None:
    xyz = [[500000, 5000000, 0], [500100, 5000000, 0], [500100, 5000200, 0]]
    file = save_cloud(tmp_path / "a.laz", xyz)
    x, y = pyproj.Transformer.from_crs(32633, 3857, always_xy=True).transform(
        500100, 5000000
    )
    box = (x - 5, y - 5, x + 5, y + 5)
    assert xs(tools.clip_point_cloud(file, extent=box, context=ctx)) == [500100]
    outside = tools.clip_point_cloud(file, extent=box, invert=True, context=ctx)
    assert xs(outside) == [500000, 500100]
    nothing = tools.clip_point_cloud(file, extent=(0, 0, 1, 1), context=ctx)
    assert xs(nothing) == []
    assert ctx.entries[-1].level == "warning"
    with pytest.raises(ToolError, match="Choose a polygon layer or a rectangle"):
        tools.clip_point_cloud(file, context=ctx)


# --- by value


@pytest.mark.parametrize("point_format", [3, 8])
def test_filter_by_expression(
    ctx: RunContext, tmp_path: Path, point_format: int
) -> None:
    file = save_cloud(
        tmp_path / "a.laz",
        [[i, 2 * i, 100 + i] for i in range(6)],
        point_format=point_format,
        classification=[2, 2, 5, 6, 2, 1],
        intensity=[10, 500, 65535, 0, 7, 3],
        extra={"h": np.array([0.5, np.nan, 3, -1, 2, np.inf], "f4")},
    )

    def kept(condition: str) -> list[float]:
        return xs(tools.filter_by_expression(file, condition=condition, context=ctx))

    assert kept('"classification" = 2 AND z > 100') == [1, 4]
    assert kept("intensity BETWEEN 5 AND 500 OR classification = 6") == [0, 1, 3, 4]
    assert kept("h > 0") == [0, 2, 4]
    assert kept("h IS NULL") == [1, 5]
    assert kept("NOT h > 0") == [3]
    assert kept("y - 2 * x = 0") == [0, 1, 2, 3, 4, 5]
    assert kept("z > 1000") == []


@pytest.mark.parametrize(
    ("condition", "message"),
    [
        ("class = 2", 'Unknown field "class"'),
        ("Z > 1", 'did you mean "z"'),
        ("z", "must be a condition"),
        ("z LIKE '1%'", "no text"),
        ("", "empty"),
    ],
)
def test_filter_by_wrong_expressions(
    ctx: RunContext, tmp_path: Path, condition: str, message: str
) -> None:
    file = save_cloud(tmp_path / "a.laz", [[0, 0, 0]])
    with pytest.raises(ToolError, match=message):
        tools.filter_by_expression(file, condition=condition, context=ctx)


@pytest.mark.parametrize(("point_format", "high"), [(1, 31), (6, 200)])
def test_filter_by_class(
    ctx: RunContext, tmp_path: Path, point_format: int, high: int
) -> None:
    file = save_cloud(
        tmp_path / "a.laz",
        [[i, 0, 0] for i in range(4)],
        point_format=point_format,
        classification=[2, 6, high, 0],
    )
    by_class = tools.filter_by_class
    assert xs(by_class(file, context=ctx)) == [0]
    assert xs(by_class(file, classes=f"Building, {high}", context=ctx)) == [1, 2]
    assert xs(by_class(file, classes="2, 6", invert=True, context=ctx)) == [2, 3]
    with pytest.raises(ToolError, match="is not a class"):
        by_class(file, classes="Trees", context=ctx)


def test_first_or_last_points(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(tmp_path / "a.laz", [[i, 0, 0] for i in range(5)])
    some = tools.first_or_last_points
    assert xs(some(file, count=2, context=ctx)) == [0, 1]
    assert xs(some(file, count=2, part="last", context=ctx)) == [3, 4]
    assert xs(some(file, count=9, part="last", context=ctx)) == [0, 1, 2, 3, 4]


def test_results_in_parts(
    ctx: RunContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The size of the parts that are read has no influence."""
    xyz = np.random.default_rng(1).uniform(0, 50, (1000, 3)).round(2)
    file = save_cloud(tmp_path / "a.laz", xyz)

    def results() -> list[list[list[float]]]:
        return [
            coordinates(result).tolist()
            for result in (
                tools.thin_by_step(file, step=7, start=3, context=ctx),
                tools.first_or_last_points(file, count=333, part="last", context=ctx),
                tools.thin_by_grid(file, cell_size=5, context=ctx),
                tools.thin_by_voxel(
                    file, size=9, place="mean of the points", context=ctx
                ),
                tools.remove_statistical_extremes(file, factor=0, context=ctx),
                tools.filter_by_expression(file, condition="x > y", context=ctx),
            )
        ]

    whole = results()
    monkeypatch.setattr(pc, "_CHUNK_BYTES", 11 * 30)
    assert results() == whole


# --- fewer points


def test_thin_by_step(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(tmp_path / "a.laz", [[i, 0, 0] for i in range(10)])
    assert xs(tools.thin_by_step(file, step=4, context=ctx)) == [0, 4, 8]
    assert xs(tools.thin_by_step(file, step=4, start=3, context=ctx)) == [2, 6]
    assert xs(tools.thin_by_step(file, step=1, context=ctx)) == list(range(10))
    with pytest.raises(ToolError, match="at most the step"):
        tools.thin_by_step(file, step=4, start=5, context=ctx)


@pytest.mark.parametrize("spacing", [0.5, 3, 200])
def test_thin_by_distance(ctx: RunContext, tmp_path: Path, spacing: float) -> None:
    xyz = np.random.default_rng(1).uniform(0, 20, (1500, 3)).round(2)
    file = save_cloud(tmp_path / "a.laz", xyz)
    kept = coordinates(tools.thin_by_distance(file, spacing=spacing, context=ctx))
    apart = cdist(kept, kept) + np.eye(len(kept)) * 1e9
    assert apart.min() >= spacing - 1e-6
    # Nothing more could be kept.
    assert cdist(xyz, kept).min(axis=1).max() < spacing
    assert (len(kept) == 1) == (spacing == 200)


def test_thin_by_distance_on_a_grid(ctx: RunContext, tmp_path: Path) -> None:
    """Points at exactly the spacing are all kept, and copies are removed."""
    grid = [[x, y, 0] for x in range(10) for y in range(10)]
    offset = np.array([500000.3, 5000000.7, 0.1])
    file = save_cloud(tmp_path / "a.laz", np.array(grid * 2) + offset)
    kept = tools.thin_by_distance(file, spacing=1, context=ctx)
    assert len(coordinates(kept)) == 100
    # Of two points, the first in the file is kept.
    pair = save_cloud(tmp_path / "b.laz", [[0.5, 0, 0], [0, 0, 0], [0, 0, 5]])
    assert coordinates(
        tools.thin_by_distance(pair, spacing=1, context=ctx)
    ).tolist() == [
        [0.5, 0, 0],
        [0, 0, 5],
    ]


def test_spacing_is_in_metres(ctx: RunContext, tmp_path: Path) -> None:
    feet = save_cloud(tmp_path / "a.laz", [[0, 0, 0], [3, 0, 0], [0, 4, 0]], crs=2272)
    assert xs(tools.thin_by_distance(feet, spacing=1, context=ctx)) == [0, 0]
    degrees = save_cloud(
        tmp_path / "b.laz",
        [[15, 45, 0], [15.00001, 45, 0], [15.00002, 45, 0]],
        crs=4326,
        scales=(1e-7, 1e-7, 0.01),
    )
    # A step is 0.79 m.
    assert len(xs(tools.thin_by_distance(degrees, spacing=1, context=ctx))) == 2


CELL = [
    # In the cell from 10 to 20, then alone on the border in the next one.
    [11, 11, 5],
    [16, 15, 1],
    [19, 19, 9],
    [20, 10, 7],
]


@pytest.mark.parametrize(
    ("which", "kept"),
    [
        ("highest", [19, 20]),
        ("lowest", [16, 20]),
        ("nearest to the middle", [16, 20]),
        ("first", [11, 20]),
    ],
)
def test_thin_by_grid(ctx: RunContext, tmp_path: Path, which: str, kept: Any) -> None:
    file = save_cloud(tmp_path / "a.laz", CELL)
    assert xs(tools.thin_by_grid(file, cell_size=10, which=which, context=ctx)) == kept
    same = save_cloud(tmp_path / "b.laz", [[1, 1, 1]] * 3, intensity=[1, 2, 3])
    result = tools.thin_by_grid(same, which=which, context=ctx)
    assert field(result, "intensity") == [1]


@pytest.mark.parametrize(
    ("place", "kept"),
    [
        ("first point", [[11, 11, 5], [1, 1, 15]]),
        ("mean of the points", [[13, 14, 3], [1, 1, 15]]),
        ("middle of the cube", [[15, 15, 5], [5, 5, 15]]),
    ],
)
def test_thin_by_voxel(ctx: RunContext, tmp_path: Path, place: str, kept: Any) -> None:
    xyz = [[11, 11, 5], [1, 1, 15], [15, 17, 1]]
    file = save_cloud(tmp_path / "a.laz", xyz, intensity=[1, 2, 3])
    result = tools.thin_by_voxel(file, size=10, place=place, context=ctx)
    np.testing.assert_allclose(coordinates(result), kept)
    assert field(result, "intensity") == [1, 2]


def test_voxels_in_other_units(ctx: RunContext, tmp_path: Path) -> None:
    feet = save_cloud(tmp_path / "a.laz", [[1, 1, 1], [3, 1, 1], [4, 1, 1]], crs=2272)
    result = tools.thin_by_voxel(feet, size=1, place="middle of the cube", context=ctx)
    np.testing.assert_allclose(
        coordinates(result), [[1.64, 1.64, 1.64], [4.92, 1.64, 1.64]], atol=0.01
    )
    degrees = save_cloud(tmp_path / "b.laz", [[15, 45, 0]], crs=4326)
    with pytest.raises(ToolError, match="right angles to degrees"):
        tools.thin_by_voxel(degrees, place="middle of the cube", context=ctx)


def test_nearest_to_voxel_centroid(ctx: RunContext, tmp_path: Path) -> None:
    xyz = [[0, 0, 0], [5, 5, 5], [9, 9, 9], [15, 0, 0], [15, 0, 0]]
    file = save_cloud(tmp_path / "a.laz", xyz, intensity=range(5))
    result = tools.nearest_to_voxel_centroid(file, size=10, context=ctx)
    assert field(result, "intensity") == [1, 3]


def test_farthest_point_sampling(ctx: RunContext, tmp_path: Path) -> None:
    line = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]
    file = save_cloud(tmp_path / "a.laz", [[x, 0, 0] for x in line])
    sample = tools.farthest_point_sampling
    # 10 is farthest from the mean, then 0, then 5, then 2 or 7 or 8 with 2 first.
    assert xs(sample(file, count=3, context=ctx)) == [0, 5, 10]
    assert xs(sample(file, count=100, context=ctx)) == line
    copies = save_cloud(tmp_path / "b.laz", [[1, 1, 1]] * 5 + [[2, 1, 1]])
    assert xs(sample(copies, count=4, context=ctx)) == [1, 1, 1, 2]
    cloud = np.random.default_rng(0).uniform(0, 10, (400, 3)).round(2)
    kept = coordinates(
        sample(save_cloud(tmp_path / "c.laz", cloud), count=50, context=ctx)
    )
    apart = cdist(kept, kept) + np.eye(50) * 99
    # No removed point is farther from the kept ones than these are from each other.
    assert cdist(cloud, kept).min(axis=1).max() <= apart.min() + 1e-9


def test_farthest_point_sampling_has_a_limit(
    ctx: RunContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(point_cloud_thinning, "_MOST_FARTHEST", 50)
    file = save_cloud(tmp_path / "a.laz", [[x, 0, 0] for x in range(10)])
    with pytest.raises(ToolError, match="would take too long"):
        tools.farthest_point_sampling(file, count=6, context=ctx)


# --- noise


def flat(count: int = 20) -> list[list[float]]:
    return [[x, y, 10] for x in range(count) for y in range(count)]


@pytest.mark.parametrize(
    "settings", [{}, {"method": "radius", "radius": 3, "neighbours": 5}]
)
def test_remove_outliers(ctx: RunContext, tmp_path: Path, settings: Any) -> None:
    xyz = [*flat(), [5.5, 5.5, 60], [8.5, 3.5, -40]]
    file = save_cloud(tmp_path / "a.laz", xyz, point_format=1)
    result = tools.remove_outliers(file, **settings, context=ctx)
    np.testing.assert_allclose(coordinates(result), flat())
    marked = tools.remove_outliers(
        file, **settings, action="mark as noise", context=ctx
    )
    assert field(marked, "classification") == [0] * 400 + [18, 7]
    # Points that are noise already do not count as neighbours.
    again = tools.remove_outliers(marked, **settings, factor=10, context=ctx)
    assert len(coordinates(again)) == 400


def test_outlier_settings(ctx: RunContext, tmp_path: Path) -> None:
    """Points on a line with a gap: the distances can be worked out by hand."""
    file = save_cloud(tmp_path / "a.laz", [[x, 0, 0] for x in (0, 1, 2, 3, 4, 8)])

    def kept(**settings: Any) -> list[float]:
        return xs(tools.remove_outliers(file, **settings, context=ctx))

    # The nearest neighbour is 1 away, or 4: mean 1.5, deviation 1.118.
    assert kept(neighbours=1, factor=2.2) == [0, 1, 2, 3, 4]
    assert kept(neighbours=1, factor=2.3) == [0, 1, 2, 3, 4, 8]
    radius: Any = {"method": "radius", "neighbours": 2}
    assert kept(**radius, radius=1) == [1, 2, 3]
    assert kept(**radius, radius=2) == [0, 1, 2, 3, 4]
    assert kept(**radius, radius=5) == [0, 1, 2, 3, 4, 8]
    with pytest.raises(ToolError, match="6 neighbours need more than 6 points"):
        kept(neighbours=6)
    same = save_cloud(tmp_path / "b.laz", [[1, 1, 1]] * 9)
    assert len(xs(tools.remove_outliers(same, neighbours=3, context=ctx))) == 9


def test_low_noise(ctx: RunContext, tmp_path: Path) -> None:
    """Each cell is looked at on its own; a gap above a group is no noise."""
    xyz = [
        *([1, 1, 100], [2, 2, 100.3], [3, 3, 95], [4, 4, 90]),  # two deep points
        *([11, 1, 100], [12, 1, 100.2], [13, 1, 120]),  # ground and roof
        [21, 1, 50],  # alone in its cell
        *([31, 1, 50], [32, 1, 51]),  # exactly the gap
    ]
    file = save_cloud(tmp_path / "a.laz", xyz)
    marked = tools.mark_low_noise(file, context=ctx)
    assert field(marked, "classification") == [0, 0, 7, 7, 0, 0, 0, 0, 7, 0]
    assert xs(tools.mark_low_noise(file, gap=1.1, action="remove", context=ctx)) == [
        *(1, 2, 11, 12, 13, 21, 31, 32),
    ]
    # In one large cell, the points at 50 and 51 are the lowest.
    wide = tools.mark_low_noise(file, cell_size=100, context=ctx)
    assert field(wide, "classification") == [0] * 10
    # Points that are deleted, or noise already, are not compared with.
    fields: Any = {"classification": [1, 1, 18, 1], "withheld": [0, 1, 0, 0]}
    some = save_cloud(
        tmp_path / "b.laz", [[1, 1, 9], [1, 1, 5], [1, 1, 1], [1, 1, 9.5]], **fields
    )
    assert field(tools.mark_low_noise(some, context=ctx), "classification") == [
        1,
        1,
        18,
        1,
    ]


def test_extremes(ctx: RunContext, tmp_path: Path) -> None:
    """Quartiles of 0 to 8 are 2 and 6; the median deviation is 2 * 1.4826."""
    values = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, np.nan])
    file = save_cloud(
        tmp_path / "a.laz", [[i, 0, 0] for i in range(10)], extra={"v": values}
    )
    iqr = tools.remove_statistical_extremes
    assert xs(iqr(file, field="v", context=ctx)) == list(range(9))
    assert xs(iqr(file, field="v", factor=0.25, context=ctx)) == [1, 2, 3, 4, 5, 6, 7]
    assert xs(iqr(file, field="v", factor=0, context=ctx)) == [2, 3, 4, 5, 6]
    mad = tools.remove_by_median_deviation
    assert xs(mad(file, field="v", factor=1, context=ctx)) == [2, 3, 4, 5, 6]
    assert xs(mad(file, field="v", factor=1.1, context=ctx)) == [1, 2, 3, 4, 5, 6, 7]
    assert xs(mad(file, field="v", factor=0, context=ctx)) == [4]


def test_extremes_of_one_value(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(
        tmp_path / "a.laz",
        [[0, 0, 5]] * 4,
        extra={"none": np.full(4, np.nan, "f4")},
    )
    for tool in (tools.remove_statistical_extremes, tools.remove_by_median_deviation):
        assert len(xs(tool(file, context=ctx))) == 4
        with pytest.raises(ToolError, match='No point has a value in "none"'):
            tool(file, field="none", context=ctx)
        with pytest.raises(ToolError, match="no points"):
            tool(save_cloud(tmp_path / "b.laz", []), context=ctx)


def test_filter_by_elevation_raster(ctx: RunContext, tmp_path: Path) -> None:
    """The surface rises 1 m from the centre of a cell to the next."""
    cells = np.array([[10, 11, 12], [10, 11, np.nan]], "float32")
    raster = save_raster(
        tmp_path / "h.tif", cells, crs=32633, west=0, north=20, size=10
    )
    xyz = [
        *([5, 15, 10], [10, 15, 10.5], [15, 15, 12.5], [15, 15, 9.5]),
        *([25, 5, 11], [99, 15, 11]),  # no data, and outside
    ]
    file = save_cloud(tmp_path / "a.laz", xyz)
    near = tools.filter_by_elevation_raster
    assert coordinates(near(file, raster, context=ctx)).tolist() == xyz[:2]
    assert coordinates(near(file, raster, above=1.5, context=ctx)).tolist() == xyz[:3]
    assert coordinates(near(file, raster, below=1.5, context=ctx)).tolist() == [
        *(xyz[0], xyz[1], xyz[3]),
    ]
    assert (
        coordinates(near(file, raster, invert=True, context=ctx)).tolist() == xyz[2:4]
    )
    assert coordinates(near(file, raster, above=-1, below=2, context=ctx)).tolist() == [
        xyz[3]
    ]
    with pytest.raises(ToolError, match="no height between"):
        near(file, raster, above=-3, below=2, context=ctx)
    with pytest.raises(ToolError, match="there is no band 2"):
        near(file, raster, band=2, context=ctx)


def test_elevation_raster_and_feet(ctx: RunContext, tmp_path: Path) -> None:
    raster: Raster = save_raster(
        tmp_path / "h.tif", np.full((2, 2), 30.48), crs=2272, west=0, north=20, size=10
    )
    file = save_cloud(tmp_path / "a.laz", [[5, 15, 100], [6, 15, 110]], crs=2272)
    result = tools.filter_by_elevation_raster(file, raster, context=ctx)
    assert xs(result) == [5]
