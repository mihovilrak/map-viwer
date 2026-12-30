"""Point clouds: values from neighbours, colours and order."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from cloud_files import (
    coordinates,
    everything,
    field,
    file_context,
    read_cloud,
    save_cloud,
    save_raster,
    warnings_of,
)
from mapviewer import RunContext, ToolError, library, tools
from mapviewer.library import _point_clouds as pc
from mapviewer.library import _point_math as pm
from mapviewer.library import point_cloud_features as features
from scipy.spatial.distance import cdist
from sklearn.neighbors import LocalOutlierFactor

library.load()


@pytest.fixture
def ctx(tmp_path: Path) -> RunContext:
    """A run without a database."""
    return file_context(tmp_path)


def plane(normal: Any, count: int = 400, seed: int = 0) -> Any:
    """Return points on a plane through the middle, with a normal of any length."""
    normal = np.array(normal, float) / np.linalg.norm(normal)
    points = np.random.default_rng(seed).uniform(-10, 10, (count, 3))
    return points - (points @ normal)[:, None] * normal


# --- surfaces


@pytest.mark.parametrize(
    ("normal", "found"),
    [
        ((0, 0, 1), (0, 0, 1)),
        ((1, 2, 2), (1 / 3, 2 / 3, 2 / 3)),
        ((1, 0, -1), (-math.sqrt(0.5), 0, math.sqrt(0.5))),
        ((-1, 0, 0), (1, 0, 0)),
        ((0, -1, 0), (0, 1, 0)),
    ],
)
def test_normals_of_planes(
    ctx: RunContext, tmp_path: Path, normal: Any, found: Any
) -> None:
    file = save_cloud(tmp_path / "a.laz", plane(normal), scales=(1e-6,) * 3)
    values = everything(tools.normals_and_curvature(file, context=ctx))
    normals = np.column_stack([values[f"normal_{axis}"] for axis in "xyz"])
    np.testing.assert_allclose(normals, np.tile(found, (400, 1)), atol=1e-4)
    np.testing.assert_allclose(values["curvature"], 0, atol=1e-8)


def test_curvature(ctx: RunContext, tmp_path: Path) -> None:
    """The variances of the corners of a box are the squares of half its sides."""
    box = [[x, y, z] for x in (0, 6) for y in (0, 4) for z in (0, 2)]
    file = save_cloud(tmp_path / "a.laz", box)
    values = everything(tools.normals_and_curvature(file, neighbours=7, context=ctx))
    np.testing.assert_allclose(values["curvature"], 1 / (9 + 4 + 1), rtol=1e-6)
    np.testing.assert_allclose(values["normal_z"], 1, atol=1e-6)
    found = everything(tools.covariance_features(file, neighbours=7, context=ctx))
    for name, value in (
        ("linearity", 5 / 9),
        ("planarity", 3 / 9),
        ("scattering", 1 / 9),
        ("verticality", 0),
    ):
        np.testing.assert_allclose(found[name], value, atol=1e-6)


@pytest.mark.parametrize(
    ("xyz", "expected"),
    [
        ([[i, 0, 0] for i in range(20)], (1, 0, 0, None)),
        ([[x, y, 0] for x in range(8) for y in range(8)], (None, None, 0, 0)),
        ([[x, 0, z] for x in range(8) for z in range(8)], (None, None, 0, 1)),
        ([[1, 1, 1]] * 20, (0, 0, 0, 0)),
    ],
    ids=["line", "floor", "wall", "copies"],
)
def test_covariance_of_simple_shapes(
    ctx: RunContext, tmp_path: Path, xyz: Any, expected: Any
) -> None:
    file = save_cloud(tmp_path / "a.laz", xyz)
    found = everything(tools.covariance_features(file, neighbours=8, context=ctx))
    names = ("linearity", "planarity", "scattering", "verticality")
    for name, value in zip(names, expected, strict=True):
        if value is not None:
            np.testing.assert_allclose(found[name], value, atol=1e-6, err_msg=name)
        assert ((found[name] >= 0) & (found[name] <= 1)).all()
    if expected[0] is None:
        inner = np.array(
            [1 <= p[0] <= 6 and 1 <= max(p[1:]) <= 6 and max(p[1:]) for p in xyz], bool
        )
        assert found["planarity"][inner].max() > 0.9
    normals = everything(tools.normals_and_curvature(file, neighbours=8, context=ctx))
    assert np.isfinite(normals["normal_x"]).all()


def test_coplanar(ctx: RunContext, tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    roof = plane((1, 0, 2), 300) + np.array([0, 0, 100])
    tree = rng.uniform(-10, 10, (300, 3))
    wire = np.column_stack([np.linspace(-50, 50, 60), np.full(60, 40), np.full(60, 50)])
    file = save_cloud(
        tmp_path / "a.laz", np.vstack([roof, tree, wire]), scales=(0.001,) * 3
    )

    def marked(**settings: Any) -> Any:
        result = tools.coplanar_points(file, **settings, context=ctx)
        found = np.array(field(result, "coplanar"))
        return [
            found[part].mean()
            for part in (slice(300), slice(300, 600), slice(600, 660))
        ]

    on_roof, on_tree, on_wire = marked()
    assert on_roof > 0.9
    assert on_tree < 0.05
    assert on_wire == 0
    assert marked(flatness=1)[1] > 0.5
    assert marked(roundness=1.01)[0] < 0.1


def test_plane_fit(ctx: RunContext, tmp_path: Path) -> None:
    """One point is lifted by a metre; at right angles to the slope, that is 0.8."""
    x, y = (a.ravel() for a in np.mgrid[0:10.0, 0:10.0])
    z = 0.75 * x
    z[44] += 1
    file = save_cloud(tmp_path / "a.laz", np.column_stack([x, y, z]))
    found = field(tools.plane_fit(file, neighbours=8, context=ctx), "plane_distance")
    assert found[44] == pytest.approx(0.8, abs=1e-6)
    assert found[0] == pytest.approx(0, abs=1e-6)
    copies = save_cloud(tmp_path / "b.laz", [[1, 1, 1]] * 9)
    assert (
        field(tools.plane_fit(copies, neighbours=3, context=ctx), "plane_distance")
        == [0] * 9
    )


# --- distances


@pytest.fixture
def random_cloud(tmp_path: Path) -> tuple[Any, Any]:
    xyz = np.random.default_rng(3).uniform(0, 10, (300, 3)).round(2)
    return save_cloud(tmp_path / "random.laz", xyz), xyz


def test_density(ctx: RunContext, random_cloud: Any) -> None:
    file, xyz = random_cloud
    flat = (cdist(xyz[:, :2], xyz[:, :2]) <= 2 + 1e-9).sum(axis=1)
    solid = (cdist(xyz, xyz) <= 2 + 1e-9).sum(axis=1)
    for unit, expected in (
        ("points per square metre", flat / (math.pi * 4)),
        ("points per cubic metre", solid / (4 / 3 * math.pi * 8)),
        ("points", solid),
    ):
        result = tools.point_density_field(file, radius=2, unit=unit, context=ctx)
        np.testing.assert_allclose(field(result, "density"), expected, rtol=1e-6)


def test_density_at_the_radius(ctx: RunContext, tmp_path: Path) -> None:
    offset = np.array([500000.1, 5000000.7, 0.3])
    row = np.array([[0, 0, 0], [0.3, 0, 0], [0.6, 0, 0]])
    file = save_cloud(tmp_path / "a.laz", row + offset)
    result = tools.point_density_field(file, radius=0.3, unit="points", context=ctx)
    assert field(result, "density") == [2, 3, 2]


def test_density_limits(
    ctx: RunContext, random_cloud: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    file, _ = random_cloud
    monkeypatch.setattr(pm, "_MOST_PAIRS", 1000)
    with pytest.raises(ToolError, match="points are within 5 m of each point"):
        tools.point_density_field(file, radius=5, context=ctx)


def test_neighbour_distance(ctx: RunContext, random_cloud: Any, tmp_path: Path) -> None:
    file, xyz = random_cloud
    apart = np.sort(cdist(xyz, xyz), axis=1)[:, 1:]
    distance = tools.neighbour_distance
    for settings, expected in (
        ({}, apart[:, 0]),
        ({"neighbours": 5}, apart[:, :5].mean(axis=1)),
        ({"neighbours": 5, "method": "farthest"}, apart[:, 4]),
    ):
        result = distance(file, **settings, context=ctx)
        np.testing.assert_allclose(
            field(result, "neighbour_distance"), expected, rtol=1e-6, atol=1e-6
        )
    feet = save_cloud(tmp_path / "b.laz", [[0, 0, 0], [3937, 0, 0]], crs=2272)
    assert field(distance(feet, context=ctx), "neighbour_distance") == [1200, 1200]
    copies = save_cloud(tmp_path / "c.laz", [[1, 1, 1]] * 3)
    assert field(distance(copies, context=ctx), "neighbour_distance") == [0, 0, 0]


def test_outlier_factor(ctx: RunContext, random_cloud: Any, tmp_path: Path) -> None:
    file, xyz = random_cloud
    for neighbours in (5, 20):
        model = LocalOutlierFactor(n_neighbors=neighbours).fit(xyz)
        result = tools.local_outlier_factor(file, neighbours=neighbours, context=ctx)
        np.testing.assert_allclose(
            field(result, "outlier_factor"), -model.negative_outlier_factor_, rtol=1e-4
        )
    # Copies are as dense as each other; the point beside them is not.
    copies = save_cloud(tmp_path / "b.laz", [[1, 1, 1]] * 30 + [[2, 1, 1]])
    found = field(tools.local_outlier_factor(copies, context=ctx), "outlier_factor")
    np.testing.assert_allclose(found[:30], 1)
    assert found[30] > 1e6


@pytest.mark.parametrize(
    "name",
    [
        *("normals_and_curvature", "covariance_features", "coplanar_points"),
        *("plane_fit", "neighbour_distance", "local_outlier_factor", "smooth_heights"),
    ],
)
def test_too_few_points(ctx: RunContext, tmp_path: Path, name: str) -> None:
    file = save_cloud(tmp_path / "a.laz", [[i, 0, 0] for i in range(4)])
    with pytest.raises(ToolError, match="4 neighbours need more than 4 points"):
        tools[name](file, neighbours=4, context=ctx)
    assert pc.open_cloud(tools[name](file, neighbours=3, context=ctx)).count == 4
    with pytest.raises(ToolError, match=r"no points|only 0"):
        tools[name](save_cloud(tmp_path / "b.laz", []), context=ctx)


def test_smooth_heights(ctx: RunContext, tmp_path: Path) -> None:
    z = [0, 0, 9, 0, 0, 3]
    file = save_cloud(
        tmp_path / "a.laz",
        [[i, 0, v] for i, v in enumerate(z)],
        classification=[2, 2, 2, 2, 5, 2],
    )

    def smooth(**settings: Any) -> list[float]:
        result = tools.smooth_heights(file, neighbours=2, **settings, context=ctx)
        assert coordinates(result)[:, 0].tolist() == [0, 1, 2, 3, 4, 5]
        return coordinates(result)[:, 2].tolist()

    # Each point with the two nearest: 012, 012, 123, 234, 345, 345.
    assert smooth() == [0, 0, 0, 0, 0, 0]
    assert smooth(method="mean") == [3, 3, 3, 3, 1, 1]
    # Without the point at 4, the neighbours of 5 are 2 and 3.
    assert smooth(method="mean", classes="Ground") == [3, 3, 3, 3, 0, 4]


# --- colours


def test_colours_from_an_image(ctx: RunContext, tmp_path: Path) -> None:
    red = np.array([[10, 20], [30, 255]], "uint8")
    bands = np.stack([red, red // 2, red // 5, red * 0 + 7])
    image = save_raster(tmp_path / "i.tif", bands, crs=32633, west=0, north=20, size=10)
    xyz = [[1, 19, 0], [19, 19, 5], [19.9, 0.1, 9], [50, 50, 0]]
    file = save_cloud(tmp_path / "a.laz", xyz, intensity=[1, 2, 3, 4])
    result = tools.colour_points_from_raster(file, image, context=ctx)
    found = everything(result)
    assert found["red"].tolist() == [2560, 5120, 65280, 0]
    assert found["green"].tolist() == [1280, 2560, 127 * 256, 0]
    assert found["blue"].tolist() == [512, 1024, 51 * 256, 0]
    assert found["intensity"].tolist() == [1, 2, 3, 4]
    assert read_cloud(result).header.point_format.id == 7
    assert "1 points are outside" in warnings_of(ctx)
    other = tools.colour_points_from_raster(
        file, image, red=4, green=2, blue=1, context=ctx
    )
    found = everything(other)
    assert found["red"].tolist() == [7 * 256] * 3 + [0]
    assert found["blue"].tolist() == [2560, 5120, 65280, 0]
    with pytest.raises(ToolError, match="there is no band 5"):
        tools.colour_points_from_raster(file, image, red=5, context=ctx)


@pytest.mark.parametrize(("old", "new"), [(0, 2), (1, 3), (3, 3), (6, 7), (8, 8)])
def test_colours_need_a_point_format(
    ctx: RunContext, tmp_path: Path, old: int, new: int
) -> None:
    image = save_raster(
        tmp_path / "i.tif",
        np.full((1, 1), 300, "uint16"),
        crs=32633,
        west=0,
        north=9,
        size=9,
    )
    known: Any = {"red": 5} if old in (3, 8) else {}
    file = save_cloud(
        tmp_path / "a.laz", [[1, 1, 0], [99, 1, 0]], point_format=old, **known
    )
    result = tools.colour_points_from_raster(file, image, context=ctx)
    assert read_cloud(result).header.point_format.id == new
    # One band is grey, 16 bits stay, and points outside keep their colour.
    assert field(result, "red") == [300, known.get("red", 0)]
    assert field(result, "blue") == [300, 0]


def test_colours_from_a_colour_table_and_numbers(
    ctx: RunContext, tmp_path: Path
) -> None:
    image = save_raster(
        tmp_path / "i.tif",
        np.array([[1, 2]], "uint8"),
        crs=32633,
        west=0,
        north=9,
        size=9,
    )
    with rasterio.open(image.path, "r+") as file:
        file.write_colormap(1, {1: (255, 0, 0), 2: (0, 128, 1)})
    cloud = save_cloud(tmp_path / "a.laz", [[1, 1, 0], [10, 1, 0]])
    result = tools.colour_points_from_raster(cloud, image, context=ctx)
    assert field(result, "red") == [65280, 0]
    assert field(result, "green") == [0, 128 * 256]
    numbers = save_raster(
        tmp_path / "n.tif",
        np.array([[-5.0, 1e9]], "float32"),
        crs=32633,
        west=0,
        north=9,
        size=9,
    )
    result = tools.colour_points_from_raster(cloud, numbers, context=ctx)
    assert field(result, "red") == [0, 65535]
    assert "used as they are" in warnings_of(ctx)


def test_colours_by_value(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(
        tmp_path / "a.laz",
        [[0, 0, z] for z in (0, 50, 100, 200, -9)],
        extra={"v": np.array([np.nan, 1, 1, 1, 1])},
    )
    colour = tools.colour_points_by_value
    grey = colour(file, colours="grey", lowest=0, highest=100, context=ctx)
    assert field(grey, "red") == [0, 32640, 65280, 65280, 0]
    assert field(grey, "red") == field(grey, "blue")
    ramp = colour(file, colours="blue to red", lowest=0, highest=100, context=ctx)
    assert field(ramp, "red")[:3] == [33 * 256, 247 * 256, 178 * 256]
    assert field(ramp, "green")[:3] == [102 * 256, 247 * 256, 24 * 256]
    # Without limits, the middle 96 % of the values count.
    many = save_cloud(tmp_path / "b.laz", [[0, 0, z] for z in range(101)])
    found = np.array(field(colour(many, colours="grey", context=ctx), "red"))
    assert found[2] == 0
    assert found[3] > 0
    assert found[98] == 65280 > found[97]
    empty = colour(file, field="v", colours="terrain", context=ctx)
    assert field(empty, "red") == [0] + [38 * 256] * 4
    for settings, message in (
        ({"lowest": 5, "highest": 1}, "lowest value is above"),
        ({"field": "w"}, "no field"),
    ):
        with pytest.raises(ToolError, match=message):
            colour(file, **settings, context=ctx)
    none = save_cloud(tmp_path / "c.laz", [[0, 0, 0]], extra={"v": np.array([np.nan])})
    with pytest.raises(ToolError, match='No point has a value in "v"'):
        colour(none, field="v", context=ctx)


# --- order


def test_sort(ctx: RunContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file = save_cloud(
        tmp_path / "a.laz",
        [[i, 0, 0] for i in range(6)],
        gps_time=[3, 1, 2, 1, 9, 0],
        extra={"v": np.array([1, np.nan, -1, np.inf, 0, 2])},
    )

    def order(**settings: Any) -> list[float]:
        return coordinates(tools.sort_points(file, **settings, context=ctx))[
            :, 0
        ].tolist()

    assert order() == [5, 1, 3, 2, 0, 4]
    assert order(descending=True) == [4, 0, 2, 1, 3, 5]
    assert order(field="v") == [2, 4, 0, 5, 1, 3]
    assert order(field="v", descending=True) == [5, 0, 4, 2, 1, 3]
    monkeypatch.setattr(pc, "_CHUNK_BYTES", 4 * 38)
    assert order() == [5, 1, 3, 2, 0, 4]
    assert not list(ctx.resources["workspace"].directory.glob("*.points"))
    empty = save_cloud(tmp_path / "b.laz", [])
    for tool in (tools.sort_points, tools.sort_points_spatially):
        assert pc.open_cloud(tool(empty, context=ctx)).count == 0


def slow_morton(x: int, y: int) -> int:
    return sum(((x >> i & 1) << 2 * i) | ((y >> i & 1) << 2 * i + 1) for i in range(32))


def test_sort_spatially(ctx: RunContext, tmp_path: Path) -> None:
    square = [[x, y, 0] for y in range(4) for x in range(4)]
    file = save_cloud(tmp_path / "a.laz", square, scales=(1, 1, 1))
    found = coordinates(tools.sort_points_spatially(file, context=ctx))[:, :2]
    assert found[:8].tolist() == [
        *([0, 0], [1, 0], [0, 1], [1, 1], [2, 0], [3, 0], [2, 1], [3, 1]),
    ]
    rng = np.random.default_rng(0)
    x, y = rng.integers(0, 2**32, (2, 200))
    codes = features.morton([x, y]).tolist()
    assert codes == [
        slow_morton(a, b) for a, b in zip(x.tolist(), y.tolist(), strict=True)
    ]
    # Steps of x and y can have different sizes; the order is about metres.
    uneven = save_cloud(tmp_path / "b.laz", square, scales=(0.5, 0.125, 1))
    again = coordinates(tools.sort_points_spatially(uneven, context=ctx))[:, :2]
    assert again.tolist() == found.tolist()


def test_order_needs_a_limit(
    ctx: RunContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = save_cloud(tmp_path / "a.laz", [[0, 0, 0]] * 5)
    monkeypatch.setattr(pc, "IN_MEMORY", 4)
    for tool in (tools.sort_points, tools.sort_points_spatially):
        with pytest.raises(ToolError, match="5 points; this tool can use at most 4"):
            tool(file, context=ctx)
