"""Point clouds: ground, heights, classes, trees and groups."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cloud_files import (
    Numbers,
    coordinates,
    everything,
    field,
    file_context,
    save_cloud,
    save_raster,
    warnings_of,
)
from mapviewer import RunContext, ToolError, library, tools
from mapviewer.library import _ground_math as ground
from mapviewer.library import _point_clouds as pc
from mapviewer.library import _point_math as pm
from mapviewer.library import point_cloud_classes
from mapviewer.postgis import Workspace
from psycopg import sql
from sklearn.cluster import DBSCAN

library.load()

FILTERS = {
    "smrf": tools.classify_ground_smrf,
    "pmf": tools.classify_ground_pmf,
    "cloth": tools.classify_ground_cloth,
    "skewness": tools.classify_ground_skewness,
}


@pytest.fixture
def ctx(tmp_path: Path) -> RunContext:
    """A run without a database."""
    return file_context(tmp_path)


def quiet(_: float) -> None:
    """Progress that nobody looks at."""


# --- ground


def landscape(slope: float = 0, hills: float = 0, noise: bool = True) -> Any:
    """Return points on made-up land, and what each is: g, b, t or n.

    The land is 60 m wide, with a building of 14 by 12 m that is 7 m high, three trees
    with points down to 1.5 m above the ground, and single points far below it.
    """
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 60, (2, 9000))

    def land(x: Any, y: Any) -> Any:
        return 100 + slope * x + hills * np.sin(x / 9) * np.cos(y / 11)

    z = land(x, y) + rng.normal(0, 0.03, len(x))
    kind = np.full(len(x), "g")
    roof = (x > 20) & (x < 34) & (y > 10) & (y < 22)
    z[roof] = land(27, 16) + 7
    kind[roof] = "b"
    for tree_x, tree_y in ((10, 45), (45, 45), (50, 15)):
        crown = (np.hypot(x - tree_x, y - tree_y) < 4) & (rng.random(len(x)) < 0.6)
        z[crown] = land(x[crown], y[crown]) + rng.uniform(1.5, 12, crown.sum())
        kind[crown] = "t"
    xyz = np.column_stack([x, y, z])
    if noise:
        low = np.column_stack([rng.uniform(0, 60, (10, 2)), rng.uniform(75, 90, 10)])
        xyz, kind = np.vstack([xyz, low]), np.append(kind, ["n"] * 10)
    return xyz, kind


@pytest.mark.parametrize(
    ("name", "slope", "hills", "settings"),
    [
        ("smrf", 0, 0, {}),
        ("smrf", 0, 2, {"slope": 30}),
        ("smrf", 0.3, 0, {"slope": 35}),
        ("smrf", 0.3, 2, {"slope": 50}),
        ("pmf", 0, 0, {}),
        ("pmf", 0, 2, {"slope": 30}),
        ("pmf", 0.3, 0, {"slope": 35, "window": 20}),
        ("cloth", 0, 0, {"terrain": "flat"}),
        ("cloth", 0, 2, {}),
        ("cloth", 0.3, 0, {}),
        ("cloth", 0.3, 2, {"terrain": "steep"}),
        ("skewness", 0, 0, {}),
    ],
)
def test_ground(
    ctx: RunContext,
    tmp_path: Path,
    name: str,
    slope: float,
    hills: float,
    settings: Any,
) -> None:
    """Nearly all ground is found, and hardly anything else is taken for it."""
    xyz, kind = landscape(slope, hills, noise=name != "skewness")
    file = save_cloud(tmp_path / "a.laz", xyz, scales=(0.001,) * 3)
    result = FILTERS[name](file, **settings, context=ctx)
    found = np.array(field(result, "classification"))
    assert set(found) == {1, 2}
    assert (found[kind == "g"] == 2).mean() > 0.985
    assert (found[kind == "b"] == 2).mean() < 0.005
    assert (found[kind == "t"] == 2).mean() < 0.03
    assert not (found[kind == "n"] == 2).any()
    np.testing.assert_allclose(coordinates(result), xyz, atol=0.0006)


@pytest.mark.parametrize("name", list(FILTERS))
def test_ground_of_a_plane_and_a_block(
    ctx: RunContext, tmp_path: Path, name: str
) -> None:
    """Every point is right in a case without any doubt."""
    xyz = [[x, y, 50.0] for x in range(30) for y in range(30)]
    block = [i for i, (x, y, _) in enumerate(xyz) if 10 <= x < 16 and 12 <= y < 18]
    for i in block:
        xyz[i][2] = 60
    file = save_cloud(tmp_path / "a.laz", xyz)
    found = np.array(field(FILTERS[name](file, context=ctx), "classification"))
    assert np.flatnonzero(found == 1).tolist() == block
    assert (found == 2).sum() == 864


@pytest.mark.parametrize("name", list(FILTERS))
@pytest.mark.parametrize(
    "xyz",
    [
        [[1, 2, 3]],
        [[1, 2, 3]] * 5,
        [[1, 2, 3], [4, 5, 3]],
        [[i, 0, 3] for i in range(20)],
        [[0, i, 3] for i in range(20)],
    ],
    ids=["one", "copies", "two", "row", "column"],
)
def test_ground_of_few_points(
    ctx: RunContext, tmp_path: Path, name: str, xyz: Any
) -> None:
    file = save_cloud(tmp_path / "a.laz", xyz)
    result = FILTERS[name](file, context=ctx)
    assert field(result, "classification") == [2] * len(xyz)


@pytest.mark.parametrize("name", list(FILTERS))
def test_which_points_the_ground_filters_use(
    ctx: RunContext, tmp_path: Path, name: str
) -> None:
    """Noise and deleted points have no influence and stay as they are."""
    xyz = [[x, y, 50.0] for x in range(20) for y in range(20)]
    old = np.full(400, 1)
    old[:4] = [6, 0, 7, 18]
    xyz[2][2], xyz[3][2], xyz[4][2] = -500, 900, 20
    xyz[0][2] = xyz[1][2] = 70
    withheld = np.arange(400) == 4
    file = save_cloud(tmp_path / "a.laz", xyz, classification=old, withheld=withheld)
    found = field(FILTERS[name](file, context=ctx), "classification")
    assert found == [6, 1, 7, 18, 1] + [2] * 395
    found = field(
        FILTERS[name](file, clear_classes=True, context=ctx), "classification"
    )
    assert found == [1, 1, 7, 18, 1] + [2] * 395
    # Points that were ground before, but are not, lose the class.
    again = save_cloud(
        tmp_path / "b.laz",
        xyz,
        classification=[2, 2, 7, 18] + [2] * 396,
        withheld=withheld,
    )
    found = field(FILTERS[name](again, context=ctx), "classification")
    assert found[:2] == [1, 1]
    noise = save_cloud(tmp_path / "c.laz", xyz, classification=7)
    with pytest.raises(ToolError, match="All points are noise"):
        FILTERS[name](noise, context=ctx)


def step(height: float, width: int = 10) -> list[list[float]]:
    """Return flat land with a block in the middle."""
    low, high = 25 - width / 2, 25 + width / 2
    return [
        [x, y, height if low <= x < high and low <= y < high else 0]
        for x in range(50)
        for y in range(50)
    ]


@pytest.mark.parametrize(
    ("name", "xyz", "one", "other"),
    [
        # A block is only removed by a window that is wider.
        ("smrf", step(5, 20), {"window": 5}, {"window": 12}),
        ("pmf", step(5, 20), {"window": 8}, {"window": 24}),
        # It has to be steeper than the slope allows with the window that removes it.
        ("smrf", step(2), {"slope": 60}, {"slope": 15}),
        ("pmf", step(2), {"slope": 60}, {"slope": 15}),
        # A cell can be so large that it always has ground in it.
        ("cloth", step(2), {"distance": 3}, {"distance": 0.5}),
        (
            "pmf",
            step(2),
            {"slope": 60, "maximum_distance": 3},
            {"slope": 60, "maximum_distance": 1},
        ),
        ("smrf", step(0.4), {"slope": 1}, {"slope": 1, "threshold": 0.1}),
        ("pmf", step(0.4), {"slope": 1}, {"slope": 1, "initial_distance": 0.1}),
    ],
)
def test_settings_of_the_ground_filters(
    ctx: RunContext, tmp_path: Path, name: str, xyz: Any, one: Any, other: Any
) -> None:
    """With the first settings, the block is ground; with the others, it is not."""
    file = save_cloud(tmp_path / "a.laz", xyz)
    block = np.array(xyz)[:, 2] > 0
    for settings, share in ((one, 1), (other, 0)):
        found = np.array(
            field(FILTERS[name](file, **settings, context=ctx), "classification")
        )
        assert (found[~block] == 2).mean() > 0.98
        assert (found[block] == 2).mean() == pytest.approx(share, abs=0.15), settings


def test_more_settings_of_the_ground_filters() -> None:
    """Points above a slope, a cloth that has no time to fall, and steep edges."""
    x, y = (a.ravel() for a in np.meshgrid(np.arange(30.0), np.arange(30.0)))
    slope = np.column_stack([x, y, x])
    slope[405, 2] += 1.5
    for scaling, expected in ((0.5, False), (1.25, True)):
        found = ground.smrf(slope, 1, 3, 2, 0.5, scaling, quiet)
        assert found[405] == expected
        assert np.delete(found, 405).all()
    gentle = np.column_stack([x, y, x / 2])
    assert not ground.cloth(gentle, 1, 1, 0.5, True, 5, quiet)[x > 10].any()
    assert ground.cloth(gentle, 1, 1, 0.5, True, 500, quiet).mean() > 0.95
    # A soft cloth hangs into a wide hole, a stiff one spans it.
    wide = np.array(step(1.5, 30))
    block = wide[:, 2] > 0
    soft, middle, stiff = (
        ground.cloth(wide, 1, rigidness, 0.3, True, 500, quiet)[block].mean()
        for rigidness in (1, 2, 3)
    )
    assert soft > middle + 0.1
    assert middle > stiff + 0.02
    cliff = np.column_stack([x, y, np.where(x < 15, 0, 4)])
    edge = [
        ground.cloth(cliff, 1, 3, 0.2, steep, 500, quiet).mean()
        for steep in (False, True)
    ]
    assert edge[0] < edge[1]


def test_the_cell_size_matters(ctx: RunContext, tmp_path: Path) -> None:
    """Bushes over all cells are only seen through with cells that have some ground."""
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 40, (2, 6400))
    bush = rng.random(6400) < 0.8
    z = np.where(bush, 1.5, 0)
    file = save_cloud(tmp_path / "a.laz", np.column_stack([x, y, z]))
    for name in ("smrf", "pmf", "cloth"):
        found = np.array(
            field(FILTERS[name](file, cell_size=2, context=ctx), "classification")
        )
        assert (found[bush] == 2).mean() < 0.01, name
        assert (found[~bush] == 2).mean() > 0.95, name


def test_ground_refuses(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(tmp_path / "a.laz", [[0, 0, 0], [90000, 90000, 0]])
    for name in ("smrf", "pmf", "cloth"):
        with pytest.raises(ToolError, match=r"cells are too many.* divide the cloud"):
            FILTERS[name](file, context=ctx)
    wide = save_cloud(tmp_path / "w.laz", [[0, 0, 0], [900, 900, 0]])
    for name in ("smrf", "pmf"):
        with pytest.raises(ToolError, match="window is more than 400 cells wide"):
            FILTERS[name](wide, window=500, context=ctx)
        # For a small cloud, every window that covers it is the same.
        FILTERS[name](save_cloud(tmp_path / "s.laz", step(1)), window=1e9, context=ctx)
    with pytest.raises(ToolError, match="maximum distance is below"):
        FILTERS["pmf"](file, initial_distance=5, context=ctx)
    for tool in FILTERS.values():
        with pytest.raises(ToolError, match="no points"):
            tool(save_cloud(tmp_path / "b.laz", []), context=ctx)


def test_ground_in_feet_and_degrees(ctx: RunContext, tmp_path: Path) -> None:
    """The settings are metres whatever the units of the file are."""
    xyz, kind = landscape(noise=False)
    feet = save_cloud(tmp_path / "a.laz", xyz * 3937 / 1200, crs=2272)
    found = np.array(field(FILTERS["smrf"](feet, context=ctx), "classification"))
    assert (found == np.where(kind == "g", 2, 1)).mean() > 0.985
    degrees = xyz / [78847, 111132, 1] + [15, 45, 0]
    file = save_cloud(
        tmp_path / "b.laz",
        degrees,
        crs=4326,
        scales=(1e-8, 1e-8, 0.01),
        offsets=(15, 45, 0),
    )
    found = np.array(field(FILTERS["smrf"](file, context=ctx), "classification"))
    assert (found == np.where(kind == "g", 2, 1)).mean() > 0.985


def test_filling_gaps() -> None:
    row, column = np.mgrid[0:12, 0:15].astype(float)
    plane = 3 * row - 2 * column
    cells = plane.copy()
    cells[2:8, 3:9] = np.nan
    np.testing.assert_allclose(pm.fill_gaps(cells), plane, atol=1e-9)
    cells[:, 14] = np.nan
    np.testing.assert_allclose(pm.fill_gaps(cells)[:, :14], plane[:, :14], atol=1e-9)
    empty = np.full((2, 2), np.nan)
    assert np.isnan(pm.fill_gaps(empty)).all()
    line = np.array([[1, np.nan, np.nan, 7.0]])
    assert pm.fill_gaps(line).tolist() == [[1, 1, 7, 7]]


# --- heights


@pytest.fixture
def slope_cloud(tmp_path: Path) -> Any:
    """Ground on a slope of 50 %, and three points above it."""
    xyz = [[x, y, 100 + x / 2] for x in range(0, 21, 4) for y in range(0, 21, 4)]
    classes = [2] * len(xyz)
    xyz += [[6, 6, 113], [9, 10, 103], [30, 4, 120]]
    return save_cloud(tmp_path / "slope.laz", xyz, classification=[*classes, 5, 1, 6])


def heights(file: Any) -> Numbers:
    return np.array(field(file, "height_above_ground"))


def test_height_above_nearest_ground(ctx: RunContext, slope_cloud: Any) -> None:
    height = tools.height_above_ground
    result = heights(height(slope_cloud, context=ctx))
    np.testing.assert_allclose(result[:36], 0, atol=1e-6)
    # Two ground points are as near to the first; the second is next to (8, 8 or 12).
    assert result[36] in (11, 9)
    assert result[37] == pytest.approx(-1)
    assert result[38] == pytest.approx(10)
    # Four neighbours at 104 and 102, and four of which one is nearer.
    result = heights(height(slope_cloud, neighbours=4, context=ctx))
    assert result[36] == pytest.approx(113 - 103)
    near, far = 1 / math.hypot(1, 2), 1 / math.hypot(3, 2)
    level = (2 * near * 104 + 2 * far * 106) / (2 * near + 2 * far)
    assert result[37] == pytest.approx(103 - level, abs=1e-5)
    np.testing.assert_allclose(result[:36], 0, atol=1e-5)
    limited = heights(height(slope_cloud, maximum_distance=5, context=ctx))
    assert np.isnan(limited).tolist() == [False] * 38 + [True]
    assert "1 points have no ground near them" in warnings_of(ctx)


def test_height_above_triangles(ctx: RunContext, slope_cloud: Any) -> None:
    result = heights(tools.height_above_ground_triangles(slope_cloud, context=ctx))
    np.testing.assert_allclose(result[:36], 0, atol=1e-5)
    # On the slope, 113 - 103 and 103 - 104.5; beyond it, the nearest point counts.
    np.testing.assert_allclose(result[36:], [10, -1.5, 10], atol=1e-5)


def test_heights_in_z(ctx: RunContext, slope_cloud: Any) -> None:
    result = tools.height_above_ground_triangles(
        slope_cloud, replace_heights=True, context=ctx
    )
    np.testing.assert_allclose(coordinates(result)[36:, 2], [10, -1.5, 10], atol=0.005)
    assert "height_above_ground" not in everything(result)
    result = tools.height_above_ground(
        slope_cloud, replace_heights=True, maximum_distance=5, context=ctx
    )
    assert len(coordinates(result)) == 38
    assert "were left out" in warnings_of(ctx)


def test_heights_in_feet(ctx: RunContext, tmp_path: Path) -> None:
    """The field is in metres, but z stays in the unit of the file."""
    xyz = [[0, 0, 10], [9, 0, 10], [0, 9, 10], [2, 2, 3947]]
    file = save_cloud(tmp_path / "a.laz", xyz, crs=2272, classification=[2, 2, 2, 1])
    for tool in (tools.height_above_ground, tools.height_above_ground_triangles):
        assert heights(tool(file, context=ctx))[3] == pytest.approx(1200)
        replaced = tool(file, replace_heights=True, context=ctx)
        assert coordinates(replaced)[3, 2] == pytest.approx(3937)


def test_heights_need_ground(ctx: RunContext, tmp_path: Path) -> None:
    xyz = [[0, 0, 0], [1, 1, 1]]
    file = save_cloud(tmp_path / "a.laz", xyz, classification=[2, 1], withheld=[1, 0])
    for tool in (
        *(tools.height_above_ground, tools.height_above_ground_triangles),
        tools.segment_trees,
    ):
        with pytest.raises(ToolError, match="no points of the class Ground"):
            tool(file, context=ctx)
    # One ground point is enough, and so are several on a line.
    one = save_cloud(tmp_path / "b.laz", xyz, classification=[2, 1])
    line = save_cloud(
        tmp_path / "c.laz",
        [[i, 0, i] for i in range(9)] + [[3, 1, 9]],
        classification=[2] * 9 + [1],
    )
    for tool in (tools.height_above_ground, tools.height_above_ground_triangles):
        np.testing.assert_allclose(heights(tool(one, context=ctx)), [0, 1])
        assert heights(tool(line, context=ctx))[9] == pytest.approx(6)
    many = tools.height_above_ground(one, neighbours=100, context=ctx)
    np.testing.assert_allclose(heights(many), [0, 1])


def test_many_ground_points_are_thinned(
    ctx: RunContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pm, "MOST_CORNERS", 100)
    xyz = [[x, y, x + y] for x in range(30) for y in range(30)] + [[14.5, 14.5, 50]]
    file = save_cloud(tmp_path / "a.laz", xyz, classification=[2] * 900 + [1])
    result = heights(tools.height_above_ground_triangles(file, context=ctx))
    assert result[900] == pytest.approx(21, abs=1e-4)
    assert any("900 ground points" in e.message for e in ctx.entries)
    assert 50 <= len(pm.corners(np.array(xyz)[:, :2])) <= 100


def test_height_above_raster(ctx: RunContext, tmp_path: Path) -> None:
    cells = np.array([[10, 11, 12], [10, 11, np.nan]], "float32")
    raster = save_raster(
        tmp_path / "h.tif", cells, crs=32633, west=0, north=20, size=10
    )
    file = save_cloud(tmp_path / "a.laz", [[10, 15, 20], [25, 5, 11], [99, 15, 11]])
    height = tools.height_above_terrain_raster
    result = heights(height(file, raster, context=ctx))
    np.testing.assert_allclose(result, [9.5, np.nan, np.nan])
    assert "2 points have no ground" in warnings_of(ctx)
    replaced = height(file, raster, replace_heights=True, context=ctx)
    np.testing.assert_allclose(coordinates(replaced), [[10, 15, 9.5]])
    two = save_raster(
        tmp_path / "t.tif",
        np.stack([cells, cells + 1]),
        crs=32633,
        west=0,
        north=20,
        size=10,
    )
    assert heights(height(file, two, band=2, context=ctx))[0] == 8.5
    away = save_cloud(tmp_path / "b.laz", [[999, 999, 0]])
    with pytest.raises(ToolError, match="No point is over a cell"):
        height(away, raster, context=ctx)
    unknown = save_cloud(tmp_path / "c.laz", [[1, 1, 0]], crs=None)
    with pytest.raises(ToolError, match="does not say which coordinate"):
        height(unknown, raster, context=ctx)


# --- values and classes


@pytest.mark.parametrize("point_format", [1, 6])
def test_assign_values(ctx: RunContext, tmp_path: Path, point_format: int) -> None:
    file = save_cloud(
        tmp_path / "a.laz",
        [[i, 0, 10 * i] for i in range(4)],
        point_format=point_format,
        classification=[1, 2, 1, 5],
        intensity=[7, 8, 9, 10],
    )

    def assigned(name: str, **settings: Any) -> list[float]:
        result = tools.assign_point_values(file, **settings, context=ctx)
        return everything(result)[name].tolist()

    assert assigned("classification", value="6") == [6] * 4
    assert assigned(
        "classification", value="6", condition="classification = 1 AND z > 5"
    ) == [1, 2, 6, 5]
    # Classes above 31 need the newer point formats.
    assert assigned("classification", value="70", condition="x = 0") == [70, 2, 1, 5]
    assert assigned("intensity", field="Intensity", value="intensity * 2") == [
        *(14, 16, 18, 20),
    ]
    assert assigned("z", field="z", value="z / 0 + 1") == [0, 10, 20, 30]
    assert assigned(
        "z", field="z", value="z * 0.3048", condition="x > 1"
    ) == pytest.approx(
        [
            *(0, 10, 6.1, 9.14),
        ]
    )
    assert assigned("withheld", field="withheld", value="1", condition="x < 2") == [
        *(1, 1, 0, 0),
    ]


def test_assign_new_fields(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(
        tmp_path / "a.laz",
        [[i, 0, 0] for i in range(3)],
        extra={"small": np.array([1, 2, 3], "i1"), "f": np.zeros(3, "f4")},
    )
    assign = tools.assign_point_values
    result = assign(file, field="Moja č", value="x / 4", condition="x > 0", context=ctx)
    np.testing.assert_allclose(everything(result)["Moja č"], [np.nan, 0.25, 0.5])
    result = assign(result, field="moja Č", value="9", condition="x = 1", context=ctx)
    np.testing.assert_allclose(everything(result)["Moja č"], [np.nan, 9, 0.5])
    result = assign(file, field="small", value="-128", context=ctx)
    assert everything(result)["small"].tolist() == [-128] * 3
    for settings, message in (
        ({"field": "small", "value": "128"}, "holds numbers from -128 to 127"),
        ({"field": "small", "value": "0.5"}, "only holds whole numbers"),
        ({"field": "classification", "value": "256"}, "from 0 to 255"),
        ({"field": "return_number", "value": "16"}, "from 0 to 15"),
        ({"field": "f", "value": "1e39"}, "too large"),
        ({"field": "z", "value": "1e39"}, "too large"),
        ({"field": "", "value": "1"}, "1 to 31 letters"),
        ({"field": "č" * 16, "value": "1"}, "1 to 31 letters"),
        ({"value": "small > 1"}, "Expected a number"),
        ({"value": "1", "condition": "small"}, "must be a condition"),
        ({"value": "nothing"}, "Unknown field"),
    ):
        with pytest.raises(ToolError, match=message):
            assign(file, **settings, context=ctx)


@pytest.mark.integration
def test_classify_from_polygons(
    workspace: Workspace, context: RunContext, tmp_path: Path
) -> None:
    layer = workspace.create_vector(
        sql.SQL(
            "SELECT fid, ST_GeomFromText(w, 32633) AS geom, code FROM (VALUES"
            " (1, 'POLYGON((0 0,10 0,10 10,0 10,0 0),(4 4,6 4,6 6,4 6,4 4))', 9),"
            " (2, 'POLYGON((8 8,20 8,20 20,8 20,8 8))', 40),"
            " (3, 'POLYGON((30 30,40 30,40 40,30 40,30 30))', NULL),"
            " (4, NULL, 7)) AS t(fid, w, code)"
        ),
        srid=32633,
        name="Areas",
    )
    xyz = [[1, 1, 0], [5, 5, 0], [9, 9, 0], [15, 15, 0], [35, 35, 0], [50, 50, 0]]
    file = save_cloud(
        tmp_path / "a.laz", xyz, point_format=1, classification=[1, 1, 2, 1, 1, 3]
    )

    def classes(name: str = "classification", **settings: Any) -> list[float]:
        result = tools.classify_from_polygons(file, layer, **settings, context=context)
        return everything(result)[name].tolist()

    assert classes() == [6, 1, 6, 6, 6, 3]
    assert classes(value=60) == [60, 1, 60, 60, 60, 3]
    # The third polygon has no value.
    assert classes(value_field="code") == [9, 1, 40, 40, 1, 3]
    assert classes(only_classes="Ground") == [1, 1, 6, 1, 1, 3]
    assert classes("user_data", target="user_data", value=3) == [3, 0, 3, 3, 3, 0]
    assert classes("zone", target="zone", value_field="code") == [9, 0, 40, 40, 0, 0]
    with pytest.raises(ToolError, match="no field"):
        classes(value_field="nothing")
    empty = workspace.create_vector(
        sql.SQL("SELECT geom, NULL::float AS code FROM {} AS t").format(
            workspace.relation(layer)
        ),
        srid=32633,
    )
    with pytest.raises(ToolError, match='No polygon has a value in "code"'):
        tools.classify_from_polygons(file, empty, value_field="code", context=context)


def test_clean_classification(ctx: RunContext, tmp_path: Path) -> None:
    xyz = [[x, y, 0] for x in range(10) for y in range(10)]
    classes = np.where(np.arange(100) < 50, 2, 6)
    classes[[22, 77]] = 6, 2
    file = save_cloud(tmp_path / "a.laz", xyz, classification=classes)

    def cleaned(**settings: Any) -> Numbers:
        result = tools.clean_classification(file, **settings, context=ctx)
        return np.array(field(result, "classification"))

    assert cleaned().tolist() == [2] * 50 + [6] * 50
    only = cleaned(only_classes="Building")
    assert only.tolist() == [2] * 50 + [6] * 27 + [2] + [6] * 22
    # With as many votes for both, a point keeps its class.
    assert cleaned(neighbours=99).tolist() == classes.tolist()
    line = save_cloud(tmp_path / "b.laz", [[0, 0, 0], [1, 0, 0]], classification=[2, 6])
    result = tools.clean_classification(line, neighbours=1, context=ctx)
    assert field(result, "classification") == [2, 6]
    with pytest.raises(ToolError, match="need more than 8 points"):
        tools.clean_classification(line, context=ctx)


def test_cleaning_copies(ctx: RunContext, tmp_path: Path) -> None:
    """Each point votes for itself, also among many at the same place."""
    file = save_cloud(
        tmp_path / "a.laz", [[1, 1, 1]] * 40, classification=[2] * 20 + [6] * 20
    )
    result = tools.clean_classification(file, neighbours=39, context=ctx)
    assert field(result, "classification") == [2] * 20 + [6] * 20


# --- trees

TOPS = [(8, 8, 15), (17, 9, 11), (12, 20, 18), (25, 25, 6)]


def forest(slope: float = 0) -> tuple[Numbers, Numbers, Numbers]:
    """Return points on cones, their tree, and their class; the ground is below."""
    rng = np.random.default_rng(1)
    x, y = rng.uniform(0, 32, (2, 12000))
    crowns = np.stack([top - 1.8 * np.hypot(x - a, y - b) for a, b, top in TOPS])
    tree = crowns.argmax(axis=0)
    height = crowns.max(axis=0)
    height = np.where(height > 1, height, 0)
    tree = np.where(height > 0, tree, -1)
    land = 200 + slope * x
    floor = np.column_stack([rng.uniform(0, 32, (3000, 2)), np.zeros(3000)])
    floor[:, 2] = 200 + slope * floor[:, 0]
    xyz = np.vstack([np.column_stack([x, y, land + height]), floor])
    tree = np.append(tree, np.full(3000, -1))
    classes = np.where(tree >= 0, 5, 2)
    return xyz, tree, classes


@pytest.mark.parametrize("slope", [0, 0.3])
def test_trees(ctx: RunContext, tmp_path: Path, slope: float) -> None:
    xyz, tree, classes = forest(slope)
    file = save_cloud(tmp_path / "a.laz", xyz, classification=classes)
    result = tools.segment_trees(file, context=ctx)
    found = np.array(field(result, "tree_id"))
    assert any(e.message == "4 trees" for e in ctx.entries)
    height = xyz[:, 2] - 200 - slope * xyz[:, 0]
    high = (tree >= 0) & (height > 2.1)
    # The tallest tree is number 1.
    order = np.argsort([-top for *_, top in TOPS])
    number = np.argsort(order) + 1
    assert (found[high] == number[tree[high]]).mean() > 0.97
    assert not found[classes == 2].any()
    assert not found[height < 1.9].any()


def test_settings_for_trees(ctx: RunContext, tmp_path: Path) -> None:
    xyz, _, classes = forest()
    file = save_cloud(tmp_path / "a.laz", xyz, classification=classes)

    def count(**settings: Any) -> int:
        found = field(tools.segment_trees(file, **settings, context=ctx), "tree_id")
        assert set(found) == set(range(max(found) + 1))
        return max(found)

    assert count(minimum_height=7) == 3
    assert count(minimum_height=50) == 0
    # The tops are 9.1 m apart, then 12.6 and 12.1 m, and the last one 13.9 m.
    assert count(spacing=10) == 3
    assert count(spacing=13) == 2
    assert count(spacing=14) == 1
    assert count(classes="Building") == 0
    assert count(cell_size=2, smoothing=0) == 4


def test_smoothing_removes_branches(ctx: RunContext, tmp_path: Path) -> None:
    """A single high point beside the top is a tree of its own only without it."""
    x, y = (a.ravel() for a in np.mgrid[0:12.1:0.5, 0:12.1:0.5])
    z = 20 - np.hypot(x - 6, y - 6)
    z[(x == 9) & (y == 6)] = 18
    xyz = np.vstack([np.column_stack([x, y, z]), [[0, 0, 0], [12, 0, 0], [6, 12, 0]]])
    file = save_cloud(tmp_path / "a.laz", xyz, classification=[5] * len(x) + [2] * 3)
    for smoothing, trees in ((0, 2), (1, 1)):
        result = tools.segment_trees(file, smoothing=smoothing, context=ctx)
        assert max(field(result, "tree_id")) == trees


# --- groups


def blobs(seed: int = 0) -> Numbers:
    rng = np.random.default_rng(seed)
    centres = rng.uniform(0, 40, (8, 3))
    near = centres[rng.integers(0, 8, 900)] + rng.normal(0, 1, (900, 3))
    return np.vstack([near, rng.uniform(0, 40, (100, 3))]).round(2)


def canonical(labels: Any) -> list[int]:
    """Number groups in the order of their first points; -1 stays."""
    names: dict[int, int] = {}
    return [-1 if v < 0 else names.setdefault(int(v), len(names)) for v in labels]


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize(
    ("distance", "minimum"), [(1, 1), (0.6, 5), (1.5, 12), (3, 40)]
)
def test_groups_are_those_of_dbscan(seed: int, distance: float, minimum: int) -> None:
    points = blobs(seed)
    found = pm.groups(points, distance, minimum, quiet)
    model = DBSCAN(eps=distance, min_samples=minimum).fit(points)
    core = np.zeros(len(points), bool)
    core[model.core_sample_indices_] = True
    assert canonical(found[core]) == canonical(model.labels_[core])
    # Other points can be near two groups; here, the nearest one counts.
    assert ((found < 0) == (model.labels_ < 0)).all()
    border = np.flatnonzero(~core & (found >= 0))
    for i in border:
        apart = np.linalg.norm(points[core] - points[i], axis=1)
        assert found[core][apart.argmin()] == found[i]


def test_groups_with_many_near_points() -> None:
    """Dense groups whose only link is not among the nearest neighbours."""
    rng = np.random.default_rng(0)
    left = rng.uniform(0, 0.1, (300, 2))
    right = rng.uniform(0, 0.1, (300, 2)) + np.array([1.05, 0])
    points = np.vstack([left, right])
    gap = pm.cKDTree(left).query(right)[0].min()
    for distance, count in ((gap * 0.999, 2), (gap * 1.001, 1)):
        found = pm.groups(points, distance, 1, quiet)
        assert found.max() + 1 == count


def test_cluster_points(ctx: RunContext, tmp_path: Path) -> None:
    xyz = [
        *([0, 0, 0], [1, 0, 0], [2, 0, 0]),
        *([10, 0, 0], [10, 0, 1]),
        [2, 0, 5],
        *([20, 0, 0], [21, 0, 0], [22, 0, 0], [23, 0, 0]),
    ]
    file = save_cloud(tmp_path / "a.laz", xyz)

    def groups(**settings: Any) -> list[int]:
        settings = {"minimum_points": 1, **settings}
        return field(tools.cluster_points(file, **settings, context=ctx), "cluster_id")

    assert groups() == [1, 1, 1, 2, 2, 3, 4, 4, 4, 4]
    assert groups(minimum_points=2) == [1, 1, 1, 2, 2, 0, 3, 3, 3, 3]
    assert groups(minimum_points=2, maximum_points=3) == [1, 1, 1, 2, 2, 0, 0, 0, 0, 0]
    assert groups(distance_in="plan") == [1, 1, 1, 2, 2, 1, 3, 3, 3, 3]
    assert groups(distance=0.99) == list(range(1, 11))
    assert groups(distance=8.5) == [1] * 6 + [2] * 4
    with pytest.raises(ToolError, match="maximum of points is below"):
        groups(minimum_points=5, maximum_points=4)


def test_cluster_points_dbscan(ctx: RunContext, tmp_path: Path) -> None:
    """A chain of single points does not join two groups."""
    square = [[x, y, 0] for x in range(3) for y in range(3)]
    chain = [[x, 1, 0] for x in range(3, 9)]
    xyz = [*square, *chain, *([x + 9, y, 0] for x, y, _ in square), [50, 50, 0]]
    file = save_cloud(tmp_path / "a.laz", xyz)
    cluster = tools.cluster_points_dbscan
    result = field(cluster(file, minimum_points=4, context=ctx), "cluster_id")
    assert result == [1] * 9 + [1, 0, 0, 0, 0, 2] + [2] * 9 + [0]
    result = field(cluster(file, minimum_points=2, context=ctx), "cluster_id")
    assert result == [1] * 24 + [0]
    result = field(cluster(file, minimum_points=26, context=ctx), "cluster_id")
    assert result == [0] * 25
    tower = save_cloud(tmp_path / "b.laz", [[0, 0, 5 * i] for i in range(5)])
    for distance_in, expected in (("space", 0), ("plan", 1)):
        settings: Any = {"minimum_points": 3, "distance_in": distance_in}
        result = cluster(tower, **settings, context=ctx)
        assert field(result, "cluster_id") == [expected] * 5


def test_cluster_points_k_means(
    ctx: RunContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0, 0], [50, 0, 0], [0, 50, 0], [0, 0, 50]])
    group = rng.integers(0, 4, 400)
    xyz = centres[group] + rng.normal(0, 2, (400, 3))
    file = save_cloud(tmp_path / "a.laz", xyz)
    cluster = tools.cluster_points_k_means
    found = field(cluster(file, count=4, context=ctx), "cluster_id")
    assert [n - 1 for n in found] == canonical(group)
    monkeypatch.setattr(point_cloud_classes, "_SAMPLE", 200)
    found = field(cluster(file, count=4, context=ctx), "cluster_id")
    assert [n - 1 for n in found] == canonical(group)
    # In plan, the first and the last are at the same place.
    flat = field(cluster(file, count=3, distance_in="plan", context=ctx), "cluster_id")
    merged = np.where(group == 3, 0, group)
    assert [n - 1 for n in flat] == canonical(merged)
    seeds = [
        field(cluster(file, count=9, seed=seed, context=ctx), "cluster_id")
        for seed in (1, 1, 2)
    ]
    assert seeds[0] == seeds[1]
    assert seeds[0] != seeds[2]


def test_k_means_needs_enough_places(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(tmp_path / "a.laz", [[0, 0, 0]] * 3 + [[1, 1, 1]])
    cluster = tools.cluster_points_k_means
    with pytest.raises(ToolError, match="only 4 points for 5 groups"):
        cluster(file, count=5, context=ctx)
    with pytest.raises(ToolError, match="only 2 different places"):
        cluster(file, count=3, context=ctx)
    assert field(cluster(file, count=1, context=ctx), "cluster_id") == [1] * 4
    assert field(cluster(file, count=2, context=ctx), "cluster_id") == [1, 1, 1, 2]


def test_a_new_field_twice(ctx: RunContext, tmp_path: Path) -> None:
    """The second run replaces the field of the first."""
    file = save_cloud(tmp_path / "a.laz", [[0, 0, 0], [5, 0, 0]])
    first = tools.cluster_points(file, minimum_points=1, context=ctx)
    second = tools.cluster_points(first, distance=9, minimum_points=1, context=ctx)
    assert field(second, "cluster_id") == [1, 1]
    names = [f.name for f in pc.open_cloud(second).fields.values() if not f.standard]
    assert names == ["cluster_id"]
