"""Point clouds: information, conversion, joining and dividing."""

from __future__ import annotations

import csv
import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import pytest
from cloud_files import (
    coordinates,
    everything,
    field,
    file_context,
    read_cloud,
    save_cloud,
    warnings_of,
)
from mapviewer import File, RunContext, ToolError, library, tools
from mapviewer.library import _point_clouds as pc
from mapviewer.library import point_cloud_files as files

library.load()

XYZ = [[500000, 5000000, 100], [500000.5, 5000000, 104], [500010, 5000020, 102]]


@pytest.fixture
def ctx(tmp_path: Path) -> RunContext:
    """A run without a database."""
    return file_context(tmp_path)


def table(report: Any, title: str) -> list[list[Any]]:
    return next(t.rows for t in report.tables if t.title == title)


# --- reports


def test_information(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(
        tmp_path / "a.laz",
        XYZ,
        crs="EPSG:3765+5610",
        classification=[2, 2, 40],
        return_number=[1, 1, 2],
        number_of_returns=[1, 2, 2],
        withheld=[0, 0, 1],
        gps_time=[5.5, 7, 6],
        extra={"h": np.zeros(3, "f4")},
    )
    report = tools.point_cloud_information(file, context=ctx)
    values = report.values
    assert values["Points"] == 3
    assert values["Format"] == "LAZ 1.4, point format 6"
    assert "HTRS96 / Croatia TM" in values["Coordinate system"]
    assert "EPSG:3765" in values["Coordinate system"]
    assert values["Metres of a unit of height"] == 1
    assert [values[f"{e} {a}"] for a in "xyz" for e in ("Lowest", "Highest")] == [
        *(500000, 500010, 5000000, 5000020, 100, 104),
    ]
    # Two of the points are in the same square metre.
    assert values["Points per square metre"] == 1.5
    assert values["Points marked as deleted"] == 1
    assert values["GPS time"] == "5.5 to 7"
    assert values["GPS time is"] == "adjusted standard time"
    assert table(report, "Classes") == [
        [2, "Ground", 2, 66.67],
        [40, "Reserved", 1, 33.33],
    ]
    assert table(report, "Returns") == [
        *([1, 1, 1, 33.33], [2, 1, 1, 33.33], [2, 2, 1, 33.33]),
    ]
    assert ["h", "number", "extra", ""] in table(report, "Fields")
    assert ["intensity", "whole number, not negative", "LAS", ""] in table(
        report, "Fields"
    )


def test_information_about_difficult_files(ctx: RunContext, tmp_path: Path) -> None:
    empty = save_cloud(tmp_path / "a.las", [], crs=None, point_format=0)
    report = tools.point_cloud_information(empty, context=ctx)
    assert report.values["Points"] == 0
    assert report.values["Coordinate system"] == "Not known"
    assert [t.title for t in report.tables] == ["Fields"]
    # Too wide to measure in metres; everything else is still there.
    wide = save_cloud(tmp_path / "b.laz", [[0, 0, 0], [90, 60, 0]], crs=4326)
    values = tools.point_cloud_information(wide, context=ctx).values
    assert "Points per square metre" not in values
    assert values["Highest x"] == 90
    place = [[15, 45, 0], [15.00001, 45, 0], [15.001, 45, 0]]
    degrees = save_cloud(tmp_path / "c.laz", place, crs=4326, scales=(1e-7, 1e-7, 0.01))
    values = tools.point_cloud_information(degrees, context=ctx).values
    assert values["Points per square metre"] in (1.5, 1)  # 0.8 m can cross a border


def test_statistics(ctx: RunContext, tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    z = rng.normal(100, 5, 1000).round(2)
    values = rng.normal(size=1000)
    values[:3] = np.nan, np.inf, -np.inf
    classes = np.where(np.arange(1000) < 600, 2, 5)
    file = save_cloud(
        tmp_path / "a.laz",
        np.column_stack([z, z, z]),
        classification=classes,
        extra={"v": values},
        withheld=np.arange(1000) == 999,
    )
    report = tools.point_cloud_statistics(file, fields="z, v", context=ctx)
    assert report.values == {"Points": 999}
    rows = {row[0]: row[1:] for row in report.tables[0].rows}
    assert list(rows) == ["z", "v"]
    used = z[:999]
    np.testing.assert_allclose(
        rows["z"][:5], [999, used.min(), used.max(), used.mean(), used.std()]
    )
    good = values[3:999]
    np.testing.assert_allclose(
        rows["v"], [996, good.min(), good.max(), good.mean(), good.std(), 3]
    )
    some = tools.point_cloud_statistics(file, fields="z", classes="Ground", context=ctx)
    np.testing.assert_allclose(some.tables[0].rows[0][4], z[:600].mean())
    every = tools.point_cloud_statistics(file, context=ctx)
    assert [row[0] for row in every.tables[0].rows][:4] == ["x", "y", "z", "intensity"]


def test_statistics_in_parts(
    ctx: RunContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = save_cloud(
        tmp_path / "a.laz", np.random.default_rng(0).uniform(0, 9, (500, 3))
    )
    whole = tools.point_cloud_statistics(file, fields="z", context=ctx)
    monkeypatch.setattr(pc, "_CHUNK_BYTES", 7 * 30)
    parts = tools.point_cloud_statistics(file, fields="z", context=ctx)
    np.testing.assert_allclose(parts.tables[0].rows[0][1:], whole.tables[0].rows[0][1:])


def test_statistics_need_something(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(tmp_path / "a.laz", XYZ, extra={"v": np.full(3, np.nan)})
    rows = tools.point_cloud_statistics(file, fields="v", context=ctx).tables[0].rows
    assert rows == [["v", 0, None, None, None, None, 3]]
    for settings, message in (
        ({"fields": "nothing"}, 'no field "nothing"'),
        ({"classes": "9"}, "no points to describe"),
        ({"classes": "x"}, "is not a class"),
    ):
        with pytest.raises(ToolError, match=message):
            tools.point_cloud_statistics(file, **settings, context=ctx)


# --- conversion


def test_convert_formats(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(
        tmp_path / "Šuma.las", XYZ, classification=[1, 2, 3], intensity=[7, 8, 9]
    )
    small = tools.convert_point_cloud(file, context=ctx)
    assert small.name == "Šuma.laz"
    assert pc.open_cloud(small).compressed
    large = tools.convert_point_cloud(small, format="LAS", context=ctx)
    assert large.name == "Šuma.las"
    assert not pc.open_cloud(large).compressed
    assert (read_cloud(large).points.array == read_cloud(file).points.array).all()


def test_convert_versions(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(tmp_path / "a.laz", XYZ, point_format=8, nir=[1, 2, 3])
    old = tools.convert_point_cloud(file, version="LAS 1.2", context=ctx)
    header = read_cloud(old).header
    assert (str(header.version), header.point_format.id) == ("1.2", 3)
    assert "near infrared" in warnings_of(ctx)
    assert pc.open_cloud(old).system == pc.open_cloud(file).system
    new = tools.convert_point_cloud(old, version="LAS 1.4", context=ctx)
    header = read_cloud(new).header
    assert (str(header.version), header.point_format.id) == ("1.4", 7)
    np.testing.assert_allclose(coordinates(new), XYZ)
    many = save_cloud(tmp_path / "b.laz", XYZ, number_of_returns=[1, 2, 9])
    with pytest.raises(ToolError, match=r'"number_of_returns" holds .* 0 to 7'):
        tools.convert_point_cloud(many, version="LAS 1.2", context=ctx)
    waves = save_cloud(tmp_path / "c.las", XYZ, point_format=4)
    tools.convert_point_cloud(waves, context=ctx)
    assert "waveforms" in warnings_of(ctx)


def test_convert_gives_a_system(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(tmp_path / "a.laz", XYZ, crs=None)
    result = tools.convert_point_cloud(file, crs=3765, context=ctx)
    crs = pc.open_cloud(result).crs
    assert crs is not None
    assert crs.to_epsg() == 3765
    np.testing.assert_allclose(coordinates(result), XYZ)
    other = tools.convert_point_cloud(result, crs="EPSG:32633", context=ctx)
    assert pc.open_cloud(other).system == pyproj.CRS(32633)
    for crs, message in (
        (5703, "cannot be used"),
        (4978, "cannot be used"),
        ("x", "Unknown"),
    ):
        with pytest.raises(ToolError, match=message):
            tools.convert_point_cloud(file, crs=crs, context=ctx)


def test_convert_to_text(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(
        tmp_path / "a.laz",
        XYZ,
        scales=(0.001, 0.001, 0.1),
        offsets=(5e5, 5e6, 0),
        classification=[1, 2, 3],
        extra={'a,"b"': np.array([1.5, np.nan, 1e-20]), "n": np.array([1, 2, 3], "u4")},
    )
    result = tools.convert_point_cloud(file, format="text", context=ctx)
    assert result.name == "a.csv"
    with result.path.open(encoding="utf-8", newline="") as opened:
        rows = list(csv.DictReader(opened))
    assert [row["x"] for row in rows] == ["500000.000", "500000.500", "500010.000"]
    assert rows[0]["z"] == "100.0"
    assert [row["classification"] for row in rows] == ["1", "2", "3"]
    assert [row['a,"b"'] for row in rows] == ["1.5", "", "1e-20"]
    assert [row["n"] for row in rows] == ["1", "2", "3"]
    empty = save_cloud(tmp_path / "b.laz", [])
    text = tools.convert_point_cloud(empty, format="text", context=ctx)
    assert len(text.path.read_text().splitlines()) == 1


# --- other coordinates


def test_reproject(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(
        tmp_path / "a.laz", XYZ, crs="EPSG:3765+5610", intensity=[1, 2, 3]
    )
    result = tools.reproject_point_cloud(file, crs=4326, context=ctx)
    x, y = pyproj.Transformer.from_crs(3765, 4326, always_xy=True).transform(
        *np.array(XYZ, float)[:, :2].T
    )
    found = coordinates(result)
    np.testing.assert_allclose(found[:, 0], x, atol=1e-7)
    np.testing.assert_allclose(found[:, 1], y, atol=1e-7)
    assert found[:, 2].tolist() == [100, 104, 102]
    cloud = pc.open_cloud(result)
    assert cloud.crs is not None
    assert (cloud.crs.to_epsg(), cloud.height_unit) == (4326, 1)
    assert field(result, "intensity") == [1, 2, 3]
    back = tools.reproject_point_cloud(result, crs="EPSG:3765", context=ctx)
    np.testing.assert_allclose(coordinates(back), XYZ, atol=0.02)


def test_reproject_from_feet(ctx: RunContext, tmp_path: Path) -> None:
    """Heights without a unit are in that of x and y; others keep theirs."""
    place = [[2_000_000, 300_000, 1000]]
    plain = save_cloud(tmp_path / "a.laz", place, crs=2272)
    result = tools.reproject_point_cloud(plain, crs=32618, context=ctx)
    assert coordinates(result)[0, 2] == pytest.approx(304.8006, abs=0.001)
    known = save_cloud(tmp_path / "b.laz", place, crs="EPSG:2272+6360")
    result = tools.reproject_point_cloud(known, crs=32618, context=ctx)
    assert coordinates(result)[0, 2] == 1000
    assert pc.open_cloud(result).height_unit == pytest.approx(0.3048, abs=1e-5)


def test_reproject_without_a_system(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(tmp_path / "a.laz", XYZ, crs=None)
    with pytest.raises(ToolError, match="does not say which coordinate system"):
        tools.reproject_point_cloud(file, crs=4326, context=ctx)
    result = tools.reproject_point_cloud(file, crs=3857, source_crs=32633, context=ctx)
    x, y = pyproj.Transformer.from_crs(32633, 3857, always_xy=True).transform(
        500000, 5000000
    )
    np.testing.assert_allclose(coordinates(result)[0, :2], [x, y], atol=0.01)
    outside = save_cloud(tmp_path / "b.laz", [[15, 95, 0]], crs=4326)
    with pytest.raises(ToolError, match="outside of the area"):
        tools.reproject_point_cloud(outside, crs=3857, context=ctx)
    empty = save_cloud(tmp_path / "c.laz", [])
    result = tools.reproject_point_cloud(empty, crs=3857, context=ctx)
    assert pc.open_cloud(result).count == 0


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({"east": 10}, [[10, 0, 5], [20, 0, 5], [10, 20, 15]]),
        ({"north": -10, "up": 2.5}, [[0, -10, 7.5], [10, -10, 7.5], [0, 10, 17.5]]),
        # Around the middle, which is at 5, 10, 10.
        ({"turn": 90}, [[15, 5, 5], [15, 15, 5], [-5, 5, 15]]),
        ({"scale": 2}, [[-5, -10, 0], [15, -10, 0], [-5, 30, 20]]),
        ({"turn": 180, "east": 1}, [[11, 20, 5], [1, 20, 5], [11, 0, 15]]),
        (
            {"matrix": "0,-1,0,100, 1,0,0,0, 0,0,1,-5"},
            [[100, 0, 0], [100, 10, 0], [80, 0, 10]],
        ),
        (
            {"matrix": "2 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"},
            [[0, 0, 5], [20, 0, 5], [0, 20, 15]],
        ),
    ],
)
def test_transform(
    ctx: RunContext, tmp_path: Path, settings: Any, expected: Any
) -> None:
    file = save_cloud(tmp_path / "a.laz", [[0, 0, 5], [10, 0, 5], [0, 20, 15]])
    result = tools.transform_point_cloud(file, **settings, context=ctx)
    np.testing.assert_allclose(coordinates(result), expected, atol=1e-9)
    assert pc.open_cloud(result).system == pyproj.CRS(32633)


def test_transform_in_feet(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(
        tmp_path / "a.laz", [[2_000_000, 300_000, 100]], crs="EPSG:2272+5703"
    )
    result = tools.transform_point_cloud(file, east=1200, up=1, context=ctx)
    np.testing.assert_allclose(coordinates(result), [[2_003_937, 300_000, 101]])


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"matrix": "1,2,3"}, "needs 12 or 16"),
        ({"matrix": "a," * 12}, "needs 12 or 16"),
        ({"matrix": ("nan," * 12)[:-1]}, "needs 12 or 16"),
        ({"matrix": "1,0,0,0,0,1,0,0,0,0,1,0,0,0,1,1"}, "last row"),
        ({"matrix": "1,0,0,0,0,1,0,0,0,0,0,0"}, "into a plane"),
        ({"matrix": "1,0,0,0,0,1,0,0,0,0,1,0", "east": 1}, "either a matrix or"),
        ({"east": 1e300}, "too large"),
        ({"matrix": "1e300,0,0,0,0,1e300,0,0,0,0,1,0"}, "too large"),
    ],
)
def test_transform_refuses(
    ctx: RunContext, tmp_path: Path, settings: Any, message: str
) -> None:
    file = save_cloud(tmp_path / "a.laz", XYZ)
    with pytest.raises(ToolError, match=message):
        tools.transform_point_cloud(file, **settings, context=ctx)


def test_transform_needs_metres(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(tmp_path / "a.laz", [[15, 45, 0]], crs=4326)
    with pytest.raises(ToolError, match="reproject it first"):
        tools.transform_point_cloud(file, east=1, context=ctx)
    with pytest.raises(ToolError, match="no points"):
        tools.transform_point_cloud(save_cloud(tmp_path / "b.laz", []), context=ctx)


# --- joining


def test_merge(ctx: RunContext, tmp_path: Path) -> None:
    one = save_cloud(
        tmp_path / "a.laz",
        XYZ[:2],
        point_format=1,
        gps_time=[1.5, 2.5],
        extra={"h": np.array([1, 2], "f4"), "n": np.array([1, 2], "u1")},
    )
    x, y = pyproj.Transformer.from_crs(32633, 4326, always_xy=True).transform(
        500010, 5000020
    )
    two = save_cloud(
        tmp_path / "b.laz",
        [[x, y, 102]],
        crs=4326,
        scales=(1e-9, 1e-9, 0.001),
        offsets=(15, 45, 0),
        point_format=7,
        red=[600],
        classification=[70],
        extra={"n": np.array([-300], "i2"), "k": np.array([5], "u2")},
    )
    result = tools.merge_point_clouds([one, two], number_files=True, context=ctx)
    np.testing.assert_allclose(coordinates(result), XYZ, atol=0.001)
    found = everything(result)
    assert pc.open_cloud(result).number == 7
    assert found["gps_time"].tolist() == [1.5, 2.5, 0]
    assert found["red"].tolist() == [0, 0, 600]
    assert found["classification"].tolist() == [0, 0, 70]
    assert found["h"].tolist() == [1, 2, 0]
    assert found["n"].tolist() == [1, 2, -300]
    assert found["k"].tolist() == [0, 0, 5]
    assert found["file_number"].tolist() == [1, 1, 2]
    assert result.name == "a merged.laz"
    # The system of the first file is that of the result.
    other = tools.merge_point_clouds([two, one], context=ctx)
    crs = pc.open_cloud(other).crs
    assert crs is not None
    assert crs.to_epsg() == 4326
    assert "file_number" not in everything(other)


def test_merge_keeps_stored_numbers(ctx: RunContext, tmp_path: Path) -> None:
    scaling: Any = {"scales": (0.003,) * 3, "offsets": (0.0005, 1, 2)}
    parts = [save_cloud(tmp_path / f"{i}.laz", XYZ, **scaling) for i in range(3)]
    result = read_cloud(tools.merge_point_clouds(parts, context=ctx))
    assert result.X.tolist() == read_cloud(parts[0]).X.tolist() * 3
    assert result.header.offsets.tolist() == [0.0005, 1, 2]


def test_merge_converts_heights(ctx: RunContext, tmp_path: Path) -> None:
    metres = save_cloud(tmp_path / "a.laz", XYZ[:1], crs="EPSG:2272+5703")
    feet = save_cloud(tmp_path / "b.laz", [[1, 1, 3937]], crs="EPSG:2272+6360")
    result = tools.merge_point_clouds([metres, feet], context=ctx)
    np.testing.assert_allclose(coordinates(result)[1], [1, 1, 1200])


def test_merge_refuses(ctx: RunContext, tmp_path: Path) -> None:
    one = save_cloud(tmp_path / "a.laz", XYZ)
    two = save_cloud(tmp_path / "b.laz", XYZ, crs=None)
    with pytest.raises(ToolError, match="at least two"):
        tools.merge_point_clouds([one], context=ctx)
    with pytest.raises(ToolError, match=r"b.laz does not say which"):
        tools.merge_point_clouds([one, two], context=ctx)
    result = tools.merge_point_clouds([two, two], context=ctx)
    assert "taken as the same" in warnings_of(ctx)
    assert pc.open_cloud(result).count == 6
    empty = save_cloud(tmp_path / "c.laz", [])
    result = tools.merge_point_clouds([empty, one, empty], context=ctx)
    np.testing.assert_allclose(coordinates(result), XYZ)
    assert (
        pc.open_cloud(tools.merge_point_clouds([empty, empty], context=ctx)).count == 0
    )


def test_merge_warns_about_times(ctx: RunContext, tmp_path: Path) -> None:
    one = save_cloud(tmp_path / "a.laz", XYZ)
    two = tools.convert_gps_time(
        one, to=files.WEEKS, source=files.ADJUSTED, context=ctx
    )
    tools.merge_point_clouds([one, two], context=ctx)
    assert "two kinds of GPS time" in warnings_of(ctx)


# --- dividing


def test_tiles(ctx: RunContext, tmp_path: Path) -> None:
    xyz = [[0, 0, 0], [99.99, 5, 0], [100, 5, 0], [250, 199.99, 0], [-0.01, 100, 0]]
    file = save_cloud(tmp_path / "a.laz", xyz, intensity=[1, 2, 3, 4, 5])
    tiles = tools.tile_point_cloud(file, size=100, context=ctx)
    found = {t.name: field(t, "intensity") for t in tiles}
    assert found == {
        "a -100 100.laz": [5],
        "a 0 0.laz": [1, 2],
        "a 100 0.laz": [3],
        "a 200 100.laz": [4],
    }


def test_tiles_with_a_margin(ctx: RunContext, tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    xyz = rng.uniform(0, 300, (2000, 3)).round(2)
    file = save_cloud(tmp_path / "a.laz", xyz)
    tiles = tools.tile_point_cloud(file, size=100, margin=10, context=ctx)
    assert len(tiles) == 9
    for tile, (west, south) in zip(
        tiles, itertools.product((0, 100, 200), repeat=2), strict=True
    ):
        x, y = xyz[:, 0], xyz[:, 1]
        near = (
            (x >= west - 10) & (x < west + 110) & (y >= south - 10) & (y < south + 110)
        )
        assert tile.name == f"a {west} {south}.laz"
        found = coordinates(tile)
        assert sorted(found.round(2).tolist()) == sorted(xyz[near].tolist())


def test_tiles_in_other_systems(ctx: RunContext, tmp_path: Path) -> None:
    feet = save_cloud(
        tmp_path / "a.laz", [[0, 0, 0], [3936, 0, 0], [3938, 0, 0]], crs=2272
    )
    tiles = tools.tile_point_cloud(feet, size=1200, context=ctx)
    assert [len(coordinates(t)) for t in tiles] == [2, 1]
    x, y = pyproj.Transformer.from_crs(32633, 4326, always_xy=True).transform(
        [499990, 500010], [5000050] * 2
    )
    degrees = save_cloud(
        tmp_path / "b.laz",
        np.column_stack([x, y, [1, 2]]),
        crs=4326,
        scales=(1e-8, 1e-8, 0.01),
        offsets=(15, 45, 0),
    )
    tiles = tools.tile_point_cloud(degrees, size=100, context=ctx)
    assert [t.name for t in tiles] == ["b 499900 5000000.laz", "b 500000 5000000.laz"]
    np.testing.assert_allclose(coordinates(tiles[0])[0, :2], [x[0], y[0]], atol=1e-8)


def test_tiles_refuse(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(tmp_path / "a.laz", [[i, 0, 0] for i in range(300)])
    with pytest.raises(ToolError, match=r"files; at most 200 .* Choose a larger size"):
        tools.tile_point_cloud(file, size=1, context=ctx)
    with pytest.raises(ToolError, match="half of the size"):
        tools.tile_point_cloud(file, size=10, margin=5.1, context=ctx)
    with pytest.raises(ToolError, match="no points"):
        tools.tile_point_cloud(save_cloud(tmp_path / "b.laz", []), context=ctx)


@pytest.mark.parametrize(
    ("count", "most", "sizes"), [(1000, 250, [250] * 4), (10, 4, [3, 3, 4])]
)
def test_split_by_point_count(
    ctx: RunContext, tmp_path: Path, count: int, most: int, sizes: Any
) -> None:
    xyz = np.random.default_rng(6).uniform((0, 0, 0), (100, 10, 5), (count, 3)).round(2)
    file = save_cloud(tmp_path / "a.laz", xyz)
    parts = tools.split_by_point_count(file, most=most, context=ctx)
    found = [coordinates(part) for part in parts]
    assert sorted(map(len, found)) == sizes
    assert parts[0].name == "a part 1.laz"
    # The parts are side by side along the longer side.
    order = sorted(found, key=lambda part: part[:, 0].min())
    for left, right in itertools.pairwise(order):
        assert left[:, 0].max() <= right[:, 0].min()
    assert sorted(np.concatenate(found).round(2).tolist()) == sorted(xyz.tolist())


def test_split_by_point_count_of_copies(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(tmp_path / "a.laz", [[1, 1, 1]] * 7)
    parts = tools.split_by_point_count(file, most=3, context=ctx)
    assert [len(coordinates(part)) for part in parts] == [2, 2, 3]
    assert len(tools.split_by_point_count(file, most=7, context=ctx)) == 1
    many = save_cloud(tmp_path / "b.laz", [[1, 1, 1]] * 201)
    with pytest.raises(ToolError, match="201 files"):
        tools.split_by_point_count(many, most=1, context=ctx)


def test_split_by_field_value(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(
        tmp_path / "a.laz",
        [[i, 0, 0] for i in range(4)],
        classification=[5, 2, 70, 2],
        extra={"v": np.array([1.5, np.nan, -2, 1.5])},
    )
    parts = tools.split_by_field_value(file, context=ctx)
    assert {p.name: coordinates(p)[:, 0].tolist() for p in parts} == {
        "a 2 Ground.laz": [1, 3],
        "a 5 High vegetation.laz": [0],
        "a 70 Own class.laz": [2],
    }
    parts = tools.split_by_field_value(file, field="v", context=ctx)
    assert {p.name: coordinates(p)[:, 0].tolist() for p in parts} == {
        "a v -2.laz": [2],
        "a v 1.5.laz": [0, 3],
        "a v without a value.laz": [1],
    }
    many = save_cloud(tmp_path / "b.laz", [[i, 0, 0] for i in range(201)])
    with pytest.raises(ToolError, match="fewer values"):
        tools.split_by_field_value(many, field="x", context=ctx)
    with pytest.raises(ToolError, match="no field"):
        tools.split_by_field_value(file, field="w", context=ctx)


@pytest.mark.parametrize("point_format", [1, 6])
def test_split_by_return(ctx: RunContext, tmp_path: Path, point_format: int) -> None:
    file = save_cloud(
        tmp_path / "a.laz",
        [[i, 0, 0] for i in range(8)],
        point_format=point_format,
        return_number=[1, 1, 2, 3, 3, 0, 0, 5],
        number_of_returns=[1, 3, 3, 3, 4, 0, 2, 3],
    )

    def split(**settings: Any) -> dict[str, list[float]]:
        parts = tools.split_by_return(file, **settings, context=ctx)
        return {
            p.name[2:].removesuffix(" returns.laz"): coordinates(p)[:, 0].tolist()
            for p in parts
        }

    assert split() == {
        "first": [1, 6],
        "last": [3, 7],
        "intermediate": [2, 4],
        "only": [0, 5],
    }
    assert split(single_returns="with the first")["first"] == [0, 1, 5, 6]
    assert split(single_returns="with the last")["last"] == [0, 3, 5, 7]


# --- times


def test_gps_time(ctx: RunContext, tmp_path: Path) -> None:
    """2026-05-01 is a Friday; its week started on 26 April, 2416 weeks after the start.

    26 April 2026 is 16,912 days after 6 January 1980.
    """
    file = save_cloud(tmp_path / "a.laz", XYZ, gps_time=[0, 86400.5, 604_800])
    result = tools.convert_gps_time(
        file, source=files.WEEKS, date="2026-05-01", context=ctx
    )
    start = 16_912 * 86_400 - 1_000_000_000
    assert field(result, "gps_time") == [start, start + 86400.5, start + 604_800]
    assert not pc.open_cloud(result).gps_weeks
    back = tools.convert_gps_time(result, to=files.WEEKS, context=ctx)
    assert field(back, "gps_time") == [0, 86400.5, 604_800]
    assert pc.open_cloud(back).gps_weeks
    same = tools.convert_gps_time(back, to=files.WEEKS, context=ctx)
    assert field(same, "gps_time") == [0, 86400.5, 604_800]
    assert "already" in warnings_of(ctx)


@pytest.mark.parametrize(
    ("date", "message"),
    [("", "need a date"), ("1.5.2026", "is not a date"), ("1970-01-01", "starts on")],
)
def test_gps_time_needs_a_week(
    ctx: RunContext, tmp_path: Path, date: str, message: str
) -> None:
    file = save_cloud(tmp_path / "a.laz", XYZ)
    with pytest.raises(ToolError, match=message):
        tools.convert_gps_time(file, source=files.WEEKS, date=date, context=ctx)


def test_gps_time_of_other_files(ctx: RunContext, tmp_path: Path) -> None:
    without = save_cloud(tmp_path / "a.laz", XYZ, point_format=0)
    with pytest.raises(ToolError, match="has no GPS times"):
        tools.convert_gps_time(without, context=ctx)
    broken = save_cloud(tmp_path / "b.laz", XYZ, gps_time=np.nan)
    with pytest.raises(ToolError, match="not valid"):
        tools.convert_gps_time(broken, to=files.WEEKS, context=ctx)
    empty = save_cloud(tmp_path / "c.laz", [])
    result = tools.convert_gps_time(empty, to=files.WEEKS, context=ctx)
    assert pc.open_cloud(result).gps_weeks


def test_results_do_not_change_the_input(ctx: RunContext, tmp_path: Path) -> None:
    file = save_cloud(tmp_path / "a.laz", XYZ)
    before = file.path.read_bytes()
    tools.transform_point_cloud(file, east=5, context=ctx)
    assert file.path.read_bytes() == before
    assert isinstance(tools.tile_point_cloud(file, context=ctx)[0], File)
