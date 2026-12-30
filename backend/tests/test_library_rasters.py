"""Raster tools on small files. No database is needed."""

from __future__ import annotations

import math
import zipfile
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import rasterio
import rasterio.warp
from mapviewer import Raster, RunContext, ToolError, library, tools
from mapviewer.library import _raster
from mapviewer.postgis import Workspace
from rasterio import Affine
from rasterio.crs import CRS  # ty: ignore[import-not-found]
from rasterio.enums import ColorInterp

from conftest import requires_gdal

library.load()
NAN = math.nan
UTM = 32633
SIZE = 10.0


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    """Context with a workspace that has files but no database."""
    folder = tmp_path / "run"
    folder.mkdir()
    return RunContext(resources={"workspace": Workspace(cast(Any, None), folder)})


class Maker:
    """Writes small rasters."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.number = 0

    def __call__(
        self,
        values: Any,
        dtype: str = "float32",
        *,
        srid: int = UTM,
        corner: tuple[float, float] = (500_000, 5_000_000),
        size: float = SIZE,
        nodata: float | None = None,
        alpha: bool = False,
        colours: dict[int, Any] | None = None,
        names: tuple[str, ...] = (),
        south_up: bool = False,
    ) -> Raster:
        data = np.asarray(values, dtype)
        if data.ndim == 2:
            data = data[None]
        self.number += 1
        path = self.folder / f"raster{self.number}.tif"
        x, y = corner
        step = size if south_up else -size
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            count=data.shape[0],
            height=data.shape[1],
            width=data.shape[2],
            dtype=dtype,
            crs=CRS.from_epsg(srid),
            transform=Affine(size, 0, x, 0, step, y),
            nodata=nodata,
            alpha="UNSPECIFIED",
        ) as file:
            if alpha:
                kinds = [ColorInterp.undefined] * data.shape[0]
                kinds[0], kinds[-1] = ColorInterp.gray, ColorInterp.alpha
                file.colorinterp = tuple(kinds)
            if colours:
                file.write_colormap(1, colours)
            for band, name in enumerate(names, 1):
                file.set_band_description(band, name)
            file.write(data)
        return Raster(path, f"r{self.number}")


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    return Maker(tmp_path)


def cells(raster: Raster, band: int = 1) -> np.ndarray:
    """Return a band as decimal numbers with NaN where there is no data."""
    with _raster.open_raster(raster) as reader:
        return reader.read_all(band).astype(float)


def log(run: RunContext) -> str:
    return "\n".join(entry.message for entry in run.entries)


def same(raster: Raster, expected: Any, band: int = 1, **options: Any) -> None:
    np.testing.assert_allclose(cells(raster, band), expected, **options)


# --- reading and writing


def test_nodata_alpha_and_nan(make: Maker) -> None:
    same(make([[1, 2, 9]], "uint8", nodata=9), [[1, 2, NAN]])
    same(make([[1, 2, NAN]]), [[1, 2, NAN]])
    image = make([[[5, 6]], [[0, 255]]], "uint8", alpha=True)
    same(image, [[NAN, 6]])
    with _raster.open_raster(image) as reader:
        assert reader.bands == [1]
        with pytest.raises(ToolError, match="no band 2"):
            reader.check_band(2)


def test_rows_from_the_south(make: Maker) -> None:
    raster = make([[1, 2], [3, 4]], south_up=True)
    same(raster, [[3, 4], [1, 2]])


def test_padding_and_positions(make: Maker) -> None:
    raster = make([[1, 2], [3, 4]])
    with _raster.open_raster(raster) as reader:
        padded = reader.read(1, (0, 1, 1, 2), pad=1)
        np.testing.assert_array_equal(padded, [[NAN] * 3, [1, 2, NAN], [3, 4, NAN]])
        xs, ys = np.array([500_015.0, 499_000]), np.array([4_999_985.0, 5_000_000])
        np.testing.assert_array_equal(reader.at(1, xs, ys, smooth=False), [4, NAN])


@pytest.mark.parametrize(
    ("srid", "corner", "size"),
    [(4326, (15.5, 45.5), 0.01), (3857, (1_700_000, 5_700_000), 1000)],
)
def test_true_areas_and_lengths(
    make: Maker, srid: int, corner: tuple[float, float], size: float
) -> None:
    raster = make(np.ones((30, 30)), srid=srid, corner=corner, size=size)
    with _raster.open_raster(raster) as reader:
        areas = _raster.cell_areas(reader.grid)
        east, north = _raster.metres_per_unit(reader.grid)
        grid = _raster.metric_grid(reader.grid, RunContext())
    assert areas[15] == pytest.approx(east * north * size**2, rel=1e-3)
    if srid == 4326:
        assert north == pytest.approx(111_140, rel=1e-3)
    else:
        assert east == pytest.approx(math.cos(math.radians(45.4)), rel=1e-2)
    assert grid.crs.to_epsg() == 32633
    west, south, right, top = grid.bounds
    # The box around the slightly turned raster is up to a cell larger.
    assert (right - west) * (top - south) == pytest.approx(30 * areas.sum(), rel=0.1)


def test_too_wide_for_metres(make: Maker, run: RunContext) -> None:
    raster = make(np.ones((10, 40)), srid=4326, corner=(-10, 50), size=1)
    with pytest.raises(ToolError, match="too wide"):
        tools.proximity(raster, context=run)


# --- management


def test_clip_by_extent(make: Maker, run: RunContext) -> None:
    raster = make(np.arange(100).reshape(10, 10), srid=3857, corner=(0, 100))
    result = tools.clip_raster_by_extent(raster, extent=(20, 45, 40, 70), context=run)
    # The southern border cuts a row, which is kept.
    same(result, np.arange(100).reshape(10, 10)[3:6, 2:4])
    with pytest.raises(ToolError, match="outside"):
        tools.clip_raster_by_extent(raster, extent=(500, 0, 600, 9), context=run)


def test_merge(make: Maker, run: RunContext) -> None:
    left = make([[1, 2]], "uint8", nodata=0)
    right = make([[4, 5]], "uint8", corner=(500_010, 5_000_000))
    expected = {
        "first": [[1, 2, 5]],
        "last": [[1, 4, 5]],
        "mean": [[1, 3, 5]],
        "minimum": [[1, 2, 5]],
        "maximum": [[1, 4, 5]],
    }
    for overlap, values in expected.items():
        same(tools.merge_rasters([left, right], overlap=overlap, context=run), values)
    lower = make([[7]], corner=(500_000, 4_999_980))
    merged = tools.merge_rasters([left, lower], context=run)
    same(merged, [[1, 2], [NAN, NAN], [7, NAN]])
    far = make([[7]], corner=(500_000, 0), size=0.1)
    with pytest.raises(ToolError, match="too far"):
        tools.merge_rasters([far, left], context=run)


def test_trim(make: Maker, run: RunContext) -> None:
    raster = make([[0, 0, 0], [0, 3, 0], [0, 0, 4]], "uint8", nodata=0)
    result = tools.trim_empty_borders(raster, context=run)
    same(result, [[3, NAN], [NAN, 4]])
    with rasterio.open(result.path) as file:
        assert (file.transform.c, file.transform.f) == (500_010, 4_999_990)


def test_align(make: Maker, run: RunContext) -> None:
    first = make([[1, 2], [3, 4]])
    second = make([[8]], "uint8", size=10, corner=(500_010, 4_999_990))
    results = tools.align_rasters([first, second], resampling="nearest", context=run)
    same(results[0], [[1, 2], [3, 4]])
    same(results[1], [[NAN, NAN], [NAN, 8]])


def test_resample_to_metres(make: Maker, run: RunContext) -> None:
    raster = make([[1, 2], [3, 4]], "uint8")
    result = tools.resample_raster(raster, cell_size=5, method="nearest", context=run)
    same(result, np.repeat(np.repeat([[1, 2], [3, 4]], 2, 0), 2, 1))
    web = make(np.ones((20, 20)), srid=3857, corner=(1_700_000, 5_700_000), size=100)
    result = tools.resample_raster(web, cell_size=140, method="nearest", context=run)
    with rasterio.open(result.path) as file:
        # 140 true metres are about 200 units at 45 degrees north.
        assert file.transform.a == pytest.approx(200, rel=0.02)
        assert {file.width, file.height} <= {10, 11}


def test_aggregate(make: Maker, run: RunContext) -> None:
    raster = make([[1, 3, 9], [5, 7, 9]], "uint8", nodata=9)
    same(tools.aggregate_cells(raster, factor=2, context=run), [[4, NAN]])
    result = tools.aggregate_cells(
        raster, factor=2, statistic="most common", context=run
    )
    same(result, [[1, NAN]])
    with rasterio.open(result.path) as file:
        assert file.dtypes[0] == "uint8"
        assert file.transform.a == 20


def test_bands(make: Maker, run: RunContext) -> None:
    raster = make([[[1]], [[2]], [[3]], [[4]]], "uint8", names=("a", "b", "c", "d"))
    result = tools.extract_bands(raster, bands="3, 1", context=run)
    with rasterio.open(result.path) as file:
        assert file.read()[:, 0, 0].tolist() == [3, 1]
        assert file.descriptions == ("c", "a")
    result = tools.rearrange_bands(raster, order="4,3,2,1", context=run)
    with rasterio.open(result.path) as file:
        assert file.read()[:, 0, 0].tolist() == [4, 3, 2, 1]
        # GDAL would make the fourth band of an image an alpha band.
        assert ColorInterp.alpha not in file.colorinterp
    for order in ("1,2", "1,2,3,3", "1,2,3,5", "x"):
        with pytest.raises(ToolError):
            tools.rearrange_bands(raster, order=order, context=run)
    other = make([[1000]], "uint16")
    stacked = tools.stack_bands([raster, other], context=run)
    with rasterio.open(stacked.path) as file:
        assert file.read()[:, 0, 0].tolist() == [1, 2, 3, 4, 1000]
        assert file.descriptions[-1] == other.name


def test_alpha_is_kept(make: Maker, run: RunContext) -> None:
    raster = make([[[5, 6]], [[7, 8]], [[0, 255]]], "uint8", alpha=True)
    result = tools.extract_bands(raster, bands="2", context=run)
    same(result, [[NAN, 8]])


def test_set_nodata(make: Maker, run: RunContext) -> None:
    raster = make([[1, 2, 9]], "uint8", nodata=9)
    result = tools.set_nodata_value(raster, value=2, context=run)
    same(result, [[1, NAN, NAN]])
    with rasterio.open(result.path) as file:
        assert file.nodata == 2
    with pytest.raises(ToolError, match="cannot hold"):
        tools.set_nodata_value(raster, value=300, context=run)


def test_fill(make: Maker, run: RunContext) -> None:
    raster = make([[1, 1, 0, 1, 1]] * 5, "uint8", nodata=0)
    same(tools.fill_nodata(raster, context=run), np.ones((5, 5)))
    same(
        tools.fill_nodata_with_constant(raster, value=7, context=run),
        [[1, 1, 7, 1, 1]] * 5,
    )
    result = tools.fill_nodata_with_constant(raster, value=0.5, context=run)
    same(result, [[1, 1, 0.5, 1, 1]] * 5)
    row = make([[5, 0, 0, 0, 0, 0, 0, 0]], "uint8", nodata=0)
    filled = cells(tools.fill_nodata(row, distance=2, context=run))
    assert filled[0, 1] == 5
    assert np.isnan(filled[0, -1])


def test_values_to_nodata(make: Maker, run: RunContext) -> None:
    raster = make([list(range(256))], "uint8")
    result = tools.values_to_nodata(raster, values="3", minimum=2, context=run)
    expected = np.arange(256.0)
    expected[:2] = expected[3] = NAN
    same(result, [expected])
    with rasterio.open(result.path) as file:
        # Every value was in use, so the type had to grow.
        assert file.dtypes[0] == "int16"
    with pytest.raises(ToolError):
        tools.values_to_nodata(raster, context=run)


def test_change_type(make: Maker, run: RunContext) -> None:
    raster = make([[-3, 1.4, 300, NAN]])
    kind = "whole numbers, 8 bit (0 to 255)"
    result = tools.change_data_type(raster, type=kind, context=run)
    same(result, [[0, 1, 255, NAN]])
    assert "2 values were too large or small" in log(run)
    result = tools.change_data_type(raster, type=kind, too_large="nodata", context=run)
    same(result, [[NAN, 1, NAN, NAN]])


def test_rescale(make: Maker, run: RunContext) -> None:
    raster = make([[10, 15, 20, NAN]])
    kind = "whole numbers, 8 bit (0 to 255)"
    result = tools.rescale_raster(raster, type=kind, context=run)
    same(result, [[0, 128, 255, NAN]])
    result = tools.rescale_raster(
        raster, new_minimum=1, new_maximum=0, old_maximum=15, context=run
    )
    same(result, [[1, 0, 0, NAN]])


def test_remove_small_patches(make: Maker, run: RunContext) -> None:
    values = np.ones((6, 6), "uint8")
    values[2, 2] = 5
    values[4:, :] = 3
    values[0, 0] = 0
    raster = make(values, "uint8", nodata=0)
    values[2, 2] = 1
    expected = np.where(values == 0, NAN, values)
    same(tools.remove_small_patches(raster, size=3, context=run), expected)
    with pytest.raises(ToolError, match="decimal"):
        tools.remove_small_patches(make([[1.5]]), context=run)


def test_mask(make: Maker, run: RunContext) -> None:
    raster = make([[1, 2, 3]], "uint8")
    mask = make([[1, 0, 9]], "uint8", nodata=9)
    same(tools.mask_raster(raster, mask, context=run), [[1, NAN, NAN]])
    same(tools.mask_raster(raster, mask, invert=True, context=run), [[NAN, 2, 3]])


def test_colour_table_is_kept(make: Maker, run: RunContext) -> None:
    colours = {1: (255, 0, 0, 255), 2: (0, 255, 0, 255)}
    raster = make([[1, 2]], "uint8", colours=colours)
    result = tools.values_to_nodata(raster, values="2", context=run)
    with rasterio.open(result.path) as file:
        assert file.colormap(1)[1] == (255, 0, 0, 255)


# --- files


@requires_gdal
def test_formats(make: Maker, run: RunContext) -> None:
    raster = make(np.arange(600).reshape(20, 30))
    png = tools.convert_raster_format(raster, format="PNG", context=run)
    assert png.name.endswith(".zip")
    with zipfile.ZipFile(png.path) as archive:
        assert any(name.endswith(".png") for name in archive.namelist())
    for name in ("GeoTIFF", "Esri ASCII grid", "GeoPackage", "JPEG"):
        result = tools.convert_raster_format(raster, format=name, context=run)
        assert result.path.stat().st_size > 0


@requires_gdal
def test_cog_compress_and_overviews(make: Maker, run: RunContext) -> None:
    values = np.arange(600 * 600).reshape(600, 600)
    raster = make(values)
    file = tools.create_cloud_optimized_geotiff(raster, context=run)
    with rasterio.open(file.path) as source:
        assert source.overviews(1)
        np.testing.assert_array_equal(source.read(1), values)
    for method in ("DEFLATE", "LZW", "ZSTD"):
        same(tools.compress_raster(raster, method=method, context=run), values)
    with pytest.raises(ToolError, match="8 bit"):
        tools.compress_raster(raster, method="JPEG", context=run)
    result = tools.build_overviews(raster, context=run)
    with rasterio.open(result.path) as source:
        assert source.overviews(1) == [2]


def test_information(make: Maker, run: RunContext) -> None:
    report = tools.raster_information(make([[1, 2]], nodata=-1), context=run)
    assert report.values["Coordinate system"] == "EPSG:32633"
    assert (report.values["Columns"], report.values["Rows"]) == (2, 1)
    assert report.tables[0].rows[0][2] == "float32"


# --- algebra


def test_calculator(make: Maker, run: RunContext) -> None:
    a = make([[[1, 2, NAN, 4]], [[5, 5, 5, 0]]], names=("red", "nir"))
    b = make([[1, 0, 1, 2]], "uint8")
    result = tools.raster_calculator([a, b], formula="A / B + A2", context=run)
    same(result, [[6, NAN, NAN, 2]])
    same(
        tools.raster_calculator([a], formula="nir - red", context=run),
        [[4, 3, NAN, -4]],
    )
    result = tools.raster_calculator([a, b], formula="A > 1 and B < 2", context=run)
    same(result, [[0, 1, NAN, 0]])
    with rasterio.open(result.path) as file:
        assert file.dtypes[0] == "uint8"
    with pytest.raises(ToolError, match="not known"):
        tools.raster_calculator([a], formula="C + 1", context=run)


def test_calculator_functions_are_known_to_numexpr(
    make: Maker, run: RunContext
) -> None:
    from mapviewer.library._formula import FUNCTIONS

    raster = make([[0.25, 0.5]])
    for name in FUNCTIONS:
        result = cells(
            tools.raster_calculator([raster], formula=f"{name}(A)", context=run)
        )
        assert np.isfinite(result).all(), name
    formula = "where(A < 0.3, min(A, 0.1), atan2(A, 1) % 2) + (A > 0) * round(A)"
    result = tools.raster_calculator([raster], formula=formula, context=run)
    same(result, [[0.1, math.atan(0.5) + 1]], rtol=1e-6)


def test_conditional(make: Maker, run: RunContext) -> None:
    a = make([[1, 5, NAN, 5]])
    b = make([[7, NAN, 7, 8]])
    result = tools.conditional_raster(
        [a, b], condition="A > 2", if_true="B * 2", if_false="-1", context=run
    )
    same(result, [[-1, NAN, NAN, 16]])
    result = tools.conditional_raster([a], condition="A > 2", context=run)
    same(result, [[NAN, 5, NAN, 5]])


def test_difference_and_comparison(make: Maker, run: RunContext) -> None:
    a, b = make([[3, 9]], "uint8", nodata=9), make([[5, 1]], "uint8")
    same(tools.raster_difference(a, b, context=run), [[-2, NAN]])
    same(tools.compare_with_value(a, value=3, context=run), [[0, NAN]])
    kind = "greater than or equal to"
    same(tools.compare_with_value(a, comparison=kind, value=3, context=run), [[1, NAN]])
    tenth = make([[0.1]])
    result = tools.compare_with_value(
        tenth, comparison="equal to", value=0.1, context=run
    )
    same(result, [[1]])


def test_weights(make: Maker, run: RunContext) -> None:
    a, b = make([[1, 3, NAN]]), make([[4, 4, 4]])
    same(tools.weighted_sum([a, b], weights="2, 0.5", context=run), [[4, 8, NAN]])
    same(tools.weighted_overlay([a, b], weights="50,50", context=run), [[3, 4, NAN]])
    for weights in ("50", "50,60", "a,b"):
        with pytest.raises(ToolError):
            tools.weighted_overlay([a, b], weights=weights, context=run)


def test_classes(make: Maker, run: RunContext) -> None:
    raster = make([[0, 1, 2, 3, 4, 5, 6, 7, 8, 100, NAN]])
    result = tools.reclassify_by_table(raster, table="0:5=1; 5:=2", context=run)
    same(result, [[1] * 5 + [2] * 5 + [NAN]])
    result = tools.reclassify_by_table(
        raster, table="5:=nodata", other_values="keep", context=run
    )
    same(result, [[0, 1, 2, 3, 4] + [NAN] * 6])
    result = tools.replace_values(raster, replacements="100=-1; 0=nodata", context=run)
    same(result, [[NAN, 1, 2, 3, 4, 5, 6, 7, 8, -1, NAN]])
    result = tools.equal_interval_slice(raster, classes=2, context=run)
    same(result, [[1] * 9 + [2, NAN]])
    result = tools.quantile_slice(raster, classes=2, context=run)
    same(result, [[1] * 5 + [2] * 5 + [NAN]])
    result = tools.threshold_otsu(raster, context=run)
    same(result, [[0] * 9 + [1, NAN]])


def test_replace_makes_room(make: Maker, run: RunContext) -> None:
    raster = make([[1, 2, 3]], "uint8")
    result = tools.replace_values(raster, replacements="1=300", context=run)
    same(result, [[300, 2, 3]])


# --- statistics


def test_cell_statistics(make: Maker, run: RunContext) -> None:
    a, b = make([[1, NAN, 3]]), make([[3, 5, 5]], "uint8", nodata=0)
    same(tools.cell_statistics([a, b], context=run), [[2, 5, 4]])
    same(tools.cell_statistics([a, b], skip_empty=False, context=run), [[2, NAN, 4]])
    same(tools.cell_statistics([a, b], statistic="count", context=run), [[2, 1, 2]])


def test_statistics_report(make: Maker, run: RunContext) -> None:
    raster = make([[1, 2], [3, 0]], "uint8", nodata=0)
    report = tools.raster_statistics(raster, context=run)
    assert report.values["Mean"] == 2
    assert report.values["Empty cells"] == 1
    assert report.values["Standard deviation"] == pytest.approx(math.sqrt(2 / 3))
    empty = tools.raster_statistics(make([[NAN]]), context=run)
    assert empty.values["Minimum"] is None


def test_histogram(make: Maker, run: RunContext) -> None:
    raster = make([[1, 1, 2, 4]], "uint8")
    report = tools.raster_histogram(raster, context=run)
    assert report.charts[0].x == ["1", "2", "3", "4"]
    assert report.charts[0].series == {"Band 1": [2, 1, 0, 1]}
    report = tools.raster_histogram(make([[0, 5, 10]]), classes=2, context=run)
    assert report.charts[0].series == {"Band 1": [1, 2]}


def test_volume(make: Maker, run: RunContext) -> None:
    raster = make([[1, 3], [NAN, 2]])
    report = tools.raster_surface_volume(raster, level=2, context=run)
    assert report.values["Volume above the level (m³)"] == 100
    assert report.values["Volume below the level (m³)"] == 100
    result = tools.cut_and_fill(raster, make([[2, 0], [1, 2]]), context=run)
    same(result, [[1, -3], [NAN, 0]])
    assert "Cut (removed): 300.0 m³" in log(run)
    assert "Fill (added): 100.0 m³" in log(run)


# --- filters, groups and distance


def test_filters_do_not_depend_on_blocks(
    make: Maker, run: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(4)
    raster = make(rng.random((40, 50)))
    names = ("focal_mean", "focal_median", "focal_minimum", "focal_maximum")
    whole = [cells(tools[name](raster, radius=3, context=run)) for name in names]
    whole.append(cells(tools.gaussian_smoothing(raster, sigma=1.5, context=run)))
    split = _raster.windows
    monkeypatch.setattr(_raster, "windows", lambda h, w, _size=0: split(h, w, 16))
    parts = [cells(tools[name](raster, radius=3, context=run)) for name in names]
    parts.append(cells(tools.gaussian_smoothing(raster, sigma=1.5, context=run)))
    for one, other in zip(whole, parts, strict=True):
        np.testing.assert_allclose(one, other, rtol=1e-6)
    assert whole[0][10, 10] == pytest.approx(cells(raster)[7:14, 7:14].mean())


def test_group_regions(make: Maker, run: RunContext) -> None:
    raster = make([[1, 0, 2], [0, 1, 2]], "uint8")
    same(tools.group_regions(raster, context=run), [[1, NAN, 2], [NAN, 1, 2]])
    result = tools.group_regions(raster, diagonal=False, skip_zero=False, context=run)
    same(result, [[1, 2, 3], [4, 5, 3]])


def test_proximity(make: Maker, run: RunContext) -> None:
    raster = make([[1, 0, 0, NAN], [0, 0, 0, 2]])
    root = 10 * math.sqrt(2)
    same(
        tools.proximity(raster, context=run),
        [[0, 10, root, 10], [10, root, 10, 0]],
        rtol=1e-6,
    )
    result = tools.proximity(raster, targets="2", maximum_distance=10, context=run)
    same(result, [[NAN, NAN, NAN, 10], [NAN, NAN, 10, 0]])


def test_proximity_in_degrees_is_in_metres(make: Maker, run: RunContext) -> None:
    values = np.zeros((101, 101))
    values[50, 50] = 1
    raster = make(values, srid=4326, corner=(15, 45), size=0.001)
    result = tools.proximity(raster, context=run)
    with rasterio.open(result.path) as file:
        assert file.crs.to_epsg() == 32633
    distance = cells(result)
    assert np.count_nonzero(distance == 0) in (1, 2)
    # 0.05 degrees are about 5.6 km from north to south and 3.9 km across.
    assert distance[0].min() == pytest.approx(5_560, rel=0.03)
    assert distance[:, 0].min() == pytest.approx(3_940, rel=0.03)


# --- terrain


def plane(make: Maker, east: float, south: float, **options: Any) -> Raster:
    """Heights that rise by some metres per cell to the east and south."""
    row, column = np.indices((20, 20))
    return make(100 + column * east + row * south, **options)


@requires_gdal
def test_slope_and_aspect(make: Maker, run: RunContext) -> None:
    raster = plane(make, 10, 0)
    inner = (slice(2, -2), slice(2, -2))
    result = cells(tools.slope(raster, context=run))[inner]
    np.testing.assert_allclose(result, 45, atol=0.01)
    result = cells(tools.slope(raster, unit="percent", height_factor=0.5, context=run))
    np.testing.assert_allclose(result[inner], 50, atol=0.01)
    result = cells(tools.aspect(raster, context=run))[inner]
    np.testing.assert_allclose(result, 270, atol=0.01)
    result = cells(tools.slope(raster, method="ZevenbergenThorne", context=run))[inner]
    np.testing.assert_allclose(result, 45, atol=0.01)


@requires_gdal
@pytest.mark.parametrize(
    ("srid", "corner", "size", "rise"),
    # A slope of 10 percent, from the true width of a cell.
    [
        (4326, (15, 45), 0.001, 7.88),
        (3857, (1_669_792, 5_621_521), 100, 7.07),
    ],
)
def test_slope_in_other_systems(
    make: Maker,
    run: RunContext,
    srid: int,
    corner: tuple[float, float],
    size: float,
    rise: float,
) -> None:
    raster = plane(make, rise, 0, srid=srid, corner=corner, size=size)
    result = cells(tools.slope(raster, unit="percent", context=run))
    middle = result[result.shape[0] // 2, result.shape[1] // 2]
    assert middle == pytest.approx(10, rel=0.05)


@requires_gdal
def test_other_terrain_tools(make: Maker, run: RunContext) -> None:
    raster = plane(make, 10, 0)
    middle = (10, 10)
    flat = plane(make, 0, 0)
    shade = cells(tools.hillshade(flat, context=run))[middle]
    assert shade == pytest.approx(180, abs=2)  # 255 times the sine of 45 degrees
    assert cells(tools.multidirectional_hillshade(flat, context=run))[middle] > 100
    assert cells(tools.roughness(raster, context=run))[middle] == pytest.approx(20)
    result = tools.topographic_position_index(raster, context=run)
    assert cells(result)[middle] == pytest.approx(0, abs=1e-4)
    # Six neighbours differ by 10.
    result = tools.terrain_ruggedness_index(raster, context=run)
    assert cells(result)[middle] == pytest.approx(math.sqrt(600), rel=1e-4)
    result = tools.terrain_ruggedness_index(raster, method="Wilson", context=run)
    assert cells(result)[middle] == pytest.approx(7.5)


@requires_gdal
def test_colour_relief(make: Maker, run: RunContext) -> None:
    raster = make([[0, 50, 100, NAN]])
    result = tools.colour_relief(raster, colours="0=#000000; 100=#ff0000", context=run)
    with rasterio.open(result.path) as file:
        red, green, _, alpha = file.read()
    assert red[0, :3].tolist() == [0, pytest.approx(127, abs=1), 255]
    assert not green.any()
    assert alpha[0].tolist() == [255, 255, 255, 0]
    tools.colour_relief(raster, ramp="viridis", context=run)
    with pytest.raises(ToolError):
        tools.colour_relief(raster, colours="0=red", context=run)


def test_canopy_height(make: Maker, run: RunContext) -> None:
    result = tools.canopy_height_model(make([[12, 9]]), make([[10, 10]]), context=run)
    same(result, [[2, 0]])


# --- hydrology


def valley() -> np.ndarray:
    """Slopes towards the middle column, which falls to the south, with a pit."""
    row, column = np.indices((30, 21))
    heights = np.abs(column - 10) * 3.0 + (30 - row) * 1.0
    heights[15, 10] = 2
    return heights


def test_from_heights_to_streams(make: Maker, run: RunContext) -> None:
    heights = make(valley())
    filled = cells(tools.fill_sinks(heights, context=run))
    assert filled[15, 10] == filled[16, 10]
    direction = tools.flow_direction_d8(heights, context=run)
    water = tools.flow_accumulation(direction, context=run)
    count = cells(water)
    # All water leaves the raster somewhere.
    assert count[cells(direction) == 0].sum() == 30 * 21
    assert count.max() == count[29, 10]
    area = tools.flow_accumulation(direction, unit="square metres", context=run)
    np.testing.assert_allclose(cells(area), count * 100)
    streams = tools.stream_network(water, limit=100, context=run)
    marks = cells(streams)
    assert marks[29, 10] == 1
    assert marks[:, :9].sum() == 0
    order = cells(tools.stream_order_strahler(streams, direction, context=run))
    assert np.nanmax(order) == 1
    basins = cells(tools.basins(direction, minimum_size=200, context=run))
    assert np.nanmax(basins) == 1
    with pytest.raises(ToolError, match="no flow directions"):
        tools.flow_accumulation(heights, context=run)


def test_wetness(make: Maker, run: RunContext) -> None:
    result = tools.topographic_wetness_index(
        make([[10, 10]]), make([[45, 0]]), least_slope=1, context=run
    )
    expected = [[math.log(100), math.log(100 / math.tan(math.radians(1)))]]
    same(result, expected, rtol=1e-6)


# --- satellite images


def test_indices(make: Maker, run: RunContext) -> None:
    # Blue, green, red, near infrared, shortwave infrared.
    image = make(
        [[[500, 0]], [[800, 0]], [[1000, 0]], [[3000, 0]], [[2000, 0]]], "uint16"
    )
    both: dict[str, Any] = {"near_infrared": 4, "context": run}
    same(tools.ndvi(image, red=3, **both), [[0.5, NAN]])
    same(tools.ndwi(image, green=2, **both), [[-2200 / 3800, NAN]], rtol=1e-6)
    same(tools.ndmi(image, shortwave_infrared=5, **both), [[0.2, NAN]], rtol=1e-6)
    same(tools.ndbi(image, shortwave_infrared=5, **both), [[-0.2, NAN]], rtol=1e-6)
    same(tools.nbr(image, shortwave_infrared=5, **both), [[0.2, NAN]], rtol=1e-6)
    result = tools.mndwi(image, green=2, shortwave_infrared=5, context=run)
    same(result, [[-1200 / 2800, NAN]], rtol=1e-6)
    result = tools.custom_normalized_difference(
        image, first_band=4, second_band=3, context=run
    )
    same(result, [[0.5, NAN]])
    result = tools.evi(image, blue=1, red=3, scale=10_000, **both)
    same(result, [[2.5 * 0.2 / (0.3 + 0.6 - 0.375 + 1), 0]], rtol=1e-6)
    result = tools.savi(image, red=3, scale=10_000, **both)
    same(result, [[0.2 / 0.9 * 1.5, 0]], rtol=1e-6)
    assert "probably wrong" not in log(run)
    tools.savi(image, red=3, **both)
    assert "probably wrong" in log(run)
    with pytest.raises(ToolError, match="no band 6"):
        tools.ndvi(image, red=6, **both)


def test_burn_severity(make: Maker, run: RunContext) -> None:
    before = make([[[3, 3, 3]], [[1, 1, 1]]])  # burn ratio 0.5
    after = make([[[3, 1, 9]], [[1, 3, 1]]])  # 0.5, -0.5 and 0.8
    bands: dict[str, Any] = {
        "near_infrared": 1,
        "shortwave_infrared": 2,
        "context": run,
    }
    same(tools.dnbr_burn_severity(before, after, **bands), [[3, 7, 1]])
    result = tools.dnbr_burn_severity(before, after, output="difference", **bands)
    same(result, [[0, 1, -0.3]], atol=1e-6)


def test_reflectance(make: Maker, run: RunContext) -> None:
    image = make([[1000, 3000, 0]], "uint16", nodata=0)
    result = tools.digital_numbers_to_reflectance(
        image, gain=0.0001, offset=-0.1, sun_elevation=30, context=run
    )
    same(result, [[0, 0.4, NAN]], atol=1e-6)


def test_cloud_mask(make: Maker, run: RunContext) -> None:
    image = make([[1, 2, 3, 4]], "uint8")
    scl = make([[4, 9, 3, 6]], "uint8")
    same(
        tools.cloud_mask_from_quality_band(image, scl, context=run), [[1, NAN, NAN, 4]]
    )
    assert "50.0% of the image was hidden" in log(run)
    # Clear, cloud, water, snow.
    bits = make([[1 << 6, 1 << 3, 1 << 7, 1 << 5]], "uint16")
    options: dict[str, Any] = {
        "kind": "Landsat quality band (QA_PIXEL)",
        "context": run,
    }
    result = tools.cloud_mask_from_quality_band(image, bits, hide_snow=True, **options)
    same(result, [[1, NAN, 3, NAN]])
    options = {"kind": "other: list of bits", "context": run}
    result = tools.cloud_mask_from_quality_band(image, bits, numbers="6,7", **options)
    same(result, [[NAN, 2, NAN, 4]])
    with pytest.raises(ToolError):
        tools.cloud_mask_from_quality_band(image, bits, **options)


def test_composites(make: Maker, run: RunContext) -> None:
    images = [make([[1, NAN]]), make([[100, 4]]), make([[3, 8]])]
    same(tools.median_composite(images, context=run), [[3, 6]])
    bands = [make([[0, 5, 10, NAN]]), make([[0, 1, 2, 3]]), make([[4, 4, 4, 4]])]
    result = tools.band_composite(bands, cut=0, context=run)
    with rasterio.open(result.path) as file:
        data = file.read()
        assert file.colorinterp[3] == ColorInterp.alpha
    assert data[0, 0].tolist() == [0, 128, 255, 0]
    assert data[1, 0].tolist() == [0, 85, 170, 0]
    assert data[3, 0].tolist() == [255, 255, 255, 0]


def test_pansharpening(make: Maker, run: RunContext) -> None:
    colours = make([[[60]] * 1, [[120]], [[180]]], "uint8", size=20)
    grey = make([[120, 60], [120, 240]], "uint8")
    result = tools.pansharpening(colours, grey, context=run)
    same(result, [[60, 30], [60, 120]])
    same(result, [[180, 90], [180, 255]], band=3)  # limited to 8 bit


# --- mistakes that were made


def test_patches_larger_than_the_raster(make: Maker, run: RunContext) -> None:
    """The program refused a size above the number of cells."""
    raster = make([[1, 1, 2]], "uint8")
    same(tools.remove_small_patches(raster, size=100, context=run), [[1, 1, 2]])
    cell = make([[5]], "uint8")
    same(tools.remove_small_patches(cell, context=run), [[5]])


@requires_gdal
def test_grey_webp(make: Maker, run: RunContext) -> None:
    """The format has no grey pictures, and the program refused one band."""
    raster = make(np.arange(64).reshape(8, 8) * 4, "uint8")
    file = tools.convert_raster_format(raster, format="WebP", context=run)
    with zipfile.ZipFile(file.path) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".webp"))
    with rasterio.open(f"/vsizip/{file.path}/{name}") as picture:
        cells_ = picture.read()
    assert cells_.shape == (3, 8, 8)
    np.testing.assert_allclose(cells_[0], cells_[2], atol=12)


def test_values_beyond_the_type(make: Maker, run: RunContext) -> None:
    raster = make([[1, 5, NAN]])
    same(tools.compare_with_value(raster, value=1e300, context=run), [[0, 0, NAN]])
    result = tools.compare_with_value(
        raster, comparison="less than", value=1e300, context=run
    )
    same(result, [[1, 1, NAN]])
    result = tools.values_to_nodata(raster, minimum=3, maximum=1e300, context=run)
    same(result, [[NAN, 5, NAN]])
    result = tools.change_data_type(raster, type="decimal numbers, 64 bit", context=run)
    same(result, [[1, 5, NAN]])


# --- rasters that go beyond 180 degrees


def around(make: Maker, west: float, count: int, size: float, **options: Any) -> Raster:
    """Return a raster in degrees whose values are the longitudes, from 0 to 360."""
    longitudes = (west + (np.arange(count) + 0.5) * size) % 360
    cells = np.tile(longitudes, (8, 1))
    return make(cells, srid=4326, corner=(west, 4 * size), size=size, **options)


def longitudes_of(grid: _raster.Grid) -> np.ndarray:
    """Return the longitude of each column, from 0 to 360, along the equator."""
    xs, ys = grid.centres(np.array([grid.height / 2 - 0.5]), np.arange(grid.width))
    lon, _ = rasterio.warp.transform(
        grid.crs, "EPSG:4326", xs, np.broadcast_to(ys, xs.shape)
    )
    return np.asarray(lon) % 360


@pytest.mark.parametrize("nodata", [None, -9])
@pytest.mark.parametrize(
    ("west", "count", "srid", "corner", "size", "shape"),
    [
        # From 178 to 182, on the zone that starts at 180.
        (178, 40, 32601, (-20_000, 40_000), 20_000, (4, 18)),
        (-182, 40, 32660, (650_000, 40_000), 20_000, (4, 18)),
        # The whole earth from 0 to 360, on one from -180 to 180, and back.
        (0, 360, 4326, (-180, 5), 10, (1, 36)),
        (-180, 360, 4326, (0, 5), 10, (1, 36)),
        (0, 360, 3857, (-2e7, 4e5), 1e6, (1, 40)),
        # Longitudes that nobody should use, but some do.
        (358, 40, 4326, (-2, 0.4), 0.1, (8, 40)),
    ],
)
def test_nothing_is_lost_at_180_degrees(
    make: Maker,
    west: float,
    count: int,
    srid: int,
    corner: tuple[float, float],
    size: float,
    shape: tuple[int, int],
    nodata: float | None,
) -> None:
    step = 0.1 if count == 40 else 1
    raster = around(make, west, count, step, nodata=nodata)
    crs = CRS.from_epsg(srid)
    transform = Affine(size, 0, corner[0], 0, -size, corner[1])
    grid = _raster.Grid(crs, transform, shape[1], shape[0])
    with _raster.open_raster(raster, grid) as reader:
        values = reader.read_all(1)[(shape[0] - 1) // 2]
    expected = longitudes_of(grid)
    off = np.abs((values - expected + 180) % 360 - 180)
    assert off.max() <= step / 2 + 0.01  # NaN would fail as well


def test_merge_across_180_degrees(make: Maker, run: RunContext) -> None:
    whole = around(make, 0, 360, 1)
    ordinary = around(make, -180, 180, 1)
    result = tools.align_rasters([ordinary, whole], context=run)
    same(result[1], cells(ordinary))
    result = tools.raster_difference(ordinary, whole, context=run)
    same(result, np.zeros((8, 180)))


def test_positions_beyond_180_degrees(make: Maker) -> None:
    with _raster.open_raster(around(make, 0, 360, 1)) as reader:
        found = reader.at(1, np.array([-0.5, -179.5, 179.5, 0.5]), np.zeros(4), False)
        assert found.tolist() == [359.5, 180.5, 179.5, 0.5]
        assert reader.grid.window_of((-20, 0, -10, 1)) == (3, 4, 340, 350)
        assert reader.grid.window_of((10, 0, 20, 1)) == (3, 4, 10, 20)
    with _raster.open_raster(around(make, 10, 5, 1)) as reader:
        assert np.isnan(reader.at(1, np.array([9.9, 15.1]), np.zeros(2), False)).all()
        assert reader.grid.window_of((-20, 0, -10, 1)) is None


@pytest.mark.parametrize("resampling", ["nearest", "bilinear", "cubic", "average"])
def test_empty_cells_of_one_band_only(
    make: Maker, run: RunContext, resampling: str
) -> None:
    """The nodata value was mixed into cells nearby, if another band had data there."""
    values = np.arange(36.0).reshape(6, 6)
    full = np.full((6, 6), 5.0)
    values[2, 2] = full[4, 4] = -9999
    raster = make([full, values], nodata=-9999)
    other = make(np.zeros((6, 6)), corner=(500_004, 5_000_000))
    _, result = tools.align_rasters([other, raster], resampling=resampling, context=run)
    for band, low, high in ((1, 5, 5), (2, 0, 35)):
        found = cells(result, band)
        found = found[np.isfinite(found)]
        assert len(found) >= 34
        assert low <= found.min() <= found.max() <= high
