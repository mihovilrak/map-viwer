"""Tools for the coordinate systems of rasters, and helpers. No database is needed."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pyproj
import pytest
import rasterio
from mapviewer import Raster, RunContext, ToolError, library, tools
from mapviewer.library import _raster
from mapviewer.library import _systems as systems
from mapviewer.postgis import Workspace
from rasterio import Affine
from rasterio.crs import CRS  # ty: ignore[import-not-found]
from rasterio.enums import ColorInterp

from conftest import requires_gdal

library.load()
NAN = math.nan
MakeRaster = Callable[..., Raster]


@pytest.fixture
def run(tmp_path: Path) -> RunContext:
    """Context with a workspace that has files but no database."""
    folder = tmp_path / "run"
    folder.mkdir()
    return RunContext(resources={"workspace": Workspace(cast(Any, None), folder)})


@pytest.fixture
def make(tmp_path: Path) -> MakeRaster:
    """Write a raster; ``corner`` is the north-west one."""
    count = 0

    def _make(
        values: Any,
        dtype: str = "float32",
        *,
        srid: int | None = 32633,
        corner: tuple[float, float] = (500_000, 5_000_000),
        size: float | tuple[float, float] = 10,
        nodata: float | None = None,
        colours: dict[int, Any] | None = None,
        shear: float = 0,
    ) -> Raster:
        nonlocal count
        count += 1
        data = np.asarray(values, dtype)
        data = data[None] if data.ndim == 2 else data
        dx, dy = size if isinstance(size, tuple) else (size, size)
        path = tmp_path / f"raster{count}.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            count=data.shape[0],
            height=data.shape[1],
            width=data.shape[2],
            dtype=dtype,
            crs=CRS.from_epsg(srid) if srid else None,
            transform=Affine(dx, shear, corner[0], shear, -dy, corner[1]),
            nodata=nodata,
        ) as file:
            if colours:
                file.write_colormap(1, colours)
            file.write(data)
        return Raster(path, f"r{count}")

    return _make


def ramp(raster: Raster, srid: int = 32633) -> tuple[np.ndarray, np.ndarray]:
    """Return the values and the east coordinate in another system of each cell."""
    with _raster.open_raster(raster) as reader:
        rows, columns = np.indices((reader.grid.height, reader.grid.width))
        xs, ys = reader.grid.centres(rows.ravel(), columns.ravel())
        own = reader.grid.crs.to_epsg()
        east, _ = pyproj.Transformer.from_crs(own, srid, always_xy=True).transform(
            xs, ys
        )
        return reader.read_all(1).ravel(), np.array(east)


def log(run: RunContext, level: str | None = None) -> str:
    return "\n".join(e.message for e in run.entries if level in (None, e.level))


def world(make: MakeRaster, step: float = 1) -> Raster:
    """Return a raster of the whole earth whose values are the latitudes."""
    rows = np.arange(90 - step / 2, -90, -step)
    values = np.repeat(rows[:, None], round(360 / step), axis=1)
    return make(values, srid=4326, corner=(-180, 90), size=step)


# --- reproject raster


@requires_gdal
def test_values_stay_at_their_place(make: MakeRaster, run: RunContext) -> None:
    # Each cell holds its east coordinate, so the result shows where it came from.
    columns = 500_005 + 10.0 * np.arange(200)
    raster = make(np.repeat(columns[None], 100, axis=0), "float64")
    result = tools.reproject_raster(raster, crs=3765, context=run)
    with rasterio.open(result.path) as file:
        assert file.crs.to_epsg() == 3765
        assert file.res == pytest.approx((10, 10), rel=0.05)
    values, east = ramp(result)
    assert 0.8 < np.isfinite(values).mean() < 1  # the corners are empty
    inner = (values > 500_010) & (values < 501_990)  # not half a cell from the edge
    np.testing.assert_allclose(values[inner], east[inner], atol=1.3)
    assert result.name == "r1 EPSG 3765"


@requires_gdal
@pytest.mark.parametrize("dtype", ["uint8", "int16", "float32"])
def test_empty_cells(make: MakeRaster, run: RunContext, dtype: str) -> None:
    data = np.full((60, 60), 7)
    data[20:40, 20:40] = 9
    raster = make(data, dtype, nodata=9, size=1000)
    result = tools.reproject_raster(raster, crs=3035, method="nearest", context=run)
    values, _ = ramp(result)
    assert set(values[np.isfinite(values)].tolist()) == {7.0}
    assert np.isnan(values).sum() > 400


@requires_gdal
def test_classes_are_not_mixed(make: MakeRaster, run: RunContext) -> None:
    data = np.indices((50, 50)).sum(axis=0) % 2 * 4 + 1  # only 1 and 5
    colours = {1: (255, 0, 0, 255), 5: (0, 0, 255, 255)}
    raster = make(data, "uint8", colours=colours)
    result = tools.reproject_raster(raster, crs=3765, method="cubic", context=run)
    values, _ = ramp(result)
    assert set(values[np.isfinite(values)].tolist()) == {1.0, 5.0}
    assert "nearest cell" in log(run, "warning")
    with rasterio.open(result.path) as file:
        assert file.colormap(1)[5][:3] == (0, 0, 255)


@requires_gdal
def test_bands_are_kept(make: MakeRaster, run: RunContext) -> None:
    raster = make(np.stack([np.full((20, 20), v) for v in (1, 2)]), "int16")
    result = tools.reproject_raster(raster, crs=3765, context=run)
    with rasterio.open(result.path) as file:
        assert (file.count, file.dtypes[0]) == (2, "int16")
        assert [file.read(b, masked=True).max() for b in (1, 2)] == [1, 2]


@requires_gdal
def test_images_get_an_alpha_band(make: MakeRaster, run: RunContext) -> None:
    raster = make(np.full((3, 40, 40), 200), "uint8")
    result = tools.reproject_raster(raster, crs=3765, context=run)
    with rasterio.open(result.path) as file:
        assert file.count == 4
        assert file.colorinterp[3] == ColorInterp.alpha
        assert set(np.unique(file.read(4)).tolist()) == {0, 255}
        assert (file.read(1)[file.read(4) == 255] == 200).all()


@requires_gdal
def test_scaled_values(make: MakeRaster, run: RunContext) -> None:
    raster = make(np.full((40, 40), 50), "int16", nodata=-1)
    with rasterio.open(raster.path, "r+") as file:
        file.scales, file.offsets = (0.1,), (2.0,)
    result = tools.reproject_raster(raster, crs=3765, context=run)
    values, _ = ramp(result)
    assert np.nanmin(values) == np.nanmax(values) == pytest.approx(7)


@requires_gdal
def test_a_system_without_a_code(make: MakeRaster, run: RunContext) -> None:
    text = "+proj=laea +lat_0=45 +lon_0=15 +ellps=GRS80 +units=m"
    wkt = pyproj.CRS.from_user_input(text).to_wkt()
    raster = make(np.ones((50, 50)), srid=4326, corner=(14, 46), size=0.04)
    result = tools.reproject_raster(raster, crs=wkt, context=run)
    with rasterio.open(result.path) as file:
        assert file.crs.to_dict()["lat_0"] == 45
        # 2 degrees are 154.9 km at 46 degrees north and 160.4 km at 44 degrees
        assert (file.bounds.left, file.bounds.right) == pytest.approx(
            (-80_200, 80_200), abs=4000
        )


@requires_gdal
def test_cell_size(make: MakeRaster, run: RunContext) -> None:
    raster = make(np.ones((100, 100)), size=100)
    result = tools.reproject_raster(raster, crs=3765, cell_size=500, context=run)
    with rasterio.open(result.path) as file:
        assert file.res == (500, 500)
        assert 20 <= file.width <= 22

    result = tools.reproject_raster(raster, crs=4326, cell_size=500, context=run)
    with rasterio.open(result.path) as file:
        latitude = (file.bounds.top + file.bounds.bottom) / 2
        dx, dy = file.res
    # 500 m on the ellipsoid, at about 45 degrees north
    _, _, across = pyproj.Geod(ellps="WGS84").inv(15, latitude, 15 + dx, latitude)
    _, _, up = pyproj.Geod(ellps="WGS84").inv(15, latitude, 15, latitude + dy)
    assert (across, up) == pytest.approx((500, 500), rel=1e-3)

    result = tools.reproject_raster(
        raster,
        crs=4326,
        cell_size=0.01,
        cell_unit="units of the new system",
        context=run,
    )
    with rasterio.open(result.path) as file:
        assert file.res == pytest.approx((0.01, 0.01))


def test_too_many_cells(make: MakeRaster, run: RunContext) -> None:
    raster = make(np.ones((10, 10)))
    with pytest.raises(ToolError, match="too small"):
        tools.reproject_raster(raster, crs=3765, cell_size=1e-9, context=run)


@requires_gdal
def test_same_system(make: MakeRaster, run: RunContext) -> None:
    raster = make(np.arange(12).reshape(3, 4), "uint8")
    result = tools.reproject_raster(raster, crs=32633, method="cubic", context=run)
    with rasterio.open(result.path) as file:
        np.testing.assert_array_equal(file.read(1), np.arange(12).reshape(3, 4))
        assert file.nodata is None
    assert "already" in log(run, "warning")


@requires_gdal
def test_the_world_is_cut_to_the_area(make: MakeRaster, run: RunContext) -> None:
    raster = world(make)
    result = tools.reproject_raster(raster, crs=3857, context=run)
    with rasterio.open(result.path) as file:
        assert max(abs(v) for v in file.bounds) < 20_300_000
        assert file.width > 200
        assert file.height > 200
    assert "cut to the area" in log(run, "warning")
    values, _ = ramp(result)
    assert np.nanmax(values) == pytest.approx(85, abs=1.5)

    result = tools.reproject_raster(raster, crs=3031, context=run)
    values, _ = ramp(result)
    assert np.nanmin(values) < -88
    assert np.nanmax(values) < -45  # in the corners of the square

    result = tools.reproject_raster(raster, crs=2154, context=run)
    values, _ = ramp(result)
    assert 38 < np.nanmin(values) < np.nanmax(values) < 53


@requires_gdal
def test_the_world_in_one_map(make: MakeRaster, run: RunContext) -> None:
    # The corners of this map are not on the earth, which is no mistake.
    equal = tools.reproject_raster(world(make), crs=8857, context=run)
    assert log(run, "warning") == ""
    values, _ = ramp(equal)
    assert 0.05 < np.isnan(values).mean() < 0.3  # nothing is repeated there
    back = tools.reproject_raster(equal, crs=4326, context=run)
    assert "cut to" not in log(run, "warning")
    with rasterio.open(back.path) as file:
        assert file.bounds.right - file.bounds.left == pytest.approx(360, abs=8)


@requires_gdal
def test_across_the_180th_meridian(make: MakeRaster, run: RunContext) -> None:
    # The values are longitudes from 170 to 190 degrees.
    longitudes = 170.05 + np.arange(200) * 0.1
    raster = make(
        np.repeat(longitudes[None], 60, axis=0),
        "float64",
        srid=4326,
        corner=(170, -14),
        size=0.1,
    )
    result = tools.reproject_raster(raster, crs=3832, context=run)
    values, east = ramp(result, 4326)
    assert np.isfinite(values).mean() > 0.95
    assert (np.nanmin(values), np.nanmax(values)) == pytest.approx((170, 190), abs=0.2)
    good = np.isfinite(values)
    np.testing.assert_allclose(values[good], east[good] % 360, atol=0.1)
    with pytest.raises(ToolError, match="180th meridian"):
        tools.reproject_raster(raster, crs=3857, context=run)


@requires_gdal
def test_area_without_the_raster(make: MakeRaster, run: RunContext) -> None:
    raster = make(np.ones((100, 100)), srid=4326, corner=(15, 46), size=0.01)
    with pytest.raises(ToolError, match="can not show the area"):
        tools.reproject_raster(raster, crs=3031, context=run)
    tools.reproject_raster(raster, crs=2154, context=run)
    assert "outside of the area" in log(run, "warning")


def test_rasters_at_impossible_places(make: MakeRaster, run: RunContext) -> None:
    raster = make(np.ones((5, 5)), srid=4326)
    with pytest.raises(ToolError, match="not at a place on the earth"):
        tools.reproject_raster(raster, crs=3765, context=run)


@pytest.mark.parametrize("crs", [999999, "nonsense", 4978, 5703])
def test_unusable_systems(make: MakeRaster, run: RunContext, crs: int | str) -> None:
    raster = make(np.ones((5, 5)))
    for tool in (tools.reproject_raster, tools.assign_raster_projection):
        with pytest.raises(ToolError, match=r"Unknown|not a system for maps"):
            tool(raster, crs=crs, context=run)


# --- assign raster projection


@requires_gdal
@pytest.mark.parametrize("srid", [32633, None])
def test_assign(make: MakeRaster, run: RunContext, srid: int | None) -> None:
    data = np.random.default_rng(1).integers(0, 255, (2, 30, 40))
    raster = make(data, "uint8", srid=srid, corner=(455_000, 5_075_000), nodata=3)
    before = raster.path.read_bytes()
    result = tools.assign_raster_projection(raster, crs=3765, context=run)
    with rasterio.open(raster.path) as old, rasterio.open(result.path) as new:
        assert new.crs.to_epsg() == 3765
        assert (new.transform, new.nodata) == (old.transform, 3)
        np.testing.assert_array_equal(new.read(), old.read())
    assert raster.path.read_bytes() == before  # inputs are never changed
    assert "The raster is now at longitude 15.92" in log(run)


@requires_gdal
def test_assign_keeps_colours_and_rotation(make: MakeRaster, run: RunContext) -> None:
    raster = make([[1, 2]], "uint8", colours={2: (9, 8, 7, 255)}, shear=3)
    result = tools.assign_raster_projection(raster, crs="EPSG:3765", context=run)
    with rasterio.open(result.path) as file:
        assert file.colormap(1)[2] == (9, 8, 7, 255)
        assert file.transform.b == 3


@requires_gdal
def test_assign_a_system_without_a_code(make: MakeRaster, run: RunContext) -> None:
    text = "+proj=laea +lat_0=45 +lon_0=16 +ellps=GRS80 +units=m"
    raster = make(np.ones((3, 3)), corner=(0, 0))
    wkt = pyproj.CRS.from_user_input(text).to_wkt()
    result = tools.assign_raster_projection(raster, crs=wkt, context=run)
    with rasterio.open(result.path) as file:
        assert file.crs.to_epsg() is None
        assert file.crs.to_dict()["lon_0"] == 16


def test_assign_an_impossible_system(make: MakeRaster, run: RunContext) -> None:
    with pytest.raises(ToolError, match="can not have"):
        tools.assign_raster_projection(make(np.ones((3, 3))), crs=4326, context=run)


@requires_gdal
def test_assign_with_cells_beyond_the_pole(make: MakeRaster, run: RunContext) -> None:
    # Centres of the cells are on the poles in many global datasets.
    raster = make(np.ones((181, 360)), srid=None, corner=(-180.5, 90.5), size=1)
    result = tools.assign_raster_projection(raster, crs=4326, context=run)
    assert result.name == "r1 EPSG 4326"


# --- places


def box(*points: tuple[float, float]) -> systems.Box:
    lon, lat = np.array(points, float).T
    found = systems.box_of(lon, lat)
    assert found is not None
    return found


def test_boxes() -> None:
    assert box((10, 1), (20, 5)) == systems.Box(10, 1, 20, 5)
    assert box((179, 1), (-178, 5)) == systems.Box(179, 1, 182, 5)
    assert box((179, 1), (-178, 5)).middle == (-179.5, 3)
    assert str(box((179, 1), (-178, 5))).startswith("longitude 179.00 to -178.00")
    assert box((-180, -90), (0, 0), (90, 0), (-90, 0), (180, 90)).west == -180
    assert systems.box_of(np.array([NAN]), np.array([NAN])) is None


def test_distances_between_boxes() -> None:
    one = box((10, 0), (20, 0))
    assert one.distance(box((15, 0), (30, 0))) == 0
    degree = 111_319.49
    assert one.distance(box((21, 0), (30, 0))) == pytest.approx(degree, abs=1)
    assert one.distance(box((0, 0), (9, 0))) == pytest.approx(degree, abs=1)
    fiji = box((179, 0), (-179, 0))
    assert fiji.distance(box((-178, 0), (-170, 0))) == pytest.approx(degree, abs=1)
    assert box((-178, 0), (-170, 0)).distance(fiji) == pytest.approx(degree, abs=1)
    assert fiji.distance(box((-179.5, 0), (-179.5, 0))) == 0


def test_degrees() -> None:
    lon, lat = systems.to_degrees(
        pyproj.CRS.from_epsg(4258), np.array([16.0, 459_000]), np.array([45.0, 5e6])
    )
    assert (lon[0], lat[0]) == pytest.approx((16, 45))
    assert np.isnan(lat[1])
    # In grads, counted from Paris
    lon, lat = systems.to_degrees(
        pyproj.CRS.from_epsg(4807), np.array([0.0, 0.0]), np.array([50.0, 95.0])
    )
    assert (lon[0], lat[0]) == pytest.approx((2.337, 45), abs=0.01)
    assert lat[1] == pytest.approx(85.5, abs=0.01)
