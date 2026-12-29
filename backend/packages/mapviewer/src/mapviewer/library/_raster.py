"""Reading and writing rasters for tools. Needs ``rasterio`` and ``pyproj``.

Rasters are processed in blocks, so that large ones do not have to fit in memory.
Cells are read as floating point numbers with NaN where there is no data, or
unchanged together with a mask. "No data" follows from the nodata value, a mask or
an alpha band.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import math
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, LiteralString

import numpy as np
import pyproj
import rasterio
import rasterio.features
import rasterio.warp
from psycopg import sql
from rasterio import Affine
from rasterio._err import CPLE_BaseError
from rasterio.crs import CRS
from rasterio.enums import ColorInterp, MaskFlags, Resampling
from rasterio.errors import RasterioError
from rasterio.vrt import WarpedVRT

from mapviewer.data import Raster, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library._raster_math import (
    Cells,
    Totals,
    Window,
    fits,
    float_type,
    sample,
    to_type,
    windows,
    zone_area,
)
from mapviewer.postgis import WEB_SRID, Workspace, unique_name
from mapviewer.tools import Param

if TYPE_CHECKING:
    from mapviewer.context import RunContext

NAN = math.nan
IN_MEMORY = 50_000_000
"""Most cells of tools that need the whole raster at once."""

_UTM_WIDTH = 12.0
_WIDER = {
    "uint8": "int16",
    "int8": "int16",
    "uint16": "int32",
    "int16": "int32",
    "uint32": "int64",
    "int32": "int64",
}
_STRETCHED = (
    "mercator",
    "popular visualisation",
    "equidistant cylindrical",
    "miller",
)
"""Projections in metres whose metres are only right along one line."""

BAND = Param("band", "integer", 1, minimum=1, help="Number of the band, from 1")
RESAMPLING = Param(
    "resampling",
    "choice",
    "bilinear",
    choices=("nearest", "bilinear", "cubic", "average"),
    help="How cells are read if the grids differ; use nearest for classes",
)


# --- coordinate systems


def _projection(crs: CRS) -> pyproj.CRS:
    code = crs.to_epsg()
    found = pyproj.CRS.from_epsg(code) if code else pyproj.CRS.from_wkt(crs.to_wkt())
    if found.is_compound:
        found = found.sub_crs_list[0]
    if found.is_bound and found.source_crs is not None:
        found = found.source_crs
    return found


def _is_stretched(projection: pyproj.CRS) -> bool:
    operation = projection.coordinate_operation
    name = operation.method_name.lower() if operation else ""
    return name.startswith(_STRETCHED)


def _metres(projection: pyproj.CRS) -> float:
    """Return the length of a unit of a projected system."""
    return float(projection.axis_info[0].unit_conversion_factor)


def is_metric(crs: CRS) -> bool:
    """Whether distances can be measured in a system: projected, in metres."""
    projection = _projection(crs)
    return (
        projection.is_projected
        and abs(_metres(projection) - 1) < 1e-9
        and not _is_stretched(projection)
    )


@functools.lru_cache(maxsize=256)
def turn_of(crs: CRS) -> float | None:
    """Return the length of the equator in the units of a system: 360 for degrees.

    Coordinates that differ by it are the same place. ``None`` for systems in which that
    is not so.
    """
    if crs.to_epsg() == WEB_SRID:
        return 40_075_016.685578488
    projection = _projection(crs)
    if not projection.is_geographic:
        return None
    return math.tau / float(projection.axis_info[0].unit_conversion_factor)


def crs_name(crs: CRS) -> str:
    """Return a short name for the log."""
    code = crs.to_epsg()
    return f"EPSG:{code}" if code else _projection(crs).name


def read_crs(value: int | str) -> CRS:
    """Read a coordinate system that the user typed.

    Raises:
        ToolError: If it is not known.
    """
    try:
        if isinstance(value, int) or value.strip().isdigit():
            return CRS.from_epsg(int(value))
        return CRS.from_user_input(value.strip())
    except (RasterioError, ValueError):
        raise ToolError(f"Unknown coordinate system {value}") from None


# --- grids


@dataclasses.dataclass(slots=True, frozen=True)
class Grid:
    """Position and size of the cells of a raster, rows from north to south."""

    crs: CRS
    transform: Affine
    width: int
    height: int

    @property
    def cells(self) -> int:
        """Number of cells."""
        return self.width * self.height

    @property
    def size(self) -> tuple[float, float]:
        """Width and height of a cell, in units of the coordinate system."""
        return self.transform.a, -self.transform.e

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """West, south, east and north."""
        west, north = self.transform.c, self.transform.f
        dx, dy = self.size
        return west, north - self.height * dy, west + self.width * dx, north

    @property
    def window(self) -> Window:
        """Window of the whole raster."""
        return 0, self.height, 0, self.width

    def part(self, window: Window) -> Grid:
        """Return the grid of a window."""
        top, bottom, left, right = window
        dx, dy = self.size
        west, _, _, north = self.bounds
        return Grid(
            self.crs,
            Affine(dx, 0, west + left * dx, 0, -dy, north - top * dy),
            right - left,
            bottom - top,
        )

    def window_of(self, bounds: Sequence[float], margin: int = 0) -> Window | None:
        """Return the cells that touch a box; ``None`` if it is outside.

        A raster can go from 0 to 360 degrees, and the box from -180 to 180. The part of
        the box that covers most of the raster counts.
        """
        west, south, east, north = bounds
        if not all(map(math.isfinite, bounds)):
            return None
        dx, dy = self.size
        x, _, x_east, y = self.bounds
        turn = turn_of(self.crs)
        if turn is not None:
            shift = max(
                (0, -1, 1),
                key=lambda k: min(east + k * turn, x_east) - max(west + k * turn, x),
            )
            west, east = west + shift * turn, east + shift * turn
        # A box that ends on a cell border must not take the next cell along.
        tiny = 1e-6
        top = max(0, math.floor((y - north) / dy + tiny) - margin)
        bottom = min(self.height, math.ceil((y - south) / dy - tiny) + margin)
        left = max(0, math.floor((west - x) / dx + tiny) - margin)
        right = min(self.width, math.ceil((east - x) / dx - tiny) + margin)
        if top >= bottom or left >= right:
            return None
        return top, bottom, left, right

    def positions(self, xs: Cells, ys: Cells) -> tuple[Cells, Cells]:
        """Return row and column positions; 0.5 is the centre of the first."""
        west, _, east, north = self.bounds
        dx, dy = self.size
        turn = turn_of(self.crs)
        if turn is not None:
            with np.errstate(invalid="ignore"):
                moved = west + (xs - west) % turn
                xs = np.where((xs < west) | (xs > east), moved, xs)
        return (north - ys) / dy, (xs - west) / dx

    def centres(self, rows: Cells, columns: Cells) -> tuple[Cells, Cells]:
        """Return the coordinates of cell centres."""
        west, _, _, north = self.bounds
        dx, dy = self.size
        return west + (columns + 0.5) * dx, north - (rows + 0.5) * dy

    def matches(self, other: Grid) -> bool:
        """Whether both have the same cells."""
        if (self.width, self.height) != (other.width, other.height):
            return False
        tolerance = 1e-3 * min(self.size)
        near = all(
            abs(a - b) <= tolerance
            for a, b in zip(self.bounds, other.bounds, strict=True)
        )
        return near and self.crs == other.crs

    def limit(self, cells: int, advice: str = "") -> None:
        """Raise :class:`ToolError` if there are more cells."""
        if self.cells > cells:
            raise ToolError(
                f"{self.cells:,} cells are too many for this tool; it can handle"
                f" {cells:,}. "
                + (advice or "Clip the raster or give it larger cells first")
            )


def metric_grid(grid: Grid, context: RunContext) -> Grid:
    """Return a grid in which distances and areas are true metres.

    It is the raster's own grid if that is projected in metres. Otherwise the
    UTM zone in its middle is used, with cells of about the same size.

    Raises:
        ToolError: If the raster is too wide for one zone.
    """
    if is_metric(grid.crs):
        return grid
    try:
        west, south, east, north = rasterio.warp.transform_bounds(
            grid.crs, CRS.from_epsg(4326), *grid.bounds
        )
    except RasterioError as exc:
        raise ToolError(f"The position of the raster is not clear: {exc}") from exc
    if east < west:
        east += 360
    if not east - west <= _UTM_WIDTH:
        raise ToolError(
            "The raster is too wide to measure in metres; reproject it to a"
            " suitable coordinate system, or clip it"
        )
    zone = min(60, int(((west + east) / 2 % 360 + 180) % 360 // 6) + 1)
    crs = CRS.from_epsg((32600 if (south + north) / 2 >= 0 else 32700) + zone)
    context.log(f"Measuring in {crs_name(crs)}; the raster is converted to it")
    transform, width, height = rasterio.warp.calculate_default_transform(
        grid.crs, crs, grid.width, grid.height, *grid.bounds
    )
    return Grid(crs, transform, int(width), int(height))


def cell_areas(grid: Grid) -> Cells:
    """Return the true area of a cell in each row, in square metres.

    Projected systems are trusted, except for the Mercator family.
    """
    projection = _projection(grid.crs)
    dx, dy = grid.size
    if projection.is_projected and not _is_stretched(projection):
        return np.full(grid.height, dx * dy * _metres(projection) ** 2)
    to_degrees = _to_degrees(projection)
    west, _, _, north = grid.bounds
    ys = north - np.arange(grid.height + 1) * dy
    lon, lat = to_degrees(np.full(ys.shape, west), ys)
    lon_east, _ = to_degrees(np.full(ys.shape, west + dx), ys)
    width = float(np.nanmedian((lon_east - lon) % 360))
    geod = projection.get_geod()
    if geod is None:
        raise ToolError("The coordinate system has no size of the earth")
    lat = lat.clip(-90, 90)
    return zone_area(lat[1:], lat[:-1], width, geod.a, geod.f)


def _to_degrees(projection: pyproj.CRS) -> Callable[[Cells, Cells], Any]:
    geodetic = projection.geodetic_crs
    if geodetic is None:
        raise ToolError("The raster has no position on the earth")
    return pyproj.Transformer.from_crs(projection, geodetic, always_xy=True).transform


def metres_per_unit(grid: Grid) -> tuple[float, float]:
    """Return the true length of one unit to the east and north, in the middle."""
    projection = _projection(grid.crs)
    if projection.is_projected and not _is_stretched(projection):
        return _metres(projection), _metres(projection)
    geod = projection.get_geod()
    if geod is None:
        raise ToolError("The coordinate system has no size of the earth")
    west, south, east, north = grid.bounds
    x, y = (west + east) / 2, (south + north) / 2
    dx, dy = grid.size
    lon, lat = _to_degrees(projection)(
        np.array([x - dx, x + dx, x, x]), np.array([y, y, y - dy, y + dy])
    )
    _, _, length = geod.inv(lon[[0, 2]], lat[[0, 2]], lon[[1, 3]], lat[[1, 3]])
    return float(length[0] / (2 * dx)), float(length[1] / (2 * dy))


def _regular(dataset: Any) -> Grid:
    """Return the grid of a raster, without rotation and from the north."""
    t = dataset.transform
    if t.b == 0 and t.d == 0 and t.a > 0 and t.e < 0:
        return Grid(dataset.crs, t, dataset.width, dataset.height)
    corners = [
        (t.a * column + t.b * row + t.c, t.d * column + t.e * row + t.f)
        for column in (0, dataset.width)
        for row in (0, dataset.height)
    ]
    xs, ys = zip(*corners, strict=True)
    dx, dy = math.hypot(t.a, t.d), math.hypot(t.b, t.e)
    return Grid(
        dataset.crs,
        Affine(dx, 0, min(xs), 0, -dy, max(ys)),
        max(1, round((max(xs) - min(xs)) / dx)),
        max(1, round((max(ys) - min(ys)) / dy)),
    )


# --- reading


class Reader:
    """An open raster, seen on a grid.

    Attributes:
        name: Name for the user.
        grid: Its cells; those of another raster if it was aligned.
        own_grid: Its cells in the file.
        bands: Numbers of the bands with data, without the alpha band.
        alpha: Number of the alpha band, if there is one.
        is_image: Whether the file itself has an alpha band.
        dtype: Type of the values.
        nodata: Value for "no data", if there is one.
        descriptions: Names of the bands.
        colormap: Colour table of the first band, if there is one.
    """

    def __init__(
        self, dataset: Any, views: Sequence[Any], grid: Grid, name: str
    ) -> None:
        """Use :func:`open_raster`."""
        view = views[0]
        self._view = view
        self._others = views[1:]
        self.name = name
        self.grid = grid
        self.own_grid = _regular(dataset)
        kinds = list(view.colorinterp)
        self.alpha = (
            kinds.index(ColorInterp.alpha) + 1 if ColorInterp.alpha in kinds else None
        )
        self.bands = [b for b in dataset.indexes if b != self.alpha]
        if not self.bands:
            self.bands, self.alpha = [1], None
        self.is_image = ColorInterp.alpha in dataset.colorinterp
        self.dtype = str(np.result_type(*(dataset.dtypes[b - 1] for b in self.bands)))
        if np.dtype(self.dtype).kind not in "iuf":
            raise ToolError(f"{name}: complex numbers are not supported")
        self.nodata = dataset.nodata
        self.descriptions = [dataset.descriptions[b - 1] or "" for b in self.bands]
        self._scales = {b: dataset.scales[b - 1] for b in self.bands}
        self._offsets = {b: dataset.offsets[b - 1] for b in self.bands}
        self.colormap: dict[int, Any] | None = None
        if dataset.colorinterp[0] == ColorInterp.palette:
            with contextlib.suppress(ValueError):
                self.colormap = dataset.colormap(1)

    @property
    def has_gaps(self) -> bool:
        """Whether the raster can have empty cells."""
        flags = self._view.mask_flag_enums
        return np.dtype(self.dtype).kind == "f" or any(
            MaskFlags.all_valid not in flags[b - 1] for b in self.bands
        )

    @property
    def scaled(self) -> bool:
        """Whether stored values have to be multiplied or shifted."""
        return any(self._scales[b] != 1 or self._offsets[b] != 0 for b in self.bands)

    @property
    def scales(self) -> tuple[list[float], list[float]]:
        """Scale and offset of each band."""
        return list(self._scales.values()), list(self._offsets.values())

    @property
    def float_type(self) -> np.dtype[Any]:
        """Type of the values that :meth:`read` returns."""
        return np.dtype(np.float64) if self.scaled else float_type(self.dtype)

    def check_band(self, band: int) -> int:
        """Return the number of a band.

        Raises:
            ToolError: If there is no such band.
        """
        if band not in self.bands:
            count = len(self.bands)
            raise ToolError(
                f"{self.name} has {count} band{'s' if count != 1 else ''};"
                f" there is no band {band}"
            )
        return band

    def raw(
        self, window: Window, bands: Sequence[int] | None = None
    ) -> tuple[Cells, Cells]:
        """Read stored values.

        Returns:
            The values and whether they are valid, each by band, row and column.
        """
        bands = list(self.bands if bands is None else bands)
        data, valid = self._raw(self._view, window, bands)
        for view in self._others:
            if valid.all():
                break
            more, good = self._raw(view, window, bands)
            np.copyto(data, more, where=good & ~valid)
            valid |= good
        return data, valid

    def _raw(self, view: Any, window: Window, bands: list[int]) -> tuple[Cells, Cells]:
        area = ((window[0], window[1]), (window[2], window[3]))
        try:
            data = view.read(bands, window=area)
            valid = view.read_masks(bands, window=area) != 0
            if self.alpha is not None:
                valid &= view.read(self.alpha, window=area) > 0
        except RasterioError as exc:
            raise ToolError(f"{self.name} cannot be read: {exc}") from exc
        if data.dtype.kind == "f":
            valid &= np.isfinite(data)
        return data, valid

    def read(self, band: int, window: Window, pad: int = 0) -> Cells:
        """Read the values of a band, with NaN where there is no data.

        Args:
            band: Number of the band.
            window: Cells to read.
            pad: Cells to add on each side; NaN outside of the raster.
        """
        top, bottom, left, right = window
        inner = (
            max(0, top - pad),
            min(self.grid.height, bottom + pad),
            max(0, left - pad),
            min(self.grid.width, right + pad),
        )
        data, valid = self.raw(inner, [band])
        values = data[0].astype(self.float_type)
        if self._scales[band] != 1 or self._offsets[band] != 0:
            values = values * self._scales[band] + self._offsets[band]
        values[~valid[0]] = np.nan
        if pad:
            values = np.pad(
                values,
                (
                    (inner[0] - top + pad, bottom + pad - inner[1]),
                    (inner[2] - left + pad, right + pad - inner[3]),
                ),
                constant_values=np.nan,
            )
        return values

    def read_all(self, band: int) -> Cells:
        """Read a whole band."""
        return self.read(band, self.grid.window)

    def at(self, band: int, xs: Cells, ys: Cells, smooth: bool) -> Cells:
        """Read values at coordinates in the system of the grid.

        Args:
            band: Number of the band.
            xs: East coordinates.
            ys: North coordinates.
            smooth: Interpolate between cell centres.
        """
        rows, columns = self.grid.positions(np.asarray(xs), np.asarray(ys))
        result = np.full(rows.shape, np.nan)
        height, width = self.grid.height, self.grid.width
        with np.errstate(invalid="ignore"):
            inside = (
                (rows >= 0) & (rows <= height) & (columns >= 0) & (columns <= width)
            )
        places = np.flatnonzero(inside)
        size = 1024
        row = np.minimum(rows[places], height - 1).astype(np.int64)
        column = np.minimum(columns[places], width - 1).astype(np.int64)
        blocks = row // size * (width // size + 1) + column // size
        order = np.argsort(blocks, kind="stable")
        starts = np.flatnonzero(np.diff(blocks[order], prepend=-1))
        for group in np.split(order, starts[1:]) if order.size else []:
            top = max(0, int(row[group].min()) - 1)
            left = max(0, int(column[group].min()) - 1)
            window = (
                top,
                min(height, int(row[group].max()) + 2),
                left,
                min(width, int(column[group].max()) + 2),
            )
            chosen = places[group]
            result[chosen] = sample(
                self.read(band, window),
                rows[chosen] - top,
                columns[chosen] - left,
                smooth,
            )
        return result

    @property
    def covers(self) -> Window:
        """The part of the grid in which the file has cells."""
        if self._others:
            return self.grid.window
        own, bounds = self.own_grid, self.own_grid.bounds
        if own.crs != self.grid.crs:
            try:
                bounds = rasterio.warp.transform_bounds(own.crs, self.grid.crs, *bounds)
            except RasterioError:
                return self.grid.window
            if not all(map(math.isfinite, bounds)) or bounds[2] < bounds[0]:
                return self.grid.window
        return self.grid.window_of(bounds, margin=4) or (0, 0, 0, 0)

    def blocks(self, size: int = 2048) -> Iterator[Window]:
        """Split the raster into windows."""
        return windows(self.grid.height, self.grid.width, size)

    def totals(self, band: int, context: RunContext, distinct: bool = False) -> Totals:
        """Return exact statistics of a band."""
        totals = Totals(distinct)
        for window in self.blocks():
            context.check_cancelled()
            totals.add(self.read(band, window))
        return totals


_THOROUGH = {"SAMPLE_GRID": "YES", "SAMPLE_STEPS": "ALL", "SOURCE_EXTRA": 2}
"""Look at all cells to find out which part of the file is needed. Usually some on the
edges are enough, but not if a jump in the coordinates is among them."""


def _shifts(own: Grid, wanted: Grid) -> list[float]:
    """Return how far a raster has to be moved to be found by every cell of a grid.

    Conversions give longitudes from -180 to 180. Rasters that go from 0 to 360, or
    cross the 180th meridian, are therefore also read one turn further west or east.
    """
    turn = turn_of(own.crs)
    if turn is None:
        return [0.0]
    west, _, east, _ = own.bounds
    if own.crs == wanted.crs:
        low, _, high, _ = wanted.bounds
    else:
        low, high = -turn / 2, turn / 2
        if turn_of(wanted.crs) == turn:
            low, high = min(low, wanted.bounds[0]), max(high, wanted.bounds[2])
    tiny = 1e-9 * turn
    shifts = [0.0]
    for number in (-1, 1, -2, 2):
        shift = number * turn
        if min(high, east + shift) - max(low, west + shift) > tiny:
            shifts.append(shift)
    return shifts


@contextlib.contextmanager
def open_raster(
    raster: Raster, grid: Grid | None = None, resampling: str = "nearest"
) -> Generator[Reader]:
    """Open a raster.

    Args:
        raster: What to open.
        grid: Read it on this grid instead of its own.
        resampling: How to do that; classes with a colour table are always read
            with ``nearest``.

    Raises:
        ToolError: If the file cannot be read or has no coordinate system.
    """
    name = raster.name or "The raster"
    with contextlib.ExitStack() as stack:
        try:
            dataset = stack.enter_context(rasterio.open(raster.path))
            if dataset.crs is None:
                raise ToolError(f"{name} has no coordinate system")
            t = dataset.transform
            own = Grid(dataset.crs, t, dataset.width, dataset.height)
            regular = _regular(dataset)
            wanted = grid or regular
            views = [dataset]
            if own.transform != regular.transform or not wanted.matches(regular):
                kinds = dataset.colorinterp
                if kinds[0] == ColorInterp.palette and resampling != "mode":
                    resampling = "nearest"
                shifts = _shifts(regular, wanted)
                views = [
                    stack.enter_context(
                        WarpedVRT(
                            dataset,
                            src_transform=Affine(t.a, t.b, t.c + shift, t.d, t.e, t.f),
                            crs=wanted.crs,
                            transform=wanted.transform,
                            width=wanted.width,
                            height=wanted.height,
                            resampling=Resampling[resampling],
                            add_alpha=dataset.nodata is None
                            and ColorInterp.alpha not in kinds,
                            # A cell can be empty in one band only. Otherwise its
                            # nodata value would be used like a measured one.
                            UNIFIED_SRC_NODATA="NO",
                            **(_THOROUGH if len(shifts) > 1 else {}),
                        )
                    )
                    for shift in shifts
                ]
            else:
                wanted = regular
            reader = Reader(dataset, views, wanted, name)
        except RasterioError as exc:
            raise ToolError(f"{name} cannot be read: {exc}") from exc
        yield reader


@contextlib.contextmanager
def open_all(
    rasters: Sequence[Raster],
    context: RunContext,
    resampling: str = "nearest",
    grid: Grid | None = None,
) -> Generator[list[Reader]]:
    """Open several rasters on the grid of the first, or on a given one."""
    with contextlib.ExitStack() as stack:
        readers: list[Reader] = []
        for raster in rasters:
            reader = stack.enter_context(open_raster(raster, grid, resampling))
            grid = grid or reader.grid
            if not reader.own_grid.matches(grid):
                context.log(
                    f"{reader.name} has another grid; its cells are read with"
                    f" {'nearest' if reader.colormap else resampling} resampling"
                )
            readers.append(reader)
        yield readers


# --- writing


@dataclasses.dataclass(slots=True, frozen=True)
class Layout:
    """How the cells of a new raster are stored.

    Attributes:
        dtype: Type of the values.
        nodata: Value for "no data".
        alpha: Mark cells without data in an alpha band instead.
        descriptions: Names of the bands; as many as there are bands.
        colormap: Colour table.
        scales: Scale and offset of each band.
    """

    dtype: str = "float32"
    nodata: float | None = NAN
    alpha: bool = False
    descriptions: Sequence[str] = ("",)
    colormap: dict[int, Any] | None = None
    scales: tuple[list[float], list[float]] | None = None


CLASSES = Layout("uint8", 0)
"""Classes numbered from 1."""
YES_NO = Layout("uint8", 255)
"""Cells that are 0 or 1."""


def keep_layout(
    readers: Sequence[Reader],
    context: RunContext,
    *,
    gaps: bool,
    values: Iterable[float] = (),
    descriptions: Sequence[str] | None = None,
) -> Layout:
    """Choose how to store cells that keep the values of the input.

    Args:
        readers: The inputs.
        context: For the log.
        gaps: Whether cells become empty that were not. If not, and the input
            has no empty cells, the result does not need a nodata value.
        values: New values that must fit too.
        descriptions: Names of the bands, if they are not those of the first.
    """
    first = readers[0]
    values = [v for v in values if not math.isnan(v)]
    dtype = np.result_type(*(r.dtype for r in readers))
    if dtype.kind != "f":
        if not all(v == int(v) for v in values):
            dtype = float_type(dtype)
        else:
            while not all(fits(v, dtype) for v in values):
                wider = _WIDER.get(str(dtype))
                dtype = np.dtype(wider) if wider else np.dtype(np.float64)
    elif not all(fits(v, dtype) for v in values):
        dtype = np.dtype(np.float64)
    names = first.descriptions if descriptions is None else descriptions
    layout = Layout(str(dtype), None, False, names)
    if str(dtype) == first.dtype and len(readers) == 1:
        layout = dataclasses.replace(
            layout,
            colormap=first.colormap if len(names) == 1 else None,
            scales=first.scales
            if first.scaled and len(names) == len(first.bands)
            else None,
        )
    if (
        not gaps
        and dtype.kind != "f"
        and not any(r.has_gaps or r.alpha for r in readers)
    ):
        return layout
    small = str(dtype) in ("uint8", "uint16")
    if small and (first.is_image or (first.nodata is None and len(names) >= 3)):
        return dataclasses.replace(layout, alpha=True, colormap=None)
    kept = first.nodata if len(readers) == 1 else None
    if kept is not None and fits(kept, dtype) and kept not in values:
        return dataclasses.replace(layout, nodata=kept)
    if dtype.kind == "f":
        return dataclasses.replace(layout, nodata=NAN)
    unused = _unused_value(readers, dtype, values, context)
    if unused is not None:
        context.log(f"The value {unused} marks cells without data")
        return dataclasses.replace(layout, nodata=unused)
    wider = _WIDER.get(str(dtype), "float64")
    nodata = NAN if wider == "float64" else limits_of(wider)[0]
    context.log(
        f"All values of the type {dtype} are used; the result has the type"
        f" {wider}, so that one is left to mark cells without data"
    )
    return dataclasses.replace(layout, dtype=wider, nodata=nodata, colormap=None)


def limits_of(dtype: Any) -> tuple[int, int]:
    """Return the lowest and highest whole number that can mark empty cells.

    GDAL gets this value as a decimal number, which is exact only up to 2^53.
    """
    info = np.iinfo(dtype)
    return max(info.min, -(2**53)), min(info.max, 2**53)


def _unused_value(
    readers: Sequence[Reader],
    dtype: np.dtype[Any],
    values: Iterable[float],
    context: RunContext,
) -> int | None:
    """Return a value that occurs in none of the rasters."""
    info = np.iinfo(dtype)
    wanted = [
        int(r.nodata) for r in readers if r.nodata is not None and fits(r.nodata, dtype)
    ]
    wanted += limits_of(dtype)[::-1]
    small = info.bits <= 16
    used = np.zeros(info.max - info.min + 1 if small else 0, bool)
    seen = {int(v) for v in values}
    for reader in readers:
        covers = reader.covers
        for window in reader.blocks():
            context.check_cancelled()
            if not overlap(window, covers):
                continue
            data, valid = reader.raw(window)
            found = data[valid]
            if small:
                used[found.astype(np.int64) - info.min] = True
            else:
                seen |= {v for v in wanted if v not in seen and (found == v).any()}
    if small:
        for value in seen:
            used[value - info.min] = True
        seen = {v for v in wanted if used[v - info.min]}
    free = next((v for v in wanted if v not in seen), None)
    if free is None and small and not used.all():
        free = int(np.flatnonzero(~used)[-1]) + info.min
    return free


def overlap(first: Window, second: Window) -> bool:
    """Whether two windows share cells."""
    return (
        first[0] < second[1]
        and second[0] < first[1]
        and first[2] < second[3]
        and second[2] < first[3]
    )


@contextlib.contextmanager
def _create(ws: Workspace, grid: Grid, layout: Layout) -> Generator[tuple[Path, Any]]:
    path = ws.new_file(".tif")
    count = len(layout.descriptions)
    dtype = np.dtype(layout.dtype)
    options: dict[str, Any] = {}
    if dtype.itemsize < 8 or dtype.kind == "f":
        options["predictor"] = 3 if dtype.kind == "f" else 2
    try:
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=grid.width,
            height=grid.height,
            count=count + layout.alpha,
            dtype=layout.dtype,
            crs=grid.crs,
            transform=grid.transform,
            nodata=None if layout.alpha else layout.nodata,
            tiled=True,
            blockxsize=512,
            blockysize=512,
            compress="deflate",
            bigtiff="IF_SAFER",
            # A fourth band is not an alpha band unless that is said below.
            alpha="UNSPECIFIED",
            **options,
        ) as dataset:
            if layout.alpha:
                kinds = list(dataset.colorinterp)
                kinds[-1] = ColorInterp.alpha
                dataset.colorinterp = kinds
            elif layout.colormap and count == 1 and layout.dtype in ("uint8", "uint16"):
                dataset.write_colormap(1, layout.colormap)
            for band, text in enumerate(layout.descriptions, 1):
                if text:
                    dataset.set_band_description(band, text)
            if layout.scales is not None and not layout.alpha:
                dataset.scales, dataset.offsets = map(tuple, layout.scales)
            yield path, dataset
    except RasterioError as exc:
        raise ToolError(f"The result cannot be written: {exc}") from exc


Result = Cells | tuple[Cells, Cells]
"""Values with NaN where there is no data, or values and whether they are valid.
One band by row and column, or several by band, row and column."""


def write(
    ws: Workspace,
    context: RunContext,
    grid: Grid,
    layout: Layout,
    function: Callable[[Window], Result],
    *,
    name: str,
    size: int = 2048,
    start: float = 0.0,
) -> Raster:
    """Create a raster block by block.

    Whole numbers are rounded; results that do not fit the type or are infinite
    become empty.

    Args:
        ws: Where the file is stored.
        context: For the progress.
        grid: Cells of the result.
        layout: How they are stored.
        function: Returns the cells of a window.
        name: Name for the user.
        size: Cells on each side of a block.
        start: Progress before the first block.
    """
    dtype = np.dtype(layout.dtype)
    total = -(-grid.height // size) * -(-grid.width // size)
    with _create(ws, grid, layout) as (path, dataset):
        for number, window in enumerate(windows(grid.height, grid.width, size)):
            context.progress(start + (1 - start) * number / total)
            result = function(window)
            data, valid = (
                result if isinstance(result, tuple) else (result, np.isfinite(result))
            )
            if data.ndim == 2:
                data, valid = data[None], valid[None]
            stored = np.zeros(data.shape, dtype)
            if data.dtype == dtype:
                stored[valid] = data[valid]
            else:
                values, outside = to_type(data[valid], dtype)
                stored[valid] = values
                if outside.any():
                    valid = valid.copy()
                    valid[valid] = ~outside
            if layout.alpha:
                stored[~valid] = 0
                top = np.iinfo(dtype).max
                mask = np.where(valid.any(axis=0), top, 0).astype(dtype)
                stored = np.concatenate([stored, mask[None]])
            elif layout.nodata is not None:
                stored[~valid] = layout.nodata
            dataset.write(
                stored, window=((window[0], window[1]), (window[2], window[3]))
            )
    return Raster(path, name)


def write_array(
    ws: Workspace,
    context: RunContext,
    grid: Grid,
    layout: Layout,
    values: Result,
    name: str,
) -> Raster:
    """Create a raster from cells that are in memory."""
    data, valid = values if isinstance(values, tuple) else (values, None)

    def part(window: Window) -> Result:
        area = (..., slice(window[0], window[1]), slice(window[2], window[3]))
        return data[area] if valid is None else (data[area], valid[area])

    return write(ws, context, grid, layout, part, name=name)


def named(raster: Raster, what: str) -> str:
    """Return a name for a result: the input and what was done to it."""
    return f"{raster.name or 'Raster'} {what}"


def part_of(context: RunContext, start: float, end: float) -> Callable[[float], None]:
    """Return a function that reports the progress of a part of a tool."""
    return lambda fraction: context.progress(start + (end - start) * fraction)


# --- vector layers


@dataclasses.dataclass(slots=True, frozen=True)
class Shape:
    """A feature in the coordinate system of a raster."""

    fid: int
    geometry: dict[str, Any]
    bounds: tuple[float, float, float, float]
    value: float | None = None


def layer_crs(layer: Vector) -> CRS:
    """Return the coordinate system of a layer."""
    try:
        return CRS.from_epsg(layer.srid)
    except RasterioError:
        raise ToolError(
            f"{layer.name or 'The layer'} has no known coordinate system"
        ) from None


def _shifted(geometry: dict[str, Any], shift: float) -> dict[str, Any]:
    """Return a geometry in GeoJSON further to the east."""

    def moved(part: Any) -> Any:
        if part and isinstance(part[0], int | float):
            return [part[0] + shift, *part[1:]]
        return [moved(inner) for inner in part]

    if geometry["type"] == "GeometryCollection":
        parts = [_shifted(part, shift) for part in geometry["geometries"]]
        return {**geometry, "geometries": parts}
    return {**geometry, "coordinates": moved(geometry["coordinates"])}


def _on_grid(geometry: dict[str, Any], grid: Grid) -> dict[str, Any]:
    """Move a geometry to where a raster that goes beyond 180 degrees has it.

    It is there twice if the raster ends in the middle of it.
    """
    turn = turn_of(grid.crs)
    if turn is None:
        return geometry
    west, _, east, _ = rasterio.features.bounds(geometry)
    low, _, high, _ = grid.bounds
    shifts = [
        shift
        for shift in (0.0, -turn, turn)
        if west + shift <= high and east + shift >= low
    ]
    if not any(shifts):
        return geometry
    copies = [_shifted(geometry, shift) if shift else geometry for shift in shifts]
    if len(copies) == 1:
        return copies[0]
    kind = geometry["type"]
    if kind == "GeometryCollection":
        return {"type": kind, "geometries": copies}
    if kind.startswith("Multi"):
        parts = [part for copy in copies for part in copy["coordinates"]]
        return {"type": kind, "coordinates": parts}
    return {"type": f"Multi{kind}", "coordinates": [c["coordinates"] for c in copies]}


def read_shapes(
    ws: Workspace,
    layer: Vector,
    crs: CRS,
    field: str | None = None,
    grid: Grid | None = None,
) -> Iterator[Shape]:
    """Read features one by one, by id.

    Args:
        ws: Where the layer is.
        layer: The layer; only selected features are read.
        crs: Coordinate system to convert to.
        field: Number field to read as :attr:`Shape.value`.
        grid: Raster on which they are used; it can go beyond 180 degrees.

    Raises:
        ToolError: If the field does not hold numbers.
    """
    value: sql.Composable = sql.SQL("NULL")
    if field is not None:
        if not ws.column(layer, field).is_number:
            raise ToolError(f'The field "{field}" does not hold numbers')
        value = sql.SQL("{}::double precision").format(identifier("t", field))
    query = sql.SQL(
        "SELECT t.fid, ST_AsGeoJSON(ST_Force2D(t.geom), 15, 0), {} FROM {} AS t"
        " WHERE t.fid > %(last)s AND NOT ST_IsEmpty(t.geom)"
        " ORDER BY t.fid LIMIT 2000"
    ).format(value, ws.relation(layer))
    source = layer_crs(layer)
    last = -(2**31)
    while True:
        with ws.connection() as conn:
            rows = conn.execute(query, {"last": last}).fetchall()
        for fid, text, number in rows:
            geometry = json.loads(text)
            if geometry["type"].startswith("Multi"):
                filled = [part for part in geometry["coordinates"] if part]
                geometry["coordinates"] = filled
            if source != crs:
                geometry = rasterio.warp.transform_geom(source, crs, geometry)
            if grid is not None:
                geometry = _on_grid(geometry, grid)
            yield Shape(fid, geometry, rasterio.features.bounds(geometry), number)
        if len(rows) < 2000:
            return
        last = rows[-1][0]


def burn(
    shapes: Iterable[tuple[Shape, float]],
    grid: Grid,
    *,
    fill: float = 0,
    dtype: str = "uint8",
    all_touched: bool = False,
) -> Cells:
    """Return the cells of a grid with the values of the shapes on them.

    Later shapes cover earlier ones.
    """
    west, south, east, north = grid.bounds
    dx, dy = grid.size
    near = [
        (shape.geometry, value)
        for shape, value in shapes
        if shape.bounds[0] <= east + dx
        and shape.bounds[2] >= west - dx
        and shape.bounds[1] <= north + dy
        and shape.bounds[3] >= south - dy
    ]
    if not near:
        return np.full((grid.height, grid.width), fill, dtype)
    try:
        return rasterio.features.rasterize(
            near,
            out_shape=(grid.height, grid.width),
            transform=grid.transform,
            fill=fill,
            all_touched=all_touched,
            dtype=dtype,
        )
    except (RasterioError, ValueError) as exc:
        raise ToolError(f"The features cannot be drawn: {exc}") from exc


@dataclasses.dataclass(slots=True, frozen=True)
class Points:
    """Positions of point features in the coordinate system of a raster."""

    fids: list[int]
    xs: Cells
    ys: Cells
    values: Cells

    def cells(self, grid: Grid) -> Cells:
        """Return the flat index of the cell of each point; -1 if outside."""
        rows, columns = grid.positions(self.xs, self.ys)
        with np.errstate(invalid="ignore"):
            inside = (
                (rows >= 0)
                & (rows <= grid.height)
                & (columns >= 0)
                & (columns <= grid.width)
            )
        row = np.where(inside, rows, 0).astype(np.int64).clip(0, grid.height - 1)
        column = np.where(inside, columns, 0).astype(np.int64).clip(0, grid.width - 1)
        return np.where(inside, row * grid.width + column, -1)


def read_points(
    ws: Workspace,
    context: RunContext,
    layer: Vector,
    crs: CRS,
    field: str | None = None,
) -> Points:
    """Read the positions of a point layer, by id.

    Features with several points, other geometries, and those without a value in
    the field are left out.

    Raises:
        ToolError: If there is no point.
    """
    value: sql.Composable = sql.SQL("1::double precision")
    if field is not None:
        if not ws.column(layer, field).is_number:
            raise ToolError(f'The field "{field}" does not hold numbers')
        value = sql.SQL("{}::double precision").format(identifier("t", field))
    query = sql.SQL(
        "SELECT s.fid, ST_X(s.p), ST_Y(s.p), s.v FROM (SELECT t.fid, {} AS v,"
        " CASE WHEN ST_Dimension(t.geom) = 0 AND ST_NumGeometries(t.geom) = 1"
        " THEN ST_GeometryN(t.geom, 1) END AS p FROM {} AS t) AS s ORDER BY s.fid"
    ).format(value, ws.relation(layer))
    with ws.connection() as conn:
        rows = conn.execute(query, {}).fetchall()
    used = [
        row
        for row in rows
        if row[1] is not None and row[3] is not None and math.isfinite(row[3])
    ]
    if not used:
        raise ToolError(f"{layer.name or 'The layer'} has no single points to use")
    if len(used) < len(rows):
        context.log(
            f"{len(rows) - len(used)} features were left out: they are not single"
            " points" + (f' or have no value in "{field}"' if field else ""),
            "warning",
        )
    xs = np.array([row[1] for row in used], float)
    ys = np.array([row[2] for row in used], float)
    xs, ys = move_points(layer_crs(layer), crs, xs, ys)
    return Points(
        [row[0] for row in used], xs, ys, np.array([row[3] for row in used], float)
    )


def stage(
    ws: Workspace, types: Sequence[LiteralString], rows: Iterable[Sequence[Any]]
) -> tuple[sql.Composable, int]:
    """Store rows in a temporary table with the columns ``c0``, ``c1``...

    Returns:
        The table for a ``FROM`` clause, and the number of rows.
    """
    table = sql.Identifier(ws.schema, ws.new_table())
    columns = sql.SQL(", ").join(
        sql.SQL("{} {}").format(sql.Identifier(f"c{number}"), sql.SQL(kind))
        for number, kind in enumerate(types)
    )
    count = 0
    with ws.connection() as conn:
        conn.execute(sql.SQL("CREATE TABLE {} ({})").format(table, columns))
        with (
            conn.cursor() as cursor,
            cursor.copy(sql.SQL("COPY {} FROM STDIN").format(table)) as copy,
        ):
            for row in rows:
                copy.write_row(row)
                count += 1
        conn.execute(sql.SQL("ANALYZE {}").format(table))
    return table, count


Field = tuple[str, LiteralString]
"""Name and PostgreSQL type of a new field."""


def store_shapes(
    ws: Workspace,
    context: RunContext,
    crs: CRS,
    fields: Sequence[Field],
    rows: Iterable[tuple[Any, ...]],
    *,
    name: str,
    shape: LiteralString = "{}",
) -> Vector:
    """Store geometries as a layer.

    Args:
        ws: Where to store them.
        context: For the log.
        crs: Coordinate system of the geometries. If PostGIS has no code for it,
            the layer gets EPSG:4326.
        fields: Fields of the layer.
        rows: The geometry, as GeoJSON data, WKT or a pair of coordinates,
            followed by the value of each field.
        name: Name for the user.
        shape: SQL to change the geometry, with ``{}`` in its place.
    """
    srid = crs.to_epsg()
    if srid is None:
        srid = 4326
        context.log("The coordinate system has no EPSG code; the layer is in degrees")
    convert = crs.to_epsg() is None

    def prepared() -> Iterator[Sequence[Any]]:
        for geometry, *values in rows:
            if convert:
                if isinstance(geometry, str):
                    raise ToolError("Give the raster a system with an EPSG code first")
                if isinstance(geometry, tuple):
                    geometry = {"type": "Point", "coordinates": geometry}
                geometry = rasterio.warp.transform_geom(
                    crs, CRS.from_epsg(4326), geometry
                )
            if isinstance(geometry, tuple):
                geometry = f"POINT({float(geometry[0])!r} {float(geometry[1])!r})"
            elif not isinstance(geometry, str):
                geometry = json.dumps(geometry)
            yield geometry, *values

    table, count = stage(ws, ["text", *(kind for _, kind in fields)], prepared())
    if not count:
        raise ToolError("Nothing was found, so there is no result")
    geometry = sql.SQL(
        "ST_SetSRID(CASE WHEN s.c0 LIKE '{{%%' THEN ST_GeomFromGeoJSON(s.c0)"
        " ELSE ST_GeomFromText(s.c0) END, {})"
    ).format(sql.Literal(srid))
    columns = [
        sql.SQL(", {} AS {}").format(sql.Identifier("s", f"c{i}"), identifier(field))
        for i, (field, _) in enumerate(fields, 1)
    ]
    return ws.create_vector(
        sql.SQL("SELECT {} AS geom {} FROM {} AS s").format(
            sql.SQL(shape).format(geometry), sql.Composed(columns), table
        ),
        srid=srid,
        name=name,
        context=context,
    )


def add_fields(
    ws: Workspace,
    context: RunContext,
    layer: Table,
    fields: Sequence[Field],
    rows: Iterable[Sequence[Any]],
    *,
    name: str,
    geometry: bool = True,
) -> Any:
    """Copy a layer with new fields.

    Args:
        ws: Where to store it.
        context: For the log.
        layer: The layer.
        fields: The new fields; a number is added to names that are taken.
        rows: Feature id and a value for each field. Features without a row get
            empty fields.
        name: Name for the user.
        geometry: Create a layer; otherwise a table without geometry.
    """
    table, _ = stage(ws, ["integer", *(kind for _, kind in fields)], rows)
    attributes, names = ws.attributes(layer, "t")
    taken = {*names, "fid", "geom"}
    columns = []
    for number, (field, _) in enumerate(fields, 1):
        new = unique_name(field, taken)
        taken.add(new)
        columns.append(
            sql.SQL(", {} AS {}").format(
                sql.Identifier("s", f"c{number}"), identifier(new)
            )
        )
    query = sql.SQL(
        "SELECT t.fid {} {} {} FROM {} AS t LEFT JOIN {} AS s ON s.c0 = t.fid"
    ).format(
        sql.SQL(", t.geom" if geometry else ""),
        attributes,
        sql.Composed(columns),
        ws.relation(layer),
        table,
    )
    if geometry:
        return ws.create_like(layer, query, name=name, context=context)
    return ws.create_table(query, name=name)


def store_table(
    ws: Workspace, fields: Sequence[Field], rows: Iterable[Sequence[Any]], *, name: str
) -> Table:
    """Store rows as a table without geometry."""
    table, _ = stage(ws, [kind for _, kind in fields], rows)
    columns = sql.SQL(", ").join(
        sql.SQL("{} AS {}").format(sql.Identifier("s", f"c{i}"), identifier(field))
        for i, (field, _) in enumerate(fields)
    )
    return ws.create_table(
        sql.SQL("SELECT {} FROM {} AS s").format(columns, table), name=name
    )


# --- lines


@functools.cache
def _geod() -> pyproj.Geod:
    return pyproj.Geod(ellps="WGS84")


@dataclasses.dataclass(slots=True, frozen=True)
class Track:
    """Points along a line.

    Attributes:
        fid: Feature of the line.
        crs: Coordinate system of the points.
        xs: East coordinates.
        ys: North coordinates.
        distance: True metres from the start of the line.
    """

    fid: int
    crs: CRS
    xs: Cells
    ys: Cells
    distance: Cells

    def in_crs(self, crs: CRS) -> tuple[Cells, Cells]:
        """Return the points in another coordinate system."""
        return move_points(self.crs, crs, self.xs, self.ys)

    def through(self, grid: Grid) -> Track:
        """Add the places where the line crosses the middle of a row or column.

        Heights between the centres of cells are interpolated, so ridges and walls are
        highest there, and lower at any other place. The points of the line must not be
        farther apart than the cells are wide.
        """
        positions = grid.positions(*self.in_crs(grid.crs))
        places = [np.arange(len(self.distance), dtype=float)]
        for position in positions:
            start, change = position[:-1] - 0.5, np.diff(position)
            with np.errstate(divide="ignore", invalid="ignore"):
                share = (np.maximum(np.floor(start), np.floor(start + change))) - start
                share = share / change
            inside = np.flatnonzero((share > 1e-6) & (share < 1 - 1e-6))
            places.append(inside + share[inside])
        every = np.unique(np.concatenate(places))
        known = places[0]
        return dataclasses.replace(
            self,
            xs=np.interp(every, known, self.xs),
            ys=np.interp(every, known, self.ys),
            distance=np.interp(every, known, self.distance),
        )


def move_points(source: CRS, target: CRS, xs: Cells, ys: Cells) -> tuple[Cells, Cells]:
    """Convert coordinates to another coordinate system.

    Points that it cannot show become infinite.
    """
    if source == target:
        return xs, ys
    try:
        moved = rasterio.warp.transform(source, target, xs, ys)
    except (CPLE_BaseError, RasterioError):
        # GDAL gives up if a single point does not fit.
        convert = pyproj.Transformer.from_crs(
            _projection(source), _projection(target), always_xy=True
        )
        moved = convert.transform(xs, ys)
    return np.asarray(moved[0], float), np.asarray(moved[1], float)


def move_edges(cells: Cells, source: Grid, target: Grid) -> Cells:
    """Mark the cells of another grid that hold an edge cell of a mask.

    Narrow shapes could get gaps, or vanish, if a mask was only resampled.

    Args:
        cells: The mask, on the source grid.
        source: Grid of the mask.
        target: Grid of the result.
    """
    wide = np.pad(cells, 1, constant_values=False)
    inner = wide[:-2, 1:-1] & wide[2:, 1:-1] & wide[1:-1, :-2] & wide[1:-1, 2:]
    rows, columns = np.nonzero(cells & ~inner)
    xs, ys = move_points(source.crs, target.crs, *source.centres(rows, columns))
    found = Points([], xs, ys, xs).cells(target)
    result = np.zeros((target.height, target.width), bool)
    result.ravel()[found[found >= 0]] = True
    return result


def _lengths(crs: CRS, xs: Cells, ys: Cells) -> Cells:
    """Return the metres between each point and the next, on the ellipsoid."""
    lon, lat = move_points(crs, CRS.from_epsg(4326), xs, ys)
    if not (np.isfinite(lon).all() and np.isfinite(lat).all()):
        raise ToolError("A line has points outside of its coordinate system")
    return np.asarray(_geod().inv(lon[:-1], lat[:-1], lon[1:], lat[1:])[2], float)


def read_tracks(
    ws: Workspace,
    context: RunContext,
    layer: Vector,
    step: float,
    *,
    straight: bool = False,
    limit: int = 100_000,
) -> list[Track]:
    """Return points along each line, about ``step`` metres apart or a little less.

    The corners of the lines are always included. Distances are measured on
    the ellipsoid.

    Args:
        ws: Where the layer is.
        context: For the log.
        layer: Layer with lines.
        step: Metres.
        straight: Go straight from the first to the last point of each line.
        limit: Most points for one line.

    Raises:
        ToolError: If there is no line, or one is too long.
    """
    tracks = []
    skipped = 0
    crs = layer_crs(layer)
    for shape in read_shapes(ws, layer, crs):
        parts = shape.geometry.get("coordinates")  # collections have none
        kind = shape.geometry["type"]
        if kind == "MultiLineString" and len(parts) == 1:
            parts = parts[0]
        elif kind != "LineString":
            skipped += 1
            continue
        corners = np.array(parts, float)
        if straight:
            corners = corners[[0, -1]]
        length = _lengths(crs, corners[:, 0], corners[:, 1])
        if not length.sum() > 0:
            skipped += 1
            continue
        pieces = np.maximum(1, np.ceil(length / step - 0.01)).astype(np.int64)
        if pieces.sum() > limit:
            raise ToolError(
                f"The line {shape.fid} needs more than {limit:,} points; choose a"
                " larger step"
            )
        index = np.repeat(np.arange(len(pieces)), pieces)
        share = np.concatenate([np.arange(n) / n for n in pieces])[:, None]
        points = corners[index] + (corners[index + 1] - corners[index]) * share
        points = np.concatenate([points, corners[-1:]])
        xs, ys = points[:, 0], points[:, 1]
        distance = np.concatenate([[0.0], np.cumsum(_lengths(crs, xs, ys))])
        tracks.append(Track(shape.fid, crs, xs, ys, distance))
    if skipped:
        context.log(
            f"{skipped} features were left out: they are not single lines", "warning"
        )
    if not tracks:
        raise ToolError(f"{layer.name or 'The layer'} has no lines to use")
    return tracks


# --- files for the GDAL programs


def plain_band(
    ws: Workspace,
    context: RunContext,
    raster: Raster,
    band: int,
    *,
    metric: bool = False,
    factor: float = 1.0,
) -> tuple[Raster, Grid]:
    """Write one band as decimal numbers, for programs that need a simple file.

    Args:
        ws: Where to store it.
        context: For the log.
        raster: The raster.
        band: Number of the band.
        metric: Convert it to a system in true metres, if it is not in one.
        factor: Multiply the values by this.
    """
    with open_raster(raster) as reader:
        reader.check_band(band)
        grid = metric_grid(reader.grid, context) if metric else reader.grid
    with open_raster(raster, grid, "bilinear") as reader:
        if reader.colormap:
            raise ToolError(f"{reader.name} holds classes, not heights or amounts")

        def read(window: Window) -> Cells:
            return reader.read(band, window) * factor

        layout = Layout("float32", -32767.0)
        return write(ws, context, grid, layout, read, name=raster.name), grid
