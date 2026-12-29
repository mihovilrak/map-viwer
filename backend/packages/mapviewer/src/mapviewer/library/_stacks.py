"""Helpers for tools that calculate cell by cell with bands or several rasters.

Everything is read and written in blocks of at most :data:`BLOCK` cells on each
side; the result never depends on them.
"""

from __future__ import annotations

import contextlib
import dataclasses
import re
from collections.abc import Callable, Generator, Sequence
from datetime import date

import numpy as np
from rasterio.crs import CRS

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.errors import ToolError
from mapviewer.library import _systems as systems
from mapviewer.library._fields import random_seed
from mapviewer.library._raster import (
    Grid,
    Layout,
    Reader,
    named,
    open_all,
    open_raster,
    write,
)
from mapviewer.library._raster_math import Cells, Window, parse_number, split_list
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port

BLOCK = 2048
"""Most cells on each side of a block."""
_MEMORY = 24_000_000
"""Values to hold at the same time when many bands are combined."""

RASTER = Port("raster", "raster", help="Raster to process")
RESULT = Port("result", "raster")
SERIES_BAND = Param(
    "band",
    "integer",
    1,
    minimum=1,
    help="Band to use of each raster. If there is only one raster, all of its bands"
    " are used, one after the other",
)
SKIP_EMPTY = Param(
    "skip_empty",
    "boolean",
    True,
    help="Use the rasters that have data at a cell; otherwise the result is empty as"
    " soon as one raster is",
)
TIMES = Param(
    "times",
    "text",
    "",
    help="Time of each raster, with commas between: numbers such as 2018, 2020.5 or"
    " dates such as 2024-06-30. If empty, 1, 2, 3 and so on",
)


def random_numbers(context: RunContext, seed: int | None) -> np.random.Generator:
    """Return a source of random numbers; the log has the seed if none is given."""
    seed = random_seed(context, seed)
    return np.random.default_rng([abs(seed), int(seed < 0)])


def block_size(count: int) -> int:
    """Return a block size for tools that hold ``count`` values for each cell."""
    size = BLOCK
    while size > 64 and count * size * size > _MEMORY:
        size //= 2
    return size


def warn_of_classes(reader: Reader, context: RunContext) -> None:
    """Say so if the numbers of classes are used like amounts."""
    if reader.colormap:
        context.log(
            f"{reader.name} holds classes; their numbers are treated as amounts",
            "warning",
        )


def change_bands(
    context: RunContext,
    raster: Raster,
    what: str,
    function: Callable[[Cells], Cells],
    layout: Callable[[Reader], Layout] | None = None,
) -> Raster:
    """Calculate all bands of a raster anew, cell by cell.

    Args:
        context: The run.
        raster: The input.
        what: What was done, for the name of the result.
        function: Gets decimal numbers of 64 bit by row and column, and returns as
            many; NaN is empty.
        layout: How to store the result; decimal numbers if not given.
    """
    with open_raster(raster) as reader:
        warn_of_classes(reader, context)
        chosen = (
            layout(reader)
            if layout is not None
            else Layout(str(reader.float_type), descriptions=reader.descriptions)
        )

        def part(window: Window) -> Cells:
            return np.stack(
                [
                    function(reader.read(band, window).astype(np.float64))
                    for band in reader.bands
                ]
            )

        return write(
            Workspace.of(context),
            context,
            reader.grid,
            chosen,
            part,
            name=named(raster, what),
            size=block_size(2 * len(reader.bands)),
        )


@dataclasses.dataclass(slots=True, frozen=True)
class Series:
    """Bands that belong together, such as one for each date, on the same cells.

    Attributes:
        layers: The raster and band of each.
        names: Their names for the user.
    """

    layers: list[tuple[Reader, int]]
    names: list[str]

    @property
    def grid(self) -> Grid:
        """The cells."""
        return self.layers[0][0].grid

    @property
    def dtype(self) -> str:
        """Type of decimal numbers that holds the values of all."""
        return str(np.result_type(*(reader.float_type for reader, _ in self.layers)))

    def __len__(self) -> int:
        """Return how many there are."""
        return len(self.layers)

    def read(self, window: Window) -> Cells:
        """Return the values by layer, row and column, with NaN where empty."""
        dtype = np.dtype(self.dtype)
        return np.stack(
            [reader.read(band, window).astype(dtype) for reader, band in self.layers]
        )


@contextlib.contextmanager
def open_series(
    rasters: Sequence[Raster],
    band: int,
    context: RunContext,
    resampling: str = "nearest",
    grid: Grid | None = None,
    *,
    least: int = 2,
) -> Generator[Series]:
    """Open rasters as a series: one band of each, or all bands of a single one.

    Args:
        rasters: The first one sets the cells, unless a grid is given.
        band: Number of the band.
        context: For the log.
        resampling: How to read rasters with other cells.
        grid: Cells to use.
        least: How many are needed.

    Raises:
        ToolError: If there are fewer.
    """
    with open_all(rasters, context, resampling, grid) as readers:
        if len(readers) == 1 and len(readers[0].bands) > 1:
            reader = readers[0]
            series = Series(
                [(reader, number) for number in reader.bands],
                [
                    text or f"{reader.name} {number}"
                    for number, text in zip(
                        reader.bands, reader.descriptions, strict=True
                    )
                ],
            )
        else:
            series = Series(
                [(reader, reader.check_band(band)) for reader in readers],
                [reader.name for reader in readers],
            )
        if len(series) < least:
            raise ToolError(
                f"At least {least} rasters are needed, or one raster with several bands"
            )
        yield series


def places_on_earth(crs: CRS, xs: Cells, ys: Cells, near: float) -> tuple[Cells, Cells]:
    """Return longitude and latitude; NaN where the system shows no place on the earth.

    Many projections return numbers for points outside of their map, which belong to
    another place. So the results are converted back and compared.

    Args:
        crs: System of the coordinates.
        xs: East coordinates.
        ys: North coordinates.
        near: Largest difference after converting back.
    """
    system = systems.read_system(crs.to_epsg() or crs.to_wkt())
    lon, lat = systems.to_degrees(system, xs, ys)
    if not system.is_geographic:
        back_x, back_y = systems.move(systems.WGS84, system, lon, lat)
        with np.errstate(invalid="ignore"):
            good = np.hypot(back_x - xs, back_y - ys) <= near
        lon, lat = np.where(good, lon, np.nan), np.where(good, lat, np.nan)
    return lon, lat


def parse_times(text: str, count: int) -> tuple[Cells, str]:
    """Read the times of the rasters in a series.

    Args:
        text: Numbers or dates; empty for 1, 2, 3...
        count: Number of rasters.

    Returns:
        The times; dates become years with decimals. And their unit.

    Raises:
        ToolError: If they cannot be read, or do not fit the rasters.
    """
    parts = split_list(text)
    if not parts:
        return np.arange(1.0, count + 1), "step"
    if len(parts) != count:
        raise ToolError(f"times: {len(parts)} were entered for {count} rasters")
    if any(re.search(r"\d-", part) for part in parts):
        days = []
        for part in parts:
            try:
                days.append(date.fromisoformat(part).toordinal())
            except ValueError:
                raise ToolError(
                    f'times: "{part}" is not a date such as 2024-06-30; use either'
                    " numbers or dates for all rasters"
                ) from None
        return np.array(days) / 365.2425, "year"
    return np.array([parse_number(part, "times") for part in parts]), "unit of time"
