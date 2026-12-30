"""Heights as the terrain tools need them: in true metres, with all neighbours."""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Callable, Generator

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.errors import ToolError
from mapviewer.library._raster import (
    Grid,
    Layout,
    Reader,
    metric_grid,
    named,
    open_raster,
    write,
)
from mapviewer.library._raster_math import NEIGHBOURS, Cells, Window
from mapviewer.postgis import Workspace

LEVEL = 1e-6
"""Slopes below this, as a tangent, have no direction: they come from rounding."""


@dataclasses.dataclass(slots=True, frozen=True)
class Heights:
    """An open height model.

    Attributes:
        reader: The raster.
        band: Number of the band.
        factor: Turns the values into metres.
    """

    reader: Reader
    band: int
    factor: float

    @property
    def grid(self) -> Grid:
        """The cells."""
        return self.reader.grid

    def read(self, window: Window, pad: int = 0) -> Cells:
        """Return heights in metres, NaN where there are none."""
        return self.reader.read(self.band, window, pad).astype(np.float64) * self.factor

    def read_all(self) -> Cells:
        """Return all heights.

        Raises:
            ToolError: If there are none.
        """
        cells = self.read(self.grid.window)
        if np.isnan(cells).all():
            raise ToolError("The height model has no cells with data")
        return cells


@contextlib.contextmanager
def open_heights(
    context: RunContext,
    raster: Raster,
    band: int,
    *,
    factor: float = 1.0,
    metric: bool = True,
    grid: Grid | None = None,
    resampling: str = "bilinear",
) -> Generator[Heights]:
    """Open a height model.

    Args:
        context: For the log.
        raster: The raster.
        band: Number of the band.
        factor: Turns the values into metres.
        metric: Convert it to a system in true metres, if it is not in one.
        grid: Read it on these cells instead.
        resampling: How to do either. Straight lines between cells do not bend, so
            curvatures need ``cubic``.
    """
    with open_raster(raster) as reader:
        reader.check_band(band)
        if reader.colormap:
            raise ToolError(f"{reader.name} holds classes, not heights")
        if grid is None:
            grid = metric_grid(reader.grid, context) if metric else reader.grid
    with open_raster(raster, grid, resampling) as reader:
        yield Heights(reader, band, factor)


def terrain_filter(
    context: RunContext,
    raster: Raster,
    band: int,
    name: str,
    function: Callable[[Cells, float, float], Cells | tuple[Cells, Cells]],
    *,
    reach: int = 1,
    factor: float = 1.0,
    metric: bool = True,
    layout: Layout | None = None,
    size: int = 1024,
    resampling: str = "bilinear",
) -> Raster:
    """Calculate a raster from the surroundings of each cell, block by block.

    Args:
        context: The run.
        raster: The height model.
        band: Number of the band.
        name: What was done, for the name of the result.
        function: Gets heights with ``reach`` cells more on each side, and the width
            and height of a cell in metres. Returns the cells without this margin.
        reach: How far it looks, in cells.
        factor: Turns the values into metres.
        metric: Convert the raster to a system in true metres.
        layout: How to store the result.
        size: Cells on each side of a block.
        resampling: How to convert the raster.
    """
    with open_heights(
        context, raster, band, factor=factor, metric=metric, resampling=resampling
    ) as heights:
        dx, dy = heights.grid.size

        def part(window: Window) -> Cells | tuple[Cells, Cells]:
            return function(heights.read(window, pad=reach), dx, dy)

        return write(
            Workspace.of(context),
            context,
            heights.grid,
            layout or Layout(),
            part,
            name=named(raster, name),
            size=size,
        )


Around = dict[tuple[int, int], Cells]
"""Heights by row and column step from the centre, which is ``0, 0``."""


def around(cells: Cells) -> Around:
    """Return each cell and its 8 neighbours.

    A missing neighbour gets the height at which the slope goes on from the opposite
    side, so that a plane stays a plane up to the edge. If that is missing as well, it
    is as high as the centre.

    Args:
        cells: Heights with one more cell on each side.
    """
    centre = cells[1:-1, 1:-1]
    found: Around = {(0, 0): centre}
    # The four sides first: the corners need them.
    for down, right in sorted(NEIGHBOURS, key=lambda step: step[0] * step[1] != 0):
        near = _beside(cells, down, right)
        missing = np.isnan(near)
        if missing.any():
            other = _beside(cells, -down, -right)
            across = 2 * centre - other
            if down and right:
                corner = found[down, 0] + found[0, right] - centre
                across = np.where(np.isnan(other), corner, across)
            else:
                across = np.where(np.isnan(other), centre, across)
            near = np.where(missing, across, near)
        found[down, right] = near
    return found


def _beside(cells: Cells, down: int, right: int) -> Cells:
    rows, columns = cells.shape
    return cells[1 + down : rows - 1 + down, 1 + right : columns - 1 + right]


def gradient(near: Around, dx: float, dy: float) -> tuple[Cells, Cells]:
    """Return the rise to the east and to the north, after Horn (1981)."""
    east = _side(near, 1, 1) - _side(near, 1, -1)
    north = _side(near, 0, -1) - _side(near, 0, 1)
    return east / (8 * dx), north / (8 * dy)


def _side(near: Around, axis: int, step: int, middle: float = 2) -> Cells:
    """Add up three neighbours on one side."""
    if axis:
        return near[-1, step] + middle * near[0, step] + near[1, step]
    return near[step, -1] + middle * near[step, 0] + near[step, 1]


def second_derivatives(
    near: Around, dx: float, dy: float
) -> tuple[Cells, Cells, Cells, Cells, Cells]:
    """Fit a quadratic surface to 3 by 3 cells by least squares, after Evans (1980).

    Returns:
        The rise to the east and to the north, how these change to the east and to the
        north, and how the rise to the east changes to the north.
    """
    west, middle, east = (_side(near, 1, step, 1) for step in (-1, 0, 1))
    north, centre, south = (_side(near, 0, step, 1) for step in (-1, 0, 1))
    return (
        (east - west) / (6 * dx),
        (north - south) / (6 * dy),
        (east + west - 2 * middle) / (3 * dx * dx),
        (north + south - 2 * centre) / (3 * dy * dy),
        (near[-1, 1] + near[1, -1] - near[-1, -1] - near[1, 1]) / (4 * dx * dy),
    )
