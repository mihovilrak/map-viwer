"""Raster analysis: moving windows, and groups of connected cells."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster, Table
from mapviewer.errors import ToolError
from mapviewer.library._raster import (
    BAND,
    IN_MEMORY,
    Layout,
    Reader,
    cell_areas,
    named,
    open_raster,
    store_table,
    write,
    write_array,
)
from mapviewer.library._raster_math import (
    Cells,
    Window,
    focal_extreme,
    focal_mean,
    focal_median,
    footprint,
    gaussian,
    gaussian_radius,
    label_regions,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

RASTER = Port("raster", "raster", help="Raster to process")
RESULT = Port("result", "raster")
SHAPE = Param(
    "shape",
    "choice",
    "square",
    choices=("square", "circle"),
    help="Shape of the window around each cell",
)
DIAGONAL = Param(
    "diagonal",
    "boolean",
    True,
    help="Cells that touch at a corner belong to the same group",
)


def _radius(maximum: int) -> Param:
    return Param(
        "radius",
        "integer",
        1,
        minimum=1,
        maximum=maximum,
        help="Cells on each side of the centre: 1 gives a window of 3 by 3 cells",
    )


def _filter(
    context: RunContext,
    raster: Raster,
    band: int,
    reach: int,
    name: str,
    function: Callable[[Cells], Cells],
) -> Raster:
    """Apply a function to blocks with some cells more on each side."""
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        reader.check_band(band)
        if reader.colormap:
            context.log(
                "The raster holds classes; their numbers are treated as amounts",
                "warning",
            )

        def part(window: Window) -> Cells:
            cells = function(reader.read(band, window, pad=reach))
            return cells[reach:-reach, reach:-reach]

        return write(
            ws,
            context,
            reader.grid,
            Layout(str(reader.float_type)),
            part,
            name=named(raster, name),
        )


@tools.tool(
    "focal_mean",
    "Focal mean",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[BAND, _radius(100), SHAPE],
)
def focal_mean_tool(
    context: RunContext, raster: Raster, band: int, radius: int, shape: str
) -> Raster:
    """Replace each cell by the mean of the window around it.

    Empty cells do not count and stay empty. At the edge of the raster, the window has
    fewer cells.
    """
    halves = footprint(radius, shape)
    return _filter(
        context, raster, band, radius, "mean", lambda cells: focal_mean(cells, halves)
    )


@tools.tool(
    "focal_median",
    "Focal median",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[BAND, _radius(10), SHAPE],
)
def focal_median_tool(
    context: RunContext, raster: Raster, band: int, radius: int, shape: str
) -> Raster:
    """Replace each cell by the median of the window around it.

    This removes single wrong cells and keeps edges sharper than the mean. Empty cells
    do not count and stay empty. Large windows are slow.
    """
    halves = footprint(radius, shape)
    return _filter(
        context,
        raster,
        band,
        radius,
        "median",
        lambda cells: focal_median(cells, halves),
    )


@tools.tool(
    "focal_minimum",
    "Focal minimum",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[BAND, _radius(100), SHAPE],
)
def focal_minimum(
    context: RunContext, raster: Raster, band: int, radius: int, shape: str
) -> Raster:
    """Replace each cell by the lowest value in the window around it.

    Empty cells do not count and stay empty.
    """
    halves = footprint(radius, shape)
    return _filter(
        context,
        raster,
        band,
        radius,
        "minimum",
        lambda cells: focal_extreme(cells, halves, highest=False),
    )


@tools.tool(
    "focal_maximum",
    "Focal maximum",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[BAND, _radius(100), SHAPE],
)
def focal_maximum(
    context: RunContext, raster: Raster, band: int, radius: int, shape: str
) -> Raster:
    """Replace each cell by the highest value in the window around it.

    Empty cells do not count and stay empty.
    """
    halves = footprint(radius, shape)
    return _filter(
        context,
        raster,
        band,
        radius,
        "maximum",
        lambda cells: focal_extreme(cells, halves, highest=True),
    )


@tools.tool(
    "gaussian_smoothing",
    "Gaussian smoothing",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "sigma",
            "number",
            1,
            minimum=0.1,
            maximum=100,
            help="Strength: standard deviation of the bell curve, in cells",
        ),
    ],
)
def gaussian_smoothing(
    context: RunContext, raster: Raster, band: int, sigma: float
) -> Raster:
    """Smooth a raster so that near cells count more than distant ones.

    The weights follow a bell curve and are used up to four times sigma. Empty cells do
    not count and stay empty.
    """
    return _filter(
        context,
        raster,
        band,
        gaussian_radius(sigma),
        "smoothed",
        lambda cells: gaussian(cells, sigma),
    )


# --- groups of cells


def _groups(
    context: RunContext, reader: Reader, band: int, diagonal: bool, skip_zero: bool
) -> tuple[Cells, Cells, int]:
    """Return the values of a band, and the number of the group of each cell."""
    reader.check_band(band)
    reader.grid.limit(IN_MEMORY)
    values = reader.read_all(band)
    context.progress(0.3)
    valid = ~np.isnan(values)
    if skip_zero:
        valid &= values != 0
    labels, count = label_regions(values, valid, diagonal)
    if not count:
        raise ToolError("The band has no cells to group")
    context.log(f"{count:,} groups")
    context.progress(0.7)
    return values, labels, count


SKIP_ZERO = Param("skip_zero", "boolean", True, help="Leave out cells with the value 0")


@tools.tool(
    "group_regions",
    "Group regions",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[BAND, DIAGONAL, SKIP_ZERO],
)
def group_regions(
    context: RunContext, raster: Raster, band: int, diagonal: bool, skip_zero: bool
) -> Raster:
    """Give each group of connected cells of equal value a number.

    The numbers start with 1 in the north-west. Made for classes: with decimal numbers
    nearly every cell would be a group of its own.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        _, labels, _ = _groups(context, reader, band, diagonal, skip_zero)
        return write_array(
            ws,
            context,
            reader.grid,
            Layout("int32", 0),
            (labels, labels > 0),
            named(raster, "groups"),
        )


@tools.tool(
    "patch_area",
    "Patch area",
    inputs=[RASTER],
    outputs=[Port("result", "table")],
    params=[BAND, DIAGONAL, SKIP_ZERO],
)
def patch_area(
    context: RunContext, raster: Raster, band: int, diagonal: bool, skip_zero: bool
) -> Table:
    """List the true area of each group of connected cells of equal value.

    The numbers of the patches are those of "Group regions" with the same settings. The
    area is in square metres.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        values, labels, count = _groups(context, reader, band, diagonal, skip_zero)
        if count > 1_000_000:
            raise ToolError(
                f"{count:,} patches are too many for a table; classify the raster or"
                " remove small patches first"
            )
        used = labels > 0
        rows = np.nonzero(used)[0]
        numbers = labels[used]
        cells = np.bincount(numbers, minlength=count + 1)[1:]
        areas = np.bincount(numbers, cell_areas(reader.grid)[rows], count + 1)[1:]
        value = np.zeros(count + 1)
        value[numbers] = values[used]
    columns: Sequence[list[float]] = [
        list(range(1, count + 1)),
        value[1:].tolist(),
        cells.tolist(),
        areas.tolist(),
    ]
    return store_table(
        ws,
        [
            ("patch", "integer"),
            ("value", "double precision"),
            ("cells", "bigint"),
            ("area", "double precision"),
        ],
        zip(*columns, strict=True),
        name=named(raster, "patches"),
    )
