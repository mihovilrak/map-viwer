"""Image processing: edges and other places where the brightness changes."""

from __future__ import annotations

import cv2
import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.errors import ToolError
from mapviewer.library._images import (
    RASTER,
    RESULT,
    change_filter,
    check_amounts,
    filter_band,
    gaussian_mean,
    gaussian_reach,
    opencv,
    read_whole,
    scale_of,
    surround,
    trim,
    write_whole,
)
from mapviewer.library._raster import BAND, YES_NO, Reader, open_raster
from mapviewer.library._raster_math import Cells
from mapviewer.tools import Param, tools

SOBEL = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
"""Change per cell to the east."""
SCHARR = np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]]) / 32
SMOOTHING = Param(
    "smoothing",
    "number",
    1,
    minimum=0,
    maximum=20,
    help="Blur the image first, so that noise gives no edges: standard deviation in"
    " cells, 0 for no blur",
)
WEAK = Param(
    "weak",
    "number",
    15,
    minimum=0,
    maximum=255,
    help="Edges at least this strong are kept if they continue a strong one",
)
STRONG = Param(
    "strong",
    "number",
    40,
    minimum=0,
    maximum=255,
    help="Strength from which on an edge is always found: the difference between both"
    " sides of a sharp edge, on a scale from 0 to 255",
)
OUTPUT = Param(
    "output",
    "choice",
    "strength",
    choices=("strength", "to the east", "to the north", "direction"),
    help="Strength of the change, the change in one direction, or the compass direction"
    " in degrees in which the values increase most",
)


def edges_of(
    context: RunContext,
    reader: Reader,
    band: int,
    weak: float,
    strong: float,
    smoothing: float,
) -> tuple[Cells, Cells]:
    """Find edges in a band (Canny's method).

    Returns:
        Which cells are on an edge, and which have data.
    """
    if weak > strong:
        raise ToolError("The limit for weak edges is above that for strong ones")
    check_amounts(reader)
    reader.check_band(band)
    cells, valid = read_whole(reader, [band])
    shades = scale_of(reader, [band], context).apply(cells[0])
    if smoothing > 0:
        reach = gaussian_reach(smoothing)
        shades = trim(gaussian_mean(surround(shades, reach), smoothing), reach)
    context.progress(0.3)
    wide = surround(shades, 1)
    # A step between two cells has the strength of its height. The factor keeps
    # fractions, as OpenCV takes whole numbers here.
    factor = 64
    with opencv():
        east, south = (
            np.rint(np.nan_to_num(trim(change_filter(wide, kernel), 1)) * 2 * factor)
            for kernel in (SOBEL, SOBEL.T)
        )
        found = cv2.Canny(
            east.astype(np.int16),
            south.astype(np.int16),
            # OpenCV wants more than the limit.
            max(0, weak * factor - 1),
            max(0, strong * factor - 1),
            L2gradient=True,
        )
    context.progress(0.6)
    return (found > 0) & valid, valid


@tools.tool(
    "canny_edges",
    "Canny edges",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[BAND, STRONG, WEAK, SMOOTHING],
)
def canny_edges(
    context: RunContext,
    raster: Raster,
    band: int,
    strong: float,
    weak: float,
    smoothing: float,
) -> Raster:
    """Find edges and draw them as connected lines, one cell wide.

    An edge is where the brightness changes most. The result is 1 on edges and 0
    elsewhere. Blurring makes edges weaker: use lower limits with it.

    The brightness of other types than 8 bit is first stretched from the lowest to the
    highest value to 0 to 255; the log has both. Empty cells stay empty, and there is no
    edge around them.
    """
    with open_raster(raster) as reader:
        found, valid = edges_of(context, reader, band, weak, strong, smoothing)
        context.log(f"{np.count_nonzero(found):,} cells are on edges")
        return write_whole(context, raster, reader, YES_NO, "edges", found, valid)


def _gradient(
    context: RunContext, raster: Raster, band: int, output: str, kernel: Cells
) -> Raster:
    def function(cells: Cells) -> Cells:
        if output == "to the east":
            return change_filter(cells, kernel)
        north = change_filter(cells, -kernel.T)
        if output == "to the north":
            return north
        east = change_filter(cells, kernel)
        if output == "strength":
            return np.hypot(east, north)
        largest = np.fmax.reduce(np.abs(cells), axis=None)
        flat = np.hypot(east, north) < 1e-9 * max(1.0, largest)
        return np.where(flat, np.nan, np.degrees(np.arctan2(east, north)) % 360)

    return filter_band(context, raster, band, 1, f"gradient {output}", function)


@tools.tool(
    "sobel_gradient",
    "Sobel gradient",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[BAND, OUTPUT],
)
def sobel_gradient(
    context: RunContext, raster: Raster, band: int, output: str
) -> Raster:
    """Measure how much the values change from cell to cell.

    The change is given per cell, in units of the values: 1 if each column is 1 higher
    than the one before. It is measured in the window of 3 by 3 cells, which also
    smooths a little.

    At the edge of the raster and beside empty cells, missing neighbours count as equal
    to the centre, so that the change is too small there. A direction is empty where
    nothing changes.
    """
    return _gradient(context, raster, band, output, SOBEL)


@tools.tool(
    "scharr_gradient",
    "Scharr gradient",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[BAND, OUTPUT],
)
def scharr_gradient(
    context: RunContext, raster: Raster, band: int, output: str
) -> Raster:
    """Measure how much the values change from cell to cell, with accurate directions.

    As "Sobel gradient", with weights that give nearly the same strength whatever way
    an edge runs. The change is given per cell, in units of the values.

    At the edge of the raster and beside empty cells, missing neighbours count as equal
    to the centre, so that the change is too small there. A direction is empty where
    nothing changes.
    """
    return _gradient(context, raster, band, output, SCHARR)


@tools.tool(
    "laplacian",
    "Laplacian",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "neighbours",
            "choice",
            "4",
            choices=("4", "8"),
            help="Compare with the 4 cells that share a side, or also with the 4 at the"
            " corners",
        ),
        Param(
            "smoothing",
            "number",
            0,
            minimum=0,
            maximum=20,
            help="Blur the image first against noise: standard deviation in cells, 0"
            " for no blur",
        ),
    ],
)
def laplacian(
    context: RunContext, raster: Raster, band: int, neighbours: str, smoothing: float
) -> Raster:
    """Show fine detail: the sum of the differences between a cell and its neighbours.

    The result is negative on bright spots and lines, positive on dark ones, and 0 in
    even areas and on even slopes. With smoothing, it shows larger spots (Laplacian of
    Gaussian).

    Missing neighbours at the edge of the raster and beside empty cells do not count.
    """
    corner = 1 if neighbours == "8" else 0
    kernel = np.array([[corner, 1, corner], [1, 0, 1], [corner, 1, corner]], float)

    def function(cells: Cells) -> Cells:
        if smoothing > 0:
            cells = gaussian_mean(cells, smoothing)
        return change_filter(cells, kernel)

    reach = 1 + (gaussian_reach(smoothing) if smoothing > 0 else 0)
    return filter_band(context, raster, band, reach, "Laplacian", function)


@tools.tool(
    "difference_of_gaussians",
    "Difference of Gaussians",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "small_sigma",
            "number",
            1,
            minimum=0,
            maximum=50,
            help="Detail smaller than this is left out: standard deviation of the"
            " weaker blur, in cells; 0 keeps the finest detail",
        ),
        Param(
            "large_sigma",
            "number",
            2,
            minimum=0.1,
            maximum=100,
            help="Shapes larger than this are left out: standard deviation of the"
            " stronger blur, in cells",
        ),
    ],
)
def difference_of_gaussians(
    context: RunContext,
    raster: Raster,
    band: int,
    small_sigma: float,
    large_sigma: float,
) -> Raster:
    """Show detail of one size: the difference between two blurred copies.

    The result is positive where a cell is brighter than its wider surroundings and
    negative where it is darker. Edges show as a change of sign. Empty cells do not
    count and stay empty.
    """
    if small_sigma >= large_sigma:
        raise ToolError("The large sigma must be above the small one")

    def function(cells: Cells) -> Cells:
        fine = gaussian_mean(cells, small_sigma) if small_sigma > 0 else cells
        return fine - gaussian_mean(cells, large_sigma)

    return filter_band(
        context, raster, band, gaussian_reach(large_sigma), "detail", function
    )
