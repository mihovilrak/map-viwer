"""Image processing: shapes in masks and images (mathematical morphology)."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.errors import ToolError
from mapviewer.library._images import (
    MASK,
    RASTER,
    RESULT,
    check_amounts,
    components,
    extreme,
    like_amounts,
    like_input,
    opencv,
    radius_param,
    read_bands,
    read_mask,
    trim,
    write_blocks,
    write_whole,
)
from mapviewer.library._raster import (
    BAND,
    YES_NO,
    named,
    open_raster,
    write_array,
)
from mapviewer.library._raster_math import Cells, Window, footprint
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, tools

RADIUS = radius_param(25)
SHAPE = Param(
    "shape",
    "choice",
    "square",
    choices=("square", "circle", "cross"),
    help="Shape of the window; a circle keeps round corners round",
)
DIAGONAL = Param(
    "diagonal",
    "boolean",
    True,
    help="Cells that touch only at a corner belong to the same object",
)


def window_of(radius: int, shape: str) -> Cells:
    """Return which cells belong to a window, as 0 and 1."""
    steps = np.abs(np.arange(-radius, radius + 1))
    if shape == "cross":
        return ((steps[:, None] == 0) | (steps == 0)).astype(np.uint8)
    halves = np.array(footprint(radius, shape))
    return (steps <= halves[:, None]).astype(np.uint8)


def _apply(
    context: RunContext,
    raster: Raster,
    radius: int,
    shape: str,
    what: str,
    function: Callable[[Cells, Cells], Cells],
    *,
    passes: int = 1,
    amounts: bool = False,
) -> Raster:
    """Apply a function that gets the cells of all bands and the window.

    Args:
        context: The run.
        raster: The image.
        radius: Size of the window.
        shape: Its shape.
        what: What was done, for the name.
        function: Returns the new cells.
        passes: How often it uses the window, one after the other.
        amounts: Whether the results are differences between values.
    """
    window_cells = window_of(radius, shape)
    reach = radius * passes
    with open_raster(raster) as reader:
        if amounts:
            check_amounts(reader)
            layout = like_amounts(reader, reader.descriptions)
        else:
            layout = like_input(reader, context)

        def part(window: Window) -> Cells:
            cells = read_bands(reader, reader.bands, window, reach)
            with opencv():
                return trim(function(cells, window_cells), reach)

        return write_blocks(context, raster, reader, layout, what, part)


def _open(cells: Cells, window: Cells) -> Cells:
    return extreme(extreme(cells, window, highest=False), window, highest=True)


def _close(cells: Cells, window: Cells) -> Cells:
    return extreme(extreme(cells, window, highest=True), window, highest=False)


@tools.tool(
    "erode",
    "Erode",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[RADIUS, SHAPE],
)
def erode(context: RunContext, raster: Raster, radius: int, shape: str) -> Raster:
    """Shrink bright areas: each cell becomes the lowest value in the window around it.

    In a mask, the objects lose cells on all sides, and thin ones vanish. All bands are
    processed, and the type of the cells stays.

    Empty cells do not count and stay empty. If the background of a mask is empty, fill
    it with 0 first ("Fill nodata with constant"); otherwise nothing changes.
    """
    return _apply(
        context,
        raster,
        radius,
        shape,
        "eroded",
        lambda cells, window: extreme(cells, window, highest=False),
    )


@tools.tool(
    "dilate",
    "Dilate",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[RADIUS, SHAPE],
)
def dilate(context: RunContext, raster: Raster, radius: int, shape: str) -> Raster:
    """Grow bright areas: each cell becomes the highest value in the window around it.

    In a mask, the objects gain cells on all sides, and near ones grow together. All
    bands are processed, and the type of the cells stays.

    Empty cells do not count and stay empty. If the background of a mask is empty, fill
    it with 0 first ("Fill nodata with constant"); otherwise nothing changes.
    """
    return _apply(
        context,
        raster,
        radius,
        shape,
        "dilated",
        lambda cells, window: extreme(cells, window, highest=True),
    )


@tools.tool(
    "open",
    "Open",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[RADIUS, SHAPE],
)
def open_(context: RunContext, raster: Raster, radius: int, shape: str) -> Raster:
    """Remove bright spots and lines that are narrower than the window.

    The image is eroded and then dilated with the same window, so that larger objects
    keep their size. All bands are processed, and the type of the cells stays. Empty
    cells do not count and stay empty.
    """
    return _apply(context, raster, radius, shape, "opened", _open, passes=2)


@tools.tool(
    "close",
    "Close",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[RADIUS, SHAPE],
)
def close(context: RunContext, raster: Raster, radius: int, shape: str) -> Raster:
    """Fill dark gaps and lines that are narrower than the window.

    The image is dilated and then eroded with the same window, so that objects keep
    their size but grow together over small gaps. All bands are processed, and the type
    of the cells stays. Empty cells do not count and stay empty.
    """
    return _apply(context, raster, radius, shape, "closed", _close, passes=2)


@tools.tool(
    "morphological_gradient",
    "Morphological gradient",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[RADIUS, SHAPE],
)
def morphological_gradient(
    context: RunContext, raster: Raster, radius: int, shape: str
) -> Raster:
    """Show the outlines of shapes: the difference between dilated and eroded image.

    The result is 0 where all values in the window are equal. All bands are processed.
    Whole numbers without a sign keep their type unless there are empty cells; otherwise
    the result has decimal numbers. Empty cells do not count and stay empty.
    """
    return _apply(
        context,
        raster,
        radius,
        shape,
        "outlines",
        lambda cells, window: (
            extreme(cells, window, highest=True) - extreme(cells, window, highest=False)
        ),
        amounts=True,
    )


@tools.tool(
    "top_hat",
    "Top hat",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[radius_param(25, 5), SHAPE],
)
def top_hat(context: RunContext, raster: Raster, radius: int, shape: str) -> Raster:
    """Show bright details that are narrower than the window, without the background.

    The result is the difference between the image and the opened image: 0 in even
    areas, and as much as a spot or line is brighter than its surroundings. This also
    removes uneven light. All bands are processed.

    Whole numbers without a sign keep their type unless there are empty cells;
    otherwise the result has decimal numbers. Empty cells do not count and stay empty.
    """
    return _apply(
        context,
        raster,
        radius,
        shape,
        "bright details",
        lambda cells, window: cells - _open(cells, window),
        passes=2,
        amounts=True,
    )


@tools.tool(
    "black_hat",
    "Black hat",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[radius_param(25, 5), SHAPE],
)
def black_hat(context: RunContext, raster: Raster, radius: int, shape: str) -> Raster:
    """Show dark details that are narrower than the window, without the background.

    The result is the difference between the closed image and the image: 0 in even
    areas, and as much as a spot or line is darker than its surroundings. All bands are
    processed.

    Whole numbers without a sign keep their type unless there are empty cells; otherwise
    the result has decimal numbers. Empty cells do not count and stay empty.
    """
    return _apply(
        context,
        raster,
        radius,
        shape,
        "dark details",
        lambda cells, window: _close(cells, window) - cells,
        passes=2,
        amounts=True,
    )


# --- masks


@tools.tool(
    "fill_mask_holes",
    "Fill mask holes",
    inputs=[MASK],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "largest",
            "integer",
            None,
            minimum=1,
            help="Only fill holes with at most this many cells; all if empty",
        ),
        Param(
            "diagonal",
            "boolean",
            True,
            help="Object cells that touch only at a corner close a hole",
        ),
    ],
)
def fill_mask_holes(
    context: RunContext,
    raster: Raster,
    band: int,
    largest: int | None,
    diagonal: bool,
) -> Raster:
    """Fill the holes in the objects of a mask.

    Cells with another value than 0 are objects. A hole is an area without objects that
    does not reach the edge of the raster. The result is 1 for objects and filled holes,
    and 0 for the rest.

    Empty cells count as background: they are filled if they are in a hole, and stay
    empty outside.
    """
    with open_raster(raster) as reader:
        objects, valid = read_mask(reader, band)
        labels, boxes = components(~objects, not diagonal)
        height, width = objects.shape
        left, top, wide, high, cells = boxes.T
        hole = (left > 0) & (top > 0) & (left + wide < width) & (top + high < height)
        if largest is not None:
            hole &= cells <= largest
        filled = np.concatenate([[False], hole])[labels]
        context.log(
            f"{np.count_nonzero(hole):,} holes with {np.count_nonzero(filled):,} cells"
            " were filled"
        )
        return write_whole(
            context,
            raster,
            reader,
            YES_NO,
            "filled",
            objects | filled,
            valid | filled,
        )


@tools.tool(
    "remove_small_objects",
    "Remove small objects",
    inputs=[MASK],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "smallest",
            "integer",
            10,
            minimum=2,
            help="Cells that an object needs to stay",
        ),
        DIAGONAL,
    ],
)
def remove_small_objects(
    context: RunContext, raster: Raster, band: int, smallest: int, diagonal: bool
) -> Raster:
    """Remove objects with fewer cells than a limit from a mask.

    An object is a group of connected cells with another value than 0; the values in it
    may differ. The cells of small objects become 0. All other cells keep their value.

    To merge small patches of classes with their neighbours, use "Remove small patches".
    """
    with open_raster(raster) as reader:
        objects, valid = read_mask(reader, band)
        labels, boxes = components(objects, diagonal)
        small = boxes[:, 4] < smallest
        removed = np.concatenate([[False], small])[labels]
        context.log(f"{np.count_nonzero(small):,} of {len(small):,} objects removed")
        layout = like_input(reader, context, [band])
        if layout.nodata == 0:
            # 0 means "no data" here.
            valid &= ~removed
        cells = np.where(removed, 0, reader.read_all(band))
        return write_array(
            Workspace.of(context),
            context,
            reader.grid,
            layout,
            (cells, valid),
            named(raster, "without small objects"),
        )


@tools.tool(
    "skeletonize",
    "Skeletonize",
    inputs=[MASK],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "method",
            "choice",
            "Zhang-Suen",
            choices=("Zhang-Suen", "Guo-Hall"),
            help="Guo-Hall gives thinner diagonal lines, but more short branches",
        ),
    ],
)
def skeletonize(context: RunContext, raster: Raster, band: int, method: str) -> Raster:
    """Reduce the objects of a mask to lines in their middle, one cell wide.

    Cells with another value than 0 are objects, such as roads or rivers. The result is
    1 on the lines and 0 elsewhere. Connected objects stay connected, and every object
    keeps at least one cell. Rough outlines give short branches: smooth the mask with
    "Open" or "Close" before.

    Empty cells count as background and stay empty.
    """
    kind = (
        cv2.ximgproc.THINNING_ZHANGSUEN
        if method == "Zhang-Suen"
        else cv2.ximgproc.THINNING_GUOHALL
    )
    with open_raster(raster) as reader:
        objects, valid = read_mask(reader, band)
        if not objects.any():
            raise ToolError("The mask has no objects: all cells are 0 or empty")
        # OpenCV leaves cells at the edge as they are.
        wide = np.pad(objects, 1).astype(np.uint8)
        with opencv():
            lines = cv2.ximgproc.thinning(wide * 255, thinningType=kind)
            depth = trim(cv2.distanceTransform(wide, cv2.DIST_L2, 3), 1)
        lines = trim(lines, 1) > 0
        context.progress(0.7)
        # Small squares vanish; their middle cell is put back.
        labels, boxes = components(objects, True)
        lost = np.ones(len(boxes) + 1, bool)
        lost[labels[lines]] = lost[0] = False
        rows, columns = np.nonzero(lost[labels])
        order = np.argsort(-depth[rows, columns], kind="stable")
        rows, columns = rows[order], columns[order]
        _, first = np.unique(labels[rows, columns], return_index=True)
        lines[rows[first], columns[first]] = True
        return write_whole(context, raster, reader, YES_NO, "skeleton", lines, valid)
