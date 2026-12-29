"""Raster analysis: grow, shrink and clean the areas of classes."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np
from scipy import ndimage

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.errors import ToolError
from mapviewer.library._images import WHOLE, cell_metres
from mapviewer.library._raster import (
    BAND,
    Layout,
    Reader,
    keep_layout,
    named,
    open_all,
    open_raster,
    write,
    write_array,
)
from mapviewer.library._raster_math import Cells, Window, parse_numbers
from mapviewer.library._stacks import RASTER, RESULT, block_size
from mapviewer.library.raster_statistics import count_values
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

STEPS = Param(
    "cells",
    "integer",
    1,
    minimum=1,
    maximum=100,
    help="How far the border moves, in cells",
)
SHAPE = Param(
    "shape",
    "choice",
    "circle",
    choices=("circle", "square"),
    help="Circle: the distance in a straight line. Square: steps to the 8 neighbours,"
    " which keeps corners",
)


def class_store(
    reader: Reader, context: RunContext, band: int, *, gaps: bool = False
) -> Layout:
    """Choose how to store a band whose classes stay as they are, with its colours."""
    if reader.scaled:
        return Layout(str(reader.float_type))
    name = reader.descriptions[reader.bands.index(band)]
    layout = keep_layout([reader], context, gaps=gaps, descriptions=[name])
    return layout if band == 1 else dataclasses.replace(layout, colormap=None)


def grow(values: Cells, seeds: Cells, cells: int, square: bool) -> Cells:
    """Return for each cell the value of the nearest seed, NaN if it is too far away.

    If several seeds are equally near, the lowest value is taken, so that the result
    does not depend on the order of the cells.

    Args:
        values: The cells.
        seeds: Which of them grow.
        cells: Longest distance.
        square: Count steps to the 8 neighbours instead of straight distances.
    """
    result = np.where(seeds, values, np.nan).astype(np.float64)
    if not seeds.any() or seeds.all():
        return result
    if square:
        distance = ndimage.distance_transform_cdt(~seeds, metric="chessboard")
        most = cells
    else:
        distance = np.rint(ndimage.distance_transform_edt(~seeds) ** 2)
        most = cells * cells
    rows, columns = np.nonzero((distance > 0) & (distance <= most))
    level = distance[rows, columns].astype(np.int64)
    order = np.argsort(level, kind="stable")
    rows, columns, level = rows[order], columns[order], level[order]
    down, right = np.mgrid[-cells : cells + 1, -cells : cells + 1]
    size = np.maximum(abs(down), abs(right)) if square else down**2 + right**2
    padded = np.pad(
        np.where(seeds, values, np.inf).astype(np.float64),
        cells,
        constant_values=np.inf,
    )
    levels, starts = np.unique(level, return_index=True)
    for number, first, end in zip(
        levels.tolist(), starts, [*starts[1:], len(level)], strict=True
    ):
        row, column = rows[first:end] + cells, columns[first:end] + cells
        best = np.full(len(row), np.inf)
        for step in np.argwhere(size == number) - cells:
            np.minimum(best, padded[row + step[0], column + step[1]], out=best)
        result[rows[first:end], columns[first:end]] = best
    return result


def _chosen(context: RunContext, reader: Reader, band: int, text: str) -> Cells:
    """Read a list of classes, which have to occur."""
    wanted = np.unique(parse_numbers(text, "classes")).astype(reader.float_type)
    if not wanted.size:
        raise ToolError("classes: enter at least one value")
    known = count_values(context, reader, band)[0]
    missing = wanted[~np.isin(wanted, known)]
    if missing.size:
        raise ToolError(f"classes: no cell has the value {missing[0]:g}")
    if len(known) == len(wanted):
        context.log("All classes were chosen, so no border moves", "warning")
    return wanted


def _move_borders(
    context: RunContext,
    raster: Raster,
    band: int,
    classes: str,
    cells: int,
    shape: str,
    what: str,
    function: Callable[[Cells, Cells, Cells], tuple[Cells, Cells]],
    *,
    layout: Callable[[Reader], Layout] | None = None,
) -> Raster:
    """Let some cells grow over others.

    Args:
        context: The run.
        raster: The input.
        band: Number of the band.
        classes: The classes that the user chose.
        cells: How far borders move.
        shape: ``circle`` or ``square``.
        what: What was done, for the name of the result.
        function: Gets the values, which cells are of a chosen class, and which are
            empty; returns which cells grow and which can be covered.
        layout: How to store the result.
    """
    with open_raster(raster) as reader:
        reader.check_band(band)
        wanted = _chosen(context, reader, band, classes)
        store = (
            layout(reader) if layout is not None else class_store(reader, context, band)
        )

        def part(window: Window) -> Cells:
            values = reader.read(band, window, pad=cells)
            seeds, targets = function(values, np.isin(values, wanted), np.isnan(values))
            grown = grow(values, seeds, cells, shape == "square")
            result = np.where(targets & ~np.isnan(grown), grown, values)
            return result[cells:-cells, cells:-cells]

        return write(
            Workspace.of(context),
            context,
            reader.grid,
            store,
            part,
            name=named(raster, what),
            size=block_size(8),
        )


@tools.tool(
    "expand_regions",
    "Expand regions",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        Param("classes", "text", help="Values that grow, separated by commas"),
        STEPS,
        SHAPE,
        Param(
            "fill_empty",
            "boolean",
            False,
            help="Also grow into empty cells",
        ),
    ],
)
def expand_regions(
    context: RunContext,
    raster: Raster,
    band: int,
    classes: str,
    cells: int,
    shape: str,
    fill_empty: bool,
) -> Raster:
    """Let some classes grow over their neighbours by a number of cells.

    For example, widen rivers by two cells. Chosen classes do not cover each other.
    Where two of them reach a cell, the nearer one gets it, and the lower value if both
    are equally near.
    """

    def roles(values: Cells, chosen: Cells, empty: Cells) -> tuple[Cells, Cells]:
        return chosen, ~chosen & (fill_empty | ~empty)

    return _move_borders(
        context, raster, band, classes, cells, shape, "expanded", roles
    )


@tools.tool(
    "shrink_regions",
    "Shrink regions",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        Param("classes", "text", help="Values that shrink, separated by commas"),
        STEPS,
        SHAPE,
    ],
)
def shrink_regions(
    context: RunContext, raster: Raster, band: int, classes: str, cells: int, shape: str
) -> Raster:
    """Let some classes lose a number of cells on their borders to their neighbours.

    Narrow parts and small areas disappear. Each freed cell gets the class of the
    nearest cell that is not of a chosen class, and the lower value if several are
    equally near. Borders between two chosen classes, with empty cells and at the edge
    of the raster do not move.
    """

    def roles(values: Cells, chosen: Cells, empty: Cells) -> tuple[Cells, Cells]:
        return ~chosen & ~empty, chosen

    return _move_borders(context, raster, band, classes, cells, shape, "shrunk", roles)


@tools.tool(
    "nibble",
    "Nibble",
    inputs=[
        RASTER,
        Port("mask", "raster", help="Cells to replace are 0 or empty here"),
    ],
    outputs=[RESULT],
    params=[
        BAND,
        Param("mask_band", "integer", 1, minimum=1, help="Band of the mask, from 1"),
        Param(
            "fill_empty",
            "boolean",
            False,
            help="Also replace empty cells of the raster where the mask is 0 or empty",
        ),
    ],
)
def nibble(
    context: RunContext,
    raster: Raster,
    mask: Raster,
    band: int,
    mask_band: int,
    fill_empty: bool,
) -> Raster:
    """Replace the cells of a mask by the value of the nearest cell outside of it.

    For example, remove clouds or wrong classes and let the surroundings close the gap.
    Unlike "Fill nodata", nothing is interpolated, so it is made for classes. If several
    cells are equally near, any of them is used. If the cells of the mask differ, the
    nearest one is taken. At most 25 million cells.
    """
    with open_all([raster, mask], context) as (reader, other):
        reader.check_band(band)
        other.check_band(mask_band)
        reader.grid.limit(WHOLE)
        window = reader.grid.window
        data, valid = reader.raw(window, [band])
        values, known = data[0], valid[0]
        marks, marked = other.raw(window, [mask_band])
        replace = ~(marked[0] & (marks[0] != 0))
        context.progress(0.2)
        source = known & ~replace
        if not source.any():
            raise ToolError("No cell with data is left outside of the mask")
        targets = replace & (known | fill_empty)
        across, along = cell_metres(reader.grid)
        nearest = ndimage.distance_transform_edt(
            ~source,
            sampling=(along, across),
            return_distances=False,
            return_indices=True,
        )
        context.progress(0.7)
        result = np.where(targets, values[tuple(nearest)], values)
        context.log(f"{np.count_nonzero(targets):,} cells were replaced")
        name = reader.descriptions[reader.bands.index(band)]
        layout = keep_layout([reader], context, gaps=False, descriptions=[name])
        if band != 1 or len(reader.bands) > 1:
            place = reader.bands.index(band)
            scales, offsets = reader.scales
            layout = dataclasses.replace(
                layout,
                colormap=layout.colormap if band == 1 else None,
                scales=([scales[place]], [offsets[place]]) if reader.scaled else None,
            )
        return write_array(
            Workspace.of(context),
            context,
            reader.grid,
            layout,
            (result, known | targets),
            named(raster, "nibbled"),
        )


def smooth_borders(ranks: Cells) -> Cells:
    """Grow classes by one cell over those of lower rank, then shrink them again.

    Args:
        ranks: Whole numbers, 0 where empty; higher ones cover lower ones.

    Returns:
        The rank of the class of each cell. Cells within two of the border of the array
        are not reliable.
    """
    window = np.ones((3, 3), bool)

    def highest(cells: Cells) -> Cells:
        return ndimage.maximum_filter(cells, footprint=window, mode="constant", cval=0)

    empty = ranks == 0
    grown = np.where(empty, 0, highest(ranks))
    # Empty neighbours, and those outside of the raster, do not matter.
    top = int(grown.max()) + 1
    lowest = ndimage.minimum_filter(
        np.where(empty, top, grown), footprint=window, mode="constant", cval=top
    )
    inner = (lowest == grown) & (highest(grown) == grown)
    return np.where(inner | empty, grown, ranks)


@tools.tool(
    "boundary_clean",
    "Boundary clean",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "priority",
            "choice",
            "larger area",
            choices=("larger area", "smaller area", "higher value", "lower value"),
            help="Which of two neighbouring classes may cover the other",
        ),
        Param(
            "both_ways",
            "boolean",
            False,
            help="Do it again with the opposite priority, so that no class gains much",
        ),
    ],
)
def boundary_clean(
    context: RunContext, raster: Raster, band: int, priority: str, both_ways: bool
) -> Raster:
    """Smooth the borders between classes.

    Classes with priority first grow by one cell and then shrink by one. This closes
    narrow bays and gaps of up to two cells in them, and leaves straight borders where
    they were. Empty cells stay empty and have no influence.
    """
    with open_raster(raster) as reader:
        reader.check_band(band)
        known, _, areas = count_values(context, reader, band)
        order = {
            "larger area": np.lexsort((-known, areas)),
            "smaller area": np.lexsort((-known, -areas)),
            "higher value": np.arange(len(known)),
            "lower value": np.arange(len(known))[::-1],
        }[priority]
        rank = np.empty(len(known), np.int32)
        rank[order] = np.arange(1, len(known) + 1)
        by_rank = np.concatenate([[np.nan], known[order]])
        pad = 4 if both_ways else 2

        def part(window: Window) -> Cells:
            values = reader.read(band, window, pad=pad)
            empty = np.isnan(values)
            place = np.searchsorted(known, np.where(empty, known[0], values))
            ranks = np.where(empty, 0, rank[place])
            ranks = smooth_borders(ranks)
            if both_ways:
                opposite = np.where(empty, 0, len(known) + 1 - ranks)
                opposite = smooth_borders(opposite)
                ranks = np.where(empty, 0, len(known) + 1 - opposite)
            return by_rank[ranks[pad:-pad, pad:-pad]]

        return write(
            Workspace.of(context),
            context,
            reader.grid,
            class_store(reader, context, band),
            part,
            name=named(raster, "smooth borders"),
            size=block_size(5),
        )
