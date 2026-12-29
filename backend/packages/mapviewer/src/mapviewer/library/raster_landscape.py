"""Raster analysis: measures of landscape patterns, as in FRAGSTATS."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pyproj
from rasterio.crs import CRS
from scipy import ndimage
from scipy.spatial import Delaunay, QhullError

from mapviewer.context import RunContext
from mapviewer.data import Raster, Table
from mapviewer.errors import ToolError
from mapviewer.library._raster import (
    BAND,
    IN_MEMORY,
    Field,
    Grid,
    Reader,
    cell_areas,
    is_metric,
    metric_grid,
    move_points,
    named,
    open_raster,
    store_table,
    write_array,
)
from mapviewer.library._raster_math import Cells, label_regions
from mapviewer.library._stacks import RASTER, RESULT, block_size
from mapviewer.library.raster_filters import DIAGONAL, SKIP_ZERO
from mapviewer.library.raster_regions import class_store
from mapviewer.library.raster_statistics import count_values
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

TABLE = Port("result", "table")
COUNT_BORDER = Param(
    "count_border",
    "boolean",
    False,
    help="Treat the edge of the raster and borders with empty cells as edges too",
)
_MOST_PATCHES = 1_000_000
_SIDES = ((0, 1), (1, 2), (0, 2))
_MOST_BORDER_CELLS = 1_000_000


def _classes(
    context: RunContext, reader: Reader, band: int, skip_zero: bool
) -> tuple[Cells, Cells, Cells]:
    """Return the classes of a band, their cells and true areas.

    Raises:
        ToolError: If there are no cells with data.
    """
    values, cells, areas = count_values(context, reader, band)
    if skip_zero:
        used = values != 0
        values, cells, areas = values[used], cells[used], areas[used]
    if not len(values):
        raise ToolError("The band has no cells with data other than 0")
    return values, cells, areas


def _store(
    context: RunContext,
    raster: Raster,
    what: str,
    fields: Sequence[Field],
    rows: Sequence[Sequence[Any]],
) -> Table:
    return store_table(Workspace.of(context), fields, rows, name=named(raster, what))


# --- patches


@tools.tool(
    "patch_density",
    "Patch density",
    inputs=[RASTER],
    outputs=[TABLE],
    params=[BAND, DIAGONAL, SKIP_ZERO],
)
def patch_density(
    context: RunContext, raster: Raster, band: int, diagonal: bool, skip_zero: bool
) -> Table:
    """Show how strongly a landscape is divided into patches, for each class.

    A patch is a group of connected cells of the same class. There is a row for each
    class, and a last one without a value for the whole landscape, which are all cells
    that count. The fields are:

    - patches: their number
    - area: true area in square metres
    - patch_density: patches per 100 hectares of the whole landscape
    - mean_patch_area: in square metres
    - largest_patch_percent: share of the largest patch in the whole landscape

    These are NP, CA, PD, AREA_MN and LPI in FRAGSTATS. At most 50 million cells.
    """
    with open_raster(raster) as reader:
        classes, _, areas = _classes(context, reader, band, skip_zero)
        reader.grid.limit(IN_MEMORY)
        values = reader.read_all(band)
        valid = ~np.isnan(values)
        if skip_zero:
            valid &= values != 0
        context.progress(0.3)
        labels, count = label_regions(values, valid, diagonal)
        context.progress(0.7)
        numbers = labels[valid] - 1
        size = np.bincount(
            numbers, cell_areas(reader.grid)[np.nonzero(valid)[0]], count
        )
        value = np.zeros(count, values.dtype)
        value[numbers] = values[valid]
    place = np.searchsorted(classes, value)
    patches = np.bincount(place, minlength=len(classes))
    largest = np.zeros(len(classes))
    np.maximum.at(largest, place, size)
    whole = float(areas.sum())
    rows = [
        (value, number, area, number / whole * 1e6, area / number, 100 * most / whole)
        for value, number, area, most in zip(
            [*classes.tolist(), None],
            [*patches.tolist(), count],
            [*areas.tolist(), whole],
            [*largest.tolist(), float(largest.max())],
            strict=True,
        )
    ]
    return _store(
        context,
        raster,
        "patch density",
        [
            ("value", "double precision"),
            ("patches", "integer"),
            ("area", "double precision"),
            ("patch_density", "double precision"),
            ("mean_patch_area", "double precision"),
            ("largest_patch_percent", "double precision"),
        ],
        rows,
    )


# --- edges


def side_lengths(grid: Grid) -> tuple[Cells, Cells]:
    """Return the true metres of the sides of the cells.

    Returns:
        The width of a cell along each line between rows, from the north, one more than
        there are rows; and the height of the cells in each row.
    """
    dx, dy = grid.size
    if is_metric(grid.crs):
        return np.full(grid.height + 1, dx), np.full(grid.height, dy)
    west, _, east, north = grid.bounds
    ys = north - np.arange(grid.height + 1) * dy
    middle = np.full(ys.shape, (west + east) / 2)
    points = [
        move_points(grid.crs, CRS.from_epsg(4326), xs, ys)
        for xs in (middle - dx / 2, middle + dx / 2, middle)
    ]
    geod = pyproj.Geod(ellps="WGS84")
    width = geod.inv(*points[0], *points[1])[2]
    lon, lat = points[2]
    height = geod.inv(lon[:-1], lat[:-1], lon[1:], lat[1:])[2]
    return np.asarray(width, float), np.asarray(height, float)


@tools.tool(
    "edge_density",
    "Edge density",
    inputs=[RASTER],
    outputs=[TABLE],
    params=[BAND, COUNT_BORDER, SKIP_ZERO],
)
def edge_density(
    context: RunContext, raster: Raster, band: int, count_border: bool, skip_zero: bool
) -> Table:
    """Measure how long the borders between classes are.

    There is a row for each class, and a last one without a value for the whole
    landscape, in which each border counts once. The fields are:

    - area: true area in square metres
    - edge: length of all borders with other classes in metres
    - edge_density: metres of edge per hectare of the whole landscape

    These are CA, TE and ED in FRAGSTATS. Borders follow the sides of the cells, so
    slanting ones are up to 41 percent too long, and smaller cells give longer edges:
    compare only rasters with the same cell size.
    """
    with open_raster(raster) as reader:
        classes, _, areas = _classes(context, reader, band, skip_zero)
        grid = reader.grid
        across, along = side_lengths(grid)
        edges = np.zeros(len(classes) + 1)
        total = 0.0

        def add(first: Cells, second: Cells, length: Cells) -> None:
            """Add the borders between two arrays of neighbours."""
            nonlocal total
            differ = first != second
            if not count_border:
                differ &= (first > 0) & (second > 0)
            lengths = np.broadcast_to(length, differ.shape)[differ]
            total += float(lengths.sum())
            for side in (first[differ], second[differ]):
                edges[:] += np.bincount(side, lengths, len(edges))

        for window in reader.blocks(block_size(6)):
            context.progress(window[0] / grid.height)
            values = reader.read(band, window, pad=1)
            empty = np.isnan(values)
            if skip_zero:
                empty |= values == 0
            place = np.searchsorted(classes, np.where(empty, classes[0], values))
            # 0 is empty or outside; the first class is 1.
            code = np.where(empty, 0, place + 1)
            top, bottom, left, right = window
            # Each cell has the borders on its north and west side. The last row and
            # column of the raster also have those to the outside.
            rows = slice(1, bottom - top + 1 + (bottom == grid.height))
            columns = slice(1, right - left + 1 + (right == grid.width))
            inner_rows, inner_columns = slice(1, -1), slice(1, -1)
            north = np.arange(top, top + rows.stop - 1)
            add(
                code[slice(0, rows.stop - 1), inner_columns],
                code[rows, inner_columns],
                across[north][:, None],
            )
            add(
                code[inner_rows, slice(0, columns.stop - 1)],
                code[inner_rows, columns],
                along[top:bottom][:, None],
            )
    whole = float(areas.sum())
    rows = [
        (value, area, edge, edge / whole * 1e4)
        for value, area, edge in zip(
            [*classes.tolist(), None],
            [*areas.tolist(), whole],
            [*edges[1:].tolist(), total],
            strict=True,
        )
    ]
    return _store(
        context,
        raster,
        "edge density",
        [
            ("value", "double precision"),
            ("area", "double precision"),
            ("edge", "double precision"),
            ("edge_density", "double precision"),
        ],
        rows,
    )


# --- diversity


def diversity(areas: Sequence[float]) -> dict[str, float]:
    """Return the measures of diversity for the areas of classes."""
    share = np.asarray(areas, float)
    share = share / share.sum()
    share = share[share > 0]
    count = len(share)
    shannon = float(-(share * np.log(share)).sum()) + 0.0
    simpson = max(0.0, 1 - float((share**2).sum()))
    if count == 1:
        shannon = simpson = 0.0
    return {
        "classes": count,
        "shannon_diversity": shannon,
        "shannon_evenness": shannon / float(np.log(count)) if count > 1 else 0.0,
        "simpson_diversity": simpson,
        "simpson_evenness": simpson / (1 - 1 / count) if count > 1 else 0.0,
    }


@tools.tool(
    "landscape_diversity",
    "Landscape diversity",
    inputs=[RASTER],
    outputs=[TABLE],
    params=[BAND, SKIP_ZERO],
)
def landscape_diversity(
    context: RunContext, raster: Raster, band: int, skip_zero: bool
) -> Table:
    """Measure how diverse a landscape is, from the share of each class in its area.

    The table has one row with these fields:

    - classes: number of different classes
    - shannon_diversity: 0 for one class; grows with the number of classes and with how
      evenly they share the area
    - shannon_evenness: the same divided by its highest possible value, from 0 to 1
    - simpson_diversity: probability that two random places have different classes
    - simpson_evenness: the same divided by its highest possible value
    - area: true area in square metres

    These are PR, SHDI, SHEI, SIDI and SIEI in FRAGSTATS.
    """
    with open_raster(raster) as reader:
        _, _, areas = _classes(context, reader, band, skip_zero)
    found = diversity(areas.tolist())
    fields: list[Field] = [
        (name, "integer" if name == "classes" else "double precision") for name in found
    ]
    return _store(
        context,
        raster,
        "diversity",
        [*fields, ("area", "double precision")],
        [(*found.values(), float(areas.sum()))],
    )


# --- core


def core_cells(
    codes: Cells, count: int, depth: float, size: tuple[float, float], border: bool
) -> Cells:
    """Return which cells are further than a distance from other classes.

    Args:
        codes: Number of the class of each cell from 1; 0 is empty.
        count: Number of classes.
        depth: The distance, between the centres of cells.
        size: Height and width of a cell.
        border: Treat empty cells and those outside of the array as another class.
    """
    reach = [int(depth / side) + 1 for side in size]
    result = np.zeros(codes.shape, bool)
    for code, area in enumerate(ndimage.find_objects(codes, count), 1):
        if area is None:
            continue
        around = tuple(
            slice(max(0, part.start - more), part.stop + more)
            for part, more in zip(area, reach, strict=True)
        )
        near = codes[around]
        same = near == code
        # Outside of the array is one line of cells that belong to it or not.
        inside = same if border else same | (near == 0)
        inside = np.pad(inside, 1, constant_values=not border)
        if inside.all():
            result[around] |= same
            continue
        distance = ndimage.distance_transform_edt(inside, sampling=size)[1:-1, 1:-1]
        result[around] |= same & (distance > depth * (1 + 1e-9))
    return result


@tools.tool(
    "core_area",
    "Core area",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "depth",
            "number",
            100,
            minimum=0,
            help="How far edges have an influence, in metres",
        ),
        COUNT_BORDER,
        SKIP_ZERO,
    ],
)
def core_area(
    context: RunContext,
    raster: Raster,
    band: int,
    depth: float,
    count_border: bool,
    skip_zero: bool,
) -> Raster:
    """Keep only cells that are far enough from other classes; the others become empty.

    Many plants and animals avoid the edges of a forest, for example. A cell belongs to
    the core if its centre is further than the depth from the centre of every cell with
    another class. The log has the core area of each class, for up to 20 classes.

    Rasters in degrees or Web Mercator are converted to the UTM zone in their middle. At
    most 50 million cells and 1,000 classes.
    """
    with open_raster(raster) as reader:
        reader.check_band(band)
        grid = metric_grid(reader.grid, context)
        grid.limit(IN_MEMORY)
    with open_raster(raster, grid) as reader:
        classes, _, areas = _classes(context, reader, band, skip_zero)
        if len(classes) > 1000:
            raise ToolError(
                f"The band has {len(classes):,} different values, more than 1,000;"
                ' classify it first, for example with "Reclassify by table"'
            )
        values = reader.read_all(band)
        empty = np.isnan(values)
        if skip_zero:
            empty |= values == 0
        place = np.searchsorted(classes, np.where(empty, classes[0], values))
        codes = np.where(empty, 0, place + 1).astype(np.int32)
        context.progress(0.3)
        dx, dy = grid.size
        core = core_cells(codes, len(classes), depth, (dy, dx), count_border)
        context.progress(0.8)
        cells = np.bincount(codes[core], minlength=len(classes) + 1)[1:]
        if not cells.any():
            context.log("No cell is so far from the edges", "warning")
        for value, number, area in list(
            zip(classes.tolist(), cells.tolist(), areas.tolist(), strict=True)
        )[:20]:
            context.log(
                f"Class {value:g}: {number * dx * dy / 1e4:.4g} of {area / 1e4:.4g}"
                " hectares are core"
            )
        return write_array(
            Workspace.of(context),
            context,
            grid,
            class_store(reader, context, band, gaps=True),
            (np.where(core, values, 0), core),
            named(raster, "core"),
        )


# --- distances between patches


def nearest_groups(xs: Cells, ys: Cells, groups: Cells) -> tuple[Cells, Cells, Cells]:
    """Find short connections between groups of points.

    The edges of a Delaunay triangulation hold the shortest connection of each group to
    any other, and a minimum spanning tree of all points.

    Args:
        xs: East coordinates in metres.
        ys: North coordinates.
        groups: Number of the group of each point.

    Returns:
        The two groups of each connection, and its length.
    """
    points = np.column_stack([xs, ys])
    points = points - points.mean(axis=0)
    try:
        if len(points) < 4:
            raise QhullError
        triangles = Delaunay(points).simplices
        pairs = np.concatenate([triangles[:, [a, b]] for a, b in _SIDES])
    except QhullError:
        # All points are on a line: neighbours along it are enough.
        spread = np.ptp(points, axis=0)
        order = np.lexsort((points[:, 1], points[:, 0]))
        if spread[1] > spread[0]:
            order = np.lexsort((points[:, 0], points[:, 1]))
        pairs = np.column_stack([order[:-1], order[1:]])
        if len(points) == 3:
            pairs = np.array([[0, 1], [1, 2], [0, 2]])
    first, second = pairs.T
    apart = groups[first] != groups[second]
    first, second = first[apart], second[apart]
    length = np.hypot(*(points[first] - points[second]).T)
    return groups[first], groups[second], length


@tools.tool(
    "connectivity_of_patches",
    "Connectivity of patches",
    inputs=[RASTER],
    outputs=[TABLE],
    params=[
        BAND,
        Param(
            "distance",
            "number",
            500,
            minimum=0,
            help="Patches that are at most this far apart are connected, in metres",
        ),
        DIAGONAL,
        SKIP_ZERO,
    ],
)
def connectivity_of_patches(
    context: RunContext,
    raster: Raster,
    band: int,
    distance: float,
    diagonal: bool,
    skip_zero: bool,
) -> Table:
    """List the distance from each patch to the nearest patch of the same class.

    A patch is a group of connected cells of the same class; the numbers are those of
    "Group regions" with the same settings. The fields are:

    - patch, value, cells and area, in square metres
    - nearest_patch and distance: metres between the centres of the nearest cells, ENN
      in FRAGSTATS; empty if there is no other patch of the class
    - network: patches of a class with the same number can be reached from each other in
      steps that are not longer than the distance you set
    - network_area: area of all patches in the network

    At most 50 million cells, and a million cells on the borders of patches.
    """
    with open_raster(raster) as reader:
        reader.check_band(band)
        reader.grid.limit(IN_MEMORY)
        grid = reader.grid
        metric = metric_grid(grid, context)
        values = reader.read_all(band)
    valid = ~np.isnan(values)
    if skip_zero:
        valid &= values != 0
    if not valid.any():
        raise ToolError("The band has no cells with data other than 0")
    labels, count = label_regions(values, valid, diagonal)
    if count > _MOST_PATCHES:
        raise ToolError(
            f"{count:,} patches are too many; classify the raster or remove small"
            " patches first"
        )
    context.log(f"{count:,} patches")
    context.progress(0.3)
    rows = np.nonzero(valid)[0]
    numbers = labels[valid]
    cells = np.bincount(numbers, minlength=count + 1)
    areas = np.bincount(numbers, cell_areas(grid)[rows], count + 1)
    value = np.zeros(count + 1)
    value[numbers] = values[valid]
    # Only cells with another neighbour can be the nearest ones.
    wide = np.pad(labels, 1)
    border = np.zeros(labels.shape, bool)
    height, width = labels.shape
    for down, right in ((0, 1), (2, 1), (1, 0), (1, 2)):
        border |= wide[down : down + height, right : right + width] != labels
    rows, columns = np.nonzero(border & valid)
    if len(rows) > _MOST_BORDER_CELLS:
        raise ToolError(
            f"The patches have {len(rows):,} cells on their borders, more than"
            f" {_MOST_BORDER_CELLS:,}; clip the raster or remove small patches first"
        )
    xs, ys = move_points(grid.crs, metric.crs, *grid.centres(rows, columns))
    patch = labels[rows, columns]
    nearest = np.zeros(count + 1, np.int64)
    away = np.full(count + 1, np.inf)
    network = np.arange(count + 1)
    kinds = np.unique(value[1:])
    of_kind = value[patch]
    order = np.argsort(of_kind, kind="stable")
    starts = np.searchsorted(of_kind[order], kinds)
    for number, group in enumerate(np.split(order, starts[1:])):
        context.progress(0.4 + 0.5 * number / len(kinds))
        first, second, length = nearest_groups(xs[group], ys[group], patch[group])
        one = np.concatenate([first, second])
        other = np.concatenate([second, first])
        both = np.concatenate([length, length])
        # Millimetres do not decide which of two equally near patches is named.
        by_length = np.lexsort((other, np.round(both, 3), one))
        found, at = np.unique(one[by_length], return_index=True)
        nearest[found] = other[by_length][at]
        away[found] = both[by_length][at]
        close = length <= distance * (1 + 1e-9)
        _join(network, first[close], second[close])
    names, network = np.unique(network[1:], return_inverse=True)
    network_area = np.bincount(network, areas[1:], len(names))[network]
    result = [
        (
            number,
            value[number],
            int(cells[number]),
            areas[number],
            int(nearest[number]) or None,
            float(away[number]) if nearest[number] else None,
            int(network[number - 1]) + 1,
            float(network_area[number - 1]),
        )
        for number in range(1, count + 1)
    ]
    return _store(
        context,
        raster,
        "connectivity",
        [
            ("patch", "integer"),
            ("value", "double precision"),
            ("cells", "bigint"),
            ("area", "double precision"),
            ("nearest_patch", "integer"),
            ("distance", "double precision"),
            ("network", "integer"),
            ("network_area", "double precision"),
        ],
        result,
    )


def _join(root: Cells, first: Cells, second: Cells) -> None:
    """Give connected groups the lowest number among them; changes ``root``."""
    while True:
        a, b = root[first], root[second]
        if np.array_equal(a, b):
            return
        np.minimum.at(root, np.maximum(a, b), np.minimum(a, b))
        while not np.array_equal(root, root[root]):
            root[:] = root[root]
