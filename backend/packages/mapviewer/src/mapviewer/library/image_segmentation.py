"""Image processing: objects, groups of similar cells and segments."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import cv2
import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.library._images import (
    BANDS,
    MASK,
    RASTER,
    RESULT,
    SEED,
    blocks,
    cell_metres,
    check_amounts,
    chosen_bands,
    components,
    filled_bytes,
    is_bytes,
    like_input,
    names_of,
    opencv,
    read_bands,
    read_mask,
    read_whole,
    shape_polygons,
    to_map,
    true_areas,
    write_blocks,
    write_whole,
)
from mapviewer.library._raster import (
    BAND,
    CLASSES,
    IN_MEMORY,
    YES_NO,
    Layout,
    Reader,
    burn,
    named,
    open_raster,
    read_points,
    read_shapes,
    store_shapes,
)
from mapviewer.library._raster_math import Cells, Window, footprint, label_regions
from mapviewer.library.image_morphology import DIAGONAL
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

NUMBERS = Layout("int32", 0)
"""Numbers of objects, counted from 1."""
SMALLER = 9_000_000
"""Most cells for slow methods."""
SMALLEST = Param(
    "smallest",
    "integer",
    1,
    minimum=1,
    help="Leave out objects with fewer cells",
)


def _objects(
    context: RunContext,
    reader: Reader,
    band: int,
    diagonal: bool,
    smallest: int,
    limit: int = IN_MEMORY,
) -> tuple[Cells, Cells]:
    """Number the objects in a mask; see :func:`_images.components`."""
    objects, _ = read_mask(reader, band, limit)
    labels, boxes = components(objects, diagonal)
    kept = boxes[:, 4] >= smallest
    if not kept.any():
        raise (
            ToolError("The mask has no objects: all cells are 0 or empty")
            if not (len(boxes))
            else ToolError("All objects are smaller than the limit")
        )
    if not kept.all():
        numbers = np.cumsum(kept) * kept
        labels = np.concatenate([[0], numbers])[labels].astype(np.int32)
        boxes = boxes[kept]
    context.log(f"{len(boxes):,} objects")
    return labels, boxes


# --- objects of a mask


@tools.tool(
    "connected_components",
    "Connected components",
    inputs=[MASK],
    outputs=[RESULT],
    params=[BAND, DIAGONAL, SMALLEST],
)
def connected_components(
    context: RunContext, raster: Raster, band: int, diagonal: bool, smallest: int
) -> Raster:
    """Give each object in a mask a number.

    An object is a group of connected cells with another value than 0. The numbers start
    with 1 in the north; everything else is empty in the result.

    In contrast to "Group regions", cells with different values belong to the same
    object if they are connected.
    """
    with open_raster(raster) as reader:
        labels, _ = _objects(context, reader, band, diagonal, smallest)
        return write_whole(
            context, raster, reader, NUMBERS, "objects", labels, labels > 0
        )


@tools.tool(
    "count_objects",
    "Count objects",
    inputs=[MASK],
    outputs=[Port("result", "vector")],
    params=[BAND, DIAGONAL, SMALLEST],
)
def count_objects(
    context: RunContext, raster: Raster, band: int, diagonal: bool, smallest: int
) -> Vector:
    """Count the objects in a mask and measure them.

    An object is a group of connected cells with another value than 0. The result has a
    point for each, in the middle of its cells; the middle of a bent object can be
    outside of it. The log has the number of objects.

    Fields: "cells", "area" in square metres, and "width" and "height" from west to east
    and from north to south in metres.
    """
    with open_raster(raster) as reader:
        labels, boxes = _objects(context, reader, band, diagonal, smallest)
        if len(boxes) > 1_000_000:
            raise ToolError(
                f"{len(boxes):,} objects are too many for a layer; leave out small ones"
            )
        context.progress(0.4)
        rows, columns = np.nonzero(labels)
        numbers = labels[rows, columns]
        cells = boxes[:, 4]
        size = len(boxes) + 1
        across = np.bincount(numbers, columns, size)[1:] / cells
        down = np.bincount(numbers, rows, size)[1:] / cells
        xs, ys = to_map(reader.grid, across, down)
        areas = true_areas(labels, len(boxes), reader.grid)
        width, height = cell_metres(reader.grid)
        context.log(f"Together, they cover {areas.sum():,.6g} square metres")
        return store_shapes(
            Workspace.of(context),
            context,
            reader.grid.crs,
            [
                ("cells", "bigint"),
                ("area", "double precision"),
                ("width", "double precision"),
                ("height", "double precision"),
            ],
            zip(
                zip(xs.tolist(), ys.tolist(), strict=True),
                cells.tolist(),
                areas.tolist(),
                (boxes[:, 2] * width).tolist(),
                (boxes[:, 3] * height).tolist(),
                strict=True,
            ),
            name=named(raster, "objects"),
        )


@tools.tool(
    "watershed_segmentation",
    "Watershed segmentation",
    inputs=[MASK],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "distance",
            "integer",
            5,
            minimum=1,
            maximum=50,
            help="Smallest distance between the middles of two objects, in cells;"
            " raise it if single objects are cut into pieces",
        ),
    ],
)
def watershed_segmentation(
    context: RunContext, raster: Raster, band: int, distance: int
) -> Raster:
    """Separate objects in a mask that touch each other, such as trees or grains.

    Cells with another value than 0 belong to objects. Each place that is further from
    the border than those around it is taken for the middle of an object. The objects
    grow from there until they meet, usually where they are narrowest.

    Each object gets a number from 1; everything else is empty in the result. This works
    for round objects; long ones are cut where they are narrow.
    """
    with open_raster(raster) as reader:
        objects, _ = read_mask(reader, band, SMALLER)
        if not objects.any():
            raise ToolError("The mask has no objects: all cells are 0 or empty")
        with opencv():
            wide = np.pad(objects, 1).astype(np.uint8)
            depth = cv2.distanceTransform(wide, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            depth = depth[1:-1, 1:-1]
            middles = _middles(depth, distance)
        context.progress(0.3)
        labels = _basins(depth, middles, context)
        # Number them by rows, whatever order they were found in.
        numbers, first = np.unique(labels[labels > 0], return_index=True)
        table = np.zeros(int(labels.max()) + 1, np.int32)
        table[numbers[np.argsort(first)]] = np.arange(1, len(numbers) + 1)
        labels = table[labels]
        context.log(f"{len(numbers):,} objects")
        return write_whole(
            context, raster, reader, NUMBERS, "objects", labels, labels > 0
        )


def _middles(depth: Cells, distance: int) -> Cells:
    """Number the places that are deeper than all others within a distance."""
    halves = np.array(footprint(distance, "circle"))
    steps = np.abs(np.arange(-distance, distance + 1))
    near = (steps <= halves[:, None]).astype(np.uint8)
    top = (depth > 0) & (depth >= cv2.dilate(depth, near) - 1e-4)
    # Equal places that are close belong to the same object.
    small = near if distance < 2 else np.ones((2 * (distance // 2) + 1,) * 2, np.uint8)
    joined, _ = components(cv2.dilate(top.astype(np.uint8), small) > 0, True)
    return np.where(top, joined, 0)


def _basins(depth: Cells, middles: Cells, context: RunContext) -> Cells:
    """Give each cell the number of the middle that it leads to.

    Each cell belongs to the same basin as its deepest neighbour. Basins without a
    middle join the neighbour that they share the deepest border with, until each has
    one. Groups that have none at all get new numbers.
    """
    height, width = depth.shape
    index = np.arange(height * width).reshape(height, width)
    deepest, target = depth.copy(), index.copy()
    sides = []
    for down, right in ((0, 1), (1, 0), (1, 1), (1, -1)):
        here = (slice(0, height - down), slice(max(0, -right), width - max(0, right)))
        there = (slice(down, height), slice(max(0, right), width - max(0, -right)))
        sides.append((here, there))
        for one, other in ((here, there), (there, here)):
            better = depth[other] > deepest[one]
            deepest[one] = np.where(better, depth[other], deepest[one])
            target[one] = np.where(better, index[other], target[one])
    goal = target.ravel()
    while True:
        context.check_cancelled()
        further = goal[goal]
        if np.array_equal(further, goal):
            break
        goal = further
    inside = depth.ravel() > 0
    ends, basin = np.unique(goal[inside], return_inverse=True)
    number = np.zeros(height * width, np.int64)
    number[inside] = basin + 1
    basins = number.reshape(height, width)
    context.progress(0.6)
    # The deepest place on the border between each pair of basins.
    borders = []
    for here, there in sides:
        a, b = basins[here], basins[there]
        apart = (a != b) & (a > 0) & (b > 0)
        a, b = a[apart], b[apart]
        borders.append(
            (
                np.minimum(a, b) * (len(ends) + 1) + np.maximum(a, b),
                np.minimum(depth[here][apart], depth[there][apart]),
            )
        )
    pairs = np.concatenate([pair for pair, _ in borders])
    depths = np.concatenate([d for _, d in borders])
    order = np.lexsort((-depths, pairs))
    pairs, depths = pairs[order], depths[order]
    first = np.ones(len(pairs), bool)
    first[1:] = pairs[1:] != pairs[:-1]
    pairs, depths = pairs[first], depths[first]
    order = np.argsort(-depths, kind="stable")
    context.progress(0.7)
    parent = list(range(len(ends) + 1))
    owner = [0, *middles.ravel()[ends].tolist()]

    def root(place: int) -> int:
        while parent[place] != place:
            parent[place] = parent[parent[place]]
            place = parent[place]
        return place

    for pair in pairs[order].tolist():
        one, other = map(root, divmod(pair, len(ends) + 1))
        if one == other or (owner[one] and owner[other] and owner[one] != owner[other]):
            continue
        parent[other] = one
        owner[one] = owner[one] or owner[other]
    context.progress(0.85)
    new = int(middles.max())
    result = np.zeros(len(ends) + 1, np.int64)
    for place in range(1, len(result)):
        top = root(place)
        if not owner[top]:
            new += 1
            owner[top] = new
        result[place] = owner[top]
    return result[basins]


# --- similar cells


@tools.tool(
    "k_means_colours",
    "K-means colours",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "groups",
            "integer",
            5,
            minimum=2,
            maximum=64,
            help="Number of groups",
        ),
        BANDS,
        Param(
            "output",
            "choice",
            "numbers",
            choices=("numbers", "colours"),
            help="Number the groups from dark to bright, or paint each cell in the mean"
            " colour of its group",
        ),
        Param(
            "same_weight",
            "boolean",
            False,
            help="Give all bands the same influence, whatever their range of values is",
        ),
        SEED,
    ],
)
def k_means_colours(
    context: RunContext,
    raster: Raster,
    groups: int,
    bands: str,
    output: str,
    same_weight: bool,
    seed: int,
) -> Raster:
    """Sort the cells of an image into groups of similar colour.

    The groups are found from a sample of up to 100,000 cells, so that the cells of each
    group differ as little as possible in all bands. Then each cell is given to the
    group with the nearest colour. What the groups stand for, such as water or forest,
    is up to you.

    The log has the mean values and the share of each group. Cells that are empty in one
    of the bands stay empty.
    """
    with open_raster(raster) as reader:
        check_amounts(reader)
        chosen = chosen_bands(reader, bands)
        sample = _sample(context, reader, chosen, seed)
        context.progress(0.2)
        centre = sample.mean(axis=0)
        spread = sample.std(axis=0)
        weights = np.where(spread > 0, spread, 1) if same_weight else spread.max() or 1
        points = ((sample - centre) / weights).astype(np.float32)
        distinct = len(np.unique(points, axis=0))
        if distinct < groups:
            context.log(f"There are only {distinct} different colours", "warning")
            groups = distinct
        middles = points[:1].astype(np.float64)
        if groups > 1:
            with opencv():
                cv2.setRNGSeed(seed)
                _, _, found = cv2.kmeans(
                    points,
                    groups,
                    None,
                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-4),
                    3,
                    cv2.KMEANS_PP_CENTERS,
                )
            middles = found.astype(np.float64)
        order = np.argsort((middles * weights).sum(axis=1), kind="stable")
        middles = middles[order]
        colours = middles * weights + centre
        context.progress(0.4)
        counts = np.zeros(groups, np.int64)

        def part(window: Window) -> Cells:
            cells = read_bands(reader, chosen, window)
            valid = ~np.isnan(cells).any(axis=0)
            points = (cells[:, valid].T - centre) / weights
            # Squared distance to each centre, without the part that is the same.
            nearest = np.argmin(
                (middles**2).sum(axis=1) - 2 * points @ middles.T, axis=1
            )
            np.add.at(counts, nearest, 1)
            if output == "numbers":
                result = np.full((1, *valid.shape), np.nan)
                result[0, valid] = nearest + 1
            else:
                result = np.full(cells.shape, np.nan)
                result[:, valid] = colours[nearest].T
            return result

        names = names_of(reader, chosen)
        if output == "colours":
            layout = like_input(reader, context, chosen)
        else:
            layout = _with_colours(reader, colours)
        made = write_blocks(context, raster, reader, layout, "groups", part, start=0.4)
        for number, (colour, count) in enumerate(
            zip(colours, counts.tolist(), strict=True), 1
        ):
            shown = ", ".join(f"{value:.4g}" for value in colour)
            share = 100 * count / counts.sum()
            context.log(f"Group {number}: {share:.1f} % of the cells, mean {shown}")
        if any(names) and output == "numbers":
            context.log(f"Bands: {', '.join(name or '-' for name in names)}")
        return made


def _with_colours(reader: Reader, colours: Cells) -> Layout:
    """Return the layout for numbers of groups, in their own colours for photos."""
    if not is_bytes(reader) or colours.shape[1] not in (1, 3):
        return CLASSES
    shades = np.rint(colours).clip(0, 255).astype(int)
    if shades.shape[1] == 1:
        shades = np.repeat(shades, 3, axis=1)
    table = {n: (*colour, 255) for n, colour in enumerate(shades.tolist(), 1)}
    return Layout("uint8", 0, colormap=table)


def _sample(context: RunContext, reader: Reader, bands: list[int], seed: int) -> Cells:
    """Return the values of up to 100,000 random cells with data in all bands."""
    height, width = reader.grid.height, reader.grid.width
    random = np.random.default_rng(seed)
    total = height * width
    places = np.arange(total)
    if total > 400_000:
        places = np.sort(random.choice(total, 400_000, replace=False, shuffle=False))
    rows, columns = places // width, places % width
    found = np.full((len(places), len(bands)), np.nan)
    for window in blocks(reader.grid, context):
        top, bottom, left, right = window
        inside = (rows >= top) & (rows < bottom) & (columns >= left) & (columns < right)
        if inside.any():
            cells = read_bands(reader, bands, window)
            found[inside] = cells[:, rows[inside] - top, columns[inside] - left].T
    found = found[~np.isnan(found).any(axis=1)]
    if not len(found):
        raise ToolError("There are no cells with data in all bands")
    if len(found) > 100_000:
        found = found[random.choice(len(found), 100_000, replace=False)]
    return found


COMPARE = {
    "with the start": cv2.FLOODFILL_FIXED_RANGE,
    "with the neighbour": 0,
}


@tools.tool(
    "flood_fill",
    "Flood fill",
    inputs=[RASTER, Port("points", "vector", help="Points in the areas to find")],
    outputs=[RESULT],
    params=[
        Param(
            "difference",
            "number",
            10,
            minimum=0,
            help="How much a value may differ, in units of the image",
        ),
        Param(
            "compare",
            "choice",
            "with the start",
            choices=tuple(COMPARE),
            help="Compare each cell with the one at the point, or with the neighbour"
            " from which the area grows, which follows slow changes",
        ),
        Param(
            "diagonal",
            "boolean",
            False,
            help="Areas also grow over corners",
        ),
        Param(
            "bands",
            "text",
            "",
            help="Numbers of up to three bands that all have to be similar, such as 1,"
            " 2, 3; the first three if empty",
        ),
    ],
)
def flood_fill(
    context: RunContext,
    raster: Raster,
    points: Vector,
    difference: float,
    compare: str,
    diagonal: bool,
    bands: str,
) -> Raster:
    """Find the area around each point in which the image looks the same.

    This works as the magic wand of an image editor: from the cell with the point, the
    area grows over all connected cells with similar values, for example a lake.

    The cells of the first point (by id) get the number 1, those of the second 2, and so
    on; everything else is empty. A point in the area of an earlier one gives no area of
    its own. Empty cells are borders.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        check_amounts(reader)
        chosen = chosen_bands(reader, bands) if bands.strip() else reader.bands[:3]
        if len(chosen) > 3:
            raise ToolError("Choose at most three bands")
        cells, valid = read_whole(reader, chosen)
        found = read_points(ws, context, points, reader.grid.crs)
        starts = found.cells(reader.grid)
        if len(starts) > 100_000:
            raise ToolError("At most 100,000 points can be used")
        # Small numbers around 0 keep their exact differences.
        cells = cells - np.nanmean(cells, axis=(1, 2), keepdims=True)
        pixels = np.ascontiguousarray(
            np.moveaxis(np.where(valid, cells, 0), 0, -1).astype(np.float32)
        )
        if len(chosen) == 2:
            # OpenCV takes one band or three.
            pixels = np.dstack([pixels, np.zeros(valid.shape, np.float32)])
        # 0 is free, 1 the new area, 2 a border.
        state = np.full((valid.shape[0] + 2, valid.shape[1] + 2), 2, np.uint8)
        state[1:-1, 1:-1][valid] = 0
        labels = np.zeros(valid.shape, np.int32)
        flags = (8 if diagonal else 4) | 1 << 8 | cv2.FLOODFILL_MASK_ONLY
        flags |= COMPARE[compare]
        # A tiny part more, because the values were rounded.
        rounding = 1e-6 * (difference + float(np.abs(pixels).max()))
        limit = (difference + rounding,) * pixels.shape[2]
        outside = inside = 0
        for number, start in enumerate(starts.tolist(), 1):
            if number % 100 == 0:
                context.progress(0.1 + 0.8 * number / len(starts))
            row, column = divmod(start, valid.shape[1])
            if start < 0 or not valid[row, column]:
                outside += 1
                continue
            if state[row + 1, column + 1]:
                inside += 1
                continue
            with opencv():
                _, _, _, (x, y, w, h) = cv2.floodFill(
                    pixels, state, (column, row), 0, limit, limit, flags
                )
            part = state[y + 1 : y + h + 1, x + 1 : x + w + 1]
            new = part == 1
            labels[y : y + h, x : x + w][new] = number
            part[new] = 2
        if outside:
            context.log(
                f"{outside} points are outside of the image or in empty cells",
                "warning",
            )
        if inside:
            context.log(f"{inside} points are in the area of an earlier one")
        if outside == len(starts):
            raise ToolError("No point is on a cell with data")
        return write_whole(
            context, raster, reader, NUMBERS, "areas", labels, labels > 0
        )


@tools.tool(
    "grabcut_foreground",
    "GrabCut foreground",
    inputs=[
        RASTER,
        Port("areas", "vector", help="Polygons drawn loosely around the objects"),
    ],
    outputs=[RESULT],
    params=[
        Param(
            "bands",
            "text",
            "",
            help="Numbers of one band or of three, such as 1, 2, 3; the first three if"
            " empty",
        ),
        Param(
            "rounds",
            "integer",
            5,
            minimum=1,
            maximum=20,
            help="How often the result is improved",
        ),
        SEED,
    ],
)
def grabcut_foreground(
    context: RunContext,
    raster: Raster,
    areas: Vector,
    bands: str,
    rounds: int,
    seed: int,
) -> Raster:
    """Cut objects out of their background, such as a building or a lake.

    Draw a polygon loosely around each object, with some background all around it. What
    is outside of the polygons is background. Inside, the cells are divided by their
    colour and by the edges between them.

    The result is 1 for objects and 0 for the background. The colours of the objects
    have to differ from those of the background. Values of other types than 8 bit are
    first stretched from the lowest to the highest value to 0 to 255.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        chosen = (
            chosen_bands(reader, bands)
            if bands.strip()
            else reader.bands[: 3 if len(reader.bands) >= 3 else 1]
        )
        if len(chosen) not in (1, 3):
            raise ToolError("Choose one band or three")
        image, valid = filled_bytes(reader, chosen, context, SMALLER * len(chosen))
        shapes = [
            (shape, 1.0)
            for shape in read_shapes(ws, areas, reader.grid.crs)
            if shape.geometry["type"].endswith("Polygon")
        ]
        if not shapes:
            raise ToolError(f"{areas.name or 'The layer'} has no polygons")
        inside = burn(shapes, reader.grid) > 0
        if not (inside & valid).any():
            raise ToolError("The polygons are not on cells with data")
        if (inside | ~valid).all():
            raise ToolError(
                "The polygons cover the whole image; leave some background outside"
            )
        context.progress(0.2)
        state = np.where(inside & valid, cv2.GC_PR_FGD, cv2.GC_BGD).astype(np.uint8)
        pixels = np.moveaxis(np.broadcast_to(image, (3, *valid.shape)), 0, -1)
        with opencv():
            cv2.setRNGSeed(seed)
            state, _, _ = cv2.grabCut(
                np.ascontiguousarray(pixels),
                state,
                None,
                np.zeros((1, 65)),
                np.zeros((1, 65)),
                rounds,
                cv2.GC_INIT_WITH_MASK,
            )
        found = (state == cv2.GC_FGD) | (state == cv2.GC_PR_FGD)
        if not found.any():
            context.log("No object differs from the background", "warning")
        return write_whole(context, raster, reader, YES_NO, "foreground", found, valid)


def segments(
    context: RunContext,
    reader: Reader,
    chosen: Sequence[int],
    size: int,
    smoothness: float,
) -> tuple[Cells, int]:
    """Divide an image into segments of similar colour (SLIC).

    Args:
        context: The run.
        reader: The image.
        chosen: Bands to look at.
        size: Usual width of a segment in cells.
        smoothness: Higher values give regular segments.

    Returns:
        The number of the segment of each cell, 0 where there is no data, and how many
        segments there are.
    """
    reader.grid.limit(SMALLER)
    image, valid = filled_bytes(reader, chosen, context, SMALLER * len(chosen))
    context.progress(0.1)
    # OpenCV needs an image that is larger than a segment.
    size = max(3, min(size, *valid.shape))
    if min(valid.shape) > size:
        with opencv():
            finder = cv2.ximgproc.createSuperpixelSLIC(
                np.ascontiguousarray(np.moveaxis(image, 0, -1)),
                cv2.ximgproc.SLIC,
                size,
                smoothness,
            )
            finder.iterate(10)
            finder.enforceLabelConnectivity(25)
            found = finder.getLabels()
    else:
        found = np.zeros(valid.shape, np.int32)
    context.progress(0.5)
    # Gaps can cut a segment into parts.
    labels, count = label_regions(found, valid, diagonal=False)
    if count > 500_000:
        raise ToolError(f"{count:,} segments are too many; choose a larger size")
    context.log(f"{count:,} segments")
    return labels, count


@tools.tool(
    "superpixels",
    "Superpixels",
    inputs=[RASTER],
    outputs=[Port("result", "vector")],
    params=[
        Param(
            "size",
            "integer",
            20,
            minimum=3,
            maximum=500,
            help="Usual width of a segment, in cells",
        ),
        Param(
            "smoothness",
            "number",
            10,
            minimum=0.1,
            maximum=200,
            help="Higher values give regular segments, lower ones follow the image more"
            " closely",
        ),
        Param(
            "bands",
            "text",
            "",
            help="Numbers of the bands to use, such as 1, 2, 3; all if empty",
        ),
    ],
)
def superpixels(
    context: RunContext, raster: Raster, size: int, smoothness: float, bands: str
) -> Vector:
    """Divide an image into small segments of similar colour and about equal size.

    Segments follow the borders of objects, so they are a good base for classifying an
    image by objects instead of single cells (SLIC). Fields: "cells", "area" in square
    metres and "mean_1", "mean_2"... with the mean value of each band.

    Values of other types than 8 bit are stretched from the lowest to the highest value
    to 0 to 255 for the search; the means are those of the image. Empty cells belong to
    no segment.
    """
    with open_raster(raster) as reader:
        check_amounts(reader)
        chosen = chosen_bands(reader, bands)
        labels, count = segments(context, reader, chosen, size, smoothness)
        valid = labels > 0
        numbers = labels[valid]
        cells = np.bincount(numbers, minlength=count + 1)[1:]
        areas = true_areas(labels, count, reader.grid)
        means = [
            np.bincount(numbers, plane[valid], count + 1)[1:] / cells
            for plane in read_bands(reader, chosen, reader.grid.window)
        ]
        context.progress(0.6)

        def rows() -> Iterator[tuple[Any, ...]]:
            for geometry, label in shape_polygons(labels, reader.grid):
                place = label - 1
                yield (
                    geometry,
                    int(cells[place]),
                    float(areas[place]),
                    *(float(mean[place]) for mean in means),
                )

        return store_shapes(
            Workspace.of(context),
            context,
            reader.grid.crs,
            [
                ("cells", "bigint"),
                ("area", "double precision"),
                *((f"mean_{band}", "double precision") for band in chosen),
            ],
            rows(),
            name=named(raster, "segments"),
            shape="ST_MakeValid({})",
        )
