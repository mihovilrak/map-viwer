"""Image processing: corners, lines, circles and other features as vector layers."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import cv2
import numpy as np
import rasterio.warp
from rasterio.errors import RasterioError

from mapviewer.context import RunContext
from mapviewer.data import Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.library._images import (
    MASK,
    RASTER,
    cell_metres,
    check_amounts,
    components,
    fill_nearest,
    filled_bytes,
    gaussian_mean,
    gaussian_reach,
    opencv,
    read_mask,
    read_whole,
    scale_of,
    shape_polygons,
    surround,
    to_bytes,
    to_map,
    trim,
    true_areas,
)
from mapviewer.library._raster import (
    BAND,
    Grid,
    Reader,
    named,
    open_raster,
    store_shapes,
)
from mapviewer.library._raster_math import Cells
from mapviewer.library.image_edges import SMOOTHING, STRONG, WEAK, edges_of
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

VECTOR = Port("result", "vector")
MOST = 100_000
"""Most features that a tool looks for."""


def _count(default: int, what: str) -> Param:
    return Param(
        "count",
        "integer",
        default,
        minimum=1,
        maximum=MOST,
        help=f"Most {what} to find",
    )


def _cells(name: str, default: float | None, what: str, minimum: float = 1) -> Param:
    return Param(name, "number", default, minimum=minimum, help=f"{what}, in cells")


def _inner(valid: Cells, reach: int) -> Cells:
    """Return as 8 bit mask which cells have no empty cell near them."""
    window = np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)
    # What is outside of the image does not count as empty here.
    return cv2.erode(valid.astype(np.uint8), window) * np.uint8(255)


# --- points


@tools.tool(
    "corner_detection",
    "Corner detection",
    inputs=[RASTER],
    outputs=[VECTOR],
    params=[
        BAND,
        _count(500, "corners"),
        Param(
            "quality",
            "number",
            0.05,
            minimum=0.0001,
            maximum=1,
            help="Leave out corners weaker than this share of the strongest one",
        ),
        _cells("distance", 10, "Smallest distance between two corners", 0),
        Param(
            "size",
            "integer",
            3,
            minimum=2,
            maximum=31,
            help="Size of the window in which the change is measured, in cells",
        ),
        Param(
            "method",
            "choice",
            "Shi-Tomasi",
            choices=("Shi-Tomasi", "Harris"),
            help="How the strength is calculated; Harris finds fewer points on edges",
        ),
    ],
)
def corner_detection(
    context: RunContext,
    raster: Raster,
    band: int,
    count: int,
    quality: float,
    distance: float,
    size: int,
    method: str,
) -> Vector:
    """Find corners: places where the brightness changes in two directions.

    They are good points to recognise in another image, such as corners of buildings and
    crossings. The points are in the middle of cells. The field "strength" goes from 0
    to 1 for the strongest one, which comes first.

    No corners are looked for next to empty cells.
    """
    with open_raster(raster) as reader:
        check_amounts(reader)
        reader.check_band(band)
        cells, valid = read_whole(reader, [band])
        shades = scale_of(reader, [band], context).apply(cells[0])
        # OpenCV divides the image into squares of this size. Larger numbers than it can
        # hold end the whole program instead of giving an error.
        apart = min(distance, math.hypot(*shades.shape) + 1)
        with opencv():
            corners, strengths = cv2.goodFeaturesToTrackWithQuality(
                fill_nearest(shades, valid).astype(np.float32),
                count,
                quality,
                apart,
                _inner(valid, size // 2 + 2) if not valid.all() else None,
                blockSize=size,
                useHarrisDetector=method == "Harris",
            )
        if corners is None or not len(corners):
            raise ToolError("No corners were found")
        context.progress(0.8)
        xs, ys = to_map(reader.grid, corners[:, 0, 0], corners[:, 0, 1])
        strengths = strengths.ravel() / strengths.max()
        rows = zip(xs.tolist(), ys.tolist(), strengths.tolist(), strict=True)
        return store_shapes(
            Workspace.of(context),
            context,
            reader.grid.crs,
            [("strength", "double precision")],
            (((x, y), strength) for x, y, strength in rows),
            name=named(raster, "corners"),
        )


@tools.tool(
    "keypoints_orb",
    "Keypoints (ORB)",
    inputs=[RASTER],
    outputs=[VECTOR],
    params=[
        BAND,
        _count(500, "points"),
        Param(
            "contrast",
            "integer",
            20,
            minimum=1,
            maximum=255,
            help="Brightness by which a point has to differ from its surroundings, on a"
            " scale from 0 to 255",
        ),
    ],
)
def keypoints_orb(
    context: RunContext, raster: Raster, band: int, count: int, contrast: int
) -> Vector:
    """Find distinctive points with their size and direction (ORB).

    Each point is the centre of an area that can be recognised in another image, even if
    it is turned or has another scale. Fields: "strength", "size" of the area in metres,
    and "direction" towards its brighter side, in degrees clockwise from the north of
    the grid. The strongest points come first.

    Points nearer than about 31 cells to the side of the image are not found, nor those
    in empty cells.
    """
    with open_raster(raster) as reader:
        reader.check_band(band)
        [image], valid = filled_bytes(reader, [band], context)
        if min(image.shape) < 3:
            raise ToolError("No distinctive points were found: the image is too small")
        with opencv():
            # The number is a limit for each scale, so some more are looked for.
            finder = cv2.ORB_create(nfeatures=2 * count + 50, fastThreshold=contrast)
            points = finder.detect(image, _inner(valid, 0))
        if not points:
            raise ToolError("No distinctive points were found")
        context.progress(0.8)
        points = sorted(points, key=lambda p: -p.response)[:count]
        xs, ys = to_map(
            reader.grid, [p.pt[0] for p in points], [p.pt[1] for p in points]
        )
        metres = math.sqrt(math.prod(cell_metres(reader.grid)))
        rows = [
            ((x, y), p.response, p.size * metres, (p.angle + 90) % 360)
            for x, y, p in zip(xs.tolist(), ys.tolist(), points, strict=True)
        ]
        return store_shapes(
            Workspace.of(context),
            context,
            reader.grid.crs,
            [
                ("strength", "double precision"),
                ("size", "double precision"),
                ("direction", "double precision"),
            ],
            rows,
            name=named(raster, "keypoints"),
        )


@tools.tool(
    "blob_detection",
    "Blob detection",
    inputs=[RASTER],
    outputs=[VECTOR],
    params=[
        BAND,
        Param(
            "kind",
            "choice",
            "bright",
            choices=("bright", "dark"),
            help="Whether the spots are brighter or darker than their surroundings",
        ),
        _cells("smallest", 5, "Smallest diameter of a spot", 3),
        _cells("largest", 50, "Largest diameter of a spot", 3),
        Param(
            "roundness",
            "number",
            0.7,
            minimum=0,
            maximum=1,
            help="How round a spot has to be: 1 is a circle, a square has about 0.8,"
            " and 0 allows any shape",
        ),
    ],
)
def blob_detection(
    context: RunContext,
    raster: Raster,
    band: int,
    kind: str,
    smallest: float,
    largest: float,
    roundness: float,
) -> Vector:
    """Find compact spots such as trees, tanks or cells as points.

    The image is divided into bright and dark at many levels, and spots that are there
    at two or more of them count. They have to differ from their surroundings by about
    20 on a scale from 0 to 255. The points are the centres; those in empty cells are
    left out. The field "diameter" is that of a circle with the same area, in metres.

    The brightness of other types than 8 bit is first stretched from the lowest to the
    highest value to 0 to 255.
    """
    if smallest > largest:
        raise ToolError("The smallest diameter is above the largest")
    with open_raster(raster) as reader:
        reader.check_band(band)
        [image], valid = filled_bytes(reader, [band], context)
        if kind == "dark":
            # The outlines of dark spots would be those of the cells around them.
            image = 255 - image
        options = cv2.SimpleBlobDetector_Params()
        options.minThreshold, options.maxThreshold, options.thresholdStep = 5, 256, 10
        options.minDistBetweenBlobs = max(1, smallest / 2)
        options.filterByColor, options.blobColor = True, 255
        # Only a first choice, because OpenCV's outlines are half a cell too small.
        options.filterByArea = True
        options.minArea = 0.2 * smallest**2
        options.maxArea = min(largest, 2 * math.hypot(*image.shape)) ** 2
        options.filterByCircularity = False
        options.filterByConvexity = options.filterByInertia = False
        options.collectContours = True
        with opencv():
            options.minRepeatability = 2
            points = cv2.SimpleBlobDetector_create(options).detect(image)
            outlines = _outlines(options, image, points)
        sizes = [_size_of(outline) for outline in outlines]
        context.progress(0.8)
        xs, ys = to_map(
            reader.grid, [p.pt[0] for p in points], [p.pt[1] for p in points]
        )
        metres = math.sqrt(math.prod(cell_metres(reader.grid)))
        rows = [
            ((x, y), diameter * metres)
            for x, y, p, (diameter, circle) in zip(
                xs.tolist(), ys.tolist(), points, sizes, strict=True
            )
            if smallest <= diameter <= largest
            and circle >= roundness
            and valid[_cell(p.pt[1], valid.shape[0]), _cell(p.pt[0], valid.shape[1])]
        ]
        return store_shapes(
            Workspace.of(context),
            context,
            reader.grid.crs,
            [("diameter", "double precision")],
            rows,
            name=named(raster, "spots"),
        )


def _outlines(options: Any, image: Cells, points: Any) -> list[Cells]:
    """Return the outline of each blob.

    OpenCV also returns the outlines of spots that are there at one level only, without
    saying which. So all spots are looked for once more, and found again by their place.
    """
    options.minRepeatability = 1
    finder = cv2.SimpleBlobDetector_create(options)
    every = finder.detect(image)
    outlines = finder.getBlobContours()
    if len(every) != len(outlines):
        raise ToolError("The size of the spots cannot be measured")
    places = {
        (*p.pt, p.size): outline for p, outline in zip(every, outlines, strict=True)
    }
    return [places[*p.pt, p.size] for p in points]


def _size_of(outline: Cells) -> tuple[float, float]:
    """Return the diameter and roundness of a blob from its outline.

    The outline goes through the middle of the cells on the border. The diameter is that
    of a circle with the same area.
    """
    area, length = cv2.contourArea(outline), cv2.arcLength(outline, True)
    # Pick's theorem gives the number of cells on and in the outline.
    cells = area + len(outline) / 2 + 1
    # The real border is half a cell further out.
    wider = area + length / 2 + math.pi / 4
    round_ = 4 * math.pi * wider / (length + math.pi) ** 2
    return 2 * math.sqrt(cells / math.pi), min(1.0, round_)


def _cell(position: float, size: int) -> int:
    return min(size - 1, max(0, round(position)))


# --- lines and circles


@tools.tool(
    "line_detection",
    "Line detection",
    inputs=[RASTER],
    outputs=[VECTOR],
    params=[
        BAND,
        Param(
            "source",
            "choice",
            "edges of an image",
            choices=("edges of an image", "cells of a mask"),
            help="Look for edges first, or use a raster in which the cells of lines are"
            " not 0, such as the result of a line drawing or of Skeletonize",
        ),
        _cells("shortest", 30, "Shortest line"),
        _cells("gap", 3, "Longest gap in a line", 0),
        Param(
            "votes",
            "integer",
            30,
            minimum=2,
            help="Cells that have to lie on a line; higher values find fewer lines",
        ),
        STRONG,
        WEAK,
        SMOOTHING,
    ],
)
def line_detection(
    context: RunContext,
    raster: Raster,
    band: int,
    source: str,
    shortest: float,
    gap: float,
    votes: int,
    strong: float,
    weak: float,
    smoothing: float,
) -> Vector:
    """Find straight lines, such as roads, walls and field borders, as vectors.

    Edges are found as by "Canny edges", and the straight ones among them are drawn from
    the middle of the first cell to the middle of the last one (Hough transform). A wide
    line has two edges, so it gives two lines. Use "cells of a mask" to get one line for
    each thin line of a drawing.

    Fields: "length" in metres, and "direction" in degrees from 0 to 180, clockwise from
    the north of the grid. The settings for edges are not used for a mask.
    """
    with open_raster(raster) as reader:
        if source == "cells of a mask":
            found, _ = read_mask(reader, band)
        else:
            found, _ = edges_of(context, reader, band, weak, strong, smoothing)
        context.progress(0.6)
        with opencv():
            lines = cv2.HoughLinesP(
                found.astype(np.uint8) * 255,
                1,
                math.pi / 180,
                votes,
                minLineLength=shortest - 1,
                maxLineGap=gap,
            )
        if lines is None or not len(lines):
            raise ToolError("No straight lines were found; lower the limits")
        lines = lines.reshape(-1, 4)
        context.log(f"{len(lines):,} lines")
        xs, ys = to_map(reader.grid, lines[:, [0, 2]], lines[:, [1, 3]])
        width, height = cell_metres(reader.grid)
        right, up = lines[:, 2] - lines[:, 0], lines[:, 1] - lines[:, 3]
        lengths = np.hypot(right * width, up * height)
        turns = np.degrees(np.arctan2(right * width, up * height)) % 180
        rows = (
            (
                {"type": "LineString", "coordinates": np.stack([x, y], 1).tolist()},
                length,
                turn,
            )
            for x, y, length, turn in zip(
                xs, ys, lengths.tolist(), turns.tolist(), strict=True
            )
        )
        return store_shapes(
            Workspace.of(context),
            context,
            reader.grid.crs,
            [("length", "double precision"), ("direction", "double precision")],
            rows,
            name=named(raster, "lines"),
        )


@tools.tool(
    "circle_detection",
    "Circle detection",
    inputs=[RASTER],
    outputs=[VECTOR],
    params=[
        BAND,
        _cells("smallest", 5, "Smallest radius", 2),
        _cells("largest", 50, "Largest radius", 2),
        _cells("distance", 10, "Smallest distance between two centres"),
        Param(
            "votes",
            "integer",
            20,
            minimum=1,
            help="Edge cells that have to point to a centre; lower values find circles"
            " that are not complete, but also false ones",
        ),
        STRONG,
        SMOOTHING,
    ],
)
def circle_detection(
    context: RunContext,
    raster: Raster,
    band: int,
    smallest: float,
    largest: float,
    distance: float,
    votes: int,
    strong: float,
    smoothing: float,
) -> Vector:
    """Find round objects, such as tanks, roundabouts and irrigated fields, as polygons.

    Circles are found from their edges (Hough transform), with an accuracy of about one
    cell. The clearest come first. The field "radius" is in metres. Circles whose centre
    is empty are left out.

    The brightness of other types than 8 bit is first stretched from the lowest to the
    highest value to 0 to 255.
    """
    if smallest > largest:
        raise ToolError("The smallest radius is above the largest")
    with open_raster(raster) as reader:
        check_amounts(reader)
        reader.check_band(band)
        image, valid = _smooth_bytes(context, reader, band, smoothing)
        with opencv():
            found = cv2.HoughCircles(
                image,
                cv2.HOUGH_GRADIENT,
                1,
                distance,
                # OpenCV's limit is four times the height of a sharp step.
                param1=max(1, strong * 4),
                param2=votes,
                minRadius=round(smallest),
                maxRadius=round(largest),
            )
        context.progress(0.8)
        circles = np.zeros((0, 3)) if found is None else found.reshape(-1, 3)
        width, height = cell_metres(reader.grid)
        steps = np.linspace(0, 2 * np.pi, 73)

        def rows() -> Iterator[tuple[Any, ...]]:
            for column, row, radius in circles.astype(float).tolist():
                # Here, OpenCV counts from the corner of the first cell.
                x, y = column - 0.5, row - 0.5
                if not valid[_cell(y, valid.shape[0]), _cell(x, valid.shape[1])]:
                    continue
                xs, ys = to_map(
                    reader.grid,
                    x + radius * np.cos(steps),
                    y + radius * np.sin(steps),
                )
                ring = np.stack([xs, ys], 1).tolist()
                ring[-1] = ring[0]
                yield (
                    {"type": "Polygon", "coordinates": [ring]},
                    radius * math.sqrt(width * height),
                )

        return store_shapes(
            Workspace.of(context),
            context,
            reader.grid.crs,
            [("radius", "double precision")],
            rows(),
            name=named(raster, "circles"),
        )


def _smooth_bytes(
    context: RunContext, reader: Reader, band: int, smoothing: float
) -> tuple[Cells, Cells]:
    """Read a band as 8 bit numbers, blurred, and which cells have data."""
    cells, valid = read_whole(reader, [band])
    shades = scale_of(reader, [band], context).apply(cells[0])
    if smoothing > 0:
        reach = gaussian_reach(smoothing)
        shades = trim(gaussian_mean(surround(shades, reach), smoothing), reach)
    return to_bytes(fill_nearest(shades, valid)), valid


# --- areas


@tools.tool(
    "contours_to_polygons",
    "Contours to polygons",
    inputs=[MASK],
    outputs=[VECTOR],
    params=[
        BAND,
        Param(
            "minimum",
            "number",
            None,
            help="Objects are cells with at least this value, instead of all but 0",
        ),
        Param(
            "maximum",
            "number",
            None,
            help="Objects are cells with at most this value, instead of all but 0",
        ),
        Param(
            "fill_holes",
            "boolean",
            False,
            help="Fill the holes in the objects, with everything in them",
        ),
        Param(
            "smallest",
            "integer",
            1,
            minimum=1,
            help="Leave out objects with fewer cells",
        ),
        Param(
            "simplify",
            "number",
            0,
            minimum=0,
            maximum=100,
            help="How far the outline may move to get smoother, in cells; 1 removes the"
            " steps of slanted borders",
        ),
    ],
)
def contours_to_polygons(
    context: RunContext,
    raster: Raster,
    band: int,
    minimum: float | None,
    maximum: float | None,
    fill_holes: bool,
    smallest: int,
    simplify: float,
) -> Vector:
    """Draw the outlines of the objects in a mask, or of a range of values, as polygons.

    An object is a group of cells that share sides; cells that touch only at a corner
    give separate polygons. The outlines follow the edges of the cells. Fields: "cells",
    and "area" in square metres, both before the outline is simplified.

    In contrast to "Raster to polygons", cells with different values become one object.
    """
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ToolError("The minimum is above the maximum")
    with open_raster(raster) as reader:
        objects, valid = read_mask(reader, band)
        if minimum is not None or maximum is not None:
            values = reader.read_all(band)
            objects = valid.copy()
            # Limits beyond the type of the cells become infinite, which is right here.
            with np.errstate(over="ignore", invalid="ignore"):
                if minimum is not None:
                    objects &= values >= minimum
                if maximum is not None:
                    objects &= values <= maximum
        if fill_holes:
            labels, boxes = components(~objects, True)
            left, top, width, height = boxes[:, :4].T
            hole = (left > 0) & (top > 0) & (left + width < objects.shape[1])
            hole &= top + height < objects.shape[0]
            objects |= np.concatenate([[False], hole])[labels]
        context.progress(0.3)
        labels, boxes = components(objects, False)
        kept = boxes[:, 4] >= smallest
        if np.count_nonzero(kept) > 1_000_000:
            raise ToolError(
                "There are more than 1,000,000 objects; raise the smallest number of"
                " cells"
            )
        labels = np.where(np.concatenate([[False], kept])[labels], labels, 0)
        areas = true_areas(labels, len(boxes), reader.grid)
        context.log(f"{np.count_nonzero(kept):,} objects")

        def rows() -> Iterator[tuple[Any, ...]]:
            for number, (geometry, label) in enumerate(
                shape_polygons(labels, reader.grid)
            ):
                if number % 10_000 == 0:
                    context.progress(0.5)
                yield geometry, int(boxes[label - 1, 4]), float(areas[label - 1])

        tolerance = simplify * math.sqrt(math.prod(reader.grid.size))
        return store_shapes(
            Workspace.of(context),
            context,
            reader.grid.crs,
            [("cells", "bigint"), ("area", "double precision")],
            rows(),
            name=named(raster, "outlines"),
            shape="ST_MakeValid({})"
            if not simplify
            else _simplified(reader.grid, tolerance),
        )


def _simplified(grid: Grid, tolerance: float) -> Any:
    """Return SQL that simplifies an outline by a distance in units of the grid."""
    if grid.crs.to_epsg() is None:
        raise ToolError(
            "The raster has no EPSG code, so the outlines cannot be simplified"
        )
    return f"ST_MakeValid(ST_SimplifyPreserveTopology({{}}, {tolerance!r}))"


@tools.tool(
    "template_matching",
    "Template matching",
    inputs=[
        RASTER,
        Port("template", "raster", help="Small image of what to look for"),
    ],
    outputs=[VECTOR],
    params=[
        Param(
            "band",
            "integer",
            1,
            minimum=1,
            help="Number of the band to compare, in both images",
        ),
        Param(
            "score",
            "number",
            0.8,
            minimum=0.1,
            maximum=1,
            help="How similar a place has to be: 1 is a perfect copy, 0 nothing in"
            " common",
        ),
        _count(1000, "places"),
    ],
)
def template_matching(
    context: RunContext,
    raster: Raster,
    template: Raster,
    band: int,
    score: float,
    count: int,
) -> Vector:
    """Find all places that look like a small image, such as a sign or a type of house.

    Clip the template from the image, or from another one of the same kind. Brightness
    and contrast may differ, but not size and direction. The result has a box for each
    place, with the field "score"; the best comes first. Boxes whose centres are nearer
    than half a template are taken for the same place.

    The template is read with the cell size of the image. Its empty cells do not count.
    Places with empty cells in the image are left out.
    """
    with open_raster(raster) as reader:
        check_amounts(reader)
        reader.check_band(band)
        cells, valid = read_whole(reader, [band])
        pattern = _template(context, template, reader.grid, band)
        known = ~np.isnan(pattern)
        height, width = pattern.shape
        if height > valid.shape[0] or width > valid.shape[1]:
            raise ToolError("The template is larger than the image")
        if np.count_nonzero(known) < 4 or not np.nanstd(pattern) > 0:
            raise ToolError("The template shows nothing: it has only one value")
        middle, spread = np.nanmean(pattern), np.nanstd(pattern)
        image = fill_nearest(cells[0], valid)
        context.progress(0.2)
        with opencv():
            scores = _scores(
                (image - image.mean()) / (image.std() or 1),
                np.where(known, (pattern - middle) / spread, 0),
                known,
            )
            empty = cv2.boxFilter(
                (~valid).astype(np.float64),
                cv2.CV_64F,
                (width, height),
                anchor=(0, 0),
                normalize=False,
            )[: scores.shape[0], : scores.shape[1]]
        scores[empty > 0.5] = -1
        context.progress(0.7)
        found = _best(scores, score, count, height, width)
        context.log(f"{len(found):,} places")
        west, _, _, north = reader.grid.bounds
        dx, dy = reader.grid.size
        rows = []
        for row, column, value in found:
            left, top = west + column * dx, north - row * dy
            right, bottom = left + width * dx, top - height * dy
            ring = [(left, top), (left, bottom), (right, bottom), (right, top)]
            rows.append(({"type": "Polygon", "coordinates": [[*ring, ring[0]]]}, value))
        return store_shapes(
            Workspace.of(context),
            context,
            reader.grid.crs,
            [("score", "double precision")],
            rows,
            name=named(raster, "matches"),
        )


def _template(context: RunContext, template: Raster, grid: Grid, band: int) -> Cells:
    """Read a template with the cell size and system of the image."""
    with open_raster(template) as reader:
        check_amounts(reader)
        reader.check_band(band)
        own = reader.grid
        same = own.crs == grid.crs and np.allclose(own.size, grid.size, rtol=1e-3)
        if same:
            own.limit(4_000_000)
            return reader.read_all(band).astype(np.float64)
    try:
        west, south, east, north = rasterio.warp.transform_bounds(
            own.crs, grid.crs, *own.bounds
        )
    except RasterioError as exc:
        raise ToolError(f"The position of the template is not clear: {exc}") from exc
    dx, dy = grid.size
    fitted = Grid(
        grid.crs,
        rasterio.Affine(dx, 0, west, 0, -dy, north),
        max(1, round((east - west) / dx)),
        max(1, round((north - south) / dy)),
    )
    fitted.limit(4_000_000)
    context.log("The template is converted to the cell size of the image")
    finer = own.crs == grid.crs and own.size[0] < dx
    with open_raster(template, fitted, "average" if finer else "bilinear") as reader:
        return reader.read_all(band).astype(np.float64)


def _scores(image: Cells, pattern: Cells, known: Cells) -> Cells:
    """Return the correlation of a template with each place it can have."""
    weights = known.astype(np.float32)
    total = float(known.sum())
    common = cv2.matchTemplate(
        image.astype(np.float32), pattern.astype(np.float32), cv2.TM_CCORR
    ).astype(np.float64)
    sums = cv2.matchTemplate(image.astype(np.float32), weights, cv2.TM_CCORR).astype(
        np.float64
    )
    squares = cv2.matchTemplate(
        (image * image).astype(np.float32), weights, cv2.TM_CCORR
    ).astype(np.float64)
    # The template has mean 0 and spread 1.
    variance = squares / total - (sums / total) ** 2
    # Even areas would give random scores.
    even = variance < 1e-5
    return np.where(
        even, -1.0, common / total / np.sqrt(np.where(even, 1, variance))
    ).clip(-1, 1)


def _best(
    scores: Cells, limit: float, count: int, height: int, width: int
) -> list[tuple[int, int, float]]:
    """Return rows, columns and scores of the best places that are apart."""
    window = np.ones((max(1, height // 2) | 1, max(1, width // 2) | 1), np.uint8)
    top = (scores >= limit - 1e-6) & (scores >= cv2.dilate(scores, window))
    rows, columns = np.nonzero(top)
    order = np.argsort(-scores[rows, columns], kind="stable")[:MOST]
    found: list[tuple[int, int, float]] = []
    taken = np.zeros((0, 2))
    for row, column in zip(rows[order].tolist(), columns[order].tolist(), strict=True):
        near = np.abs(taken - (row, column)) < (height / 2, width / 2)
        if near.all(axis=1).any():
            continue
        found.append((row, column, float(scores[row, column])))
        taken = np.vstack([taken, (row, column)])
        if len(found) == count:
            break
    return found


@tools.tool(
    "find_text_areas",
    "Find text areas",
    inputs=[RASTER],
    outputs=[VECTOR],
    params=[
        BAND,
        _cells("smallest", 8, "Lowest height of letters", 4),
        _cells("largest", 60, "Greatest height of letters", 4),
        Param(
            "letters",
            "integer",
            3,
            minimum=1,
            maximum=100,
            help="Letters that have to stand side by side",
        ),
        Param(
            "gap",
            "number",
            1,
            minimum=0.1,
            maximum=10,
            help="Widest gap between two letters, as a multiple of their height",
        ),
    ],
)
def find_text_areas(
    context: RunContext,
    raster: Raster,
    band: int,
    smallest: float,
    largest: float,
    letters: int,
    gap: float,
) -> Vector:
    """Find places that are likely to be text, such as the labels of a scanned map.

    Even areas with the size of letters are searched (MSER), and those of similar height
    that stand side by side in a row become one box. Fields: "letters", and "height" of
    the text in metres. The text itself is not read.

    Only horizontal text is found, dark on bright or bright on dark. Symbols, dashed
    lines and hatching can look like text; not every label is found.
    """
    if smallest > largest:
        raise ToolError("The lowest height is above the greatest")
    with open_raster(raster) as reader:
        reader.check_band(band)
        [image], valid = filled_bytes(reader, [band], context)
        if min(image.shape) < 3:
            raise ToolError("No text was found: the image is too small")
        most = int(min(image.size - 1, largest * largest * 2))
        with opencv():
            finder = cv2.MSER_create(delta=5, min_area=5, max_area=max(6, most))
            _, boxes = finder.detectRegions(image)
        context.progress(0.6)
        boxes = np.asarray(boxes, np.int64).reshape(-1, 4)
        wide, high = boxes[:, 2], boxes[:, 3]
        fits = (high >= smallest) & (high <= largest) & (wide <= 1.5 * high)
        lines = _lines_of_text(boxes[fits], image.shape, gap)
        height = cell_metres(reader.grid)[1]
        rows = []
        for left, top, right, bottom, number in lines:
            if number < letters or not valid[top:bottom, left:right].any():
                continue
            xs, ys = to_map(
                reader.grid,
                [left - 0.5, right - 0.5],
                [top - 0.5, bottom - 0.5],
            )
            (west, east), (north, south) = xs.tolist(), ys.tolist()
            ring = [(west, north), (west, south), (east, south), (east, north)]
            shape = {"type": "Polygon", "coordinates": [[*ring, ring[0]]]}
            rows.append((shape, number, (bottom - top) * height))
        return store_shapes(
            Workspace.of(context),
            context,
            reader.grid.crs,
            [("letters", "integer"), ("height", "double precision")],
            rows,
            name=named(raster, "text areas"),
        )


def _lines_of_text(
    boxes: Cells, shape: tuple[int, ...], gap: float
) -> list[tuple[int, int, int, int, int]]:
    """Join boxes that stand side by side.

    Returns:
        Left, top, right and bottom cell border of each line, and its letters.
    """
    if not len(boxes):
        return []
    # The middle of each letter, made wider, touches that of the next one.
    joined = np.zeros(shape, np.uint8)
    for left, top, width, height in boxes.tolist():
        reach = math.ceil(gap * height / 2)
        joined[
            top + height // 4 : top + height - height // 4,
            max(0, left - reach) : left + width + reach,
        ] = 1
    labels, _ = components(joined > 0, True)
    middle_row = boxes[:, 1] + boxes[:, 3] // 2
    middle_column = boxes[:, 0] + boxes[:, 2] // 2
    line = labels[middle_row, middle_column]
    found = []
    for number in np.unique(line).tolist():
        inside = boxes[line == number]
        left, top = inside[:, 0].min(), inside[:, 1].min()
        right = (inside[:, 0] + inside[:, 2]).max()
        bottom = (inside[:, 1] + inside[:, 3]).max()
        found.append((int(left), int(top), int(right), int(bottom), _apart(inside)))
    return found


def _apart(boxes: Cells) -> int:
    """Count the boxes in a line that do not overlap in width.

    The same letter is found several times, and so are the holes in it.
    """
    count, end = 0, -1
    for left, right in sorted(
        zip(boxes[:, 0].tolist(), (boxes[:, 0] + boxes[:, 2]).tolist(), strict=True),
        key=lambda box: box[1],
    ):
        if left >= end:
            count, end = count + 1, right
    return count
