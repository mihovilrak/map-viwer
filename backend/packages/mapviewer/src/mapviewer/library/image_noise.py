"""Image processing: filters against noise, speckle, stripes, gaps and haze."""

from __future__ import annotations

import math
from collections.abc import Callable

import cv2
import numpy as np
from scipy import ndimage

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.errors import ToolError
from mapviewer.library._images import (
    BANDS,
    RASTER,
    RESULT,
    SMALL_BLOCK,
    blocks,
    box_mean,
    box_moments,
    box_total,
    check_amounts,
    chosen_bands,
    extreme,
    fill_nearest,
    filter_image,
    gaussian_mean,
    gaussian_reach,
    image_layout,
    like_input,
    median,
    names_of,
    opencv,
    radius_param,
    read_bands,
    read_whole,
    scale_of,
    steps_in,
    to_bytes,
    tone_range,
    trim,
    weighted_mean,
    write_blocks,
    write_whole,
)
from mapviewer.library._raster import Reader, open_raster
from mapviewer.library._raster_math import Cells, Window
from mapviewer.tools import Param, tools

# --- plain filters


@tools.tool(
    "box_blur",
    "Box blur",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[radius_param(100)],
)
def box_blur(context: RunContext, raster: Raster, radius: int) -> Raster:
    """Replace each cell by the mean of the square window around it, in all bands.

    The type of the cells stays. Empty cells do not count and stay empty.
    """
    return filter_image(
        context, raster, radius, "blurred", lambda cells: box_mean(cells, radius)
    )


@tools.tool(
    "gaussian_blur",
    "Gaussian blur",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "sigma",
            "number",
            1.5,
            minimum=0.1,
            maximum=100,
            help="Strength: standard deviation of the bell curve, in cells",
        )
    ],
)
def gaussian_blur(context: RunContext, raster: Raster, sigma: float) -> Raster:
    """Blur an image softly, in all bands: near cells count more than distant ones.

    The weights follow a bell curve and are used up to four times sigma. The type of the
    cells stays. Empty cells do not count and stay empty.
    """
    return filter_image(
        context,
        raster,
        gaussian_reach(sigma),
        "blurred",
        lambda cells: gaussian_mean(cells, sigma),
    )


@tools.tool(
    "median_blur",
    "Median blur",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[radius_param(10)],
)
def median_blur(context: RunContext, raster: Raster, radius: int) -> Raster:
    """Replace each cell by the median of the square window around it, in all bands.

    This removes single wrong cells completely and keeps edges sharp. The type of the
    cells stays. Empty cells do not count and stay empty.

    A radius above 2 is fast for 8 bit images only.
    """
    return filter_image(
        context, raster, radius, "blurred", lambda cells: median(cells, radius)
    )


# --- filters that keep edges


def _difference(what: str) -> Param:
    return Param("difference", "number", None, minimum=1e-9, maximum=1e100, help=what)


def _usual(
    reader: Reader, difference: float | None, share: float, context: RunContext
) -> float:
    """Return a difference between values; a share of the whole range if not given."""
    if difference is not None:
        return difference
    low, high = tone_range(reader, reader.bands, context)
    found = (high - low) * share or 1.0
    context.log(f"Difference: {found:g}")
    return found


@tools.tool(
    "bilateral_filter",
    "Bilateral filter",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        radius_param(15, 3),
        _difference(
            "Difference between cells, in units of the values, from which on they"
            " hardly influence each other; a tenth of the range from black to white"
            " if empty"
        ),
        Param(
            "sigma",
            "number",
            None,
            minimum=0.1,
            maximum=100,
            help="How quickly the influence falls with the distance: standard deviation"
            " in cells; half the radius if empty",
        ),
    ],
)
def bilateral_filter(
    context: RunContext,
    raster: Raster,
    radius: int,
    difference: float | None,
    sigma: float | None,
) -> Raster:
    """Smooth even areas, but keep edges sharp.

    Each cell becomes a mean of the round window around it, in which cells count less if
    they are further away or have a different value. The differences of all bands are
    added up, so that all bands keep the same edges.

    The type of the cells stays. Empty cells do not count and stay empty. Large windows
    are slow.
    """
    spread = sigma or radius / 2
    with open_raster(raster) as reader:
        check_amounts(reader)
        limit = _usual(reader, difference, 0.1, context)
        steps = steps_in(radius, "circle")

        def part(window: Window) -> Cells:
            cells = read_bands(reader, reader.bands, window, radius)
            middle = trim(cells, radius)

            def weight(near: Cells, down: int, right: int) -> Cells:
                apart = np.abs(near - middle).sum(axis=0) / limit
                far = (down * down + right * right) / (spread * spread)
                return np.exp(-0.5 * (apart * apart + far))

            return weighted_mean(cells, radius, steps, weight, context)

        layout = like_input(reader, context)
        return write_blocks(
            context,
            raster,
            reader,
            layout,
            "smoothed",
            part,
            start=0.1,
            size=SMALL_BLOCK,
        )


@tools.tool(
    "non_local_means",
    "Non-local means",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        _difference(
            "Strength, in units of the values: about the standard deviation of the"
            " noise; a twentieth of the range from black to white if empty"
        ),
        Param(
            "patch",
            "integer",
            2,
            minimum=1,
            maximum=5,
            help="Size of the areas to compare: cells on each side of the centre",
        ),
        Param(
            "search",
            "integer",
            7,
            minimum=1,
            maximum=15,
            help="How far to look for similar areas, in cells",
        ),
    ],
)
def non_local_means(
    context: RunContext,
    raster: Raster,
    difference: float | None,
    patch: int,
    search: int,
) -> Raster:
    """Remove strong noise and keep texture and fine lines.

    Each cell becomes a mean of cells nearby whose surroundings look the same. All bands
    are compared together.

    The type of the cells stays. Empty cells do not count and stay empty. This is slow:
    the time grows with the square of the search distance.
    """
    reach = patch + search
    with open_raster(raster) as reader:
        check_amounts(reader)
        limit = _usual(reader, difference, 0.05, context)

        def part(window: Window) -> Cells:
            cells = read_bands(reader, reader.bands, window, reach)
            # The areas around the cells of the result.
            middle = trim(cells, search)

            def weight(_near: Cells, down: int, right: int) -> Cells:
                top, left = search + down, search + right
                other = cells[
                    :, top : top + middle.shape[1], left : left + middle.shape[2]
                ]
                squares = (other - middle) ** 2
                known = ~np.isnan(squares)
                if known.all():
                    # Without gaps, the sum over the bands is enough.
                    sums = box_total(squares.sum(axis=0), patch)
                    apart = sums / (len(cells) * (2 * patch + 1) ** 2)
                else:
                    sums = box_total(np.where(known, squares, 0).sum(axis=0), patch)
                    counts = box_total(known.sum(axis=0, dtype=float), patch)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        apart = sums / counts
                return np.exp(-trim(apart, patch) / (limit * limit))

            steps = steps_in(search, "square")
            return weighted_mean(cells, reach, steps, weight, context)

        layout = like_input(reader, context)
        return write_blocks(
            context,
            raster,
            reader,
            layout,
            "smoothed",
            part,
            start=0.1,
            size=SMALL_BLOCK,
        )


@tools.tool(
    "wiener_filter",
    "Wiener filter",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        radius_param(50, 2),
        Param(
            "noise",
            "number",
            None,
            minimum=0,
            help="Standard deviation of the noise, in units of the values; estimated"
            " for each band if empty",
        ),
    ],
)
def wiener_filter(
    context: RunContext, raster: Raster, radius: int, noise: float | None
) -> Raster:
    """Smooth even areas strongly, and areas with much detail hardly at all.

    Mean and variance are measured in a square window around each cell. Where the
    variance is not larger than that of the noise, the cell becomes the mean. If the
    noise is not given, the mean variance in all windows is used for it.

    The type of the cells stays. Empty cells do not count and stay empty.
    """
    with open_raster(raster) as reader:
        check_amounts(reader)
        if noise is None:
            total, count = np.zeros(len(reader.bands)), np.zeros(len(reader.bands))
            for window in blocks(reader.grid, context):
                cells = read_bands(reader, reader.bands, window, radius)
                variance = trim(box_moments(cells, radius)[1], radius)
                known = ~np.isnan(variance)
                total += np.where(known, variance, 0).sum(axis=(1, 2))
                count += known.sum(axis=(1, 2))
            levels = total / np.maximum(count, 1)
            for band, level in zip(reader.bands, levels, strict=True):
                context.log(f"Noise of band {band}: {math.sqrt(level):.4g}")
        else:
            levels = np.full(len(reader.bands), noise * noise)

        def part(window: Window) -> Cells:
            cells = read_bands(reader, reader.bands, window, radius)
            mean, variance = box_moments(cells, radius)
            level = levels[:, None, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                share = np.where(variance > level, 1 - level / variance, 0)
            return trim(mean + share * (cells - mean), radius)

        layout = like_input(reader, context)
        return write_blocks(
            context, raster, reader, layout, "smoothed", part, start=0.3
        )


# --- speckle

Speckle = Callable[[Cells, Cells, Cells], Cells]
"""Gets cells, their mean and their relative variance; returns the new cells."""


def _speckle(
    context: RunContext, raster: Raster, radius: int, function: Speckle
) -> Raster:
    """Apply a filter that gets the cells and the relative variance around them."""
    with open_raster(raster) as reader:
        check_amounts(reader)

        def part(window: Window) -> Cells:
            cells = read_bands(reader, reader.bands, window, radius)
            if np.nanmin(cells, initial=0) < 0:
                raise ToolError(
                    "The image has negative values. Speckle filters need intensity or"
                    " amplitude; convert decibels to one of them first"
                )
            mean, variance = box_moments(cells, radius)
            with np.errstate(divide="ignore", invalid="ignore"):
                relative = np.where(mean > 0, variance / (mean * mean), 0)
            return function(cells, mean, relative)

        return write_blocks(
            context,
            raster,
            reader,
            like_input(reader, context),
            "despeckled",
            part,
            size=SMALL_BLOCK,
        )


@tools.tool(
    "lee_speckle_filter",
    "Lee speckle filter",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        radius_param(25, 3),
        Param(
            "looks",
            "number",
            1,
            minimum=0.1,
            maximum=1000,
            help="Equivalent number of looks, from the description of the image: 1 for"
            " single look intensity, about 4.4 for Sentinel-1 GRD; higher values smooth"
            " less",
        ),
    ],
)
def lee_speckle_filter(
    context: RunContext, raster: Raster, radius: int, looks: float
) -> Raster:
    """Reduce the speckle of radar images and keep edges and bright objects.

    Where the values around a cell vary no more than speckle does, the cell becomes
    their mean. The more they vary, the more of its own value it keeps.

    The image has to hold intensity or amplitude, not decibels. The type of the cells
    stays. Empty cells do not count and stay empty.
    """

    def smooth(cells: Cells, mean: Cells, relative: Cells) -> Cells:
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(relative > 0, 1 - 1 / looks / relative, 0).clip(0, 1)
        return trim(mean + share * (cells - mean), radius)

    return _speckle(context, raster, radius, smooth)


@tools.tool(
    "frost_speckle_filter",
    "Frost speckle filter",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        radius_param(10, 2),
        Param(
            "damping",
            "number",
            2,
            minimum=0.01,
            maximum=100,
            help="Higher values keep more edges, lower ones smooth more",
        ),
    ],
)
def frost_speckle_filter(
    context: RunContext, raster: Raster, radius: int, damping: float
) -> Raster:
    """Reduce the speckle of radar images with weights that fall with the distance.

    Each cell becomes a mean of the square window around it. Where the values vary much,
    the weights fall quickly, so that edges are kept: they are exp(-damping x V x
    distance), with V the variance divided by the square of the mean, and the distance
    in cells.

    The image has to hold intensity or amplitude, not decibels. The type of the cells
    stays. Empty cells do not count and stay empty.
    """
    steps = steps_in(radius, "square")

    def smooth(cells: Cells, _mean: Cells, relative: Cells) -> Cells:
        rate = -damping * trim(relative, radius)
        return weighted_mean(
            cells,
            radius,
            steps,
            lambda _near, down, right: np.exp(rate * math.hypot(down, right)),
            context,
        )

    return _speckle(context, raster, radius, smooth)


# --- colours, stripes, gaps and haze

_SHIFTS = 5
"""How often the window of the mean shift filter moves at most."""


@tools.tool(
    "mean_shift_filter",
    "Mean shift filter",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        radius_param(20, 5),
        Param(
            "difference",
            "number",
            20,
            minimum=1,
            maximum=255,
            help="Colours that differ less than this belong together; black and white"
            " differ by 255 in each band",
        ),
        BANDS,
    ],
)
def mean_shift_filter(
    context: RunContext, raster: Raster, radius: int, difference: float, bands: str
) -> Raster:
    """Flatten areas of similar colour, so that an image looks painted.

    From each cell, a window moves to where the cells of similar colour are, up to five
    times, and the cell gets their mean colour. This is a good preparation for finding
    objects.

    One to three bands can be used. The result has values from 0 to 255; other types
    than 8 bit are first stretched from the lowest to the highest value. Cells that are
    empty in one band stay empty; those around them see the nearest colour there.
    """
    with open_raster(raster) as reader:
        check_amounts(reader)
        chosen = chosen_bands(reader, bands)
        if len(chosen) > 3:
            raise ToolError("Choose at most three bands")
        scale = scale_of(reader, chosen, context)
        reach = radius * (_SHIFTS + 1)
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, _SHIFTS, 1)

        def part(window: Window) -> Cells:
            # The nearest cell with data can be as far away again.
            cells = scale.apply(read_bands(reader, chosen, window, 2 * reach))
            valid = ~np.isnan(cells).any(axis=0)
            filled = to_bytes(fill_nearest(cells, valid))
            pixels = np.zeros((*valid.shape, 3), np.uint8)
            pixels[..., : len(chosen)] = np.moveaxis(filled, 0, -1)
            with opencv():
                result = cv2.pyrMeanShiftFiltering(
                    pixels, radius, difference, maxLevel=0, termcrit=criteria
                )
            planes = np.moveaxis(result, -1, 0)[: len(chosen)]
            return trim(np.where(valid, planes, np.nan), 2 * reach)

        layout = image_layout(reader, context, names_of(reader, chosen))
        return write_blocks(
            context, raster, reader, layout, "flattened", part, start=0.1
        )


@tools.tool(
    "remove_stripes",
    "Remove stripes",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "direction",
            "choice",
            "rows",
            choices=("rows", "columns"),
            help="Whether the stripes run along the rows or the columns of the image",
        ),
        Param(
            "width",
            "number",
            10,
            minimum=1,
            maximum=200,
            help="Differences between rows that change over more rows than this are"
            " kept, because they belong to the image",
        ),
    ],
)
def remove_stripes(
    context: RunContext, raster: Raster, direction: str, width: float
) -> Raster:
    """Remove stripes that a scanner left, because its sensors were not equal.

    Each cell is compared with those above and below it. What most cells of a row have
    in common in these differences (the mean of the middle half) is the stripe, and is
    subtracted from the row. Each band is corrected by itself.

    The stripes have to run exactly along the rows or columns: use the original image,
    not one that was turned or reprojected. Objects that fill more than a quarter of a
    row can leave weak stripes, and near the first and last row some of them can remain.
    The type of the cells stays.
    """
    with open_raster(raster) as reader:
        check_amounts(reader)
        cells, _ = read_whole(reader, reader.bands)
        strongest = 0.0
        for number, plane in enumerate(cells):
            context.progress(0.8 * number / len(cells))
            turned = plane.T if direction == "columns" else plane
            offsets = _middle_mean(_from_neighbours(turned, width, context))
            offsets[np.isnan(offsets)] = 0
            turned -= offsets[:, None]
            strongest = max(strongest, float(np.abs(offsets).max()))
        context.log(f"The strongest stripe differs by {strongest:.4g}")
        return write_whole(
            context,
            raster,
            reader,
            like_input(reader, context),
            "without stripes",
            cells,
        )


def _from_neighbours(cells: Cells, width: float, context: RunContext) -> Cells:
    """Return how much each cell differs from a smooth line through its column.

    The line is fitted to the cells nearby, with weights that follow a bell curve, so
    that a steady change from top to bottom is no difference.
    """
    steps = np.arange(-math.ceil(4 * width), math.ceil(4 * width) + 1)
    weights = np.exp(-0.5 * (steps / width) ** 2)
    kernels = [weights, weights * steps, weights * steps**2]
    result = np.empty(cells.shape)
    for first in range(0, cells.shape[1], 512):
        context.check_cancelled()
        part = cells[:, first : first + 512]
        known = ~np.isnan(part)
        centre = part[known].mean() if known.any() else 0.0
        values = np.where(known, part - centre, 0)

        def total(kernel: Cells, data: Cells) -> Cells:
            return ndimage.correlate1d(data, kernel, axis=0, mode="constant")

        there = known.astype(np.float64)
        s0, s1, s2 = (total(kernel, there) for kernel in kernels)
        t0, t1 = (total(kernel, values) for kernel in kernels[:2])
        below = s0 * s2 - s1 * s1
        with np.errstate(divide="ignore", invalid="ignore"):
            line = np.where(
                below > 1e-9 * s0 * s2, (s2 * t0 - s1 * t1) / below, t0 / s0
            )
        result[:, first : first + 512] = np.where(known, values - line, np.nan)
    return result


def _middle_mean(cells: Cells) -> Cells:
    """Return the mean of the middle half of the values in each row."""
    ordered = np.sort(cells, axis=1)
    known = np.count_nonzero(~np.isnan(ordered), axis=1)
    sums = np.pad(np.cumsum(np.nan_to_num(ordered), axis=1), ((0, 0), (1, 0)))
    lower, line = known // 4, np.arange(len(known))
    upper = known - lower
    with np.errstate(divide="ignore", invalid="ignore"):
        return (sums[line, upper] - sums[line, lower]) / (upper - lower)


@tools.tool(
    "inpaint_gaps",
    "Inpaint gaps",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "damaged_value",
            "number",
            None,
            help="Also repair cells with this value in all bands, such as 0 for black"
            " scratches",
        ),
        Param(
            "largest",
            "integer",
            10_000,
            minimum=1,
            help="Leave gaps with more cells than this as they are, such as the empty"
            " border of a turned image",
        ),
        radius_param(20, 3),
        Param(
            "method",
            "choice",
            "Telea",
            choices=("Telea", "Navier-Stokes"),
            help="Telea is a weighted mean of the cells around; Navier-Stokes continues"
            " lines better",
        ),
    ],
)
def inpaint_gaps(
    context: RunContext,
    raster: Raster,
    damaged_value: float | None,
    largest: int,
    radius: int,
    method: str,
) -> Raster:
    """Repair scratches, dead cells and small gaps from their surroundings.

    Empty cells are filled from the border of the gap to its middle, so that edges and
    colours continue into it. All other cells stay as they are, and so does the type.

    This makes an image look whole; the new cells are no measurements. For heights and
    the like, "Fill nodata" is better.
    """
    code = cv2.INPAINT_TELEA if method == "Telea" else cv2.INPAINT_NS
    with open_raster(raster) as reader:
        check_amounts(reader)
        cells, _ = read_whole(reader, reader.bands)
        empty = np.isnan(cells)
        damaged = np.zeros(empty.shape[1:], bool)
        if damaged_value is not None:
            damaged = (cells == damaged_value).all(axis=0)
            if damaged.all():
                raise ToolError("All cells have the damaged value")
        result = cells.copy()
        repaired = kept = 0
        for number, plane in enumerate(result):
            context.progress(0.8 * number / len(result))
            gaps = empty[number] | damaged
            if gaps.all():
                raise ToolError(f"Band {reader.bands[number]} has no cells with data")
            if not gaps.any():
                continue
            with opencv():
                _, labels, sizes, _ = cv2.connectedComponentsWithStats(
                    gaps.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S
                )
                small = sizes[:, cv2.CC_STAT_AREA] <= largest
                small[0] = False
                wanted = small[labels]
                kept += int(np.count_nonzero(gaps & ~wanted))
                if not wanted.any():
                    continue
                known = plane[~gaps]
                # Telea's method in OpenCV is off by up to 1.4, whatever the range is.
                centre, spread = known.mean(), (np.ptp(known) or 1.0) / 65_535
                scaled = fill_nearest((plane - centre) / spread, ~gaps)
                new = cv2.inpaint(
                    scaled.astype(np.float32), wanted.astype(np.uint8), radius, code
                )
            plane[wanted] = new[wanted] * spread + centre
            repaired += int(np.count_nonzero(wanted))
        context.log(f"{repaired:,} cells were repaired")
        if kept:
            context.log(f"{kept:,} cells are in gaps that are too large")
        return write_whole(
            context, raster, reader, like_input(reader, context), "repaired", result
        )


@tools.tool(
    "haze_removal",
    "Haze removal",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "strength",
            "number",
            0.8,
            minimum=0.05,
            maximum=1,
            help="Share of the haze to remove; some haze looks natural in the distance",
        ),
        radius_param(30, 7),
        Param(
            "bands",
            "text",
            "",
            help="Numbers of the visible bands, such as 1, 2, 3; all if empty",
        ),
    ],
)
def haze_removal(
    context: RunContext, raster: Raster, strength: float, radius: int, bands: str
) -> Raster:
    """Clear an image that was taken through haze or thin fog.

    In a clear image, nearly every small area has a cell that is dark in at least one
    band. How bright the darkest cell in the window is shows how thick the haze is, and
    the brightest of those places show its colour (dark channel method).

    This suits photos and images in natural colours. Large white areas such as snow or
    clouds are taken for haze and get too dark. The window should be larger than white
    roofs. The type of the cells stays; cells that are empty in one band are empty in
    the result.
    """
    window_cells = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    wide = 4 * radius
    reach = radius + 2 * wide
    with open_raster(raster) as reader:
        check_amounts(reader)
        chosen = chosen_bands(reader, bands)
        if len(chosen) < 2:
            raise ToolError("Haze can only be told apart with at least two bands")
        black, white = tone_range(reader, chosen, context)
        if black == white:
            raise ToolError("The image has the same value everywhere")

        def read(window: Window, pad: int) -> Cells:
            cells = (read_bands(reader, chosen, window, pad) - black) / (white - black)
            cells[:, np.isnan(cells).any(axis=0)] = np.nan
            return cells

        def dark(cells: Cells) -> Cells:
            return extreme(cells.min(axis=0), window_cells, highest=False)

        # Cells and colours by the brightness of the darkest cell around.
        counts, colours = np.zeros(1001), np.zeros((len(chosen), 1001))
        for window in blocks(reader.grid, context):
            cells = read(window, radius)
            with opencv():
                level = trim(dark(cells), radius)
            known = ~np.isnan(level)
            place = np.rint(level[known] * 1000).astype(np.int64)
            counts += np.bincount(place, minlength=1001)
            for total, plane in zip(colours, trim(cells, radius), strict=True):
                total += np.bincount(place, plane[known], minlength=1001)
        if not counts.any():
            raise ToolError("There are no cells with data in all bands")
        context.progress(0.3)
        above = np.cumsum(counts[::-1])[::-1]
        haziest = above <= max(above[0] / 1000, counts[counts > 0][-1])
        haze = (colours[:, haziest].sum(axis=1) / counts[haziest].sum()).clip(0.05, 1)
        shown = ", ".join(f"{v * (white - black) + black:.4g}" for v in haze)
        context.log(f"Colour of the haze: {shown}")
        colour = haze[:, None, None]

        def part(window: Window) -> Cells:
            cells = read(window, reach)
            grey = cells.mean(axis=0)
            with opencv():
                clear = 1 - strength * dark(cells / colour)
                clear = trim(_follow(clear, grey, wide), reach)
            cells = trim(cells, reach)
            result = (cells - colour) / clear.clip(0.1, 1) + colour
            return result * (white - black) + black

        layout = like_input(reader, context, chosen)
        return write_blocks(
            context, raster, reader, layout, "without haze", part, start=0.3
        )


def _follow(cells: Cells, guide: Cells, radius: int) -> Cells:
    """Smooth cells so that they keep the edges of another image (guided filter)."""
    mean, variance = box_moments(guide, radius)
    level = box_mean(cells, radius)
    slope = (box_mean(cells * guide, radius) - mean * level) / (variance + 1e-3)
    return box_mean(slope, radius) * guide + box_mean(level - slope * mean, radius)
