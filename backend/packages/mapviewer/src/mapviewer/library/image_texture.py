"""Image processing: texture, and filters by the length of waves."""

from __future__ import annotations

import math
from collections.abc import Callable

import cv2
import numpy as np
import scipy.fft

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.errors import ToolError
from mapviewer.library._images import (
    RASTER,
    RESULT,
    change_filter,
    check_amounts,
    fill_nearest,
    filter_band,
    has_empty_cells,
    like_input,
    opencv,
    radius_param,
    read_bands,
    read_whole,
    tone_range,
    trim,
    write_blocks,
    write_whole,
)
from mapviewer.library._raster import BAND, Layout, open_raster
from mapviewer.library._raster_math import NEIGHBOURS, Cells, Window
from mapviewer.tools import Param, tools

MEASURES = (
    "contrast",
    "dissimilarity",
    "homogeneity",
    "correlation",
    "energy",
    "entropy",
)
DIRECTIONS = {
    "east-west": ((0, 1),),
    "north-south": ((1, 0),),
    "north-east": ((1, -1),),
    "south-east": ((1, 1),),
    "all": ((0, 1), (1, 0), (1, -1), (1, 1)),
}


@tools.tool(
    "texture_co_occurrence",
    "Texture (co-occurrence)",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "measure",
            "choice",
            "contrast",
            choices=MEASURES,
            help="What to measure; see the description",
        ),
        radius_param(15, 3),
        Param(
            "levels",
            "integer",
            16,
            minimum=2,
            maximum=32,
            help="Shades that are told apart; more show finer differences but are slow",
        ),
        Param(
            "distance",
            "integer",
            1,
            minimum=1,
            maximum=10,
            help="Compare cells that are this many cells apart",
        ),
        Param(
            "direction",
            "choice",
            "all",
            choices=tuple(DIRECTIONS),
            help="Compare cells in this direction, for textures such as furrows",
        ),
    ],
)
def texture_co_occurrence(
    context: RunContext,
    raster: Raster,
    band: int,
    measure: str,
    radius: int,
    levels: int,
    distance: int,
    direction: str,
) -> Raster:
    """Measure the texture around each cell, for example to tell forest from grass.

    The brightness is divided into levels. All pairs of cells in the window with the
    given distance and direction are compared (Haralick's co-occurrence matrix):

    - contrast: mean square of the difference between their levels; dissimilarity: mean
      difference; both are 0 in even areas
    - homogeneity: 1 in even areas, less the more they differ
    - correlation: 1 if neighbours change together, 0 for random values
    - energy: 1 in even areas, small if there are many different pairs
    - entropy: 0 in even areas, large if there are many different pairs

    8 bit values are divided from 0 to 255, others from the lowest to the highest value.
    Empty cells do not count and stay empty.
    """
    if distance > 2 * radius:
        raise ToolError("The window is smaller than the distance; use a larger radius")
    with open_raster(raster) as reader:
        check_amounts(reader)
        reader.check_band(band)
        low, high = tone_range(reader, [band], context)
        factor = levels / (high - low) if high > low else 0.0
        steps = [(d * distance, r * distance) for d, r in DIRECTIONS[direction]]

        def part(window: Window) -> Cells:
            cells = read_bands(reader, [band], window, radius)[0]
            level = np.floor((cells - low) * factor).clip(0, levels - 1)
            pairs = _Pairs(level, steps, radius)
            with opencv():
                return trim(
                    np.where(
                        np.isnan(cells), np.nan, _measure(pairs, measure, context)
                    ),
                    radius,
                )

        layout = Layout(descriptions=(measure,))
        return write_blocks(context, raster, reader, layout, measure, part, start=0.1)


class _Pairs:
    """Pairs of cells, and sums over those that are completely in a window."""

    def __init__(self, level: Cells, steps: list[tuple[int, int]], radius: int) -> None:
        self.level, self.steps, self.radius = level, steps, radius
        self.sides = []
        height, width = level.shape
        for down, right in steps:
            # A pair is stored in the north-western cell of the box around it.
            first, second = np.full((2, height, width), np.nan)
            box = (slice(0, height - down), slice(0, width - abs(right)))
            east = (slice(0, height - down), slice(abs(right), width))
            south = (slice(down, height), slice(0, width - abs(right)))
            corner = (slice(down, height), slice(abs(right), width))
            first[box] = level[box if right >= 0 else east]
            second[box] = level[corner if right >= 0 else south]
            self.sides.append((first, second, ~np.isnan(first) & ~np.isnan(second)))
        self.count = self.total(lambda a, _: np.ones(a.shape))

    def total(self, function: Callable[[Cells, Cells], Cells]) -> Cells:
        """Sum a function of both cells of each pair over the window of each cell.

        Cells nearer than the radius to the border of the array are wrong.
        """
        result = np.zeros(self.level.shape)
        side, radius = 2 * self.radius + 1, self.radius
        for (down, right), (a, b, valid) in zip(self.steps, self.sides, strict=True):
            sums = cv2.boxFilter(
                np.where(valid, function(a, b), 0.0),
                cv2.CV_64F,
                (side - abs(right), side - down),
                anchor=(0, 0),
                normalize=False,
            )
            result[radius:, radius:] += sums[:-radius, :-radius]
        return result

    def mean(self, function: Callable[[Cells, Cells], Cells], single: float) -> Cells:
        """Average a function; ``single`` is the result where there is no pair."""
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = self.total(function) / self.count
        return np.where(self.count > 0.5, mean, single)


def _measure(pairs: _Pairs, measure: str, context: RunContext) -> Cells:
    if measure == "contrast":
        return pairs.mean(lambda a, b: (a - b) ** 2, 0)
    if measure == "dissimilarity":
        return pairs.mean(lambda a, b: np.abs(a - b), 0)
    if measure == "homogeneity":
        return pairs.mean(lambda a, b: 1 / (1 + (a - b) ** 2), 1)
    if measure == "correlation":
        middle = pairs.mean(lambda a, b: (a + b) / 2, 0)
        spread = pairs.mean(lambda a, b: (a * a + b * b) / 2, 0) - middle**2
        common = pairs.mean(lambda a, b: a * b, 0) - middle**2
        even = spread < 1e-9
        return np.where(even, 1, common / np.where(even, 1, spread)).clip(-1, 1)
    # The matrix is symmetric: a pair counts half in each direction.
    result = np.zeros(pairs.level.shape)
    codes = [
        np.unique((np.minimum(a, b) * 100 + np.maximum(a, b))[valid])
        for a, b, valid in pairs.sides
    ]
    for code in np.unique(np.concatenate(codes)).tolist():
        context.check_cancelled()
        first, second = divmod(int(code), 100)

        def same(a: Cells, b: Cells, i: int = first, j: int = second) -> Cells:
            return ((a == i) & (b == j)) | ((a == j) & (b == i))

        share = pairs.mean(same, 0)
        times = 1 if first == second else 2
        share = share / times
        if measure == "energy":
            result += times * share * share
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                result -= np.where(share > 1e-12, times * share * np.log(share), 0)
    if measure == "energy":
        return np.where(pairs.count > 0.5, result, 1)
    return np.maximum(result, 0)


@tools.tool(
    "local_binary_pattern",
    "Local binary pattern",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        radius_param(20),
        Param(
            "kind",
            "choice",
            "kinds of patterns",
            choices=("kinds of patterns", "codes"),
            help="10 kinds that do not depend on the direction, or 256 codes",
        ),
    ],
)
def local_binary_pattern(
    context: RunContext, raster: Raster, band: int, radius: int, kind: str
) -> Raster:
    """Describe the texture around each cell with a number.

    Each cell is compared with its 8 neighbours at the distance of the radius. Those
    that are at least as bright count. The numbers do not depend on the light: use their
    histogram in an area ("Zonal histogram") to compare textures.

    - Kinds of patterns: the number of brighter neighbours, 0 to 8, if they are side by
      side; 9 for all other patterns. 0 is a bright spot, 8 a dark or even one, 4 an
      edge.
    - Codes: the sum of 1, 2, 4, 8... for the brighter neighbours, clockwise from the
      east.

    Missing neighbours count as equal to the cell. Empty cells stay empty.
    """
    with open_raster(raster) as reader:
        check_amounts(reader)
        reader.check_band(band)
        codes = kind == "codes"
        if not codes:
            layout = Layout("uint8", 255)
        elif has_empty_cells(reader, context):
            layout = Layout("int16", -1)
        else:
            layout = Layout("uint8", None)

        def part(window: Window) -> Cells:
            cells = read_bands(reader, [band], window, radius)[0]
            middle = trim(cells, radius)
            height, width = middle.shape
            bits = np.empty((8, height, width), np.int64)
            for number, (down, right) in enumerate(NEIGHBOURS):
                top, left = radius * (1 + down), radius * (1 + right)
                near = cells[top : top + height, left : left + width]
                bits[number] = (near >= middle) | np.isnan(near)
            if codes:
                result = np.tensordot(1 << np.arange(8), bits, axes=1)
            else:
                changes = np.count_nonzero(bits != np.roll(bits, 1, axis=0), axis=0)
                result = np.where(changes <= 2, bits.sum(axis=0), 9)
            return np.where(np.isnan(middle), np.nan, result)

        return write_blocks(context, raster, reader, layout, "patterns", part)


@tools.tool(
    "gabor_filter",
    "Gabor filter",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "wavelength",
            "number",
            8,
            minimum=2,
            maximum=50,
            help="Distance from one stripe to the next, in cells",
        ),
        Param(
            "direction",
            "number",
            0,
            minimum=0,
            maximum=180,
            help="Compass direction in which the stripes run: 0 for north-south, 90 for"
            " east-west",
        ),
        Param(
            "output",
            "choice",
            "strength",
            choices=("strength", "waves"),
            help="How strong the stripes are, or the stripes themselves",
        ),
    ],
)
def gabor_filter(
    context: RunContext,
    raster: Raster,
    band: int,
    wavelength: float,
    direction: float,
    output: str,
) -> Raster:
    """Find stripes of a certain width and direction, such as furrows, rows or waves.

    The strength is the height of the waves above the mean, in units of the values: half
    the difference between bright and dark stripes. It is 0 where the image is even, and
    small for stripes of another width or direction.

    Missing neighbours at the edge of the raster and beside empty cells count as equal
    to the cell. Empty cells stay empty.
    """
    even, odd = _gabor(wavelength, direction)

    def function(cells: Cells) -> Cells:
        waves = change_filter(cells, even)
        if output == "waves":
            return waves
        return np.hypot(waves, change_filter(cells, odd))

    return filter_band(context, raster, band, len(even) // 2, "stripes", function)


def _gabor(wavelength: float, direction: float) -> tuple[Cells, Cells]:
    """Return the weights for waves with a crest, and a slope, in the centre.

    They are scaled so that a wave with the right length and direction gives its
    height.
    """
    # About one octave of wavelengths passes.
    sigma = 0.56 * wavelength
    radius = math.ceil(3 * sigma)
    down, right = np.mgrid[-radius : radius + 1, -radius : radius + 1].astype(float)
    angle = math.radians(direction)
    across = right * math.cos(angle) + down * math.sin(angle)
    bell = np.exp(-(down * down + right * right) / (2 * sigma * sigma))
    phase = 2 * math.pi * across / wavelength
    even, odd = bell * np.cos(phase), bell * np.sin(phase)
    even -= bell * (even.sum() / bell.sum())
    return even / (even * np.cos(phase)).sum(), odd / (even * np.cos(phase)).sum()


# --- the whole image as a sum of waves


@tools.tool(
    "fourier_spectrum",
    "Fourier spectrum",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "values",
            "choice",
            "logarithm",
            choices=("logarithm", "height"),
            help="Height of the waves in units of the image, or log10(1 + height),"
            " which shows weak ones too",
        ),
        Param(
            "soft_edges",
            "boolean",
            True,
            help="Fade the image out towards its sides; otherwise their difference"
            " shows as a cross",
        ),
    ],
)
def fourier_spectrum(
    context: RunContext, raster: Raster, band: int, values: str, soft_edges: bool
) -> Raster:
    """Show which waves an image is made of, to find regular patterns and stripes.

    The cell in the middle stands for the mean, which is left out. A cell beside it
    stands for waves in that direction: the further away, the shorter they are. A wave
    that repeats n times across the image is n cells from the middle. So the result has
    the size and place of the image, but its cells have nothing to do with the places
    below them.

    The log has the strongest waves. Empty cells are treated as equal to the mean.
    """
    with open_raster(raster) as reader:
        check_amounts(reader)
        reader.check_band(band)
        cells, valid = read_whole(reader, [band])
        height, width = valid.shape
        weights = np.ones(valid.shape)
        if soft_edges:
            down, right = (
                np.sin(np.pi * (np.arange(n) + 0.5) / n) ** 2 for n in valid.shape
            )
            weights = np.outer(down, right)
        weights = np.where(valid, weights, 0)
        known = np.where(valid, cells[0], 0)
        mean = (known * weights).sum() / weights.sum()
        waves = scipy.fft.fft2(np.where(valid, known - mean, 0) * weights)
        context.progress(0.5)
        size = np.fft.fftshift(np.abs(waves)) * 2 / weights.sum()
        _describe(context, size, float(np.abs(known).max()))
        result = np.log10(1 + size) if values == "logarithm" else size
        layout = Layout(str(reader.float_type))
        return write_whole(
            context, raster, reader, layout, "spectrum", result.reshape(height, width)
        )


def _describe(context: RunContext, size: Cells, highest: float) -> None:
    """Write the strongest waves to the log."""
    height, width = size.shape
    order = np.argsort(size, axis=None)[::-1][:12]
    shown = 0
    seen: list[tuple[int, int]] = []
    for row, column in zip(*np.unravel_index(order, size.shape), strict=True):
        down, right = int(row) - height // 2, int(column) - width // 2
        strength = float(size[row, column])
        if (down, right) == (0, 0) or strength <= 1e-9 * max(highest, 1e-30):
            continue
        # The spectrum is symmetric, and strong waves spread to their neighbours.
        if any(
            max(abs(down - s * d), abs(right - s * r)) < 3
            for d, r in seen
            for s in (1, -1)
        ):
            continue
        seen.append((down, right))
        across, along = right / width, down / height
        length = 1 / math.hypot(across, along)
        angle = math.degrees(math.atan2(across, -along)) % 180
        context.log(
            f"Waves of {length:.4g} cells in the direction {angle:.0f} degrees with a"
            f" height of {strength:.4g}"
        )
        shown += 1
        if shown == 3:
            break
    if not shown:
        context.log("There are no waves: the image is even")


WAVELENGTH = Param(
    "wavelength",
    "number",
    10,
    minimum=2,
    maximum=10_000,
    help="Length of the waves at the limit, in cells; they keep half of their height",
)
FALL = Param(
    "limit",
    "choice",
    "soft",
    choices=("soft", "medium", "sharp"),
    help="Soft (Gaussian) gives no rings around edges, medium (Butterworth) cuts more"
    " clearly, sharp (ideal) cuts exactly but gives rings",
)


def _low_pass(cells: Cells, wavelength: float, limit: str) -> Cells:
    """Remove the waves that are shorter than a length from a band."""
    valid = ~np.isnan(cells)
    pads = [(min(n, math.ceil(2 * wavelength)),) * 2 for n in cells.shape]
    # The image is mirrored on all sides, so that they do not influence each other.
    wide = np.pad(fill_nearest(cells, valid), pads, mode="symmetric")
    centre = wide.mean()
    down = scipy.fft.fftfreq(wide.shape[0])[:, None] * wavelength
    right = scipy.fft.rfftfreq(wide.shape[1])[None, :] * wavelength
    squares = down * down + right * right
    if limit == "soft":
        share = np.exp(-math.log(2) * squares)
    elif limit == "medium":
        share = 1 / (1 + squares * squares)
    else:
        share = np.where(squares < 1 - 1e-9, 1.0, np.where(squares > 1 + 1e-9, 0, 0.5))
    result = scipy.fft.irfft2(scipy.fft.rfft2(wide - centre) * share, wide.shape)
    (top, _), (left, _) = pads
    result = result[top : top + cells.shape[0], left : left + cells.shape[1]] + centre
    return np.where(valid, result, np.nan)


def _pass(
    context: RunContext,
    raster: Raster,
    what: str,
    function: Callable[[Cells], Cells],
    amounts: bool,
) -> Raster:
    with open_raster(raster) as reader:
        check_amounts(reader)
        cells, _ = read_whole(reader, reader.bands)
        results = []
        for number, plane in enumerate(cells):
            context.progress(0.8 * number / len(cells))
            if np.isnan(plane).all():
                raise ToolError(f"Band {reader.bands[number]} has no cells with data")
            results.append(function(plane))
        layout = (
            Layout(str(reader.float_type), descriptions=reader.descriptions)
            if amounts
            else like_input(reader, context)
        )
        return write_whole(context, raster, reader, layout, what, np.stack(results))


@tools.tool(
    "low_pass_filter",
    "Low-pass filter",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[WAVELENGTH, FALL],
)
def low_pass_filter(
    context: RunContext, raster: Raster, wavelength: float, limit: str
) -> Raster:
    """Keep broad shapes and remove fine detail and noise.

    The image is taken apart into waves, and those shorter than the limit are left out.
    All bands are processed, and the type of the cells stays.

    Empty cells stay empty; their neighbours see the nearest value in them. At its
    sides, the image is continued as in a mirror.
    """
    return _pass(
        context,
        raster,
        "broad shapes",
        lambda cells: _low_pass(cells, wavelength, limit),
        amounts=False,
    )


@tools.tool(
    "high_pass_filter",
    "High-pass filter",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[WAVELENGTH, FALL],
)
def high_pass_filter(
    context: RunContext, raster: Raster, wavelength: float, limit: str
) -> Raster:
    """Keep fine detail and remove broad shapes, such as uneven light.

    The image is taken apart into waves, and those longer than the limit are left out,
    also the mean. The result has decimal numbers around 0. Together with that of
    "Low-pass filter" it gives the image again. All bands are processed.

    Empty cells stay empty; their neighbours see the nearest value in them. At its
    sides, the image is continued as in a mirror.
    """
    return _pass(
        context,
        raster,
        "fine detail",
        lambda cells: cells - _low_pass(cells, wavelength, limit),
        amounts=True,
    )
