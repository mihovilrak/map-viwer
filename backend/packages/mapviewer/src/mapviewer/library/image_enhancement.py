"""Image processing: brightness, contrast, sharpness and colours."""

from __future__ import annotations

import math
from collections.abc import Callable

import cv2
import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.errors import ToolError
from mapviewer.library._images import (
    BANDS,
    RASTER,
    RESULT,
    Histogram,
    Scale,
    blocks,
    change_filter,
    check_amounts,
    chosen_bands,
    filter_image,
    gaussian_mean,
    gaussian_reach,
    has_empty_cells,
    image_layout,
    is_bytes,
    like_input,
    opencv,
    read_bands,
    scale_of,
    tone_range,
    typed_layout,
    write_blocks,
)
from mapviewer.library._raster import Layout, Reader, open_raster
from mapviewer.library._raster_math import Cells, Window
from mapviewer.tools import Param, Port, tools


def _percent(name: str, what: str, maximum: float = 50) -> Param:
    return Param(name, "number", 2, minimum=0, maximum=maximum, help=what)


def _histograms(
    reader: Reader, context: RunContext, end: float = 0.4
) -> list[Histogram]:
    """Count the values of all bands."""
    found = []
    for number, band in enumerate(reader.bands):
        context.progress(end * number / len(reader.bands))
        found.append(Histogram(reader, band, context))
    return found


def _exchange(
    context: RunContext,
    raster: Raster,
    reader: Reader,
    layout: Layout,
    what: str,
    functions: list[Callable[[Cells], Cells]],
) -> Raster:
    """Apply a function of its own to each band."""

    def part(window: Window) -> Cells:
        cells = read_bands(reader, reader.bands, window)
        return np.stack([f(c) for f, c in zip(functions, cells, strict=True)])

    return write_blocks(context, raster, reader, layout, what, part, start=0.4)


@tools.tool(
    "contrast_stretch",
    "Contrast stretch",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        _percent("dark_percent", "Share of the darkest cells that become black", 100),
        _percent("bright_percent", "Share of the brightest cells that become white"),
        Param(
            "together",
            "boolean",
            False,
            help="Use the same limits for all bands, which keeps the colours",
        ),
    ],
)
def contrast_stretch(
    context: RunContext,
    raster: Raster,
    dark_percent: float,
    bright_percent: float,
    together: bool,
) -> Raster:
    """Cut the extremes of an image and stretch the rest from black to white.

    The result has values from 0 to 255 in all bands. With 0 percent on both sides, the
    lowest value becomes 0 and the highest 255.

    If more cells than are cut have the same value, as the background of a drawing, the
    lowest and highest values are used instead. The log has the limits of each band.
    """
    if dark_percent + bright_percent >= 100:
        raise ToolError("This would cut all cells; choose smaller percentages")
    with open_raster(raster) as reader:
        check_amounts(reader)
        limits = []
        for band, counts in zip(
            reader.bands, _histograms(reader, context), strict=True
        ):
            low = counts.quantile(dark_percent / 100)
            high = counts.quantile(1 - bright_percent / 100)
            if low == high:
                low, high = counts.low, counts.high
            if low == high:
                context.log(f"Band {band} has the same value everywhere", "warning")
            limits.append((low, high))
        if together:
            limits = [(min(p[0] for p in limits), max(p[1] for p in limits))] * len(
                limits
            )
        for band, (low, high) in zip(reader.bands, limits, strict=True):
            context.log(f"Band {band}: {low:g} becomes black, {high:g} becomes white")
        return _exchange(
            context,
            raster,
            reader,
            image_layout(reader, context, reader.descriptions),
            "stretched",
            [Scale(*pair).apply for pair in limits],
        )


@tools.tool(
    "histogram_equalization",
    "Histogram equalization",
    inputs=[RASTER],
    outputs=[RESULT],
)
def histogram_equalization(context: RunContext, raster: Raster) -> Raster:
    """Spread the values so that all shades from dark to bright are used equally often.

    The result has values from 0 to 255. It shows detail in images that are mostly dark
    or mostly bright. Each band is changed by itself, so the colours of a photo change
    too. If large even areas become too noisy, use "Adaptive histogram equalization".
    """
    with open_raster(raster) as reader:
        check_amounts(reader)
        functions: list[Callable[[Cells], Cells]] = []
        for counts in _histograms(reader, context):
            functions.append(_equalizer(counts, is_bytes(reader)))
        return _exchange(
            context,
            raster,
            reader,
            image_layout(reader, context, reader.descriptions),
            "equalized",
            functions,
        )


def _equalizer(counts: Histogram, keep: bool) -> Callable[[Cells], Cells]:
    ends = np.cumsum(counts.counts)
    rest = counts.count - int(counts.counts[0])
    if rest:
        results = np.rint((ends - ends[0]) * (255 / rest))
    else:
        # All cells have the same value.
        results = counts.values if keep else np.zeros(1)
    return lambda cells: counts.translate(cells, results)


@tools.tool(
    "adaptive_histogram_equalization",
    "Adaptive histogram equalization",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "limit",
            "number",
            2,
            minimum=0,
            maximum=100,
            help="How much contrast may grow; lower values amplify less noise, 0 sets"
            " no limit",
        ),
        Param(
            "tiles",
            "integer",
            8,
            minimum=1,
            maximum=64,
            help="Parts on each side of the image; more tiles bring out smaller detail",
        ),
    ],
)
def adaptive_histogram_equalization(
    context: RunContext, raster: Raster, limit: float, tiles: int
) -> Raster:
    """Improve the contrast of each part of an image by itself (CLAHE).

    The image is divided into tiles. The shades are spread evenly within each tile, and
    blended between them, so that no borders appear. This brings out detail in shadows
    and in bright places at the same time.

    The result has values from 0 to 255. Other types than 8 bit are first stretched from
    the lowest to the highest value; the log has both. Each band is changed by itself.
    """
    with open_raster(raster) as reader:
        check_amounts(reader)
        layout = image_layout(reader, context, reader.descriptions)
        functions = []
        for number, band in enumerate(reader.bands):
            context.progress(0.4 * number / len(reader.bands))
            scale = scale_of(reader, [band], context)
            functions.append(_Tiles(context, reader, band, scale, limit, tiles))

        def part(window: Window) -> Cells:
            return np.stack([function.part(window) for function in functions])

        return write_blocks(
            context, raster, reader, layout, "equalized", part, start=0.4
        )


class _Tiles:
    """Tables with the new shades of each tile."""

    def __init__(
        self,
        context: RunContext,
        reader: Reader,
        band: int,
        scale: Scale,
        limit: float,
        tiles: int,
    ) -> None:
        self._reader, self._band, self._scale = reader, band, scale
        grid = reader.grid
        self._size = (-(-grid.height // tiles), -(-grid.width // tiles))
        self._count = (
            -(-grid.height // self._size[0]),
            -(-grid.width // self._size[1]),
        )
        down, across = self._count
        counts = np.zeros(down * across * 256, np.int64)
        for window in blocks(grid, context):
            shades = np.rint(scale.apply(reader.read(band, window)))
            valid = ~np.isnan(shades)
            rows = np.arange(window[0], window[1])[:, None] // self._size[0]
            columns = np.arange(window[2], window[3])[None, :] // self._size[1]
            place = (rows * across + columns)[valid] * 256
            counts += np.bincount(
                place + shades[valid].astype(np.int64), minlength=counts.size
            )
        tables = [self._table(c, limit) for c in counts.reshape(-1, 256)]
        self._tables = np.array(tables).reshape(down, across, 256)
        self._used = (counts.reshape(down, across, 256).sum(axis=2) > 0).astype(float)

    @staticmethod
    def _table(counts: Cells, limit: float) -> Cells:
        """Return the new shade for each old one in a tile."""
        total = int(counts.sum())
        if not total:
            return np.zeros(256)
        if limit > 0:
            # What is above the limit is shared by all shades.
            top = limit * total / 256
            excess = np.maximum(counts - top, 0).sum()
            counts = np.minimum(counts, top) + excess / 256
        return np.rint(np.cumsum(counts) * (255 / total)).clip(0, 255)

    def part(self, window: Window) -> Cells:
        """Return the new cells of a window, blended between tiles."""
        cells = np.rint(self._scale.apply(self._reader.read(self._band, window)))
        empty = np.isnan(cells)
        shades = np.where(empty, 0, cells).astype(np.int64)
        total, weights = np.zeros(shades.shape), np.zeros(shades.shape)
        rows = np.arange(window[0], window[1]) / self._size[0] - 0.5
        columns = np.arange(window[2], window[3]) / self._size[1] - 0.5
        top, left = np.floor(rows), np.floor(columns)
        for down, share in ((0, 1 - rows + top), (1, rows - top)):
            row = (top + down).clip(0, self._count[0] - 1).astype(np.int64)[:, None]
            for right, part in ((0, 1 - columns + left), (1, columns - left)):
                column = (left + right).clip(0, self._count[1] - 1).astype(np.int64)
                weight = share[:, None] * part * self._used[row, column]
                total += weight * self._tables[row, column, shades]
                weights += weight
        with np.errstate(divide="ignore", invalid="ignore"):
            # The own tile of a cell with data always has a weight.
            return np.where(empty, np.nan, total / weights)


@tools.tool(
    "histogram_matching",
    "Histogram matching",
    inputs=[
        RASTER,
        Port("reference", "raster", help="Image whose brightness and colours to copy"),
    ],
    outputs=[RESULT],
)
def histogram_matching(
    context: RunContext, raster: Raster, reference: Raster
) -> Raster:
    """Give an image the brightness and colours of another one.

    Each value is exchanged for the one with the same rank in the reference: the median
    becomes the median of the reference, and so on. This helps before images from
    different days are merged or compared. The result has the type of the reference.

    Both should show similar things, but need not have the same place, size or type. The
    reference needs as many bands as the image, or a single one that is used for all.
    """
    with open_raster(raster) as reader, open_raster(reference) as other:
        check_amounts(reader)
        check_amounts(other)
        if len(other.bands) not in (1, len(reader.bands)):
            raise ToolError(
                f"The image has {len(reader.bands)} bands and the reference"
                f" {len(other.bands)}; they need the same number"
            )
        targets = _histograms(other, context, 0.2)
        if len(targets) < len(reader.bands):
            targets *= len(reader.bands)
        functions = [
            _matcher(counts, target)
            for counts, target in zip(
                _histograms(reader, context), targets, strict=True
            )
        ]
        layout = typed_layout(
            str(other.float_type) if other.scaled else other.dtype,
            reader.descriptions,
            has_empty_cells(reader, context),
            nodata=other.nodata,
            image=reader.is_image,
        )
        return _exchange(context, raster, reader, layout, "matched", functions)


def _matcher(counts: Histogram, target: Histogram) -> Callable[[Cells], Cells]:
    results = np.interp(
        np.cumsum(counts.counts) / counts.count,
        np.cumsum(target.counts) / target.count,
        target.values,
    )
    return lambda cells: counts.translate(cells, results)


def _tones(
    context: RunContext,
    raster: Raster,
    what: str,
    function: Callable[[Cells, float, float], Cells],
) -> Raster:
    """Apply a function that gets the cells and the values of black and white."""
    with open_raster(raster) as reader:
        check_amounts(reader)
        low, high = tone_range(reader, reader.bands, context)

        def part(window: Window) -> Cells:
            return function(read_bands(reader, reader.bands, window), low, high)

        return write_blocks(
            context, raster, reader, like_input(reader, context), what, part, start=0.3
        )


@tools.tool(
    "gamma_correction",
    "Gamma correction",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "gamma",
            "number",
            1.5,
            minimum=0.05,
            maximum=20,
            help="Above 1 makes the image brighter, below 1 darker",
        )
    ],
)
def gamma_correction(context: RunContext, raster: Raster, gamma: float) -> Raster:
    """Brighten or darken the middle tones; black and white stay.

    Black and white are 0 and 255 in 8 bit images, otherwise the lowest and highest
    value of all bands. The type of the cells stays.
    """

    def change(cells: Cells, low: float, high: float) -> Cells:
        if low == high:
            return cells
        return low + (high - low) * ((cells - low) / (high - low)) ** (1 / gamma)

    return _tones(context, raster, "gamma corrected", change)


@tools.tool(
    "brightness_and_contrast",
    "Brightness and contrast",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "brightness",
            "number",
            0,
            minimum=-100,
            maximum=100,
            help="Percent of the range from black to white to add",
        ),
        Param(
            "contrast",
            "number",
            1,
            minimum=0,
            maximum=100,
            help="Factor for the distance from middle grey: 2 doubles the contrast, 0.5"
            " halves it",
        ),
    ],
)
def brightness_and_contrast(
    context: RunContext, raster: Raster, brightness: float, contrast: float
) -> Raster:
    """Make an image brighter or darker, and change its contrast.

    Middle grey is halfway between black and white: 0 and 255 in 8 bit images, otherwise
    the lowest and highest value of all bands. The type of the cells stays; results that
    it cannot hold get its lowest or highest value.
    """

    def change(cells: Cells, low: float, high: float) -> Cells:
        middle = (low + high) / 2
        return (cells - middle) * contrast + middle + brightness / 100 * (high - low)

    return _tones(context, raster, "adjusted", change)


@tools.tool(
    "invert_image",
    "Invert image",
    inputs=[RASTER],
    outputs=[RESULT],
)
def invert_image(context: RunContext, raster: Raster) -> Raster:
    """Make a negative: dark becomes bright and bright becomes dark.

    8 bit values are subtracted from 255. Otherwise, the lowest and highest value of all
    bands change places. The type of the cells stays.
    """
    return _tones(
        context, raster, "inverted", lambda cells, low, high: low - cells + high
    )


@tools.tool(
    "posterize",
    "Posterize",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "tones",
            "integer",
            4,
            minimum=2,
            maximum=128,
            help="Number of different values in each band",
        )
    ],
)
def posterize(context: RunContext, raster: Raster, tones: int) -> Raster:
    """Reduce the shades of each band to a few.

    The range from black to white is divided into equal steps. Black and white are 0 and
    255 in 8 bit images, otherwise the lowest and highest value of all bands. The type
    of the cells stays.
    """

    def change(cells: Cells, low: float, high: float) -> Cells:
        if low == high:
            return cells
        step = np.floor((cells - low) / (high - low) * tones).clip(0, tones - 1)
        return low + step * ((high - low) / (tones - 1))

    return _tones(context, raster, "posterized", change)


# --- sharpness

AMOUNT = Param(
    "amount",
    "number",
    1,
    minimum=0.01,
    maximum=20,
    help="How strongly to sharpen",
)


@tools.tool(
    "sharpen",
    "Sharpen",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        AMOUNT,
        Param(
            "neighbours",
            "choice",
            "4",
            choices=("4", "8"),
            help="Compare with the 4 cells that share a side, or also with the 4 at the"
            " corners, which is stronger",
        ),
    ],
)
def sharpen(
    context: RunContext, raster: Raster, amount: float, neighbours: str
) -> Raster:
    """Make edges and fine detail clearer.

    Each cell is moved away from its neighbours: their differences to it, times the
    amount, are subtracted from it. Noise becomes stronger too; "Unsharp mask" can leave
    out weak differences.

    The type of the cells stays; results that it cannot hold get its lowest or highest
    value. Empty cells have no influence.
    """
    corner = 1 if neighbours == "8" else 0
    kernel = np.array([[corner, 1, corner], [1, 0, 1], [corner, 1, corner]], float)
    return filter_image(
        context,
        raster,
        1,
        "sharpened",
        lambda cells: cells - amount * change_filter(cells, kernel),
    )


@tools.tool(
    "unsharp_mask",
    "Unsharp mask",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "sigma",
            "number",
            2,
            minimum=0.3,
            maximum=50,
            help="Size of the detail to sharpen: standard deviation of the blur, in"
            " cells",
        ),
        AMOUNT,
        Param(
            "threshold",
            "number",
            0,
            minimum=0,
            help="Leave cells as they are if they differ less from the blurred image,"
            " to keep noise down",
        ),
    ],
)
def unsharp_mask(
    context: RunContext, raster: Raster, sigma: float, amount: float, threshold: float
) -> Raster:
    """Sharpen an image with a blurred copy of itself.

    The difference to the blurred copy, times the amount, is added to each cell.

    The type of the cells stays; results that it cannot hold get its lowest or highest
    value. Empty cells have no influence.
    """

    def change(cells: Cells) -> Cells:
        detail = cells - gaussian_mean(cells, sigma)
        return np.where(np.abs(detail) < threshold, cells, cells + amount * detail)

    return filter_image(context, raster, gaussian_reach(sigma), "sharpened", change)


# --- colours


@tools.tool(
    "white_balance",
    "White balance",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "method",
            "choice",
            "average is grey",
            choices=("average is grey", "brightest is white"),
            help="What should have no colour",
        ),
        Param(
            "percent",
            "number",
            1,
            minimum=0,
            maximum=50,
            help='For "brightest is white": share of the brightest cells of each band'
            " that is ignored, such as reflections",
        ),
    ],
)
def white_balance(
    context: RunContext, raster: Raster, method: str, percent: float
) -> Raster:
    """Remove a colour cast, such as the yellow of artificial light.

    Each band is multiplied by a factor. "Average is grey" gives all bands the same mean
    and suits images with many different colours. "Brightest is white" gives the bright
    cells of all bands the same value and suits images with clouds, snow or paper.

    Use it for the visible bands only; infrared bands have no colour to correct. The log
    has the factors. The type of the cells stays; results that it cannot hold get its
    highest value.
    """
    with open_raster(raster) as reader:
        check_amounts(reader)
        if len(reader.bands) < 2:
            raise ToolError("A colour cast needs an image with several bands")
        if method == "average is grey":
            levels = [_mean(reader, band, context) for band in reader.bands]
            target = math.fsum(levels) / len(levels)
        else:
            levels = [
                counts.quantile(1 - percent / 100)
                for counts in _histograms(reader, context)
            ]
            target = max(levels)
        if not all(level > 0 for level in levels):
            raise ToolError("Every band needs values above 0")
        factors = np.array([target / level for level in levels])
        for band, factor in zip(reader.bands, factors, strict=True):
            context.log(f"Band {band} is multiplied by {factor:.4g}")

        def part(window: Window) -> Cells:
            return read_bands(reader, reader.bands, window) * factors[:, None, None]

        return write_blocks(
            context,
            raster,
            reader,
            like_input(reader, context),
            "balanced",
            part,
            start=0.4,
        )


def _mean(reader: Reader, band: int, context: RunContext) -> float:
    totals = reader.totals(band, context)
    if not totals.count:
        raise ToolError(f"Band {band} has no cells with data")
    return totals.mean


@tools.tool(
    "decorrelation_stretch",
    "Decorrelation stretch",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BANDS,
        Param(
            "spread",
            "number",
            50,
            minimum=1,
            maximum=127,
            help="Standard deviation of the new values; larger ones give stronger"
            " colours, but cut more extremes",
        ),
    ],
)
def decorrelation_stretch(
    context: RunContext, raster: Raster, bands: str, spread: float
) -> Raster:
    """Exaggerate small differences in colour, for example between kinds of rock.

    Bands that show nearly the same are changed until they have nothing in common, and
    then get the same mean (127.5) and spread. The result has values from 0 to 255. Its
    colours resemble the original ones, but are much stronger.

    Cells that are empty in one of the bands are empty in the result.
    """
    with open_raster(raster) as reader:
        check_amounts(reader)
        chosen = chosen_bands(reader, bands)
        if len(chosen) < 2:
            raise ToolError("Colour differences need at least two bands")
        mean, turn = _decorrelation(context, reader, chosen)
        names = [reader.descriptions[reader.bands.index(b)] for b in chosen]

        def part(window: Window) -> Cells:
            cells = read_bands(reader, chosen, window) - mean[:, None, None]
            return np.tensordot(turn, cells, axes=1) * spread + 127.5

        return write_blocks(
            context,
            raster,
            reader,
            image_layout(reader, context, names),
            "decorrelated",
            part,
            start=0.4,
        )


def _decorrelation(
    context: RunContext, reader: Reader, bands: list[int]
) -> tuple[Cells, Cells]:
    """Return the means, and the matrix that gives uncorrelated bands of spread 1."""
    count = 0
    total = np.zeros(len(bands))
    for window in blocks(reader.grid, context):
        cells = read_bands(reader, bands, window).reshape(len(bands), -1)
        cells = cells[:, ~np.isnan(cells).any(axis=0)]
        count += cells.shape[1]
        total += cells.sum(axis=1)
    if count < 2:
        raise ToolError("There are no cells with data in all bands")
    context.progress(0.2)
    mean = total / count
    products = np.zeros((len(bands), len(bands)))
    for window in blocks(reader.grid, context):
        cells = read_bands(reader, bands, window).reshape(len(bands), -1)
        cells = cells[:, ~np.isnan(cells).any(axis=0)] - mean[:, None]
        products += cells @ cells.T
    spreads = np.sqrt(np.diag(products) / count)
    if not (spreads > 0).all():
        flat = bands[int(np.argmin(spreads))]
        raise ToolError(f"Band {flat} has the same value everywhere")
    # Correlations instead of covariances: bands with small numbers count as much.
    strength, axes = np.linalg.eigh(products / count / np.outer(spreads, spreads))
    used = strength > 1e-9 * strength.max()
    if not used.all():
        context.log(
            "Some bands show exactly the same, so they stay alike in the result",
            "warning",
        )
    axes, strength = axes[:, used], strength[used]
    return mean, (axes / np.sqrt(strength)) @ axes.T / spreads


CONVERSIONS: dict[str, tuple[int, tuple[str, ...]]] = {
    "RGB to HSV": (cv2.COLOR_RGB2HSV, ("hue", "saturation", "value")),
    "RGB to Lab": (cv2.COLOR_RGB2Lab, ("lightness", "a", "b")),
    "RGB to greyscale": (cv2.COLOR_RGB2GRAY, ("grey",)),
    "HSV to RGB": (cv2.COLOR_HSV2RGB, ("red", "green", "blue")),
    "Lab to RGB": (cv2.COLOR_Lab2RGB, ("red", "green", "blue")),
}


@tools.tool(
    "colour_space_conversion",
    "Colour space conversion",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "conversion",
            "choice",
            "RGB to HSV",
            choices=tuple(CONVERSIONS),
            help="What to convert",
        ),
        Param(
            "bands",
            "text",
            "",
            help="Numbers of the red, green and blue band (or of the bands of the other"
            " system), such as 3, 2, 1; the first three if empty",
        ),
        Param(
            "white",
            "number",
            None,
            minimum=1e-9,
            help="Value of full brightness when RGB is converted; if empty, 255 for 8"
            " bit images and otherwise the highest value of the three bands",
        ),
    ],
)
def colour_space_conversion(
    context: RunContext,
    raster: Raster,
    conversion: str,
    bands: str,
    white: float | None,
) -> Raster:
    """Convert the colours of an image to another system, or back.

    - HSV: hue in degrees from 0 (red) over 120 (green) and 240 (blue) to 360,
      saturation and value (brightness) from 0 to 1.
    - Lab: lightness from 0 to 100, and the colour as a (green to red) and b (blue to
      yellow), about -127 to 127. Equal distances look equally different.
    - Greyscale: 0.299 red + 0.587 green + 0.114 blue; the type of the cells stays.

    HSV and Lab are stored as decimal numbers. The conversions back expect such bands
    and give an image with values from 0 to 255.
    """
    code, names = CONVERSIONS[conversion]
    with open_raster(raster) as reader:
        check_amounts(reader)
        chosen = chosen_bands(reader, bands, 3)
        from_rgb = conversion.startswith("RGB")
        grey = conversion == "RGB to greyscale"
        if grey:
            white = 1.0
        elif from_rgb and white is None:
            white = tone_range(reader, chosen, context)[1]
            if white <= 0:
                raise ToolError("The image is black; there are no colours to convert")

        def part(window: Window) -> Cells:
            cells = read_bands(reader, chosen, window)
            valid = ~np.isnan(cells).any(axis=0)
            cells = np.where(valid, cells, 0)
            if grey:
                result = np.tensordot([0.299, 0.587, 0.114], cells, axes=1)[None]
            else:
                if from_rgb and white is not None:
                    cells = (cells / white).clip(0, 1)
                pixels = np.moveaxis(cells, 0, -1).astype(np.float32)
                with opencv():
                    result = np.moveaxis(cv2.cvtColor(pixels, code), -1, 0)
                result = result.astype(np.float64)
                if not from_rgb:
                    result = result * 255
            return np.where(valid, result, np.nan)

        if grey:
            layout = like_input(reader, context, chosen[:1])
            layout = Layout(
                layout.dtype, layout.nodata, alpha=layout.alpha, descriptions=names
            )
        elif from_rgb:
            layout = Layout(descriptions=names)
        else:
            empty = has_empty_cells(reader, context)
            layout = typed_layout("uint8", names, empty)
        return write_blocks(
            context, raster, reader, layout, conversion.split(" to ")[1], part
        )
