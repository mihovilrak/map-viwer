"""Remote sensing: indices from the bands of satellite images, and composites."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.errors import ToolError
from mapviewer.library._raster import (
    BAND,
    RESAMPLING,
    Grid,
    Layout,
    Reader,
    keep_layout,
    named,
    open_all,
    open_raster,
    write,
)
from mapviewer.library._raster_math import (
    Cells,
    Window,
    median_of,
    parse_numbers,
    split_list,
)
from mapviewer.library.raster_algebra import block_size
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

IMAGE = Port("image", "raster", help="Image with all needed bands")
RESULT = Port("result", "raster")


def band_param(name: str, what: str, landsat: int, sentinel: str) -> Param:
    return Param(
        name,
        "integer",
        minimum=1,
        help=f"Number of the {what} band in the file; band {landsat} of Landsat 8 and"
        f" 9, {sentinel} of Sentinel-2",
    )


BLUE = band_param("blue", "blue", 2, "B2")
GREEN = band_param("green", "green", 3, "B3")
RED = band_param("red", "red", 4, "B4")
NIR = band_param("near_infrared", "near infrared", 5, "B8")
SWIR = band_param("shortwave_infrared", "shortwave infrared", 6, "B11")
SWIR2 = band_param("shortwave_infrared", "second shortwave infrared", 7, "B12")
SCALE = Param(
    "scale",
    "number",
    1,
    minimum=1e-9,
    help="Divide the values by this to get reflectance from 0 to 1: 10000 for"
    " Sentinel-2, 1 if they are reflectance already",
)


INDEX = Layout()
"""Decimal numbers, as most indices are."""


def ratio(first: Cells, second: Cells) -> Cells:
    """Return (first - second) / (first + second), NaN where the sum is 0."""
    a, b = first.astype(np.float64), second.astype(np.float64)
    total = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total == 0, np.nan, (a - b) / total)


def enhanced(blue: Cells, red: Cells, nir: Cells) -> Cells:
    """Return the enhanced vegetation index of reflectances."""
    below = nir + 6 * red - 7.5 * blue + 1
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(below == 0, np.nan, 2.5 * (nir - red) / below)


def soil_adjusted(red: Cells, nir: Cells, soil: float) -> Cells:
    """Return the soil adjusted vegetation index of reflectances."""
    below = nir + red + soil
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(below == 0, np.nan, (nir - red) / below * (1 + soil))


def index_of(
    context: RunContext,
    image: Raster,
    bands: Sequence[int],
    name: str,
    function: Callable[..., Cells],
    scale: float | None = None,
    layout: Layout = INDEX,
) -> Raster:
    """Calculate an index from some bands of an image.

    Args:
        context: The run.
        image: The image.
        bands: Band numbers, passed on to the function in this order.
        name: Name of the index.
        function: Gets the cells of each band.
        scale: Divide the bands by this; ``None`` if the index does not need it.
        layout: How the result is stored.
    """
    ws = Workspace.of(context)
    if len(set(bands)) < len(bands):
        raise ToolError("Choose a different band for each colour")
    high = total = 0
    with open_raster(image) as reader:
        for band in bands:
            reader.check_band(band)

        def part(window: Window) -> Cells:
            nonlocal high, total
            cells = [reader.read(band, window) for band in bands]
            if scale is not None:
                cells = [c.astype(np.float64) / scale for c in cells]
                high += sum(int(np.count_nonzero(c > 2)) for c in cells)
                total += sum(c.size for c in cells)
            return function(*cells)

        result = write(ws, context, reader.grid, layout, part, name=named(image, name))
    if high > 0.01 * total:
        context.log(
            f"{high:,} values are above 2 after dividing by the scale. Reflectance goes"
            " from 0 to 1, so the scale is probably wrong, and with it the index",
            "warning",
        )
    return result


@tools.tool(
    "ndvi",
    "NDVI",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[RED, NIR],
)
def ndvi(context: RunContext, image: Raster, red: int, near_infrared: int) -> Raster:
    """Calculate the normalized difference vegetation index.

    (NIR - red) / (NIR + red), from -1 to 1. Above about 0.3 there is green
    vegetation, near 0 bare soil, below 0 water. Cells where both bands are 0 become
    empty. The scale of the values does not matter, but both bands need the same one,
    without an offset.
    """
    return index_of(context, image, [near_infrared, red], "NDVI", ratio)


@tools.tool(
    "evi",
    "EVI",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[BLUE, RED, NIR, SCALE],
)
def evi(
    context: RunContext,
    image: Raster,
    blue: int,
    red: int,
    near_infrared: int,
    scale: float,
) -> Raster:
    """Calculate the enhanced vegetation index.

    2.5 * (NIR - red) / (NIR + 6 * red - 7.5 * blue + 1). It still shows differences
    where vegetation is dense and NDVI does not. The bands must be reflectance from 0
    to 1, so set the scale. Clouds and snow give meaningless values.
    """
    return index_of(context, image, [blue, red, near_infrared], "EVI", enhanced, scale)


@tools.tool(
    "savi",
    "SAVI",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[
        RED,
        NIR,
        SCALE,
        Param(
            "soil_factor",
            "number",
            0.5,
            minimum=0,
            maximum=1,
            help="1 for very sparse, 0.5 for medium, 0 for dense vegetation",
        ),
    ],
)
def savi(
    context: RunContext,
    image: Raster,
    red: int,
    near_infrared: int,
    scale: float,
    soil_factor: float,
) -> Raster:
    """Calculate the soil adjusted vegetation index.

    (NIR - red) / (NIR + red + L) * (1 + L), where L is the soil factor. For areas where
    much soil is visible between plants. The bands must be reflectance from 0 to 1, so
    set the scale.
    """
    return index_of(
        context,
        image,
        [red, near_infrared],
        "SAVI",
        lambda r, n: soil_adjusted(r, n, soil_factor),
        scale,
    )


@tools.tool(
    "ndwi",
    "NDWI",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[GREEN, NIR],
)
def ndwi(context: RunContext, image: Raster, green: int, near_infrared: int) -> Raster:
    """Calculate the normalized difference water index of McFeeters.

    (green - NIR) / (green + NIR), from -1 to 1. Open water is mostly above 0.
    Buildings can be above 0 as well: use MNDWI in towns. For moisture in plants use
    NDMI.
    """
    return index_of(context, image, [green, near_infrared], "NDWI", ratio)


@tools.tool(
    "mndwi",
    "MNDWI",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[GREEN, SWIR],
)
def mndwi(
    context: RunContext, image: Raster, green: int, shortwave_infrared: int
) -> Raster:
    """Calculate the modified normalized difference water index.

    (green - SWIR) / (green + SWIR), from -1 to 1. Open water is mostly above 0,
    buildings are below.
    """
    return index_of(context, image, [green, shortwave_infrared], "MNDWI", ratio)


@tools.tool(
    "ndmi",
    "NDMI",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[NIR, SWIR],
)
def ndmi(
    context: RunContext, image: Raster, near_infrared: int, shortwave_infrared: int
) -> Raster:
    """Calculate the normalized difference moisture index.

    (NIR - SWIR) / (NIR + SWIR), from -1 to 1. High values mean that plants hold much
    water, low ones dry or missing vegetation.
    """
    return index_of(context, image, [near_infrared, shortwave_infrared], "NDMI", ratio)


@tools.tool(
    "ndbi",
    "NDBI",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[SWIR, NIR],
)
def ndbi(
    context: RunContext, image: Raster, shortwave_infrared: int, near_infrared: int
) -> Raster:
    """Calculate the normalized difference built-up index.

    (SWIR - NIR) / (SWIR + NIR), from -1 to 1. Buildings and roads are mostly above 0,
    but so is dry bare soil.
    """
    return index_of(context, image, [shortwave_infrared, near_infrared], "NDBI", ratio)


@tools.tool(
    "nbr",
    "NBR",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[NIR, SWIR2],
)
def nbr(
    context: RunContext, image: Raster, near_infrared: int, shortwave_infrared: int
) -> Raster:
    """Calculate the normalized burn ratio.

    (NIR - SWIR) / (NIR + SWIR), with the second shortwave infrared band. Burned areas
    have low values. Compare images from before and after a fire with "dNBR burn
    severity".
    """
    return index_of(context, image, [near_infrared, shortwave_infrared], "NBR", ratio)


@tools.tool(
    "custom_normalized_difference",
    "Custom normalized difference",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[
        Param("first_band", "integer", minimum=1, help="Number of the band, from 1"),
        Param("second_band", "integer", minimum=1, help="Number of the other band"),
    ],
)
def custom_normalized_difference(
    context: RunContext, image: Raster, first_band: int, second_band: int
) -> Raster:
    """Calculate (first - second) / (first + second) from any two bands.

    The result goes from -1 to 1 if the bands have no negative values. Cells where the
    sum is 0 become empty.
    """
    return index_of(
        context, image, [first_band, second_band], "normalized difference", ratio
    )


SEVERITY = (-0.25, -0.1, 0.1, 0.27, 0.44, 0.66)
"""Limits of the burn severity classes of the USGS."""


@tools.tool(
    "dnbr_burn_severity",
    "dNBR burn severity",
    inputs=[
        Port("before", "raster", help="Image from before the fire; sets the cells"),
        Port("after", "raster", help="Image from after the fire, with the same bands"),
    ],
    outputs=[RESULT],
    params=[
        NIR,
        SWIR2,
        Param(
            "output",
            "choice",
            "classes",
            choices=("classes", "difference"),
            help="Severity classes, or the difference as decimal numbers",
        ),
    ],
)
def dnbr_burn_severity(
    context: RunContext,
    before: Raster,
    after: Raster,
    near_infrared: int,
    shortwave_infrared: int,
    output: str,
) -> Raster:
    """Compare the burn ratio (NBR) from before and after a fire.

    The difference is NBR before minus NBR after; high values are badly burned. The
    classes of the USGS are:

    - 1 strong regrowth (below -0.25), 2 weak regrowth (to -0.1), 3 unburned (to 0.1)
    - 4 low (to 0.27), 5 moderate-low (to 0.44), 6 moderate-high (to 0.66), 7 high
    severity

    Both images should be from the same season and free of clouds.
    """
    ws = Workspace.of(context)
    bands = near_infrared, shortwave_infrared
    if near_infrared == shortwave_infrared:
        raise ToolError("Choose a different band for each colour")
    with open_all([before, after], context, "bilinear") as readers:
        for reader in readers:
            for band in bands:
                reader.check_band(band)

        def part(window: Window) -> Cells:
            old, new = (ratio(*(r.read(b, window) for b in bands)) for r in readers)
            change = old - new
            if output == "difference":
                return change
            return severity(change)

        return write(
            ws,
            context,
            readers[0].grid,
            Layout("uint8", 0) if output == "classes" else Layout(),
            part,
            name=named(before, "burn severity"),
        )


def severity(change: Cells) -> Cells:
    """Return the class of a difference of burn ratios, from 1 to 7."""
    classes = np.searchsorted(np.array(SEVERITY), change, side="right") + 1.0
    return np.where(np.isnan(change), np.nan, classes)


# --- correction and composites


@tools.tool(
    "digital_numbers_to_reflectance",
    "Digital numbers to reflectance",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[
        Param(
            "gain",
            "number",
            0.0001,
            minimum=-1e15,
            maximum=1e15,
            help="Factor: 0.00002 for Landsat 8 and 9 level 1, 0.0000275 for Landsat"
            " collection 2 level 2, 0.0001 for Sentinel-2",
        ),
        Param(
            "offset",
            "number",
            0,
            minimum=-1e15,
            maximum=1e15,
            help="Added after the factor: -0.1 for Landsat level 1, -0.2 for level 2,"
            " -0.1 for Sentinel-2 since January 2022",
        ),
        Param(
            "sun_elevation",
            "number",
            None,
            minimum=1,
            maximum=90,
            help="Height of the sun in degrees, from the metadata; only for Landsat"
            " level 1, otherwise leave it empty",
        ),
        Param(
            "limit",
            "boolean",
            False,
            help="Set values below 0 to 0 and above 1 to 1",
        ),
    ],
)
def digital_numbers_to_reflectance(
    context: RunContext,
    image: Raster,
    gain: float,
    offset: float,
    sun_elevation: float | None,
    limit: bool,
) -> Raster:
    """Turn the numbers stored in a satellite image into reflectance from 0 to 1.

    Reflectance is the number times the gain, plus the offset, divided by the sine of
    the sun's height if you enter it. All bands are converted in the same way. The
    values are in the metadata file of the image; check them there. The haze of the
    atmosphere is not removed.
    """
    ws = Workspace.of(context)
    if gain == 0:
        raise ToolError("The gain must not be 0")
    sun = 1.0 if sun_elevation is None else math.sin(math.radians(sun_elevation))
    with open_raster(image) as reader:
        if reader.scaled:
            context.log(
                "The file has its own scale and offset; they are used first", "warning"
            )

        def part(window: Window) -> Cells:
            cells = np.stack([reader.read(b, window) for b in reader.bands])
            result = (cells.astype(np.float64) * gain + offset) / sun
            return result.clip(0, 1) if limit else result

        return write(
            ws,
            context,
            reader.grid,
            Layout(descriptions=reader.descriptions),
            part,
            name=named(image, "reflectance"),
            size=block_size(2 * len(reader.bands)),
        )


CLOUD_BANDS = (
    "Sentinel-2 scene classification (SCL)",
    "Landsat quality band (QA_PIXEL)",
    "other: list of values",
    "other: list of bits",
)


def clouds(
    quality: Cells, kind: str, numbers: Sequence[int], water: bool, snow: bool
) -> Cells:
    """Return which cells to hide.

    Args:
        quality: Whole numbers of the quality band.
        kind: One of ``CLOUD_BANDS``.
        numbers: Values or bits, for the other kinds.
        water: Hide water too.
        snow: Hide snow and ice too.
    """
    if kind.startswith("Sentinel"):
        # 0 none, 1 defective, 3 shadow, 8 and 9 cloud, 10 cirrus.
        hidden = [0, 1, 3, 8, 9, 10] + [6] * water + [11] * snow
        return np.isin(quality, hidden)
    if kind.startswith("Landsat"):
        # Bits: 0 fill, 1 dilated cloud, 2 cirrus, 3 cloud, 4 shadow, 5 snow, 7 water.
        bits = [0, 1, 2, 3, 4] + [5] * snow + [7] * water
    elif kind == "other: list of values":
        return np.isin(quality, list(numbers))
    else:
        bits = list(numbers)
    return np.bitwise_and(quality, sum(1 << bit for bit in set(bits))) != 0


@tools.tool(
    "cloud_mask_from_quality_band",
    "Cloud mask from quality band",
    inputs=[IMAGE, Port("quality", "raster", help="Quality band of the same image")],
    outputs=[RESULT],
    params=[
        Param(
            "kind",
            "choice",
            "Sentinel-2 scene classification (SCL)",
            choices=CLOUD_BANDS,
            help="How to read the quality band",
        ),
        Param("quality_band", "integer", 1, minimum=1, help="Number of the band"),
        Param(
            "numbers",
            "text",
            "",
            help="For other quality bands: values or bits (from 0) to hide, separated"
            " by commas",
        ),
        Param(
            "hide_water", "boolean", False, help="Water, if the quality band marks it"
        ),
        Param("hide_snow", "boolean", False, help="Snow and ice"),
    ],
)
def cloud_mask_from_quality_band(
    context: RunContext,
    image: Raster,
    quality: Raster,
    kind: str,
    quality_band: int,
    numbers: str,
    hide_water: bool,
    hide_snow: bool,
) -> Raster:
    """Empty the cells of an image that show clouds, cloud shadows or errors.

    Cirrus, and cells without data in the quality band, are hidden too. If the quality
    band has larger cells, as that of Sentinel-2, the nearest one is used. Thin clouds
    and shadows are not always recognised in the quality band.
    """
    ws = Workspace.of(context)
    chosen = []
    if kind.startswith("other"):
        for part in split_list(numbers):
            if not part.isdigit() or (kind.endswith("bits") and int(part) > 31):
                raise ToolError(f'"{part}" is not a value or bit')
            chosen.append(int(part))
        if not chosen:
            raise ToolError("Enter the values or bits to hide")
    hidden = total = 0
    with open_all([image, quality], context) as (reader, flags):
        flags.check_band(quality_band)
        if np.dtype(flags.dtype).kind == "f":
            raise ToolError("The quality band must hold whole numbers")

        def part_of_image(window: Window) -> tuple[Cells, Cells]:
            nonlocal hidden, total
            data, valid = reader.raw(window)
            codes, known = flags.raw(window, [quality_band])
            bad = clouds(codes[0].astype(np.int64), kind, chosen, hide_water, hide_snow)
            bad |= ~known[0]
            total += int(np.count_nonzero(valid.any(axis=0)))
            hidden += int(np.count_nonzero(valid.any(axis=0) & bad))
            return data, valid & ~bad

        result = write(
            ws,
            context,
            reader.grid,
            keep_layout([reader], context, gaps=True),
            part_of_image,
            name=named(image, "without clouds"),
        )
    if total:
        context.log(f"{100 * hidden / total:.1f}% of the image was hidden")
    return result


def _same_bands(readers: Sequence[Reader]) -> int:
    count = len(readers[0].bands)
    for reader in readers:
        if len(reader.bands) != count:
            raise ToolError(
                f"{reader.name} has {len(reader.bands)} bands, {readers[0].name} has"
                f" {count}"
            )
    return count


@tools.tool(
    "median_composite",
    "Median composite",
    inputs=[
        Port(
            "images",
            "raster",
            many=True,
            help="Images of the same area from several dates; the first one sets the"
            " cells",
        )
    ],
    outputs=[RESULT],
    params=[RESAMPLING],
)
def median_composite(
    context: RunContext, images: list[Raster], resampling: str
) -> Raster:
    """Combine images from several dates to one, with the median of each cell and band.

    Clouds and shadows disappear if a place is clear in more than half of the images.
    Hide them with "Cloud mask from quality band" first for a better result: empty
    cells do not count.
    """
    ws = Workspace.of(context)
    with open_all(images, context, resampling) as readers:
        count = _same_bands(readers)
        dtype = str(np.result_type(*(reader.float_type for reader in readers)))

        def part(window: Window) -> Cells:
            result = []
            for number in range(count):
                stack = [r.read(r.bands[number], window) for r in readers]
                result.append(median_of(np.stack(stack).astype(dtype)))
            return np.stack(result)

        return write(
            ws,
            context,
            readers[0].grid,
            Layout(dtype, descriptions=readers[0].descriptions),
            part,
            name="Median composite",
            size=block_size(3 * len(readers) + count),
        )


@tools.tool(
    "band_composite",
    "Band composite",
    inputs=[
        Port(
            "images",
            "raster",
            many=True,
            help="One image with several bands, or one raster for each band",
        )
    ],
    outputs=[RESULT],
    params=[
        Param("red", "integer", 1, minimum=1, help="Band to show in red"),
        Param("green", "integer", 2, minimum=1, help="Band to show in green"),
        Param("blue", "integer", 3, minimum=1, help="Band to show in blue"),
        Param(
            "cut",
            "number",
            2,
            minimum=0,
            maximum=40,
            help="Percent of the darkest and brightest cells of each band that become"
            " black or full colour",
        ),
    ],
)
def band_composite(
    context: RunContext,
    images: list[Raster],
    red: int,
    green: int,
    blue: int,
    cut: float,
) -> Raster:
    """Make a colour picture from three bands.

    The bands of all inputs are counted on from the first one: with three rasters of one
    band, 2 is the second raster. Choose red, green and blue for true colours; near
    infrared, red and green show vegetation in red. The result is an 8 bit image with an
    alpha band, to look at, not to calculate with.
    """
    ws = Workspace.of(context)
    with open_all(images, context, "bilinear") as readers:
        every = [(reader, band) for reader in readers for band in reader.bands]
        chosen = []
        for number in (red, green, blue):
            if number > len(every):
                raise ToolError(f"There are only {len(every)} bands, not {number}")
            chosen.append(every[number - 1])
        limits = [_limits(context, reader, band, cut) for reader, band in chosen]

        def part(window: Window) -> tuple[Cells, Cells]:
            cells = np.stack([reader.read(band, window) for reader, band in chosen])
            valid = ~np.isnan(cells).any(axis=0)
            result = [
                ((c.astype(np.float64) - low) / (high - low)).clip(0, 1) * 255
                for c, (low, high) in zip(cells, limits, strict=True)
            ]
            return (
                np.where(valid, np.stack(result), 0),
                np.broadcast_to(valid, cells.shape).copy(),
            )

        return write(
            ws,
            context,
            readers[0].grid,
            Layout("uint8", None, True, ("Red", "Green", "Blue")),
            part,
            name="Band composite",
        )


def _limits(
    context: RunContext, reader: Reader, band: int, cut: float
) -> tuple[float, float]:
    """Return the values between which most cells of a band are."""
    totals = reader.totals(band, context)
    if not totals.count:
        raise ToolError(f"Band {band} of {reader.name} has no cells with data")
    low, high = totals.minimum, totals.maximum
    if low == high:
        return low - 1, high
    if cut:
        # Two rounds: outliers would make the steps of the first one too coarse.
        for _round in range(2):
            edges = np.linspace(low, high, 4097)
            counts = np.zeros(4096, np.int64)
            below = 0
            for window in reader.blocks():
                context.check_cancelled()
                cells = reader.read(band, window)
                cells = cells[~np.isnan(cells)]
                below += int(np.count_nonzero(cells < low))
                counts += np.histogram(cells, edges)[0]
            ends = below + np.cumsum(counts)
            share = cut / 100 * totals.count
            first = int(np.searchsorted(ends, share, side="right"))
            last = int(np.searchsorted(ends, totals.count - share, side="left"))
            first, last = min(first, 4095), min(last, 4095)
            low, high = float(edges[first]), float(edges[max(last, first) + 1])
    context.log(f"{reader.name}, band {band}: {low:g} to {high:g}")
    return low, high


@tools.tool(
    "pansharpening",
    "Pansharpening",
    inputs=[
        Port("image", "raster", help="Colour image with larger cells"),
        Port("panchromatic", "raster", help="Grey image with small cells"),
    ],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "weights",
            "text",
            "",
            help="Share of each colour band in the grey image, with commas between;"
            " empty for equal shares",
        ),
    ],
)
def pansharpening(
    context: RunContext, image: Raster, panchromatic: Raster, band: int, weights: str
) -> Raster:
    """Give a colour image the sharpness of a grey image of the same time.

    Brovey method: each colour is multiplied by the grey value divided by the weighted
    mean of all colours. Both images need the same scale of values, and the grey image
    should cover the colours used. The band setting is that of the grey image. The
    colours change a little: do not calculate indices from the result.
    """
    ws = Workspace.of(context)
    with open_raster(panchromatic) as grey:
        grey.check_band(band)
        grid: Grid = grey.grid
        with open_raster(image, grid, "cubic") as reader:
            count = len(reader.bands)
            shares = _shares(weights, count)
            if grid.size[0] > reader.own_grid.size[0] and (
                grid.crs == reader.own_grid.crs
            ):
                raise ToolError("The grey image has larger cells than the colour image")

            def part(window: Window) -> Cells:
                colours = np.stack(
                    [reader.read(b, window).astype(np.float64) for b in reader.bands]
                )
                sharp = grey.read(band, window).astype(np.float64)
                mean = np.tensordot(shares, colours, axes=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    result = np.where(mean > 0, colours * (sharp / mean), np.nan)
                return result.clip(0, highest) if image_type else result

            image_type = reader.dtype in ("uint8", "uint16")
            highest = np.iinfo(reader.dtype).max if image_type else 0
            names = reader.descriptions
            layout = (
                Layout(reader.dtype, None, True, names)
                if image_type
                else Layout(descriptions=names)
            )
            return write(
                ws,
                context,
                grid,
                layout,
                part,
                name=named(image, "sharpened"),
                size=block_size(2 * count),
            )


def _shares(text: str, count: int) -> Cells:
    numbers = parse_numbers(text, "weights") or [1.0] * count
    if len(numbers) != count or min(numbers) < 0 or sum(numbers) <= 0:
        raise ToolError(
            f"Enter one weight, not negative, for each of the {count} bands"
        )
    return np.array(numbers) / sum(numbers)
