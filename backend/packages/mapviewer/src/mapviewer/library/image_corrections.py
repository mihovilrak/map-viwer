"""Remote sensing: haze, temperature, slopes, radar values, composites, sharpening."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.errors import ToolError
from mapviewer.library._images import chosen_bands
from mapviewer.library._raster import (
    BAND,
    RESAMPLING,
    Grid,
    Layout,
    Reader,
    metres_per_unit,
    named,
    open_all,
    open_raster,
    write,
)
from mapviewer.library._raster_math import Cells, Window
from mapviewer.library.raster_algebra import block_size
from mapviewer.library.spectral_indices import IMAGE, NIR, RED, RESULT, ratio
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

KELVIN = 273.15
RADIATION = 14_388.0
"""Planck's constant times the speed of light by Boltzmann's, in micrometres kelvin."""
_LARGEST = 1e30


def _unit(name: str, what: str) -> Param:
    return Param(
        name, "choice", "celsius", choices=("celsius", "kelvin"), help=f"Unit of {what}"
    )


@tools.tool(
    "dark_object_subtraction",
    "Dark object subtraction",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[
        Param(
            "percent",
            "number",
            0.1,
            minimum=0,
            maximum=5,
            help="Percent of the cells that count as dark objects; the brightest of"
            " them sets the haze. 0 takes the darkest cell",
        ),
        Param(
            "dark_value",
            "number",
            0,
            help="What dark objects should have afterwards, in the unit of the image;"
            " often 1 % reflectance, because nothing is quite black",
        ),
    ],
)
def dark_object_subtraction(
    context: RunContext, image: Raster, percent: float, dark_value: float
) -> Raster:
    """Remove the brightness that haze adds to an image, band by band.

    Deep water and shadows should be almost black. If the darkest cells of a band are
    not, that is light scattered by the air, and it is subtracted from all cells. Blue
    changes most, infrared hardly. Results below 0 become 0.

    This works only if there is something dark in the image, and if the haze is the same
    everywhere. The log shows what was subtracted from each band.
    """
    with open_raster(image) as reader:
        haze = []
        for band, name in zip(reader.bands, reader.descriptions, strict=True):
            value = _darkest(context, reader, band, percent / 100)
            context.log(f"Band {band}{f' ({name})' if name else ''}: {value:g}")
            haze.append(value - dark_value)
        shift = np.array(haze)[:, None, None]

        def part(window: Window) -> Cells:
            cells = np.stack([reader.read(b, window) for b in reader.bands])
            return np.maximum(cells.astype(np.float64) - shift, 0)

        return write(
            Workspace.of(context),
            context,
            reader.grid,
            Layout(str(reader.float_type), descriptions=reader.descriptions),
            part,
            name=named(image, "without haze"),
            size=block_size(2 * len(reader.bands)),
            start=0.5,
        )


def _darkest(context: RunContext, reader: Reader, band: int, share: float) -> float:
    """Return the highest of the darkest cells of a band."""
    size = block_size(2)
    count = 0
    for window in reader.blocks(size):
        context.check_cancelled()
        count += int(np.count_nonzero(np.isfinite(reader.read(band, window))))
    if not count:
        raise ToolError(f"Band {band} of {reader.name} has no cells with data")
    wanted = max(1, math.ceil(share * count))
    kept = np.empty(0, reader.float_type)
    for window in reader.blocks(size):
        context.check_cancelled()
        cells = reader.read(band, window)
        kept = np.concatenate([kept, cells[np.isfinite(cells)]])
        if len(kept) > wanted:
            kept = np.partition(kept, wanted - 1)[:wanted]
    return float(kept.max())


# --- temperature


@tools.tool(
    "brightness_temperature",
    "Brightness temperature",
    inputs=[Port("image", "raster", help="Image with a thermal band")],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "gain",
            "number",
            0.0003342,
            help="Radiance for a step of 1 in the image (RADIANCE_MULT in the"
            " metadata); 1 if the image holds radiance",
        ),
        Param(
            "offset",
            "number",
            0.1,
            help="Radiance of the value 0 (RADIANCE_ADD); 0 for an image with radiance",
        ),
        Param(
            "k1",
            "number",
            774.8853,
            minimum=1e-6,
            maximum=1e9,
            help="First thermal constant of the band (K1_CONSTANT); the default is that"
            " of band 10 of Landsat 8",
        ),
        Param(
            "k2",
            "number",
            1321.0789,
            minimum=1e-6,
            maximum=1e9,
            help="Second thermal constant, in kelvin (K2_CONSTANT)",
        ),
        _unit("unit", "the result"),
    ],
)
def brightness_temperature(
    context: RunContext,
    image: Raster,
    band: int,
    gain: float,
    offset: float,
    k1: float,
    k2: float,
    unit: str,
) -> Raster:
    """Turn the numbers of a thermal band into temperatures.

    The radiance is gain * number + offset, and the temperature K2 / ln(K1 / radiance +
    1). The defaults are for band 10 of Landsat 8; the numbers for other bands and
    satellites are in the metadata file of the image.

    This is the temperature of a perfectly black surface that shines as brightly. Real
    ground is a few degrees warmer; "Land surface temperature" corrects that. Cells
    without radiance become empty.
    """
    if gain == 0:
        raise ToolError("The gain must not be 0")
    away = 0.0 if unit == "kelvin" else KELVIN
    with open_raster(image) as reader:
        reader.check_band(band)

        def part(window: Window) -> Cells:
            numbers = reader.read(band, window).astype(np.float64)
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                radiance = numbers * gain + offset
                radiance[~(radiance > 0)] = np.nan
                return k2 / np.log1p(k1 / radiance) - away

        return write(
            Workspace.of(context),
            context,
            reader.grid,
            Layout(descriptions=("brightness temperature",)),
            part,
            name=named(image, "brightness temperature"),
        )


@tools.tool(
    "land_surface_temperature",
    "Land surface temperature",
    inputs=[
        Port(
            "temperature",
            "raster",
            help="Brightness temperature, from the tool of that name",
        ),
        Port("ndvi", "raster", help="NDVI of the same day"),
    ],
    outputs=[RESULT],
    params=[
        _unit("unit", "the temperatures, before and after"),
        Param(
            "wavelength",
            "number",
            10.895,
            minimum=3,
            maximum=20,
            help="Middle of the thermal band in micrometres; the default is band 10 of"
            " Landsat 8",
        ),
        Param(
            "soil_emissivity",
            "number",
            0.97,
            minimum=0.5,
            maximum=1,
            help="How well bare ground gives off heat, compared to a black surface",
        ),
        Param(
            "vegetation_emissivity",
            "number",
            0.99,
            minimum=0.5,
            maximum=1,
            help="The same for dense vegetation",
        ),
    ],
)
def land_surface_temperature(
    context: RunContext,
    temperature: Raster,
    ndvi: Raster,
    unit: str,
    wavelength: float,
    soil_emissivity: float,
    vegetation_emissivity: float,
) -> Raster:
    """Correct a brightness temperature for what the ground is made of.

    Soil gives off a little less heat than a black surface of the same temperature, so
    it seems too cold. How much less is estimated from NDVI: below 0.2 it is bare soil,
    above 0.5 dense vegetation, and between them a mixture with the share ((NDVI - 0.2)
    / 0.3)^2 of vegetation. Below 0 it is water, with an emissivity of 0.991.

    The result is T / (1 + wavelength * T / 14388 * ln(emissivity)), in kelvin. The
    water vapour of the air is not corrected, which can be some degrees on damp days.
    Metal roofs give off much less heat than soil and still seem too cold.
    """
    away = 0.0 if unit == "kelvin" else KELVIN
    with open_all([temperature, ndvi], context, "bilinear") as (heat, plants):

        def part(window: Window) -> Cells:
            kelvin = heat.read(heat.bands[0], window).astype(np.float64) + away
            index = plants.read(plants.bands[0], window).astype(np.float64)
            kelvin[~(kelvin > 0)] = np.nan
            glow = emissivity(index, soil_emissivity, vegetation_emissivity)
            below = 1 + wavelength * kelvin / RADIATION * np.log(glow)
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(below > 0, kelvin / below - away, np.nan)

        return write(
            Workspace.of(context),
            context,
            heat.grid,
            Layout(descriptions=("land surface temperature",)),
            part,
            name=named(temperature, "land surface"),
        )


def emissivity(ndvi: Cells, soil: float, vegetation: float) -> Cells:
    """Estimate from NDVI how well the ground gives off heat."""
    share = np.clip((ndvi - 0.2) / 0.3, 0, 1) ** 2
    return np.where(ndvi < 0, 0.991, soil + (vegetation - soil) * share)


# --- slopes


@tools.tool(
    "topographic_correction",
    "Topographic correction",
    inputs=[IMAGE, Port("heights", "raster", help="Height model of the same area")],
    outputs=[RESULT],
    params=[
        Param(
            "sun_elevation",
            "number",
            45,
            minimum=1,
            maximum=90,
            help="Height of the sun in degrees, from the metadata of the image",
        ),
        Param(
            "sun_azimuth",
            "number",
            150,
            minimum=0,
            maximum=360,
            help="Direction of the sun in degrees, clockwise from north, from the"
            " metadata",
        ),
        Param(
            "method",
            "choice",
            "C correction",
            choices=("C correction", "cosine"),
            help="The cosine method makes slopes in weak light much too bright; the C"
            " correction finds out for each band how much light comes from the sky",
        ),
        Param(
            "heights_band",
            "integer",
            1,
            minimum=1,
            help="Number of the band with the heights",
        ),
    ],
)
def topographic_correction(
    context: RunContext,
    image: Raster,
    heights: Raster,
    sun_elevation: float,
    sun_azimuth: float,
    method: str,
    heights_band: int,
) -> Raster:
    """Make slopes in the sun and in the shade equally bright.

    From the slope and its direction follows at which angle i the sun shines on each
    cell. The cosine method multiplies all bands by cos(z) / cos(i), where z is the
    angle of the sun from straight above. The C correction (Teillet and others, 1982)
    uses (cos(z) + c) / (cos(i) + c); c is found for each band from how its brightness
    depends on cos(i). The log shows it.

    The height model should have cells about as large as the image, and is read on its
    cells; heights are in metres. Cells that the sun does not reach at all stay empty.
    If a band does not get brighter with more light, it is not changed by the C
    correction, and the log says so.
    """
    zenith = math.radians(90 - sun_elevation)
    azimuth = math.radians(sun_azimuth)
    with open_raster(image) as reader:
        grid = reader.grid
        east, north = metres_per_unit(grid)
        size = (grid.size[0] * east, grid.size[1] * north)
        with open_raster(heights, grid, "bilinear") as model:
            model.check_band(heights_band)

            def light(window: Window) -> Cells:
                around = model.read(heights_band, window, 1).astype(np.float64)
                return sunlight(around, size, zenith, azimuth)

            flat = math.cos(zenith)
            shares = np.zeros(len(reader.bands))
            changed = np.ones(len(reader.bands), bool)
            if method == "C correction":
                shares, changed = _sky_light(context, reader, light)

            def part(window: Window) -> Cells:
                sun = light(window)
                result = []
                for band, share, change in zip(
                    reader.bands, shares, changed, strict=True
                ):
                    cells = reader.read(band, window).astype(np.float64)
                    if change:
                        below = np.where(sun + share > 0, sun + share, np.nan)
                        cells = cells * (flat + share) / below
                    result.append(np.where(sun > 0, cells, np.nan))
                return np.stack(result)

            return write(
                Workspace.of(context),
                context,
                grid,
                Layout(str(reader.float_type), descriptions=reader.descriptions),
                part,
                name=named(image, "without shading"),
                size=block_size(2 * len(reader.bands) + 8),
                start=0.4,
            )


def sunlight(
    heights: Cells, size: tuple[float, float], zenith: float, azimuth: float
) -> Cells:
    """Return the cosine of the angle between the sun and the ground.

    Args:
        heights: Heights with a margin of one cell.
        size: Width and height of a cell in metres.
        zenith: Angle of the sun from straight above, in radians.
        azimuth: Direction of the sun from north, in radians.
    """
    centre = heights[1:-1, 1:-1]

    def beside(rows: int, columns: int) -> Cells:
        """Return a neighbour; if it is missing, go on evenly from the other side."""

        def moved(r: int, c: int) -> Cells:
            height, width = heights.shape
            return heights[1 + r : height - 1 + r, 1 + c : width - 1 + c]

        there, opposite = moved(rows, columns), moved(-rows, -columns)
        if rows and columns:
            # At the corners of the raster, both are missing.
            plain = beside(rows, 0) + beside(0, columns) - centre
        else:
            plain = centre
        other = np.where(np.isnan(opposite), plain, 2 * centre - opposite)
        return np.where(np.isnan(there), other, there)

    # Horn's method, as for slopes elsewhere.
    west = beside(-1, -1) + 2 * beside(0, -1) + beside(1, -1)
    east = beside(-1, 1) + 2 * beside(0, 1) + beside(1, 1)
    north = beside(-1, -1) + 2 * beside(-1, 0) + beside(-1, 1)
    south = beside(1, -1) + 2 * beside(1, 0) + beside(1, 1)
    to_east = (east - west) / (8 * size[0])
    to_north = (north - south) / (8 * size[1])
    upright = np.sqrt(1 + to_east**2 + to_north**2)
    across = math.sin(zenith) * (
        math.sin(azimuth) * to_east + math.cos(azimuth) * to_north
    )
    return (math.cos(zenith) - across) / upright


def _sky_light(
    context: RunContext, reader: Reader, light: Callable[[Window], Cells]
) -> tuple[Cells, Cells]:
    """Return c for each band, and whether the band can be corrected."""
    bands = len(reader.bands)
    size = block_size(2 * bands + 8)
    # Number of cells, and sums of the light, the band, their product and the light^2.
    sums = np.zeros((bands, 5))
    for window in reader.blocks(size):
        context.check_cancelled()
        sun = light(window)
        for i, band in enumerate(reader.bands):
            cells = reader.read(band, window).astype(np.float64)
            good = (sun > 0) & (np.abs(cells) <= _LARGEST)
            x, y = sun[good], cells[good]
            sums[i] += len(x), x.sum(), y.sum(), (x * y).sum(), (x**2).sum()
    shares, changed = np.zeros(bands), np.zeros(bands, bool)
    for i, (count, x, y, product, square) in enumerate(sums):
        band = reader.bands[i]
        if not count:
            raise ToolError("The image and the height model have no cells in common")
        spread = square / count - (x / count) ** 2
        if spread > 1e-12:
            rise = (product / count - x * y / count**2) / spread
            start = y / count - rise * x / count
            if rise > 0:
                # Less than 0 would make the correction stronger than the cosine.
                shares[i], changed[i] = max(0.0, start / rise), True
        if changed[i]:
            context.log(f"Band {band}: c = {shares[i]:.4g}")
        else:
            context.log(
                f"Band {band} does not get brighter with more light, so it is not"
                " changed",
                "warning",
            )
    return shares, changed


# --- composites and sharpening


@tools.tool(
    "best_pixel_composite",
    "Best pixel composite",
    inputs=[
        Port(
            "images",
            "raster",
            many=True,
            help="Images of the same area from several dates, with the same bands; the"
            " first one sets the cells",
        )
    ],
    outputs=[RESULT],
    params=[
        RED,
        NIR,
        Param(
            "add_source",
            "boolean",
            False,
            help="Add a band with the number of the image that each cell comes from",
        ),
        RESAMPLING,
    ],
)
def best_pixel_composite(
    context: RunContext,
    images: list[Raster],
    red: int,
    near_infrared: int,
    add_source: bool,
    resampling: str,
) -> Raster:
    """Combine images from several dates: each cell from the date with the highest NDVI.

    Clouds, haze and shadows lower NDVI, so the greenest date is usually the clearest
    one. All bands of a cell come from the same image, unlike in a median composite, so
    their relations stay real. Of equal values, the first image counts.

    The result shows vegetation at its best and hides harvests and fires. Over water,
    NDVI is highest for clouds: mask them first, or use the median composite. Cells
    without data in one of the bands of an image do not count.
    """
    with open_all(images, context, resampling) as readers:
        first = readers[0]
        for reader in readers:
            if len(reader.bands) != len(first.bands):
                raise ToolError(
                    f"{reader.name} has {len(reader.bands)} bands, {first.name} has"
                    f" {len(first.bands)}"
                )
            reader.check_band(red)
            reader.check_band(near_infrared)
        if red == near_infrared:
            raise ToolError("Choose a different band for each colour")
        dtype = str(np.result_type(*(reader.float_type for reader in readers)))
        places = [first.bands.index(near_infrared), first.bands.index(red)]

        def part(window: Window) -> Cells:
            shape = (window[1] - window[0], window[3] - window[2])
            result = np.full((len(first.bands), *shape), np.nan, dtype)
            source = np.full(shape, np.nan)
            best = np.full(shape, -np.inf)
            for number, reader in enumerate(readers, 1):
                cells = np.stack([reader.read(b, window) for b in reader.bands])
                index = ratio(cells[places[0]], cells[places[1]])
                index[np.isnan(cells).any(axis=0)] = np.nan
                better = index > best
                best[better], source[better] = index[better], number
                result[:, better] = cells[:, better]
            return np.concatenate([result, source[None]]) if add_source else result

        names = list(first.descriptions) + ["image"] * add_source
        return write(
            Workspace.of(context),
            context,
            first.grid,
            Layout(dtype, descriptions=names),
            part,
            name="Best pixel composite",
            size=block_size(3 * len(first.bands)),
        )


@tools.tool(
    "pansharpening_ihs",
    "Pansharpening (IHS)",
    inputs=[
        Port("image", "raster", help="Colour image with larger cells"),
        Port("panchromatic", "raster", help="Grey image with small cells"),
    ],
    outputs=[RESULT],
    params=[
        Param(
            "bands",
            "text",
            "",
            help="Numbers of the red, green and blue band in the colour image, such as"
            " 1, 2, 3; the first three if empty",
        ),
        BAND,
        Param(
            "match",
            "boolean",
            True,
            help="Bring the grey image to the average and spread of the colour image"
            " first; needed if their values have another scale",
        ),
    ],
)
def pansharpening_ihs(
    context: RunContext,
    image: Raster,
    panchromatic: Raster,
    bands: str,
    band: int,
    match: bool,
) -> Raster:
    """Give three bands the sharpness of a grey image by exchanging the brightness.

    A colour can be described by intensity, hue and saturation (IHS). The intensity, the
    average of the three bands, is replaced by the grey image; hue and saturation stay
    as they are. In effect, the difference between grey image and intensity is added to
    each band.

    The result is sharper than with "Pansharpening", but colours change more where the
    grey image sees something else than the three bands, such as the infrared light of
    plants. For pictures to look at, not to calculate with. The band setting is that of
    the grey image.
    """
    with open_raster(panchromatic) as grey:
        grey.check_band(band)
        grid: Grid = grey.grid
        with open_raster(image, grid, "cubic") as reader:
            chosen = chosen_bands(reader, bands, 3)
            if grid.size[0] > reader.own_grid.size[0] and (
                grid.crs == reader.own_grid.crs
            ):
                raise ToolError("The grey image has larger cells than the colour image")

            def read(window: Window) -> tuple[Cells, Cells, Cells]:
                cells = np.stack([reader.read(b, window) for b in chosen])
                cells = cells.astype(np.float64)
                sharp = grey.read(band, window).astype(np.float64)
                return cells, cells.mean(axis=0), sharp

            factor, shift = 1.0, 0.0
            if match:
                factor, shift = _matched(context, grey, read)
            bytes_ = reader.dtype in ("uint8", "uint16")
            highest = np.iinfo(reader.dtype).max if bytes_ else 0

            def part(window: Window) -> Cells:
                cells, intensity, sharp = read(window)
                result = cells + sharp * factor + shift - intensity
                return result.clip(0, highest) if bytes_ else result

            names = [reader.descriptions[reader.bands.index(b)] for b in chosen]
            layout = (
                Layout(reader.dtype, None, True, names)
                if bytes_
                else Layout(descriptions=names)
            )
            return write(
                Workspace.of(context),
                context,
                grid,
                layout,
                part,
                name=named(image, "sharpened"),
                size=block_size(8),
                start=0.4,
            )


def _matched(
    context: RunContext,
    grey: Reader,
    read: Callable[[Window], tuple[Cells, Cells, Cells]],
) -> tuple[float, float]:
    """Return the factor and shift that bring the grey image to the intensity."""
    count, totals, squares = 0, np.zeros(2), np.zeros(2)
    for step in range(2):
        for window in grey.blocks(block_size(8)):
            context.check_cancelled()
            _, intensity, sharp = read(window)
            good = ~(np.isnan(intensity) | np.isnan(sharp))
            pairs = np.stack([intensity[good], sharp[good]])
            if step:
                squares += ((pairs - (totals / count)[:, None]) ** 2).sum(axis=1)
            else:
                count += pairs.shape[1]
                totals += pairs.sum(axis=1)
        if not count:
            raise ToolError("The two images have no cells with data in common")
    spread = np.sqrt(squares / count)
    mean = totals / count
    if not spread[1] > 1e-12 * abs(mean[1]):
        raise ToolError("The grey image is the same everywhere")
    factor = float(spread[0] / spread[1])
    return factor, float(mean[0] - mean[1] * factor)


# --- radar


@tools.tool(
    "radar_to_decibels",
    "Radar to decibels",
    inputs=[Port("image", "raster", help="Radar image; all bands are converted")],
    outputs=[RESULT],
    params=[
        Param(
            "direction",
            "choice",
            "to decibels",
            choices=("to decibels", "from decibels"),
            help="Convert to the logarithmic scale, or back",
        ),
        Param(
            "values",
            "choice",
            "power",
            choices=("power", "amplitude"),
            help="What the image holds without decibels: power (also called intensity,"
            " sigma nought or gamma nought) or amplitude, its square root",
        ),
        Param(
            "calibration",
            "number",
            0,
            minimum=-200,
            maximum=200,
            help="Added to the decibels, such as -83 for amplitudes of ALOS PALSAR;"
            " subtracted on the way back",
        ),
    ],
)
def radar_to_decibels(
    context: RunContext, image: Raster, direction: str, values: str, calibration: float
) -> Raster:
    """Convert the strength of radar echoes to decibels, or back.

    Echoes differ by factors of a thousand, so they are easier to see and compare on a
    logarithmic scale: 10 * log10(power), or 20 * log10(amplitude), plus the calibration
    of the satellite. Water is often below -20 and towns are above 0.

    Averages, speckle filters and ratios have to be calculated with power, not with
    decibels: convert back first. Cells with 0 or less have no logarithm and become
    empty.
    """
    factor = 10 if values == "power" else 20
    with open_raster(image) as reader:

        def part(window: Window) -> Cells:
            cells = np.stack([reader.read(b, window) for b in reader.bands])
            cells = cells.astype(np.float64)
            if direction == "from decibels":
                with np.errstate(over="ignore"):
                    return 10 ** ((cells - calibration) / factor)
            cells[~(cells > 0)] = np.nan
            return factor * np.log10(cells) + calibration

        return write(
            Workspace.of(context),
            context,
            reader.grid,
            Layout(descriptions=reader.descriptions),
            part,
            name=named(image, "decibels" if direction == "to decibels" else values),
            size=block_size(2 * len(reader.bands)),
        )
