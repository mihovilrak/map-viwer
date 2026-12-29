"""Remote sensing: more vegetation indices, for soil, haze, red edge and plain RGB."""

from __future__ import annotations

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.errors import ToolError
from mapviewer.library._raster_math import Cells
from mapviewer.library.spectral_indices import (
    BLUE,
    GREEN,
    IMAGE,
    NIR,
    RED,
    RESULT,
    SCALE,
    enhanced,
    index_of,
    ratio,
)
from mapviewer.tools import Param, tools

RED_EDGE = Param(
    "red_edge",
    "integer",
    minimum=1,
    help="Number of the red edge band in the file, at about 705 nanometres; band B5 of"
    " Sentinel-2. Landsat has none",
)


def quotient(first: Cells, second: Cells) -> Cells:
    """Return first / second, NaN where the second is 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(second == 0, np.nan, first.astype(np.float64) / second)


@tools.tool("evi2", "EVI2", inputs=[IMAGE], outputs=[RESULT], params=[RED, NIR, SCALE])
def evi2(
    context: RunContext, image: Raster, red: int, near_infrared: int, scale: float
) -> Raster:
    """Calculate the enhanced vegetation index without a blue band.

    2.5 * (NIR - red) / (NIR + 2.4 * red + 1). Almost the same as EVI, for images that
    have no blue band or a noisy one. The bands must be reflectance from 0 to 1, so set
    the scale.
    """

    def function(r: Cells, n: Cells) -> Cells:
        return 2.5 * quotient(n - r, n + 2.4 * r + 1)

    return index_of(context, image, [red, near_infrared], "EVI2", function, scale)


@tools.tool(
    "msavi2", "MSAVI2", inputs=[IMAGE], outputs=[RESULT], params=[RED, NIR, SCALE]
)
def msavi2(
    context: RunContext, image: Raster, red: int, near_infrared: int, scale: float
) -> Raster:
    """Calculate a vegetation index that finds the soil correction by itself.

    (2 * NIR + 1 - sqrt((2 * NIR + 1)^2 - 8 * (NIR - red))) / 2. Like SAVI, it is for
    areas where soil is visible between plants, but there is no soil factor to choose.
    The bands must be reflectance from 0 to 1, so set the scale.
    """

    def function(r: Cells, n: Cells) -> Cells:
        base = 2 * n + 1
        with np.errstate(invalid="ignore"):
            return (base - np.sqrt(base**2 - 8 * (n - r))) / 2

    return index_of(context, image, [red, near_infrared], "MSAVI2", function, scale)


@tools.tool(
    "osavi", "OSAVI", inputs=[IMAGE], outputs=[RESULT], params=[RED, NIR, SCALE]
)
def osavi(
    context: RunContext, image: Raster, red: int, near_infrared: int, scale: float
) -> Raster:
    """Calculate the optimized soil adjusted vegetation index.

    (NIR - red) / (NIR + red + 0.16), as defined by Rondeaux and others in 1996. The
    fixed number suits most farm land. Some programs multiply the result by 1.16. The
    bands must be reflectance from 0 to 1, so set the scale.
    """

    def function(r: Cells, n: Cells) -> Cells:
        return quotient(n - r, n + r + 0.16)

    return index_of(context, image, [red, near_infrared], "OSAVI", function, scale)


@tools.tool("gndvi", "GNDVI", inputs=[IMAGE], outputs=[RESULT], params=[GREEN, NIR])
def gndvi(context: RunContext, image: Raster, green: int, near_infrared: int) -> Raster:
    """Calculate the green normalized difference vegetation index.

    (NIR - green) / (NIR + green), from -1 to 1. It reacts to the amount of chlorophyll
    more than NDVI does, and still shows differences between dense crops. Water is
    below 0.
    """
    return index_of(context, image, [near_infrared, green], "GNDVI", ratio)


@tools.tool("ndre", "NDRE", inputs=[IMAGE], outputs=[RESULT], params=[RED_EDGE, NIR])
def ndre(
    context: RunContext, image: Raster, red_edge: int, near_infrared: int
) -> Raster:
    """Calculate the normalized difference red edge index.

    (NIR - red edge) / (NIR + red edge), from -1 to 1. Light of the red edge gets
    deeper into the leaves than red light, so differences are visible in ripe and dense
    crops, where NDVI is high everywhere.
    """
    return index_of(context, image, [near_infrared, red_edge], "NDRE", ratio)


@tools.tool(
    "arvi",
    "ARVI",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[
        BLUE,
        RED,
        NIR,
        Param(
            "haze_factor",
            "number",
            1,
            minimum=0,
            maximum=2,
            help="How much the blue band corrects the red one; 0 gives NDVI",
        ),
    ],
)
def arvi(
    context: RunContext,
    image: Raster,
    blue: int,
    red: int,
    near_infrared: int,
    haze_factor: float,
) -> Raster:
    """Calculate a vegetation index that is less disturbed by smoke and haze.

    (NIR - RB) / (NIR + RB), where RB = red - factor * (blue - red). Haze makes the blue
    band brighter than the red one, and that is used to correct the red one. For hazy
    areas, such as the tropics. The scale of the values does not matter.
    """

    def function(b: Cells, r: Cells, n: Cells) -> Cells:
        b, r = b.astype(np.float64), r.astype(np.float64)
        return ratio(n, r - haze_factor * (b - r))

    bands = [blue, red, near_infrared]
    return index_of(context, image, bands, "ARVI", function)


@tools.tool("vari", "VARI", inputs=[IMAGE], outputs=[RESULT], params=[RED, GREEN, BLUE])
def vari(context: RunContext, image: Raster, red: int, green: int, blue: int) -> Raster:
    """Calculate the visible atmospherically resistant index from an RGB image.

    (green - red) / (green + red - blue). It shows green vegetation in images without a
    near infrared band, such as those of simple drones. Where green and red together are
    about as large as blue, as in shadows and water, the values are extreme and mean
    nothing.
    """

    def function(r: Cells, g: Cells, b: Cells) -> Cells:
        r, g, b = (c.astype(np.float64) for c in (r, g, b))
        return quotient(g - r, g + r - b)

    return index_of(context, image, [red, green, blue], "VARI", function)


@tools.tool(
    "excess_green",
    "Excess green",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[RED, GREEN, BLUE],
)
def excess_green(
    context: RunContext, image: Raster, red: int, green: int, blue: int
) -> Raster:
    """Find plants in an RGB image, such as young crops on bare soil.

    2 * g - r - b, where r, g and b are the shares of the three bands in their sum. It
    goes from -1 to 2; grey is 0. Plants are clearly above 0, and a threshold, for
    example by Otsu's method, separates them from soil. Black cells become empty.
    """

    def function(r: Cells, g: Cells, b: Cells) -> Cells:
        r, g, b = (c.astype(np.float64) for c in (r, g, b))
        return quotient(2 * g - r - b, r + g + b)

    return index_of(context, image, [red, green, blue], "excess green", function)


@tools.tool("gli", "GLI", inputs=[IMAGE], outputs=[RESULT], params=[RED, GREEN, BLUE])
def gli(context: RunContext, image: Raster, red: int, green: int, blue: int) -> Raster:
    """Calculate the green leaf index from an RGB image.

    (2 * green - red - blue) / (2 * green + red + blue), from -1 to 1. Leaves are above
    0, soil and anything grey or brown is at 0 or below. Black cells become empty.
    """

    def function(r: Cells, g: Cells, b: Cells) -> Cells:
        r, g, b = (c.astype(np.float64) for c in (r, g, b))
        return ratio(2 * g, r + b)

    return index_of(context, image, [red, green, blue], "GLI", function)


@tools.tool("dvi", "DVI", inputs=[IMAGE], outputs=[RESULT], params=[RED, NIR])
def dvi(context: RunContext, image: Raster, red: int, near_infrared: int) -> Raster:
    """Calculate the difference vegetation index: near infrared minus red.

    The result is in the unit of the image. Vegetation is high and soil low, but light
    and shadow change the values, so do not compare images of different days.
    """

    def function(r: Cells, n: Cells) -> Cells:
        return n.astype(np.float64) - r

    return index_of(context, image, [red, near_infrared], "DVI", function)


@tools.tool(
    "ratio_vegetation_index",
    "Ratio vegetation index",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[RED, NIR],
)
def ratio_vegetation_index(
    context: RunContext, image: Raster, red: int, near_infrared: int
) -> Raster:
    """Calculate the simple ratio of near infrared to red.

    About 1 for bare soil, and from 2 to more than 10 for green vegetation. It grows
    further where NDVI is close to its highest value. Cells without red light become
    empty.
    """
    bands = [near_infrared, red]
    return index_of(context, image, bands, "ratio vegetation index", quotient)


def _less_one(first: Cells, second: Cells) -> Cells:
    return quotient(first, second) - 1


@tools.tool("cigreen", "CIgreen", inputs=[IMAGE], outputs=[RESULT], params=[GREEN, NIR])
def cigreen(
    context: RunContext, image: Raster, green: int, near_infrared: int
) -> Raster:
    """Estimate the chlorophyll in leaves from green light.

    NIR / green - 1. The value grows evenly with the amount of chlorophyll, and so with
    the nitrogen that crops have taken up. Compare places with the same crop only. Cells
    where the green band is 0 become empty.
    """
    return index_of(context, image, [near_infrared, green], "CIgreen", _less_one)


@tools.tool(
    "cirededge", "CIrededge", inputs=[IMAGE], outputs=[RESULT], params=[RED_EDGE, NIR]
)
def cirededge(
    context: RunContext, image: Raster, red_edge: int, near_infrared: int
) -> Raster:
    """Estimate the chlorophyll in leaves from the red edge.

    NIR / red edge - 1. Like the index with green light, but it depends less on the kind
    of crop. Cells where the red edge band is 0 become empty.
    """
    return index_of(context, image, [near_infrared, red_edge], "CIrededge", _less_one)


@tools.tool(
    "lai_from_evi",
    "LAI from EVI",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[BLUE, RED, NIR, SCALE],
)
def lai_from_evi(
    context: RunContext,
    image: Raster,
    blue: int,
    red: int,
    near_infrared: int,
    scale: float,
) -> Raster:
    """Estimate the leaf area: square metres of leaves on each square metre of ground.

    3.618 * EVI - 0.118, as Boegh and others found for farm land in 2002; results below
    0 become 0. For forests and other regions this is only a rough guess, and measured
    samples with "Regression from samples" are better. The bands must be reflectance
    from 0 to 1, so set the scale.
    """

    def function(b: Cells, r: Cells, n: Cells) -> Cells:
        return np.maximum(3.618 * enhanced(b, r, n) - 0.118, 0)

    bands = [blue, red, near_infrared]
    return index_of(context, image, bands, "leaf area index", function, scale)


@tools.tool(
    "fractional_vegetation_cover",
    "Fractional vegetation cover",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[
        RED,
        NIR,
        Param(
            "soil",
            "number",
            0.05,
            minimum=-1,
            maximum=1,
            help="NDVI of bare soil in the image",
        ),
        Param(
            "vegetation",
            "number",
            0.86,
            minimum=-1,
            maximum=1,
            help="NDVI of ground that is covered by plants completely",
        ),
        Param(
            "squared",
            "boolean",
            True,
            help="Square the share, as Carlson and Ripley do; otherwise it grows evenly"
            " with NDVI",
        ),
    ],
)
def fractional_vegetation_cover(
    context: RunContext,
    image: Raster,
    red: int,
    near_infrared: int,
    soil: float,
    vegetation: float,
    squared: bool,
) -> Raster:
    """Estimate which share of the ground is covered by green plants, from 0 to 1.

    ((NDVI - soil) / (vegetation - soil))^2, after Carlson and Ripley (1997). Look up
    the NDVI of bare soil and of dense vegetation in your image: the result depends on
    both. Below the first it is 0, and above the second it is 1. Water counts as bare.
    """
    if not vegetation > soil:
        raise ToolError("The NDVI of vegetation must be higher than that of soil")

    def function(n: Cells, r: Cells) -> Cells:
        share = np.clip((ratio(n, r) - soil) / (vegetation - soil), 0, 1)
        return share**2 if squared else share

    bands = [near_infrared, red]
    return index_of(context, image, bands, "vegetation cover", function)
