"""Remote sensing: indices for water, snow, soil, minerals, towns and fire."""

from __future__ import annotations

import dataclasses

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.library._raster import YES_NO
from mapviewer.library._raster_math import Cells
from mapviewer.library.spectral_indices import (
    BLUE,
    GREEN,
    IMAGE,
    INDEX,
    NIR,
    RED,
    RESULT,
    SCALE,
    SWIR,
    SWIR2,
    index_of,
    ratio,
)
from mapviewer.library.vegetation_indices import RED_EDGE, quotient
from mapviewer.tools import Param, tools

SECOND = dataclasses.replace(SWIR2, name="second_shortwave_infrared")
"""The second band, for tools that need both."""


@tools.tool(
    "awei",
    "AWEI",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[
        BLUE,
        GREEN,
        NIR,
        SWIR,
        SECOND,
        SCALE,
        Param(
            "shadows",
            "boolean",
            True,
            help="There are shadows of mountains or buildings in the image; the blue"
            " band is only used then",
        ),
    ],
)
def awei(
    context: RunContext,
    image: Raster,
    blue: int,
    green: int,
    near_infrared: int,
    shortwave_infrared: int,
    second_shortwave_infrared: int,
    scale: float,
    shadows: bool,
) -> Raster:
    """Calculate the automated water extraction index of Feyisa and others (2014).

    Water is above 0, everything else below. With shadows: blue + 2.5 * green - 1.5 *
    (NIR + SWIR1) - 0.25 * SWIR2, which keeps dark shadows apart from water. Without:
    4 * (green - SWIR1) - (0.25 * NIR + 2.75 * SWIR2), which is better for bright towns
    in flat country. The bands must be reflectance from 0 to 1, so set the scale.
    """

    def function(b: Cells, g: Cells, n: Cells, s1: Cells, s2: Cells) -> Cells:
        if shadows:
            return b + 2.5 * g - 1.5 * (n + s1) - 0.25 * s2
        return 4 * (g - s1) - (0.25 * n + 2.75 * s2)

    bands = [blue, green, near_infrared, shortwave_infrared, second_shortwave_infrared]
    return index_of(context, image, bands, "AWEI", function, scale)


@tools.tool("msi", "MSI", inputs=[IMAGE], outputs=[RESULT], params=[NIR, SWIR])
def msi(
    context: RunContext, image: Raster, near_infrared: int, shortwave_infrared: int
) -> Raster:
    """Calculate the moisture stress index of plants.

    SWIR / NIR, from 0 to more than 3; about 0.4 to 2 for vegetation. Unlike most
    indices, high values mean *less* water in the leaves. Cells where the near infrared
    band is 0 become empty.
    """
    bands = [shortwave_infrared, near_infrared]
    return index_of(context, image, bands, "MSI", quotient)


@tools.tool(
    "ndsi",
    "NDSI",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[
        GREEN,
        NIR,
        SWIR,
        SCALE,
        Param(
            "result",
            "choice",
            "index",
            choices=("index", "snow"),
            help="The index, or 1 for snow and 0 for other cells",
        ),
        Param(
            "limit",
            "number",
            0.4,
            minimum=-1,
            maximum=1,
            help="Smallest index of snow",
        ),
    ],
)
def ndsi(
    context: RunContext,
    image: Raster,
    green: int,
    near_infrared: int,
    shortwave_infrared: int,
    scale: float,
    result: str,
    limit: float,
) -> Raster:
    """Calculate the normalized difference snow index, or a map of the snow.

    (green - SWIR) / (green + SWIR), from -1 to 1. Snow is bright in green and dark in
    shortwave infrared, so its index is high, while clouds are bright in both.

    Water has a high index too. For a map of the snow, a cell also has to be bright: a
    near infrared reflectance above 0.11 and a green one above 0.1, as for the snow maps
    of MODIS (Hall and others, 1995). Only this needs the near infrared band and the
    right scale.
    """

    def function(g: Cells, n: Cells, s: Cells) -> Cells:
        index = ratio(g, s)
        if result == "index":
            return index
        snow = (index >= limit) & (n > 0.11) & (g > 0.1)
        return np.where(np.isnan(index) | np.isnan(n), np.nan, snow)

    bands = [green, near_infrared, shortwave_infrared]
    layout = INDEX if result == "index" else YES_NO
    name = "NDSI" if result == "index" else "snow"
    return index_of(context, image, bands, name, function, scale, layout)


@tools.tool("ndti", "NDTI", inputs=[IMAGE], outputs=[RESULT], params=[RED, GREEN])
def ndti(context: RunContext, image: Raster, red: int, green: int) -> Raster:
    """Calculate the normalized difference turbidity index of water.

    (red - green) / (red + green), from -1 to 1. Clear water is below 0; the more mud
    and sand there is in it, the higher the value. Only for water: mask the land first,
    for example with MNDWI.
    """
    return index_of(context, image, [red, green], "NDTI", ratio)


@tools.tool("ndci", "NDCI", inputs=[IMAGE], outputs=[RESULT], params=[RED, RED_EDGE])
def ndci(context: RunContext, image: Raster, red: int, red_edge: int) -> Raster:
    """Calculate the normalized difference chlorophyll index of water.

    (red edge - red) / (red edge + red), from -1 to 1. Algae take up red light and
    reflect the red edge, so high values show algal blooms in lakes and at the coast.
    Only for water: mask the land first, because plants have high values too.
    """
    return index_of(context, image, [red_edge, red], "NDCI", ratio)


@tools.tool(
    "bsi", "BSI", inputs=[IMAGE], outputs=[RESULT], params=[BLUE, RED, NIR, SWIR]
)
def bsi(
    context: RunContext,
    image: Raster,
    blue: int,
    red: int,
    near_infrared: int,
    shortwave_infrared: int,
) -> Raster:
    """Calculate the bare soil index.

    ((SWIR + red) - (NIR + blue)) / ((SWIR + red) + (NIR + blue)), from -1 to 1. Bare
    soil and ploughed fields are high, vegetation and water low. Dry grass and some
    buildings are high as well.
    """

    def function(b: Cells, r: Cells, n: Cells, s: Cells) -> Cells:
        b, r, n, s = (c.astype(np.float64) for c in (b, r, n, s))
        return ratio(s + r, n + b)

    bands = [blue, red, near_infrared, shortwave_infrared]
    return index_of(context, image, bands, "BSI", function)


@tools.tool(
    "urban_index",
    "Urban index",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[NIR, SWIR2],
)
def urban_index(
    context: RunContext, image: Raster, near_infrared: int, shortwave_infrared: int
) -> Raster:
    """Calculate the urban index of Kawamura and others (1996).

    (SWIR - NIR) / (SWIR + NIR), with the second shortwave infrared band, from -1 to 1.
    Dense towns are high. Compared to NDBI, it is less disturbed by wet soil, but dry
    bare ground is high in both. This is the negative of NBR.
    """
    bands = [shortwave_infrared, near_infrared]
    return index_of(context, image, bands, "urban index", ratio)


@tools.tool(
    "iron_oxide_ratio",
    "Iron oxide ratio",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[BLUE, RED],
)
def iron_oxide_ratio(context: RunContext, image: Raster, blue: int, red: int) -> Raster:
    """Find rocks and soils that are rich in iron: red divided by blue.

    Rust-coloured surfaces reflect red light and take up blue light, so high values show
    iron oxides. Only for bare ground. Cells where the blue band is 0 become empty.
    """
    return index_of(context, image, [red, blue], "iron oxide ratio", quotient)


@tools.tool(
    "clay_minerals_ratio",
    "Clay minerals ratio",
    inputs=[IMAGE],
    outputs=[RESULT],
    params=[SWIR, SECOND],
)
def clay_minerals_ratio(
    context: RunContext,
    image: Raster,
    shortwave_infrared: int,
    second_shortwave_infrared: int,
) -> Raster:
    """Find clay and similar minerals: the first shortwave infrared band by the second.

    Clay, mica and gypsum take up light in the second band, so high values show them.
    Plants with much water have high values too, so use it for bare ground. Cells where
    the second band is 0 become empty.
    """
    bands = [shortwave_infrared, second_shortwave_infrared]
    return index_of(context, image, bands, "clay minerals ratio", quotient)


@tools.tool("bai", "BAI", inputs=[IMAGE], outputs=[RESULT], params=[RED, NIR, SCALE])
def bai(
    context: RunContext, image: Raster, red: int, near_infrared: int, scale: float
) -> Raster:
    """Calculate the burn area index, which shows charcoal after a fire.

    1 / ((0.1 - red)^2 + (0.06 - NIR)^2): the closer the two bands are to the colour of
    charcoal, the higher the value. Fresh burns are above about 100; the highest value
    is limited to 1,000,000. Water and shadows can be high too. The bands must be
    reflectance from 0 to 1, so set the scale.
    """

    def function(r: Cells, n: Cells) -> Cells:
        return 1 / np.maximum((0.1 - r) ** 2 + (0.06 - n) ** 2, 1e-6)

    return index_of(context, image, [red, near_infrared], "BAI", function, scale)
