"""Raster management: rasters with random numbers, positions and areas."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from rasterio.crs import CRS
from scipy import special

from mapviewer.context import RunContext
from mapviewer.data import Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.library._fields import SEED, random_seed
from mapviewer.library._raster import (
    Grid,
    Layout,
    cell_areas,
    move_points,
    named,
    open_raster,
    write,
)
from mapviewer.library._raster_math import Cells, Window
from mapviewer.library._stacks import RASTER, RESULT, block_size
from mapviewer.library.raster_management import grid_for
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

LAYER = Port("layer", "vector", help="The raster covers its extent")
CELL_SIZE = Param("cell_size", "number", 10, minimum=1e-6, help="Metres")
KEEP_EMPTY = Param(
    "keep_empty",
    "boolean",
    False,
    help="Leave cells empty that have no data in any band of the raster",
)
_MOST = 1_000_000


# --- random numbers


def uniform(seed: int, grid: Grid, window: Window) -> Cells:
    """Return random numbers above 0 and below 1.

    Each cell has a fixed place in the sequence, so that the numbers do not depend on
    the blocks in which they are made.
    """
    top, bottom, left, right = window
    result = np.empty((bottom - top, right - left))
    for row in range(top, bottom):
        source = np.random.PCG64([abs(seed), int(seed < 0)])
        source.advance(row * grid.width + left)
        result[row - top] = np.random.Generator(source).random(right - left)
    return np.maximum(result, 2.0**-54)


def _random(
    context: RunContext,
    layer: Vector,
    cell_size: float,
    seed: int | None,
    function: Callable[[Cells], Cells],
    layout: Layout,
    name: str,
) -> Raster:
    """Create a raster from numbers between 0 and 1."""
    ws = Workspace.of(context)
    grid = grid_for(ws, context, layer, cell_size)
    start = random_seed(context, seed)

    def part(window: Window) -> tuple[Cells, Cells]:
        result = function(uniform(start, grid, window))
        return result, np.ones(result.shape, bool)

    return write(
        ws,
        context,
        grid,
        layout,
        part,
        name=f"{layer.name or 'Layer'} {name}",
        size=block_size(4),
    )


@tools.tool(
    "random_raster_uniform",
    "Random raster (uniform)",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        CELL_SIZE,
        Param("minimum", "number", 0, help="Lowest value"),
        Param("maximum", "number", 1, help="Highest value"),
        Param(
            "whole_numbers",
            "boolean",
            False,
            help="Only whole numbers, including the lowest and the highest",
        ),
        SEED,
    ],
)
def random_raster_uniform(
    context: RunContext,
    layer: Vector,
    cell_size: float,
    minimum: float,
    maximum: float,
    whole_numbers: bool,
    seed: int | None,
) -> Raster:
    """Create a raster with random values; all values in a range are equally likely.

    For example, to test a method or as noise in a simulation. Every cell is independent
    of its neighbours. The raster is in the system of the layer if that is projected in
    metres, otherwise in the UTM zone in its middle.
    """
    if minimum >= maximum:
        raise ToolError("The minimum must be below the maximum")
    if not whole_numbers:
        if not math.isfinite(maximum - minimum):
            raise ToolError("The range is too large")
        exact = max(abs(minimum), abs(maximum)) < 1e30
        return _random(
            context,
            layer,
            cell_size,
            seed,
            lambda share: minimum + share * (maximum - minimum),
            Layout("float32" if exact else "float64"),
            "random",
        )
    low, high = math.ceil(minimum), math.floor(maximum)
    if low > high:
        raise ToolError("There is no whole number between minimum and maximum")
    if max(abs(low), abs(high)) >= 2**31:
        raise ToolError("Whole numbers can have up to 32 bit")
    return _random(
        context,
        layer,
        cell_size,
        seed,
        lambda share: np.minimum(low + np.floor(share * (high - low + 1)), high),
        Layout("int32", None),
        "random",
    )


@tools.tool(
    "random_raster_normal",
    "Random raster (normal)",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        CELL_SIZE,
        Param("mean", "number", 0, help="Middle of the values"),
        Param(
            "deviation",
            "number",
            1,
            minimum=0,
            help="Standard deviation: about two thirds of the values are not further"
            " from the mean",
        ),
        SEED,
    ],
)
def random_raster_normal(
    context: RunContext,
    layer: Vector,
    cell_size: float,
    mean: float,
    deviation: float,
    seed: int | None,
) -> Raster:
    """Create a raster with random values around a mean, with the usual bell curve.

    For example, to add errors of measurement to heights. Every cell is independent of
    its neighbours. The raster is in the system of the layer if that is projected in
    metres, otherwise in the UTM zone in its middle.
    """
    if deviation == 0:
        raise ToolError("The deviation must be above 0")
    if not math.isfinite(abs(mean) + 10 * deviation):
        raise ToolError("The values are too large")
    exact = abs(mean) + 10 * deviation < 1e30
    return _random(
        context,
        layer,
        cell_size,
        seed,
        lambda share: mean + deviation * special.ndtri(share),
        Layout("float32" if exact else "float64"),
        "random",
    )


@tools.tool(
    "random_raster_other_distribution",
    "Random raster (other distribution)",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        CELL_SIZE,
        Param(
            "distribution",
            "choice",
            "Poisson",
            choices=("Poisson", "exponential", "gamma", "binomial"),
            help="Poisson: how many events happen. Exponential: time between them."
            " Gamma: amounts such as rain. Binomial: successes in a number of attempts",
        ),
        Param(
            "mean",
            "number",
            1,
            minimum=0,
            maximum=_MOST,
            help="Mean of all distributions but the binomial",
        ),
        Param(
            "shape",
            "number",
            2,
            minimum=0.01,
            maximum=10_000,
            help="Only for gamma: 1 equals the exponential distribution, high numbers"
            " come close to a bell curve",
        ),
        Param(
            "attempts",
            "integer",
            10,
            minimum=1,
            maximum=_MOST,
            help="Only for binomial: number of attempts",
        ),
        Param(
            "probability",
            "number",
            0.5,
            minimum=0,
            maximum=1,
            help="Only for binomial: probability that an attempt succeeds",
        ),
        SEED,
    ],
)
def random_raster_other_distribution(
    context: RunContext,
    layer: Vector,
    cell_size: float,
    distribution: str,
    mean: float,
    shape: float,
    attempts: int,
    probability: float,
    seed: int | None,
) -> Raster:
    """Create a raster with random values that follow another distribution.

    Every cell is independent of its neighbours. Poisson and binomial give whole
    numbers. The raster is in the system of the layer if that is projected in metres,
    otherwise in the UTM zone in its middle.
    """
    if distribution != "binomial" and mean == 0:
        raise ToolError("The mean must be above 0")
    layout = Layout("float32")
    if distribution == "exponential":

        def function(share: Cells) -> Cells:
            return -mean * np.log1p(-share)

    elif distribution == "gamma":

        def function(share: Cells) -> Cells:
            return special.gammaincinv(shape, share) * (mean / shape)

    else:
        if distribution == "Poisson":
            most = math.ceil(mean + 12 * math.sqrt(mean) + 40)
            below = special.pdtr(np.arange(most + 1), mean)
        else:
            most = attempts
            below = special.bdtr(np.arange(most + 1), attempts, probability)
        below[-1] = 1.0
        layout = Layout("int32", None)

        def function(share: Cells) -> Cells:
            return np.searchsorted(below, share)

    return _random(
        context, layer, cell_size, seed, function, layout, f"random {distribution}"
    )


# --- positions and sizes


@tools.tool(
    "row_and_column_raster",
    "Row and column raster",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "output",
            "choice",
            "both",
            choices=("both", "row", "column"),
            help="Both gives a band for the row and one for the column",
        ),
        Param(
            "first",
            "integer",
            1,
            minimum=-1_000_000_000,
            maximum=1_000_000_000,
            help="Number of the first row and column",
        ),
        KEEP_EMPTY,
    ],
)
def row_and_column_raster(
    context: RunContext, raster: Raster, output: str, first: int, keep_empty: bool
) -> Raster:
    """Give each cell the number of its row and column.

    Rows are counted from the north, columns from the west. Such numbers are useful in
    formulas of the raster calculator, for example to choose every tenth row.
    """
    names = ("row", "column") if output == "both" else (output,)

    def values(grid: Grid, window: Window) -> list[Cells]:
        rows = np.arange(window[0], window[1])[:, None] + first
        columns = np.arange(window[2], window[3])[None, :] + first
        shape = window[1] - window[0], window[3] - window[2]
        parts = {"row": rows, "column": columns}
        return [np.broadcast_to(parts[name], shape) for name in names]

    layout = Layout("int32", -(2**31), descriptions=names)
    return _like(context, raster, layout, values, keep_empty, "rows and columns")


def _like(
    context: RunContext,
    raster: Raster,
    layout: Layout,
    function: Callable[[Grid, Window], list[Cells]],
    keep_empty: bool,
    what: str,
) -> Raster:
    """Create a raster with the cells of another one."""
    with open_raster(raster) as reader:

        def part(window: Window) -> tuple[Cells, Cells]:
            data = np.stack(function(reader.grid, window))
            valid = np.isfinite(data)
            if keep_empty:
                valid &= reader.raw(window)[1].any(axis=0)
            return data, valid

        return write(
            Workspace.of(context),
            context,
            reader.grid,
            layout,
            part,
            name=named(raster, what),
            size=block_size(4),
        )


@tools.tool(
    "latitude_and_longitude_raster",
    "Latitude and longitude raster",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "output",
            "choice",
            "both",
            choices=("both", "longitude", "latitude"),
            help="Both gives a band for the longitude (or x) and one for the latitude"
            " (or y)",
        ),
        Param(
            "unit",
            "choice",
            "degrees",
            choices=("degrees", "system of the raster"),
            help="Degrees are those of WGS 84, as used by GPS. The system of the raster"
            " gives its own coordinates, such as metres",
        ),
        KEEP_EMPTY,
    ],
)
def latitude_and_longitude_raster(
    context: RunContext, raster: Raster, output: str, unit: str, keep_empty: bool
) -> Raster:
    """Give each cell the coordinates of its middle.

    For example, for formulas in which the sun or the temperature depends on the
    latitude. Cells outside of the area of the coordinate system are empty.
    """
    degrees = unit == "degrees"
    bands = ("longitude", "latitude") if degrees else ("x", "y")
    chosen = {"both": (0, 1), "longitude": (0,), "latitude": (1,)}[output]

    def values(grid: Grid, window: Window) -> list[Cells]:
        rows, columns = np.meshgrid(
            np.arange(window[0], window[1]),
            np.arange(window[2], window[3]),
            indexing="ij",
        )
        xs, ys = grid.centres(rows, columns)
        if degrees:
            shape = xs.shape
            lon, lat = move_points(
                grid.crs, CRS.from_epsg(4326), xs.ravel(), ys.ravel()
            )
            xs, ys = lon.reshape(shape), lat.reshape(shape)
        return [(xs, ys)[number] for number in chosen]

    layout = Layout("float64", descriptions=[bands[number] for number in chosen])
    return _like(context, raster, layout, values, keep_empty, "coordinates")


UNITS = {"square metres": 1.0, "hectares": 1e-4, "square kilometres": 1e-6}


@tools.tool(
    "pixel_area_raster",
    "Pixel area raster",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "unit",
            "choice",
            "square metres",
            choices=tuple(UNITS),
            help="Unit of the areas",
        ),
        KEEP_EMPTY,
    ],
)
def pixel_area_raster(
    context: RunContext, raster: Raster, unit: str, keep_empty: bool
) -> Raster:
    """Give each cell its true area on the ground.

    In degrees and in Web Mercator, cells are smaller the further they are from the
    equator. Multiply an amount per square metre by this raster to get the amount of
    each cell. In other projected systems all cells have the same area.
    """
    found: dict[str, Cells] = {}

    def values(grid: Grid, window: Window) -> list[Cells]:
        if "areas" not in found:
            found["areas"] = cell_areas(grid) * UNITS[unit]
        areas = found["areas"][window[0] : window[1], None]
        return [np.broadcast_to(areas, (window[1] - window[0], window[3] - window[2]))]

    return _like(context, raster, Layout("float64"), values, keep_empty, "area")
