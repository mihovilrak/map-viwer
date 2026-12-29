"""Raster analysis: suitability from 0 to 1 (fuzzy logic)."""

from __future__ import annotations

import math

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.errors import ToolError
from mapviewer.library._raster import (
    BAND,
    RESAMPLING,
    Layout,
    named,
    open_all,
    open_raster,
    write,
)
from mapviewer.library._raster_math import Cells, Window
from mapviewer.library._stacks import RASTER, RESULT, block_size, warn_of_classes
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools


def membership(
    values: Cells, curve: str, first: float, second: float, steepness: float
) -> Cells:
    """Return how well values belong to a group, from 0 to 1.

    Args:
        values: Numbers of 64 bit; NaN stays.
        curve: Name of the curve.
        first: Value with 0 for ``linear``, otherwise the midpoint.
        second: Value with 1 for ``linear``, otherwise the distance from the midpoint
            at which the result is 0.5.
        steepness: Only for ``large`` and ``small``.
    """
    with np.errstate(over="ignore"):
        match curve:
            case "linear":
                return ((values - first) / (second - first)).clip(0, 1)
            case "gaussian":
                return np.exp(-math.log(2) * ((values - first) / second) ** 2)
            case "near":
                return 1 / (1 + ((values - first) / second) ** 2)
        # Values up to 0 are as small as possible.
        small = 1 / (1 + np.maximum(values / first, 0) ** steepness)
    small = np.where(np.isnan(values), np.nan, small)
    return small if curve == "small" else 1 - small


@tools.tool(
    "fuzzy_membership",
    "Fuzzy membership",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "curve",
            "choice",
            "linear",
            choices=("linear", "gaussian", "near", "large", "small"),
            help="Linear: straight from 0 to 1. Gaussian and near: 1 at the midpoint,"
            " less on both sides. Large: high values are good. Small: low values are"
            " good",
        ),
        Param(
            "zero_at",
            "number",
            None,
            help="Only for linear: the value that gets 0; empty for the lowest one. If"
            " it is above the next setting, low values are good",
        ),
        Param(
            "one_at",
            "number",
            None,
            help="Only for linear: the value that gets 1; empty for the highest one",
        ),
        Param(
            "midpoint",
            "number",
            None,
            help="For the other curves: the best value of gaussian and near, or the one"
            " with 0.5 for large and small; empty for the middle of all values",
        ),
        Param(
            "width",
            "number",
            None,
            minimum=0,
            help="For gaussian and near: distance from the midpoint at which the result"
            " is 0.5; empty for a quarter of the range of values",
        ),
        Param(
            "steepness",
            "number",
            5,
            minimum=0.1,
            maximum=100,
            help="For large and small: higher numbers give a sharper limit",
        ),
        Param(
            "emphasis",
            "choice",
            "none",
            choices=("none", "very", "somewhat"),
            help="Very lowers doubtful values (square), somewhat raises them (root)",
        ),
    ],
)
def fuzzy_membership(
    context: RunContext,
    raster: Raster,
    band: int,
    curve: str,
    zero_at: float | None,
    one_at: float | None,
    midpoint: float | None,
    width: float | None,
    steepness: float,
    emphasis: str,
) -> Raster:
    """Turn values into suitability from 0 (not at all) to 1 (fully).

    Unlike classes, this has no sharp limits: a slope of 14.9 degrees is about as good
    as one of 15.1. Use the result in "Fuzzy overlay". With c for the midpoint, w for
    the width and s for the steepness, the curves are:

    - linear: rises evenly from the value with 0 to the one with 1, flat outside
    - gaussian: 0.5 to the power of ((value - c) / w)²
    - near: 1 / (1 + ((value - c) / w)²), which falls more slowly far away
    - small: 1 / (1 + (value / c)^s); values below 0 get 1
    - large: 1 minus small

    The log has the settings that were found from the values.
    """
    ws = Workspace.of(context)
    with open_raster(raster) as reader:
        reader.check_band(band)
        warn_of_classes(reader, context)
        if curve == "linear":
            first, second = zero_at, one_at
        else:
            first, second = midpoint, width if curve in ("gaussian", "near") else 1.0
        if first is None or second is None:
            totals = reader.totals(band, context)
            if not totals.count:
                raise ToolError("The band has no cells with data")
            low, high = totals.minimum, totals.maximum
            if curve == "linear":
                first = low if first is None else first
                second = high if second is None else second
            else:
                first = (low + high) / 2 if first is None else first
                second = (high - low) / 4 if second is None else second
        if curve == "linear":
            if first == second:
                raise ToolError(
                    f"The values that get 0 and 1 are both {first:g}; enter different"
                    " ones"
                )
            context.log(f"{first:g} gets 0, and {second:g} gets 1")
        elif curve in ("large", "small"):
            if first <= 0:
                raise ToolError(
                    f"The midpoint is {first:g}; the curves large and small need one"
                    " above 0"
                )
            context.log(f"{first:g} gets 0.5")
        else:
            if second <= 0:
                raise ToolError(
                    "The width must be above 0"
                    if width is not None
                    else "All cells have the same value; enter a width above 0"
                )
            context.log(f"{first:g} gets 1; {second:g} away from it is 0.5")

        def part(window: Window) -> Cells:
            values = reader.read(band, window).astype(np.float64)
            result = membership(values, curve, first, second, steepness)
            if emphasis == "none":
                return result
            return result**2 if emphasis == "very" else np.sqrt(result)

        return write(
            ws,
            context,
            reader.grid,
            Layout("float32"),
            part,
            name=named(raster, "membership"),
            size=block_size(2),
        )


@tools.tool(
    "fuzzy_overlay",
    "Fuzzy overlay",
    inputs=[
        Port(
            "rasters",
            "raster",
            many=True,
            help='Suitability from 0 to 1, from "Fuzzy membership"; the first one sets'
            " the cells",
        )
    ],
    outputs=[RESULT],
    params=[
        Param(
            "method",
            "choice",
            "and",
            choices=("and", "or", "product", "sum", "gamma"),
            help="And: the worst counts. Or: the best counts. Product: lower than each."
            " Sum: higher than each. Gamma: between product and sum",
        ),
        Param(
            "gamma",
            "number",
            0.9,
            minimum=0,
            maximum=1,
            help="Only for gamma: 0 equals the product, 1 the sum",
        ),
        BAND,
        RESAMPLING,
    ],
)
def fuzzy_overlay(
    context: RunContext,
    rasters: list[Raster],
    method: str,
    gamma: float,
    band: int,
    resampling: str,
) -> Raster:
    """Combine rasters with suitability from 0 to 1 to one.

    - and: the lowest value, so that one bad raster makes a place bad
    - or: the highest value
    - product: all values multiplied
    - sum: 1 minus the product of what is missing to 1; not a real sum
    - gamma: sum^gamma times product^(1 - gamma)

    The result is empty where any raster is. Rasters with values that are not between 0
    and 1 are refused.
    """
    ws = Workspace.of(context)
    with open_all(rasters, context, resampling) as readers:
        for reader in readers:
            reader.check_band(band)

        def part(window: Window) -> Cells:
            product: Cells | None = None
            missing: Cells | None = None
            for reader in readers:
                values = reader.read(band, window).astype(np.float64)
                with np.errstate(invalid="ignore"):
                    # Numbers of 32 bit, and curves between cells, are not exact.
                    outside = (values < -1e-6) | (values > 1 + 1e-6)
                if outside.any():
                    raise ToolError(
                        f"{reader.name} has the value {values[outside][0]:g}, which is"
                        ' not between 0 and 1; use "Fuzzy membership" first'
                    )
                values = values.clip(0, 1)
                if product is None or missing is None:
                    product, missing = values, 1 - values
                elif method == "and":
                    product = np.minimum(product, values)
                elif method == "or":
                    missing = np.minimum(missing, 1 - values)
                else:
                    product, missing = product * values, missing * (1 - values)
            if product is None or missing is None:
                raise ToolError("At least one raster is needed")
            if method in ("and", "product"):
                return product
            if method in ("or", "sum"):
                return 1 - missing
            return (1 - missing) ** gamma * product ** (1 - gamma)

        return write(
            ws,
            context,
            readers[0].grid,
            Layout("float32"),
            part,
            name=f"Fuzzy {method}",
            size=block_size(4),
        )
