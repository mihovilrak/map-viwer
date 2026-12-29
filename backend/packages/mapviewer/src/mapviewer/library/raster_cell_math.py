"""Raster analysis: simple calculations with the cells of one or a few rasters."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.library._raster import (
    BAND,
    RESAMPLING,
    YES_NO,
    Layout,
    Reader,
    keep_layout,
    open_all,
    open_raster,
    write,
)
from mapviewer.library._raster_math import Cells, Window
from mapviewer.library._stacks import (
    RASTER,
    RESULT,
    block_size,
    change_bands,
)
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools


class _Lost:
    """Counts cells that have no result, and tells the user."""

    def __init__(self) -> None:
        self.count = 0

    def empty(self, values: Cells, where: Cells) -> Cells:
        """Empty some cells."""
        self.count += int(np.count_nonzero(where & ~np.isnan(values)))
        return np.where(where, np.nan, values)

    def report(self, context: RunContext, why: str) -> None:
        if self.count:
            context.log(f"{self.count:,} cells are empty now: {why}", "warning")


# --- several rasters


@tools.tool(
    "raster_ratio",
    "Raster ratio",
    inputs=[
        Port("raster", "raster", help="Raster to divide; sets the cells"),
        Port("divide_by", "raster", help="Raster to divide by"),
    ],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "divide_by_band", "integer", 1, minimum=1, help="Band of the second raster"
        ),
        Param(
            "factor",
            "number",
            1,
            help="The result is multiplied by this: 100 gives percent",
        ),
        RESAMPLING,
    ],
)
def raster_ratio(
    context: RunContext,
    raster: Raster,
    divide_by: Raster,
    band: int,
    divide_by_band: int,
    factor: float,
    resampling: str,
) -> Raster:
    """Divide one raster by another, cell by cell.

    The result has the cells of the first raster. It is empty where one of the rasters
    is, and where the second one is 0; the log says how often that happened.
    """
    lost = _Lost()
    with open_all([raster, divide_by], context, resampling) as (first, second):
        first.check_band(band)
        second.check_band(divide_by_band)

        def part(window: Window) -> Cells:
            above = first.read(band, window).astype(np.float64)
            below = second.read(divide_by_band, window).astype(np.float64)
            zero = below == 0
            with np.errstate(over="ignore"):
                ratio = above / np.where(zero, 1, below) * factor
            return lost.empty(ratio, zero)

        result = write(
            Workspace.of(context),
            context,
            first.grid,
            Layout(str(np.result_type(first.float_type, second.float_type))),
            part,
            name=f"{raster.name or 'Raster'} by {divide_by.name or 'raster'}",
            size=block_size(2),
        )
    lost.report(context, "the second raster is 0 there")
    return result


_CONDITIONS = Port(
    "rasters",
    "raster",
    many=True,
    help="Cells with another value than 0 are true. The first one sets the cells",
)
_EMPTY_IS_FALSE = Param(
    "empty_is_false",
    "boolean",
    False,
    help="Treat empty cells as false. Otherwise the result is empty where they make it"
    " uncertain",
)


def _logical(
    context: RunContext,
    rasters: list[Raster],
    band: int,
    empty_is_false: bool,
    deciding: bool,
    name: str,
) -> Raster:
    """Combine yes and no. One raster with the value ``deciding`` settles a cell."""
    with open_all(rasters, context) as readers:
        for reader in readers:
            reader.check_band(band)

        def part(window: Window) -> tuple[Cells, Cells]:
            shape = window[1] - window[0], window[3] - window[2]
            settled, empty = np.zeros(shape, bool), np.zeros(shape, bool)
            for reader in readers:
                data, valid = reader.raw(window, [band])
                true = (data[0] != 0) & valid[0]
                missing = ~valid[0]
                if empty_is_false:
                    missing = np.zeros(shape, bool)
                settled |= (true == deciding) & ~missing
                empty |= missing
            return np.where(settled, deciding, not deciding), settled | ~empty

        return write(
            Workspace.of(context),
            context,
            readers[0].grid,
            YES_NO,
            part,
            name=name,
            size=block_size(2),
        )


@tools.tool(
    "logical_and",
    "Logical AND",
    inputs=[_CONDITIONS],
    outputs=[RESULT],
    params=[BAND, _EMPTY_IS_FALSE],
)
def logical_and(
    context: RunContext, rasters: list[Raster], band: int, empty_is_false: bool
) -> Raster:
    """Mark cells with 1 if all rasters are true there, and with 0 if not.

    A cell is true if its value is not 0. Where a raster is empty, the result is 0 if
    another one is false, because then it does not matter; otherwise it is empty. If the
    cells of the rasters differ, the nearest cell is used.
    """
    return _logical(context, rasters, band, empty_is_false, False, "All true")


@tools.tool(
    "logical_or",
    "Logical OR",
    inputs=[_CONDITIONS],
    outputs=[RESULT],
    params=[BAND, _EMPTY_IS_FALSE],
)
def logical_or(
    context: RunContext, rasters: list[Raster], band: int, empty_is_false: bool
) -> Raster:
    """Mark cells with 1 if at least one raster is true there, and with 0 if not.

    A cell is true if its value is not 0. Where a raster is empty, the result is 1 if
    another one is true, because then it does not matter; otherwise it is empty. If the
    cells of the rasters differ, the nearest cell is used.
    """
    return _logical(context, rasters, band, empty_is_false, True, "Any true")


# --- functions of one raster


def round_cells(values: Cells, decimals: int, method: str, exact: float) -> Cells:
    """Round numbers; halves are rounded away from 0.

    Args:
        values: Numbers of 64 bit; NaN stays.
        decimals: Decimals to keep; -2 rounds to hundreds.
        method: ``nearest``, ``down``, ``up`` or ``towards zero``.
        exact: Relative error of the numbers. 0.3 is a little more in 32 bit, and must
            not be rounded up to 0.4.
    """
    # Powers of 10 below 1 are not exact, so only whole ones are used.
    step = 10.0 ** abs(decimals)
    with np.errstate(over="ignore", invalid="ignore"):
        moved = values * step if decimals >= 0 else values / step
        near = np.rint(moved * 2) / 2
        moved = np.where(np.abs(moved - near) <= exact * np.abs(moved), near, moved)
        match method:
            case "nearest":
                result = np.copysign(np.floor(np.abs(moved) + 0.5), moved)
            case "down":
                result = np.floor(moved)
            case "up":
                result = np.ceil(moved)
            case _:
                result = np.trunc(moved)
        result = result / step if decimals >= 0 else result * step
        # Numbers with more digits than the type can hold stay as they are.
        result = np.where(np.isfinite(moved), result, values)
    return result + 0.0  # no minus 0


@tools.tool(
    "round_raster",
    "Round raster",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "decimals",
            "integer",
            0,
            minimum=-9,
            maximum=9,
            help="Decimals to keep: 0 for whole numbers, -2 for hundreds",
        ),
        Param(
            "method",
            "choice",
            "nearest",
            choices=("nearest", "down", "up", "towards zero"),
            help="Nearest rounds halves away from 0: 2.5 becomes 3, -2.5 becomes -3",
        ),
    ],
)
def round_raster(
    context: RunContext, raster: Raster, decimals: int, method: str
) -> Raster:
    """Keep fewer decimals of the values in all bands.

    Decimal numbers stay decimal numbers, also without decimals; use "Change data type"
    to store them as whole numbers. Whole numbers only change if you round to tens,
    hundreds and so on. Empty cells stay empty.
    """

    def layout(reader: Reader) -> Layout:
        whole = np.dtype(reader.dtype).kind in "iu" and not reader.scaled
        # Rounded up, 255 does not fit into 8 bit any more.
        if whole and np.dtype(reader.dtype).itemsize <= 2:
            return Layout("int32", -(2**31), descriptions=reader.descriptions)
        return Layout(str(reader.float_type), descriptions=reader.descriptions)

    with open_raster(raster) as source:
        exact = 1.2e-7 if source.dtype in ("float16", "float32") else 4e-16
    return change_bands(
        context,
        raster,
        "rounded",
        lambda values: round_cells(values, decimals, method, exact),
        layout,
    )


@tools.tool(
    "absolute_value", "Absolute value", inputs=[RASTER], outputs=[RESULT], params=[]
)
def absolute_value(context: RunContext, raster: Raster) -> Raster:
    """Remove the sign of all values: -5 becomes 5.

    All bands are changed. Whole numbers with a sign get a larger type, because the
    lowest one would not fit without its sign. Empty cells stay empty.
    """

    def layout(reader: Reader) -> Layout:
        if not reader.scaled:
            if reader.dtype in ("uint8", "uint16", "uint32"):
                return keep_layout([reader], context, gaps=False)
            if reader.dtype in ("int8", "int16"):
                larger = "int16" if reader.dtype == "int8" else "int32"
                return Layout(larger, -1, descriptions=reader.descriptions)
        return Layout(str(reader.float_type), descriptions=reader.descriptions)

    return change_bands(context, raster, "without sign", np.abs, layout)


@tools.tool(
    "logarithm_of_raster",
    "Logarithm of raster",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "base",
            "choice",
            "natural",
            choices=("natural", "10", "2"),
            help="Natural means the base e, about 2.718",
        ),
        Param(
            "add",
            "number",
            0,
            help="Added to the values before, for example 1 for counts that can be 0",
        ),
    ],
)
def logarithm_of_raster(
    context: RunContext, raster: Raster, base: str, add: float
) -> Raster:
    """Calculate the logarithm of all bands, which spreads low values.

    There is no logarithm of 0 and of negative values: these cells become empty, and the
    log says how many there are.
    """
    lost = _Lost()
    functions: dict[str, Callable[[Cells], Cells]] = {
        "natural": np.log,
        "10": np.log10,
        "2": np.log2,
    }

    def function(values: Cells) -> Cells:
        with np.errstate(invalid="ignore"):
            values = values + add
            outside = values <= 0
        return functions[base](lost.empty(values, outside))

    result = change_bands(context, raster, "logarithm", function)
    lost.report(context, "there is no logarithm of 0 and negative values")
    return result


@tools.tool(
    "square_root_of_raster",
    "Square root of raster",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[],
)
def square_root_of_raster(context: RunContext, raster: Raster) -> Raster:
    """Calculate the square root of all bands.

    Negative values have no root: these cells become empty, and the log says how many
    there are.
    """
    lost = _Lost()
    result = change_bands(
        context,
        raster,
        "square root",
        lambda values: np.sqrt(lost.empty(values, values < 0)),
    )
    lost.report(context, "negative values have no square root")
    return result


@tools.tool(
    "trigonometric_function",
    "Trigonometric function",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "function",
            "choice",
            "sine",
            choices=(
                "sine",
                "cosine",
                "tangent",
                "arcsine",
                "arccosine",
                "arctangent",
            ),
            help="The functions that start with arc give the angle for a value",
        ),
        Param(
            "unit",
            "choice",
            "degrees",
            choices=("degrees", "radians"),
            help="Unit of the angles that go in or come out",
        ),
    ],
)
def trigonometric_function(
    context: RunContext, raster: Raster, function: str, unit: str
) -> Raster:
    """Calculate sine, cosine, tangent or their inverse for all bands.

    For example, the tangent of a slope in degrees is the slope as a ratio. Cells
    without a result become empty, and the log says how many: the tangent of 90 degrees,
    and the arcsine and arccosine of values that are not between -1 and 1.
    """
    lost = _Lost()
    degrees = unit == "degrees"

    def calculate(values: Cells) -> Cells:
        if function.startswith("arc"):
            if function != "arctangent":
                values = lost.empty(values, np.abs(values) > 1)
            inverse = {
                "arcsine": np.arcsin,
                "arccosine": np.arccos,
                "arctangent": np.arctan,
            }[function]
            angle = inverse(values)
            return np.degrees(angle) if degrees else angle
        # Turns are removed first: the sine of 180 degrees has to be exactly 0.
        angle = np.mod(values, 360.0) if degrees else values
        radians = np.radians(angle) if degrees else angle
        sine, cosine = np.sin(radians), np.cos(radians)
        if degrees:
            sine = np.where(np.mod(angle, 180) == 0, 0.0 * angle, sine)
            cosine = np.where(np.mod(angle, 180) == 90, 0.0 * angle, cosine)
        if function == "sine":
            return sine
        if function == "cosine":
            return cosine
        none = np.abs(cosine) < 1e-12
        return lost.empty(sine / np.where(none, 1, cosine), none)

    result = change_bands(context, raster, function, calculate)
    lost.report(context, f"their value has no {function}")
    return result
