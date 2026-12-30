"""Rasters whose cells are classes: their numbers, colours and names."""

from __future__ import annotations

import colorsys
import dataclasses
from collections.abc import Sequence

import numpy as np

from mapviewer.context import RunContext
from mapviewer.library._raster import Layout
from mapviewer.library._raster_math import Cells, fits

_COLOURS = (
    *("#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#edc948", "#b07aa1"),
    *("#76b7b2", "#9c755f", "#ff9da7", "#1b9e77", "#666666", "#bcbd22"),
)
"""Colours that are easy to tell apart."""


def colour(place: int) -> tuple[int, int, int, int]:
    """Return a colour for the class at a place in a list."""
    if place < len(_COLOURS):
        text = _COLOURS[place]
        return int(text[1:3], 16), int(text[3:5], 16), int(text[5:7], 16), 255
    # Steps of the golden angle never come close to a hue that was used before.
    rgb = colorsys.hsv_to_rgb(place * 0.61803 % 1, 0.45 + place % 3 * 0.2, 0.85)
    red, green, blue = (round(part * 255) for part in rgb)
    return red, green, blue, 255


@dataclasses.dataclass(slots=True, frozen=True)
class ClassLayout:
    """How classes are stored in a raster.

    Attributes:
        layout: Type, value for "no data" and colours.
        values: The number of each class.
    """

    layout: Layout
    values: Cells

    def cells(self, places: Cells) -> Cells:
        """Turn places in the list of classes into cells; NaN stays empty."""
        result = np.full(places.shape, np.nan)
        known = ~np.isnan(places)
        result[known] = self.values[places[known].astype(np.int64)]
        return result


def class_layout(
    classes: Sequence[str], numbers: Sequence[int] | None = None, *, name: str = "class"
) -> ClassLayout:
    """Choose how to store classes.

    Args:
        classes: Their names.
        numbers: Their numbers, if they have some; otherwise they count from 1.
        name: Description of the band.
    """
    if numbers is not None:
        for dtype, spare in (
            ("uint8", (0, 255)),
            ("uint16", (0, 65535)),
            ("int16", (-32768, 32767)),
            ("int32", (-(2**31), 2**31 - 1)),
        ):
            free = [v for v in spare if v not in numbers]
            if free and all(fits(v, dtype) for v in numbers):
                return _layout(numbers, dtype, free[0], name)
    count = len(classes)
    return _layout(range(1, count + 1), "uint8" if count < 256 else "uint16", 0, name)


def _layout(numbers: Sequence[int], dtype: str, nodata: int, name: str) -> ClassLayout:
    colours = None
    if dtype in ("uint8", "uint16"):
        colours = {int(v): colour(i) for i, v in enumerate(numbers)}
        colours[nodata] = (0, 0, 0, 0)
    return ClassLayout(
        Layout(dtype, nodata, descriptions=(name,), colormap=colours),
        np.array(numbers, float),
    )


def log_classes(
    context: RunContext, classes: Sequence[str], stored: ClassLayout
) -> None:
    """Tell which number stands for which class."""
    listed = [
        f"{int(value)} = {name}"
        for name, value in zip(classes, stored.values, strict=True)
    ]
    context.log(f"Classes in the raster: {', '.join(listed)}")
