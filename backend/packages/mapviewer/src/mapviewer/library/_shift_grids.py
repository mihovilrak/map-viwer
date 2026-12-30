"""Grid files with the shift between two datums, in the format NTv2 (.gsb).

The file is read here and not by PROJ, because it comes from a user.
"""

from __future__ import annotations

import dataclasses
import itertools
import struct
from pathlib import Path

import numpy as np

from mapviewer.errors import ToolError
from mapviewer.library._raster_math import Cells

_RECORD = 16
_UNITS = {"SECONDS": 1 / 3600, "MINUTES": 1 / 60, "DEGREES": 1.0}
_MOST_PARTS = 5000


@dataclasses.dataclass(slots=True, frozen=True)
class Part:
    """A grid of shifts.

    Attributes:
        west: Of the first column, in degrees east.
        south: Of the first row, in degrees.
        width: Degrees between two columns.
        height: Degrees between two rows.
        shifts: Degrees to add to longitude and latitude, by row from the south and
            column from the west.
    """

    west: float
    south: float
    width: float
    height: float
    shifts: np.ndarray

    def at(self, lon: Cells, lat: Cells) -> tuple[Cells, Cells]:
        """Return the shifts between the four points around each place; NaN outside."""
        rows, columns = self.shifts.shape[:2]
        x, y = (lon - self.west) / self.width, (lat - self.south) / self.height
        near = 1e-9
        with np.errstate(invalid="ignore"):
            inside = (x >= -near) & (x <= columns - 1 + near)
            inside &= (y >= -near) & (y <= rows - 1 + near)
        result = np.full((2, len(lon)), np.nan)
        x, y = x[inside], y[inside]
        left = np.clip(np.floor(x).astype(int), 0, columns - 2)
        low = np.clip(np.floor(y).astype(int), 0, rows - 2)
        a, b = (x - left)[:, None], (y - low)[:, None]
        found = (
            self.shifts[low, left] * (1 - a) * (1 - b)
            + self.shifts[low, left + 1] * a * (1 - b)
            + self.shifts[low + 1, left] * (1 - a) * b
            + self.shifts[low + 1, left + 1] * a * b
        )
        result[:, inside] = found.T
        return result[0], result[1]


@dataclasses.dataclass(slots=True, frozen=True)
class ShiftGrid:
    """The content of a file; finer parts come first.

    Attributes:
        parts: The grids.
        source: Name of the datum that the file starts from.
        target: Name of the datum that it leads to.
    """

    parts: tuple[Part, ...]
    source: str
    target: str

    def shift(self, lon: Cells, lat: Cells) -> tuple[Cells, Cells]:
        """Return degrees to add to positions; NaN outside of the grid."""
        x, y = np.full(len(lon), np.nan), np.full(len(lon), np.nan)
        # The grid of a country at the date line can go beyond 180 degrees.
        for part, turn in itertools.product(self.parts, (0, 360, -360)):
            open_ = np.isnan(x)
            if not open_.any():
                break
            x[open_], y[open_] = part.at(lon[open_] + turn, lat[open_])
        return x, y

    def forward(self, lon: Cells, lat: Cells) -> tuple[Cells, Cells]:
        """Move positions as the file says."""
        x, y = self.shift(lon, lat)
        return lon + x, lat + y

    def backward(self, lon: Cells, lat: Cells) -> tuple[Cells, Cells]:
        """Find the positions that :meth:`forward` moves to these."""
        x, y = self.shift(lon, lat)
        for _ in range(20):
            new_x, new_y = self.shift(lon - x, lat - y)
            change = np.nanmax(
                np.abs(np.concatenate([new_x - x, new_y - y])), initial=0.0
            )
            x, y = new_x, new_y
            if change < 1e-12:
                break
        return lon - x, lat - y


def _text(data: bytes) -> str:
    return data.decode("latin-1").strip(" \0")


def read_grid(path: Path) -> ShiftGrid:
    """Read a file.

    Raises:
        ToolError: If it is not such a file, or damaged.
    """
    broken = ToolError(f"{path.name} is not a grid file in the format NTv2, or damaged")
    data = path.read_bytes()
    if len(data) < 22 * _RECORD:
        raise broken
    order = next((o for o in "<>" if struct.unpack_from(f"{o}i", data, 8)[0] == 11), "")
    if not order or not data.startswith(b"NUM_OREC"):
        raise broken

    def number(place: int, kind: str) -> float:
        return struct.unpack_from(f"{order}{kind}", data, place * _RECORD + 8)[0]

    def word(place: int) -> str:
        return _text(data[place * _RECORD + 8 : place * _RECORD + 16])

    unit = _UNITS.get(word(3).upper())
    count = int(number(2, "i"))
    if unit is None or not 0 < count <= _MOST_PARTS:
        raise broken
    source, target = word(5), word(6)
    parts = []
    start = 11
    for _ in range(count):
        if (start + 11) * _RECORD > len(data):
            raise broken
        south, north, east, west, height, width = (
            number(start + i, "d") * unit for i in range(4, 10)
        )
        points = int(number(start + 10, "i"))
        sides = (south, north, east, west, height, width)
        # Longitudes are positive to the west in these files.
        if not (
            np.isfinite(sides).all()
            and width > 0
            and height > 0
            and west > east
            and north > south
            and max(map(abs, sides)) <= 720
            and points > 0
        ):
            raise broken
        rows = round((north - south) / height) + 1
        columns = round((west - east) / width) + 1
        end = (start + 11 + points) * _RECORD
        if rows * columns != points or rows < 2 or columns < 2 or end > len(data):
            raise broken
        values = np.frombuffer(
            data, f"{order}f4", points * 4, (start + 11) * _RECORD
        ).reshape(rows, columns, 4)
        if not np.isfinite(values[..., :2]).all():
            raise broken
        # From the west, and with shifts to the east.
        shifts = np.stack([-values[:, ::-1, 1], values[:, ::-1, 0]], axis=-1)
        parts.append(Part(-west, south, width, height, shifts.astype(float) * unit))
        start = end // _RECORD
    parts.sort(key=lambda part: part.width * part.height)
    return ShiftGrid(tuple(parts), source, target)
