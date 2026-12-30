"""Grid files with shifts between two datums (NTv2), made for tests."""

from __future__ import annotations

import struct
from collections.abc import Callable
from pathlib import Path

from mapviewer import File

# Shifts in seconds as a plane, so that values between the points are exact:
# to the north 3 + 0.1 * lat, and to the west -2 + 0.2 * lon.


def ntv2(
    path: Path,
    *,
    order: str = "<",
    unit: str = "SECONDS",
    fine: bool = False,
    change: Callable[[bytearray], None] | None = None,
) -> File:
    """Write a grid from 13 to 20 degrees east and 42 to 47 degrees north."""
    size = {"SECONDS": 3600, "MINUTES": 60, "DEGREES": 1}[unit]

    def number(name: str, value: int) -> bytes:
        return name.ljust(8).encode() + struct.pack(f"{order}i4x", value)

    def word(name: str, value: str) -> bytes:
        return name.ljust(8).encode() + value.ljust(8).encode()

    def real(name: str, value: float) -> bytes:
        return name.ljust(8).encode() + struct.pack(f"{order}d", value)

    parts = [("WHOLE", "NONE", 42.0, 47.0, 13.0, 20.0, 0.5, 0.0)]
    if fine:
        # Half a second more to the north, in a small part.
        parts.append(("FINE", "WHOLE", 45.0, 46.0, 15.0, 16.0, 0.25, 0.5))
    data = number("NUM_OREC", 11) + number("NUM_SREC", 11)
    data += number("NUM_FILE", len(parts)) + word("GS_TYPE", unit)
    data += word("VERSION", "test") + word("SYSTEM_F", "MGI") + word("SYSTEM_T", "ETRS")
    data += b"".join(real(n, 6377397.0) for n in ("MAJOR_F", "MINOR_F"))
    data += b"".join(real(n, 6378137.0) for n in ("MAJOR_T", "MINOR_T"))
    for name, parent, south, north, west, east, step, more in parts:
        rows = round((north - south) / step) + 1
        columns = round((east - west) / step) + 1
        data += word("SUB_NAME", name) + word("PARENT", parent)
        data += word("CREATED", "") + word("UPDATED", "")
        sides = {"S_LAT": south, "N_LAT": north, "E_LONG": -east, "W_LONG": -west}
        sides |= {"LAT_INC": step, "LONG_INC": step}
        data += b"".join(real(n, v * size) for n, v in sides.items())
        data += number("GS_COUNT", rows * columns)
        for row in range(rows):
            for column in range(columns):
                lat, lon = south + row * step, east - column * step
                shift = (3 + 0.1 * lat + more, -2 + 0.2 * lon, 0, 0)
                data += struct.pack(f"{order}4f", *(v * size / 3600 for v in shift))
    data += b"END     " + bytes(8)
    changed = bytearray(data)
    if change:
        change(changed)
    path.write_bytes(changed)
    return File(path, path.name)


def moved(lon: float, lat: float, more: float = 0) -> tuple[float, float]:
    """Return where the grid moves a place."""
    return lon - (-2 + 0.2 * lon) / 3600, lat + (3 + 0.1 * lat + more) / 3600
