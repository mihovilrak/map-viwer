"""Photos with a position (EXIF), written byte by byte for the tests."""

from __future__ import annotations

import dataclasses
import struct

import cv2
import numpy as np

Angle = tuple[float, float, float]


@dataclasses.dataclass(frozen=True)
class Position:
    """What a camera writes about the place.

    Attributes:
        latitude: Degrees, minutes and seconds.
        longitude: Degrees, minutes and seconds.
        letters: ``N`` or ``S`` and ``E`` or ``W``.
        altitude: Metres; negative below the sea.
        direction: Degrees clockwise from north.
    """

    latitude: Angle
    longitude: Angle
    letters: str = "NE"
    altitude: float | None = None
    direction: float | None = None


def _directory(entries: list[tuple[int, int, bytes, int]], start: int) -> bytes:
    """Return a TIFF directory: tag, type, value and count of each entry."""
    head = struct.pack("<H", len(entries))
    extra = b""
    after = start + 2 + 12 * len(entries) + 4
    for tag, type_, value, count in entries:
        place = value.ljust(4, b"\0")
        if len(value) > 4:
            place = struct.pack("<I", after + len(extra))
            extra += value + b"\0" * (len(value) % 2)
        head += struct.pack("<HHI", tag, type_, count) + place
    return head + struct.pack("<I", 0) + extra


def _text(tag: int, value: str) -> tuple[int, int, bytes, int]:
    data = value.encode() + b"\0"
    return tag, 2, data, len(data)


def _fractions(tag: int, *values: float) -> tuple[int, int, bytes, int]:
    data = b"".join(struct.pack("<II", round(v * 1000), 1000) for v in values)
    return tag, 5, data, len(values)


def photo(position: Position | None, *, taken: str = "", camera: str = "") -> bytes:
    """Return a small JPEG photo.

    Args:
        position: Where it was taken; nothing if it does not say so.
        taken: Date and time, such as ``2026:05:01 10:20:30``.
        camera: Name of the camera.
    """
    cells = np.full((16, 16, 3), 120, np.uint8)
    jpeg = cv2.imencode(".jpg", cells)[1].tobytes()
    gps = []
    if position is not None:
        gps = [
            _text(1, position.letters[0]),
            _fractions(2, *position.latitude),
            _text(3, position.letters[1]),
            _fractions(4, *position.longitude),
        ]
        if position.altitude is not None:
            gps.append((5, 1, bytes([position.altitude < 0]), 1))
            gps.append(_fractions(6, abs(position.altitude)))
        if position.direction is not None:
            gps.append(_fractions(17, position.direction))
    main = [_text(0x0110, camera)] if camera else []
    count = len(main) + bool(taken) + bool(gps)
    # The two other directories come after the first one and its long values.
    after = 8 + 2 + 12 * count + 4
    after += sum(len(v) + len(v) % 2 for _, _, v, _ in main if len(v) > 4)
    more = b""
    if taken:
        main.append((0x8769, 4, struct.pack("<I", after), 1))
        more = _directory([_text(0x9003, taken)], after)
    if gps:
        main.append((0x8825, 4, struct.pack("<I", after + len(more)), 1))
        more += _directory(gps, after + len(more))
    exif = b"Exif\0\0" + struct.pack("<2sHI", b"II", 42, 8) + _directory(main, 8) + more
    return jpeg[:2] + struct.pack(">BBH", 0xFF, 0xE1, len(exif) + 2) + exif + jpeg[2:]
