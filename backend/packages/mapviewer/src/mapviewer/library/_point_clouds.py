"""Point cloud files (LAS and LAZ) for tools: reading, writing, systems and units.

The files come from users, so nothing in them is trusted. The header is read here,
with every size compared with the size of the file, before the points go to the
library that unpacks them; the extent and the counts in the header are not used.

Points are read in chunks. Tools that need all of them at once use :func:`load`, which
has a limit. Results are written with the point format, scales, offsets, extra fields
and coordinate system of the input, so that coordinates that a tool does not change keep
their exact stored numbers.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import math
import re
import struct
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

import laspy
import lazrs
import numpy as np
import pyproj
from laspy.header import Version
from laspy.point.record import PackedPointRecord
from laspy.vlrs.geotiff import create_geotiff_projection_vlrs
from pyproj.exceptions import ProjError
from rasterio.crs import CRS

from mapviewer.data import File
from mapviewer.errors import ToolError
from mapviewer.files import POINT_CLOUD_SUFFIXES
from mapviewer.library._raster import crs_name, is_metric
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port

if TYPE_CHECKING:
    from mapviewer.context import RunContext

Numbers = np.ndarray[Any, np.dtype[Any]]

CLOUD = Port("cloud", "point_cloud", help="LAS or LAZ file")
RESULT = Port("result", "point_cloud")

MAX_POINTS = 500_000_000
"""Most points of a file."""
IN_MEMORY = 20_000_000
"""Most points of tools that need all of them at once."""
NEIGHBOURS = 10_000_000
"""Most points of tools that look for the neighbours of each point."""
_CHUNK = 1_000_000
_CHUNK_BYTES = 64 * 1024**2
_MAX_VLRS = 32 * 1024**2
"""Most bytes between the header and the points."""
_MAX_WKT = 200_000
_MAX_COORDINATE = 1e12
_UTM_WIDTH = 12.0

GROUND, LOW_NOISE, HIGH_NOISE = 2, 7, 18
NOISE = (LOW_NOISE, HIGH_NOISE)
CLASSES = {
    0: "Never classified",
    1: "Unclassified",
    2: "Ground",
    3: "Low vegetation",
    4: "Medium vegetation",
    5: "High vegetation",
    6: "Building",
    7: "Low noise",
    8: "Model key point",
    9: "Water",
    10: "Rail",
    11: "Road surface",
    12: "Overlap",
    13: "Wire guard",
    14: "Wire conductor",
    15: "Transmission tower",
    16: "Wire connector",
    17: "Bridge deck",
    18: "High noise",
    19: "Overhead structure",
    20: "Ignored ground",
    21: "Snow",
    22: "Temporal exclusion",
}
"""The classes of LAS 1.4. Numbers from 64 are free for users."""

_ANGLE = 0.006
"""Degrees of a step of the scan angle in the point formats from 6."""
_WAVES = {4: 1, 5: 3, 9: 6, 10: 8}
"""Point formats with waveforms, and the same ones without."""
_COLOURED = {0: 2, 1: 3, 6: 7}
_NEW = {0: 6, 1: 6, 2: 7, 3: 7}
"""Point formats from LAS 1.4 that hold all that older ones do."""
_EXTRA_TYPES = ("u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f4", "f8")

_LAZ_ITEMS = {6: 20, 7: 8, 8: 6, 10: 30, 11: 6, 12: 8, 13: 29, 9: 29}
"""Size of the parts of a compressed point; 0 and 14 are extra bytes of any size."""
_LAYERS = {10: 9, 11: 1, 12: 2, 13: 1}
"""Number of layers of the parts of a point in the formats from 6."""


# --- errors


def _broken(name: str, reason: str) -> ToolError:
    return ToolError(f"{name} cannot be read: {reason}")


@contextlib.contextmanager
def _unpacking(name: str) -> Generator[None]:
    """Turn all errors of the libraries into one that a user understands."""
    try:
        yield
    except (ToolError, MemoryError):
        raise
    except Exception as exc:
        raise _broken(name, "the points in it are damaged") from exc
    except BaseException as exc:
        # A failed check in lazrs is no Exception, so that nobody catches it.
        if type(exc).__name__ != "PanicException":
            raise
        raise _broken(name, "the points in it are damaged") from None


# --- the header


@dataclasses.dataclass(slots=True, frozen=True)
class Record:
    """A record with information about the file, such as its coordinate system."""

    user: str
    number: int
    description: str
    data: bytes


@dataclasses.dataclass(slots=True, frozen=True)
class Field:
    """A value that every point has.

    Attributes:
        name: Its name in settings and reports.
        type: NumPy type of the stored values; empty for several values in one field,
            which tools copy but cannot use.
        standard: Whether it is a field of the LAS format and not an extra one.
        description: Text from the file.
    """

    name: str
    type: str
    standard: bool = True
    description: str = ""


@dataclasses.dataclass(slots=True, frozen=True)
class Cloud:
    """An opened point cloud.

    Attributes:
        path: Where the file is.
        name: Name for the user.
        count: Number of points.
        version: Version of the LAS format, such as ``(1, 4)``.
        format: The point format.
        compressed: Whether it is a LAZ file.
        scales: Size of a step of x, y and z.
        offsets: Added to x, y and z.
        records: Information in the file, without what belongs to its storage.
        crs: Coordinate system of x and y; ``None`` if it is not known.
        system: The whole system, also of the heights.
        height_unit: Metres of a unit of the heights; ``None`` if it is not known.
        remarks: What the user should know about the system.
        start: Position of the first point in the file.
        gps_weeks: Whether GPS times are seconds of the week.
        source_id: Number of the flight line of the file.
        made_by: Program and system that made the file.
    """

    path: Path
    name: str
    count: int
    version: tuple[int, int]
    format: laspy.PointFormat
    compressed: bool
    scales: tuple[float, float, float]
    offsets: tuple[float, float, float]
    records: tuple[Record, ...]
    laz: bytes
    crs: CRS | None
    system: pyproj.CRS | None
    height_unit: float | None
    remarks: tuple[str, ...]
    start: int
    gps_weeks: bool
    source_id: int
    made_by: tuple[str, str]

    @property
    def number(self) -> int:
        """Number of the point format."""
        return int(self.format.id)

    @property
    def fields(self) -> dict[str, Field]:
        """The fields of a point by name."""
        return _fields(self.format)

    @property
    def largest_class(self) -> int:
        """The highest class that the point format can hold."""
        return 255 if self.number >= 6 else 31

    def field(self, name: str) -> Field:
        """Return a field that holds one number.

        Raises:
            ToolError: If there is none with this name.
        """
        fields = self.fields
        found = fields.get(name)
        if found is None:
            same = [key for key in fields if key.casefold() == name.casefold()]
            found = fields[same[0]] if len(same) == 1 else None
        if found is None:
            usable = ", ".join(f.name for f in fields.values() if f.type)
            raise ToolError(
                f'There is no field "{name}" in {self.name}; it has {usable}'
            )
        if not found.type:
            raise ToolError(f'The field "{found.name}" holds several values')
        return found

    def chunks(
        self,
        context: RunContext,
        start: float = 0.0,
        end: float = 1.0,
        size: int = _CHUNK,
    ) -> Iterator[Points]:
        """Read all points, a part at a time.

        Args:
            context: Gets the progress and stops the work if it is cancelled.
            start: Progress before the first part.
            end: Progress after the last one.
            size: Most points of a part.
        """
        size = max(1, min(size, _CHUNK_BYTES // self.format.size))
        kind = self.format.dtype()
        with self.path.open("rb") as file:
            file.seek(self.start)
            unpack = None
            if self.compressed and self.count:
                with _unpacking(self.name):
                    unpack = lazrs.LasZipDecompressor(file, self.laz, None)
            first = 0
            while first < self.count:
                context.progress(start + (end - start) * first / self.count)
                count = min(size, self.count - first)
                buffer = bytearray(count * self.format.size)
                with _unpacking(self.name):
                    if unpack is not None:
                        unpack.decompress_many(buffer)
                    elif file.readinto(buffer) < len(buffer):
                        raise _broken(self.name, "it ends too early")
                    array = np.frombuffer(buffer, kind)
                yield Points(self, PackedPointRecord(array, self.format), first)
                first += count
        context.progress(end)

    def require_points(self) -> None:
        """Raise :class:`ToolError` if there are no points."""
        if not self.count:
            raise ToolError(f"{self.name} has no points")

    def require_system(self) -> CRS:
        """Return the coordinate system of x and y.

        Raises:
            ToolError: If it is not known.
        """
        if self.crs is None:
            raise ToolError(
                f"{self.name} does not say which coordinate system it has; give it one"
                ' with "Convert point cloud"'
            )
        return self.crs


@functools.lru_cache(maxsize=32)
def _names(number: int) -> tuple[str, ...]:
    return tuple(laspy.PointFormat(number).dimension_names)


def _fields(format_: laspy.PointFormat) -> dict[str, Field]:
    fields = {name: Field(name, "f8") for name in "xyz"}
    for dimension in format_.dimensions:
        name = dimension.name
        if name in ("X", "Y", "Z") or "wave" in name or name in _WAVE_FIELDS:
            continue
        if dimension.is_standard:
            if name == "scan_angle_rank":
                name = "scan_angle"
            kind = dimension.type_str() if dimension.num_bits >= 8 else "u1"
            fields[name] = Field(name, "f8" if name == "scan_angle" else kind)
            continue
        kind = ""
        if dimension.num_elements == 1:
            kind = "f8" if dimension.is_scaled else dimension.type_str()
        fields[name] = Field(name, kind, False, dimension.description)
    return fields


_WAVE_FIELDS = ("return_point_wave_location", "x_t", "y_t", "z_t")


class Points:
    """Some points of a cloud.

    Attributes:
        cloud: Where they come from.
        first: Number of the first point in the file, from 0.
    """

    def __init__(self, cloud: Cloud, record: PackedPointRecord, first: int) -> None:
        """Use :meth:`Cloud.chunks`."""
        self.cloud = cloud
        self.record = record
        self.first = first

    def __len__(self) -> int:
        """Return the number of points."""
        return len(self.record.array)

    def __getitem__(self, name: str) -> Numbers:
        """Return the values of a field; x, y and z in units of the system."""
        if name in ("x", "y", "z"):
            axis = "xyz".index(name)
            stored = self.record.array["XYZ"[axis]]
            return stored * self.cloud.scales[axis] + self.cloud.offsets[axis]
        old = self.cloud.number < 6
        if name == "scan_angle":
            stored = self.record.array["scan_angle_rank" if old else name]
            return stored.astype(float) if old else stored * _ANGLE
        return np.asarray(self.record[name])

    def take(self, chosen: Numbers) -> Points:
        """Return only some of the points.

        Args:
            chosen: Whether to keep each point, or their positions.
        """
        array = self.record.array[chosen]
        return Points(self.cloud, PackedPointRecord(array, self.cloud.format), 0)

    @property
    def usable(self) -> Numbers:
        """Points that are not marked as deleted ("withheld")."""
        return self["withheld"] == 0


def packed(cloud: Cloud, array: Numbers) -> PackedPointRecord:
    """Return stored points of a cloud in a form that :class:`Points` takes."""
    return PackedPointRecord(array, cloud.format)


def _text(data: bytes) -> str:
    """Return the text before the first zero, without control characters."""
    text = data.split(b"\0")[0].decode("utf-8", "replace")
    return "".join(c for c in text if c.isprintable()).strip()


def open_cloud(file: File) -> Cloud:
    """Open a LAS or LAZ file.

    Raises:
        ToolError: If it is not such a file, damaged or too large.
    """
    path = file.path.resolve()
    name = file.name or path.name
    if path.suffix.lower() not in POINT_CLOUD_SUFFIXES:
        raise ToolError(
            f"{name} is not a point cloud; this tool reads"
            f" {' and '.join(POINT_CLOUD_SUFFIXES)} files"
        )
    if not path.is_file():
        raise ToolError(f"{name} does not exist")
    with path.open("rb") as stream:
        return _read_header(stream, path, name)


def _read_header(file: BinaryIO, path: Path, name: str) -> Cloud:
    size = path.stat().st_size
    head = file.read(375).ljust(375, b"\0")
    if head[:4] != b"LASF":
        raise _broken(name, "it is not a LAS or LAZ file")
    if size < 227:
        raise _broken(name, "it ends too early")
    encoding = int.from_bytes(head[6:8], "little")
    version = (head[24], head[25])
    if version not in ((1, 0), (1, 1), (1, 2), (1, 3), (1, 4)):
        raise _broken(name, f"version {version[0]}.{version[1]} is not supported")
    length, start, amount, number, width, count = struct.unpack_from(
        "<HIIBHI", head, 94
    )
    if version == (1, 4):
        count = struct.unpack_from("<Q", head, 247)[0] or count
    scales = struct.unpack_from("<3d", head, 131)
    offsets = struct.unpack_from("<3d", head, 155)
    if not (227 <= length <= start <= size) or start - length > _MAX_VLRS:
        raise _broken(name, "its header is damaged")
    compressed, number = number >= 128, number % 128
    if number > 10:
        raise _broken(name, f"the point format {number} is not known")
    if not all(math.isfinite(v) for v in (*scales, *offsets)) or min(scales) <= 0:
        raise _broken(name, "the scale of its coordinates is not valid")
    reach = max(2**31 * s + abs(o) for s, o in zip(scales, offsets, strict=True))
    if reach > _MAX_COORDINATE:
        raise _broken(name, "the scale of its coordinates is not valid")
    if count > MAX_POINTS:
        raise ToolError(
            f"{name} has {count:,} points; at most {MAX_POINTS:,} can be used"
        )
    file.seek(length)
    records = _read_records(file.read(start - length), amount)
    records += _read_late_records(file, head, size, version)
    format_ = _point_format(name, number, width, records)
    laz = b""
    if compressed and count:
        found = [r for r in records if r.user == "laszip encoded" and r.number == 22204]
        if not found:
            raise _broken(name, "it does not say how it is compressed")
        laz = found[0].data
        _check_laz(file, name, laz, format_, count, start, size)
    elif count * width > size - start:
        raise _broken(name, "it ends too early")
    system, height_unit, remarks = _read_system(records, encoding)
    return Cloud(
        path=path,
        name=name,
        count=count,
        version=version,
        format=format_,
        compressed=compressed,
        scales=scales,
        offsets=offsets,
        records=tuple(records),
        laz=laz,
        crs=plane_of(system),
        system=system,
        height_unit=height_unit,
        remarks=tuple(remarks),
        start=start,
        gps_weeks=not encoding & 1,
        source_id=int.from_bytes(head[4:6], "little"),
        made_by=(_text(head[26:58]), _text(head[58:90])),
    )


def _read_records(data: bytes, amount: int) -> list[Record]:
    """Read the records after the header; damaged ones at the end are left out."""
    records = []
    place = 0
    while len(records) < amount and place + 54 <= len(data):
        length = int.from_bytes(data[place + 20 : place + 22], "little")
        end = place + 54 + length
        if end > len(data):
            break
        records.append(
            Record(
                _text(data[place + 2 : place + 18]),
                int.from_bytes(data[place + 18 : place + 20], "little"),
                _text(data[place + 22 : place + 54]),
                data[place + 54 : end],
            )
        )
        place = end
    return records


def _read_late_records(
    file: BinaryIO, head: bytes, size: int, version: tuple[int, int]
) -> list[Record]:
    """Read the coordinate system from the records after the points."""
    records: list[Record] = []
    if version != (1, 4):
        return records
    place, amount = struct.unpack_from("<QI", head, 235)
    for _ in range(min(amount, 1000)):
        if not 0 < place <= size - 60:
            break
        file.seek(place)
        start = file.read(60)
        length = int.from_bytes(start[20:28], "little")
        if length > size - place - 60:
            break
        user, number = _text(start[2:18]), int.from_bytes(start[18:20], "little")
        if user == "LASF_Projection" and length < 65536:
            records.append(Record(user, number, _text(start[28:60]), file.read(length)))
        place += 60 + length
    return records


def _point_format(
    name: str, number: int, width: int, records: Sequence[Record]
) -> laspy.PointFormat:
    """Return the fields of a point, with the extra ones."""
    format_ = laspy.PointFormat(number)
    spare = width - format_.size
    if spare < 0:
        raise _broken(name, "its header is damaged")
    data = b"".join(r.data for r in records if (r.user, r.number) == ("LASF_Spec", 4))
    extra = []
    taken = {n.casefold() for n in _names(number)} | {"x", "y", "z", "scan_angle"}
    for place in range(0, len(data) - 191 if spare else 0, 192):
        part = data[place : place + 192]
        kind, options = part[2], part[3]
        if kind == 0:
            count, type_ = options, "u1"
        elif kind <= 30:
            count, type_ = (kind - 1) // 10 + 1, _EXTRA_TYPES[(kind - 1) % 10]
        else:
            break
        size = count * np.dtype(type_).itemsize
        if not size or size > spare:
            break
        spare -= size
        scales = np.frombuffer(part, "<f8", 3, 112)[:count] if options & 8 else None
        shifts = np.frombuffer(part, "<f8", 3, 136)[:count] if options & 16 else None
        if kind == 0 or not all(
            v is None or np.isfinite(v).all() for v in (scales, shifts)
        ):
            scales = shifts = None
        if scales is not None or shifts is not None:
            scales = np.ones(count) if scales is None else scales.copy()
            shifts = np.zeros(count) if shifts is None else shifts.copy()
        extra.append(
            laspy.ExtraBytesParams(
                _free(_text(part[4:36]) or "extra", taken),
                type_ if count == 1 else f"{count}{type_}",
                _short(_text(part[160:192]), 32),
                offsets=shifts,
                scales=scales,
            )
        )
    if spare:
        extra.append(laspy.ExtraBytesParams(_free("extra", taken), f"{spare}u1"))
    for params in extra:
        format_.add_extra_dimension(params)
    return format_


def _short(text: str, size: int) -> str:
    return text.encode()[:size].decode(errors="ignore")


def _free(name: str, taken: set[str]) -> str:
    """Return a name for an extra field that no other field has."""
    base, name = name, _short(name, 31)
    number = 1
    while name.casefold() in taken:
        number += 1
        name = _short(base, 28) + f"_{number}"
    taken.add(name.casefold())
    return name


def _check_laz(
    file: BinaryIO,
    name: str,
    data: bytes,
    format_: laspy.PointFormat,
    count: int,
    start: int,
    size: int,
) -> None:
    """Check the sizes in a LAZ file before memory is reserved for them.

    lazrs trusts them: a few changed bytes could make it ask for more memory than there
    is, which would end the whole process.
    """
    damaged = _broken(name, "its header is damaged")
    if len(data) < 34:
        raise damaged
    compressor, coder = struct.unpack_from("<HH", data)
    per_chunk = int.from_bytes(data[12:16], "little")
    parts = int.from_bytes(data[32:34], "little")
    if len(data) < 34 + 6 * parts or not per_chunk:
        raise damaged
    if compressor not in (2, 3) or coder:
        raise _broken(name, "its kind of compression is not supported")
    items = [struct.unpack_from("<HHH", data, 34 + 6 * i) for i in range(parts)]
    if any(_LAZ_ITEMS.get(kind, wide) != wide for kind, wide, _ in items) or (
        sum(wide for _, wide, _ in items) != format_.size
    ):
        raise damaged
    layered = any(kind in _LAYERS for kind, _, _ in items)
    if layered != (compressor == 3) or layered != (format_.id >= 6):
        raise damaged
    file.seek(start)
    table = int.from_bytes(file.read(8), "little", signed=True)
    if table == -1:
        file.seek(size - 8)
        table = int.from_bytes(file.read(8), "little", signed=True)
    if not start + 8 <= table <= size - 8:
        raise _broken(name, "it ends too early")
    file.seek(table)
    chunks = int.from_bytes(file.read(8)[4:], "little")
    # Every chunk starts with a whole point.
    if chunks * format_.size > table - start - 8 or not chunks:
        raise damaged
    if per_chunk != 2**32 - 1 and not (
        (chunks - 1) * per_chunk < count <= chunks * per_chunk
    ):
        raise damaged
    file.seek(start)
    with _unpacking(name):
        sizes = lazrs.read_chunk_table(file, lazrs.LazVlr(data))
    place, points = start + 8, 0
    layers = sum(_LAYERS.get(k, w if k == 14 else 0) for k, w, _ in items)
    for in_chunk, length in sizes:
        points += in_chunk
        if length < format_.size or place + length > table:
            raise damaged
        if layered:
            file.seek(place + format_.size)
            found = np.frombuffer(file.read(4 + 4 * layers), "<u4")
            if len(found) <= layers or (
                found.sum(dtype=np.int64) - found[0] + format_.size + 4 * len(found)
                > length
            ):
                raise damaged
        place += length
    if per_chunk == 2**32 - 1 and points < count:
        raise damaged


# --- coordinate systems


_FEET = {9001: 1.0, 9002: 0.3048, 9003: 1200 / 3937}
"""Units in GeoTIFF keys, in metres."""


def _read_system(
    records: Sequence[Record], encoding: int
) -> tuple[pyproj.CRS | None, float | None, list[str]]:
    """Return the system of a file, metres of a unit of height, and remarks."""
    texts = [r.data for r in records if (r.user, r.number) == ("LASF_Projection", 2112)]
    keys = [r.data for r in records if (r.user, r.number) == ("LASF_Projection", 34735)]
    remarks: list[str] = []
    system: pyproj.CRS | None = None
    height: float | None = None
    for data in texts:
        text = data.split(b"\0")[0].decode("utf-8", "replace").strip()
        if not text or len(text) > _MAX_WKT:
            continue
        with contextlib.suppress(ProjError):
            system = pyproj.CRS.from_wkt(text)
            break
    if system is None:
        for data in keys:
            system, height, remarks = _from_keys(data)
            if system is not None:
                break
    if system is None:
        if texts or keys:
            remarks.append("The coordinate system in the file cannot be understood")
        return None, height, remarks
    plane = horizontal(system)
    if plane is None:
        remarks.append(
            f"The coordinate system {system.name} does not say where on a map the"
            " points are"
        )
        return None, height, remarks
    return system, height_unit_of(system) or height, remarks


def _from_keys(data: bytes) -> tuple[pyproj.CRS | None, float | None, list[str]]:
    """Read the coordinate system from GeoTIFF keys with EPSG codes."""
    values = np.frombuffer(data[: len(data) // 8 * 8], "<u2").reshape(-1, 4)
    keys = {int(k): int(v) for k, place, _, v in values[1:].tolist() if place == 0}
    code = keys.get(3072) or keys.get(2048)
    height = _FEET.get(keys.get(4099, 0))
    remarks: list[str] = []
    try:
        system = pyproj.CRS.from_epsg(code) if code else None
    except ProjError:
        system = None
    if system is None:
        return None, height, remarks
    unit = _FEET.get(keys.get(3076, 0))
    if system.is_projected and unit and abs(unit / length_unit(system) - 1) > 1e-9:
        remarks.append(
            f"The file names the system {system.name}, but another unit of length than"
            " that system has"
        )
        return None, height, remarks
    with contextlib.suppress(ProjError):
        vertical = pyproj.CRS.from_epsg(keys.get(4096, 0))
        if vertical.is_vertical and not system.is_compound:
            name = f"{system.name} + {vertical.name}"
            system = pyproj.crs.CompoundCRS(name, [system, vertical])
    return system, height, remarks


def horizontal(system: pyproj.CRS | None) -> pyproj.CRS | None:
    """Return the part of a system for x and y."""
    if system is None:
        return None
    for _ in range(5):
        if system.is_bound and system.source_crs is not None:
            system = system.source_crs
        elif system.is_compound:
            system = system.sub_crs_list[0]
        elif len(system.axis_info) == 3 and not system.is_geocentric:
            system = system.to_2d()
        else:
            break
    usable = system.is_projected or system.is_geographic
    return system if usable and len(system.axis_info) == 2 else None


def plane_of(system: pyproj.CRS | None) -> CRS | None:
    """Return the system of x and y for rasters and layers."""
    plane = horizontal(system)
    if plane is None:
        return None
    code = plane.to_epsg()
    return CRS.from_epsg(code) if code else CRS.from_wkt(plane.to_wkt())


def height_unit_of(system: pyproj.CRS) -> float | None:
    """Return the metres of a unit of the heights, if the system has any."""
    if system.is_bound and system.source_crs is not None:
        return height_unit_of(system.source_crs)
    if system.is_compound:
        found = [height_unit_of(part) for part in system.sub_crs_list[1:]]
        return next((unit for unit in found if unit), None)
    axes = system.axis_info
    if system.is_vertical:
        return float(axes[0].unit_conversion_factor)
    if len(axes) == 3 and not system.is_geocentric:
        return float(axes[2].unit_conversion_factor)
    return None


def length_unit(plane: pyproj.CRS | None) -> float:
    """Return the metres of a unit of a projected system; 1 for others."""
    if plane is None or not plane.is_projected:
        return 1.0
    return float(plane.axis_info[0].unit_conversion_factor)


@dataclasses.dataclass(slots=True, frozen=True)
class Frame:
    """A plane in which a cloud can be measured.

    Attributes:
        crs: System of the coordinates; ``None`` if the cloud has none.
        unit: Metres of a unit of x and y there.
        height_unit: Metres of a unit of the heights, which are never converted.
        convert: Converts x and y of the cloud; ``None`` if they are used as they are.
    """

    crs: CRS | None
    unit: float
    height_unit: float
    convert: Callable[..., Any] | None = None

    def place(self, x: Numbers, y: Numbers) -> tuple[Numbers, Numbers]:
        """Return positions in the system of the frame."""
        if self.convert is None:
            return x, y
        moved = self.convert(x, y)
        if not (np.isfinite(moved[0]).all() and np.isfinite(moved[1]).all()):
            raise ToolError("Some points are outside of their coordinate system")
        return np.asarray(moved[0]), np.asarray(moved[1])

    def metres(self, x: Numbers, y: Numbers, z: Numbers) -> Numbers:
        """Return positions in metres, one row for each point."""
        x, y = self.place(x, y)
        return np.column_stack([x * self.unit, y * self.unit, z * self.height_unit])


Bounds = tuple[Numbers, Numbers]
"""Lowest and highest x, y and z."""


def bounds_of(
    cloud: Cloud, context: RunContext, start: float = 0.0, end: float = 0.0
) -> Bounds:
    """Return the real extent of the points, which can differ from the header.

    Raises:
        ToolError: If there are no points.
    """
    cloud.require_points()
    low, high = np.full(3, 2**31), np.full(3, -(2**31))
    for points in cloud.chunks(context, start, end):
        for axis, name in enumerate("XYZ"):
            stored = points.record.array[name]
            low[axis] = min(low[axis], stored.min())
            high[axis] = max(high[axis], stored.max())
    scales, offsets = np.array(cloud.scales), np.array(cloud.offsets)
    return low * scales + offsets, high * scales + offsets


def frame_of(cloud: Cloud, context: RunContext, bounds: Bounds | None = None) -> Frame:
    """Choose a system to measure a cloud in.

    It is the cloud's own system if that is projected, in metres or feet. Degrees and
    Web Mercator, which stretches lengths, are replaced by the UTM zone in the middle.

    Args:
        cloud: The cloud.
        context: For the log.
        bounds: Extent of the points; it is looked up if it is not given.

    Raises:
        ToolError: If the cloud is too wide for one zone.
    """
    for text in cloud.remarks:
        context.log(text, "warning")
    crs = cloud.crs
    if crs is None or cloud.system is None:
        low, high = bounds or bounds_of(cloud, context)
        if (
            max(cloud.scales[:2]) < 1e-5
            and min(low[0] + 180, low[1] + 90, 180 - high[0], 90 - high[1]) >= 0
        ):
            raise ToolError(
                f"{cloud.name} does not say which coordinate system it has, and seems"
                ' to be in degrees; give it a system with "Convert point cloud"'
            )
        context.log(
            f"{cloud.name} does not say which coordinate system it has; its coordinates"
            " are taken as metres",
            "warning",
        )
        return Frame(None, 1.0, cloud.height_unit or 1.0)
    plane = horizontal(cloud.system)
    if plane is None:
        raise ToolError("The coordinate system cannot be used")
    unit = length_unit(plane)
    height_unit = cloud.height_unit or unit
    if abs(height_unit - 1) > 1e-9:
        context.log("The heights are in feet; lengths in the settings are in metres")
    if is_metric(crs):
        return Frame(crs, 1.0, height_unit)
    if plane.is_projected and abs(unit - 1) > 1e-9:
        return Frame(crs, unit, height_unit)
    low, high = bounds or bounds_of(cloud, context)
    to_degrees = pyproj.Transformer.from_crs(plane, WGS84, always_xy=True)
    west, south, east, north = to_degrees.transform_bounds(*low[:2], *high[:2])
    if east < west:
        east += 360
    if not east - west <= _UTM_WIDTH or not -89.9 < south <= north < 89.9:
        raise ToolError(
            f"{cloud.name} is too wide to measure in metres; reproject it to a suitable"
            " coordinate system, or clip it"
        )
    zone = min(60, int(((west + east) / 2 % 360 + 180) % 360 // 6) + 1)
    target = CRS.from_epsg((32600 if south + north >= 0 else 32700) + zone)
    context.log(f"Measuring in {crs_name(target)}")
    convert = pyproj.Transformer.from_crs(plane, target.to_epsg(), always_xy=True)
    return Frame(target, 1.0, height_unit, convert.transform)


WGS84 = pyproj.CRS.from_epsg(4326)


def read_system(value: int | str) -> pyproj.CRS:
    """Read a coordinate system that the user typed, for positions on a map.

    Raises:
        ToolError: If it is not known or not suitable.
    """
    try:
        if isinstance(value, int) or value.strip().isdigit():
            system = pyproj.CRS.from_epsg(int(value))
        else:
            system = pyproj.CRS.from_user_input(value.strip())
    except (ProjError, ValueError, OverflowError):
        raise ToolError(f"Unknown coordinate system {value}") from None
    if horizontal(system) is None:
        raise ToolError(f"{system.name} cannot be used for positions on a map")
    return system


def converter(source: CRS, target: CRS) -> Callable[..., Any]:
    """Return a function that converts x and y from one system to another."""
    parts = [
        crs.to_epsg() or pyproj.CRS.from_wkt(crs.to_wkt()) for crs in (source, target)
    ]
    return pyproj.Transformer.from_crs(*parts, always_xy=True).transform


# --- all points at once


class Loaded:
    """The positions of all points, and some of their fields.

    Attributes:
        cloud: Where they come from.
        x: East coordinates, in units of the system.
        y: North coordinates.
        z: Heights.
        fields: Other values by name.
    """

    def __init__(self, cloud: Cloud, fields: Sequence[str]) -> None:
        """Use :func:`load`."""
        self.cloud = cloud
        self.x, self.y, self.z = (np.empty(cloud.count) for _ in range(3))
        self.fields: dict[str, Numbers] = {
            name: np.empty(cloud.count, cloud.field(name).type) for name in fields
        }

    def __len__(self) -> int:
        """Return the number of points."""
        return self.cloud.count

    def __getitem__(self, name: str) -> Numbers:
        """Return the values of a field."""
        return self.fields[name]

    @property
    def bounds(self) -> Bounds:
        """Lowest and highest x, y and z."""
        axes = (self.x, self.y, self.z)
        return (
            np.array([axis.min() for axis in axes]),
            np.array([axis.max() for axis in axes]),
        )


def load(
    cloud: Cloud,
    context: RunContext,
    fields: Sequence[str] = (),
    *,
    limit: int = IN_MEMORY,
    end: float = 0.1,
) -> Loaded:
    """Read the positions of all points.

    Args:
        cloud: The cloud.
        context: For the progress.
        fields: Other fields to read.
        limit: Most points.
        end: Progress after reading.

    Raises:
        ToolError: If there are none, or too many.
    """
    cloud.require_points()
    if cloud.count > limit:
        raise ToolError(
            f"{cloud.name} has {cloud.count:,} points; this tool can use at most"
            f' {limit:,}. Divide it with "Tile point cloud" or thin it first'
        )
    data = Loaded(cloud, fields)
    for points in cloud.chunks(context, 0, end):
        part = slice(points.first, points.first + len(points))
        data.x[part], data.y[part], data.z[part] = (points[axis] for axis in "xyz")
        for name, values in data.fields.items():
            values[part] = points[name]
    return data


# --- writing


@dataclasses.dataclass(slots=True, frozen=True)
class Extra:
    """A new field.

    Attributes:
        name: At most 31 bytes; a field of the input with this name is replaced.
        type: NumPy type, such as ``f4``.
        description: At most 32 bytes.
    """

    name: str
    type: str
    description: str = ""


class Output:
    """A point cloud that is being written.

    Attributes:
        file: The file, for the result of a tool.
        count: Number of points written so far.
    """

    def __init__(
        self,
        file: File,
        writer: laspy.LasWriter,
        source: Cloud,
        scales: Sequence[float],
        offsets: Sequence[float],
    ) -> None:
        """Use :func:`create`."""
        self.file = file
        self.count = 0
        self._writer = writer
        self._format = writer.header.point_format
        self._source = source
        self._scales = tuple(scales)
        self._offsets = tuple(offsets)

    def write(self, points: Points, **values: Any) -> None:
        """Add points.

        Args:
            points: Points of the input, or of a cloud with the same or fewer fields.
            values: New values of fields, for all these points: ``x``, ``y`` and ``z``
                in units of the result, numbers for all others.
        """
        if not len(points):
            return
        cloud = points.cloud
        same = cloud.format == self._format
        moved = {
            axis
            for axis, name in enumerate("xyz")
            if name not in values
            and (cloud.scales[axis], cloud.offsets[axis])
            != (self._scales[axis], self._offsets[axis])
        }
        if same and not values and not moved:
            record = points.record
        else:
            record = self._converted(points, same)
            for axis in moved:
                values["xyz"[axis]] = points["xyz"[axis]]
            for name, new in values.items():
                self._set(record, name, new)
        self._writer.write_points(record)
        self.count += len(points)

    def _converted(self, points: Points, same: bool) -> PackedPointRecord:
        """Copy points to the point format of the result."""
        if same:
            return PackedPointRecord(points.record.array.copy(), self._format)
        record = PackedPointRecord.zeros(len(points), self._format)
        source = points.cloud
        for name in "XYZ":
            record.array[name] = points.record.array[name]
        have = {dimension.name for dimension in source.format.dimensions}
        for dimension in self._format.dimensions:
            name = dimension.name
            if name in ("X", "Y", "Z"):
                continue
            if name in ("scan_angle", "scan_angle_rank"):
                self._set(record, "scan_angle", points["scan_angle"])
            elif name not in have:
                continue
            elif dimension.is_standard:
                self._set(record, name, points[name])
            elif record.array.dtype[name] == points.record.array.dtype[name]:
                record.array[name] = points.record.array[name]
            else:  # clouds with different kinds of this field are merged
                record.array[name] = points[name]
        if source.number < 6 <= self._format.id:
            # The class 12 became a flag, so that such points can have a class.
            overlap = points["classification"] == 12
            record["overlap"][:] = overlap
            record["classification"][overlap] = 1
        elif self._format.id < 6 <= source.number:
            overlap = np.asarray(record["classification"]).copy()
            overlap[points["overlap"] == 1] = 12
            record["classification"][:] = overlap
        return record

    def _set(self, record: PackedPointRecord, name: str, values: Any) -> None:
        if name in ("x", "y", "z"):
            axis = "xyz".index(name)
            stored = np.rint(
                (np.asarray(values) - self._offsets[axis]) / self._scales[axis]
            )
            if not (np.abs(stored) < 2**31).all():
                raise ToolError("The new coordinates are too large for the file")
            record.array["XYZ"[axis]] = stored
            return
        if name == "scan_angle":
            old = self._format.id < 6
            stored = np.rint(np.asarray(values) / (1 if old else _ANGLE))
            limit = 90 if old else 30_000
            record.array["scan_angle_rank" if old else name] = stored.clip(
                -limit, limit
            )
            return
        values = np.asarray(values)
        dimension = self._format.dimension_by_name(name)
        if dimension.is_standard and dimension.kind.name != "FloatingPoint":
            largest = 2**dimension.num_bits - 1
            if values.size and not (
                float(values.min()) >= 0 and float(values.max()) <= largest
            ):
                raise ToolError(
                    f'The field "{name}" holds whole numbers from 0 to {largest} in'
                    " this kind of file"
                )
        if dimension.num_bits < 8:
            record[name][:] = values.astype(np.uint8)
        elif dimension.is_scaled:
            record[name][:] = values
        else:
            record.array[name] = values


@contextlib.contextmanager
def create(
    ws: Workspace,
    cloud: Cloud,
    name: str,
    *,
    extra: Sequence[Extra] = (),
    drop: Iterable[str] = (),
    colours: bool = False,
    largest_class: int = 0,
    system: pyproj.CRS | None = None,
    no_system: bool = False,
    scales: Sequence[float] | None = None,
    offsets: Sequence[float] | None = None,
    new_format: bool | None = None,
    gps_weeks: bool | None = None,
    suffix: str = ".laz",
) -> Generator[Output]:
    """Write a point cloud like another one.

    Args:
        ws: Where the file is stored.
        cloud: Gives the point format, extra fields, scales, offsets and system.
        name: Name for the user, without extension.
        extra: New fields.
        drop: Extra fields of the input that are left out.
        colours: Choose a point format with colours.
        largest_class: Choose a point format that can hold this class.
        system: Another coordinate system.
        no_system: Do not say any coordinate system.
        scales: Other scales.
        offsets: Other offsets.
        new_format: Use the point formats of LAS 1.4, or those before; the same as in
            the input if ``None``.
        gps_weeks: Whether GPS times are seconds of the week; as in the input if
            ``None``.
        suffix: ``.laz`` or ``.las``.
    """
    number = _WAVES.get(cloud.number, cloud.number)
    if new_format or (largest_class > 31 and number < 6):
        number = _NEW.get(number, number)
    elif new_format is False and number >= 6:
        number = {6: 1, 7: 3, 8: 3}[number]
    if colours:
        number = _COLOURED.get(number, number)
    format_ = laspy.PointFormat(number)
    replaced = {e.name.casefold() for e in extra} | {n.casefold() for n in drop}
    for dimension in cloud.format.extra_dimensions:
        if dimension.name.casefold() not in replaced:
            format_.add_extra_dimension(copied(dimension))
    for new in extra:
        format_.add_extra_dimension(
            laspy.ExtraBytesParams(new.name, new.type, new.description)
        )
    minor = max(cloud.version[1], 2)
    if number >= 6:
        minor = 4
    elif new_format is False:
        minor = 2
    header = laspy.LasHeader(version=Version(1, minor), point_format=format_)
    header.scales = np.array(cloud.scales if scales is None else scales)
    header.offsets = np.array(cloud.offsets if offsets is None else offsets)
    header.file_source_id = cloud.source_id
    header.system_identifier = _ascii(cloud.made_by[0])
    header.generating_software = "Map Viewer"
    weeks = cloud.gps_weeks if gps_weeks is None else gps_weeks
    header.global_encoding.gps_time_type = laspy.header.GpsTimeType(0 if weeks else 1)
    _add_records(header, cloud, system, no_system)
    path = ws.new_file(suffix)
    file = File(path, f"{name}{suffix}")
    with path.open("wb") as stream:
        writer = laspy.LasWriter(
            stream,
            header,
            do_compress=suffix == ".laz",
            laz_backend=laspy.LazBackend.Lazrs,
            closefd=False,
            encoding_errors="replace",
        )
        output = Output(file, writer, cloud, header.scales, header.offsets)
        try:
            yield output
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        writer.close()


def _ascii(text: str) -> str:
    return text.encode("ascii", "replace").decode()[:31]


def copied(dimension: Any) -> laspy.ExtraBytesParams:
    """Return the description of an extra field for another point format."""
    type_ = dimension.type_str()
    if dimension.num_elements > 3:
        type_ = f"{dimension.num_elements}u1"
    return laspy.ExtraBytesParams(
        dimension.name,
        type_,
        dimension.description,
        offsets=dimension.offsets,
        scales=dimension.scales,
    )


_STORAGE = ("copc", "laszip encoded")
_LEFT_OUT = (4, *range(100, 355), 65535)
"""Records about extra fields and waveforms, which would not be right any more."""


def _add_records(
    header: laspy.LasHeader, cloud: Cloud, system: pyproj.CRS | None, no_system: bool
) -> None:
    """Copy the records of the input, and write the coordinate system."""
    kept, old = [], []
    for record in cloud.records:
        if record.user in _STORAGE or (
            record.user == "LASF_Spec" and record.number in _LEFT_OUT
        ):
            continue
        copy = laspy.VLR(
            _ascii(record.user)[:15],
            record.number,
            _ascii(record.description),
            record.data,
        )
        (old if record.user == "LASF_Projection" else kept).append(copy)
    if no_system:
        header.vlrs.extend(kept)
        return
    has_text = any(v.record_id == 2112 for v in old)
    if system is None and (has_text or header.point_format.id < 6 or not old):
        header.vlrs.extend([*kept, *old])
        # Older versions do not have this flag.
        header.global_encoding.wkt = has_text and header.version.minor == 4
        return
    system = system or cloud.system
    header.vlrs.extend(kept)
    if system is None:
        return
    if header.point_format.id < 6 and not system.is_compound:
        with contextlib.suppress(RuntimeError, UnicodeEncodeError):
            header.vlrs.extend(create_geotiff_projection_vlrs(system))
            return
    if header.version.minor < 4:
        header.version = Version(1, 4)
    header.vlrs.append(
        laspy.VLR("LASF_Projection", 2112, "Coordinate system", _wkt(system) + b"\0")
    )
    header.global_encoding.wkt = True


def _wkt(system: pyproj.CRS) -> bytes:
    """Return the text form that the LAS format asks for, if the system has one."""
    for version in ("WKT1_GDAL", "WKT2_2019"):
        with contextlib.suppress(ProjError):
            return system.to_wkt(version).encode()
    raise ToolError(f"The coordinate system {system.name} cannot be written")


def title(cloud: Cloud, what: str) -> str:
    """Return a name for a result: the input and what was done to it."""
    stem = re.sub(r"\.(las|laz)$", "", cloud.name, flags=re.IGNORECASE)
    return f"{stem} {what}"


def scaling_for(
    low: Sequence[float],
    high: Sequence[float],
    scales: Sequence[float],
    cloud: Cloud,
) -> tuple[list[float], list[float]]:
    """Return scales and offsets with which coordinates can be stored.

    Args:
        low: Lowest x, y and z.
        high: Highest x, y and z.
        scales: The wanted scales; larger ones are used if they do not suffice.
        cloud: Its offsets are kept for an axis with the same scale, so that numbers
            which do not change are not rounded again.
    """
    chosen, offsets = [], []
    for axis, wanted in enumerate(scales):
        bottom, top, scale = float(low[axis]), float(high[axis]), float(wanted)
        offset = cloud.offsets[axis]
        reach = max(abs(bottom - offset), abs(top - offset))
        if scale != cloud.scales[axis] or reach >= (2**31 - 1) * scale:
            while (top - bottom) / 2 + 1000 * scale >= 2**31 * scale:
                scale *= 10
            step = 10 ** math.ceil(math.log10(1000 * scale))
            offset = math.floor((bottom + top) / 2 / step) * step + 0.0
        chosen.append(scale)
        offsets.append(offset)
    return chosen, offsets


def selected(
    context: RunContext,
    file: File,
    what: str,
    keep: Callable[[Points], Numbers],
    start: float = 0.0,
) -> File:
    """Write the points for which a function returns true.

    Args:
        context: The run.
        file: The input.
        what: What was done, for the name of the result.
        keep: Returns whether to keep each point.
        start: Progress before the first point.
    """
    cloud = open_cloud(file)
    with create(Workspace.of(context), cloud, title(cloud, what)) as output:
        for points in cloud.chunks(context, start):
            output.write(points.take(keep(points)))
    log_kept(context, output.count, cloud.count)
    return output.file


def log_kept(context: RunContext, kept: int, count: int) -> None:
    """Say how many points are left."""
    context.log(
        f"{kept:,} of {count:,} points were kept",
        "info" if kept or not count else "warning",
    )


# --- classes in settings


def class_name(number: int) -> str:
    """Return the name of a class for reports."""
    if number in CLASSES:
        return CLASSES[number]
    return "Reserved" if number < 64 else "Own class"


def read_classes(text: str) -> list[int]:
    """Read classes that the user typed: numbers, ranges and names.

    Example:
        >>> read_classes("ground, 6, 64-66")
        [2, 6, 64, 65, 66]

    Raises:
        ToolError: If one is not known.
    """
    known = {name.casefold(): number for number, name in CLASSES.items()}
    found: set[int] = set()
    for part in filter(None, (p.strip() for p in text.split(","))):
        if part.casefold() in known:
            found.add(known[part.casefold()])
        elif match := re.fullmatch(r"([0-9]{1,3})(?:\s*-\s*([0-9]{1,3}))?", part):
            low = int(match[1])
            high = int(match[2] or low)
            if not low <= high <= 255:
                raise ToolError(f'"{part}" is not a class; classes go from 0 to 255')
            found.update(range(low, high + 1))
        else:
            raise ToolError(
                f'"{part[:40]}" is not a class; use a number, or a name such as Ground'
            )
    if not found:
        raise ToolError("Name at least one class")
    return sorted(found)


def classes_param(
    name: str = "classes", default: str = "Ground", help_: str = "Classes to use"
) -> Param:
    """Return the setting for a list of classes."""
    return Param(
        name,
        "text",
        default,
        help=f"{help_}: names or numbers, separated by commas, such as"
        " Ground, Building, 64-70",
    )


def field_values(points: Points, field: Field) -> Numbers:
    """Return a field as decimal numbers, with NaN for infinite ones."""
    values = points[field.name].astype(float)
    if field.type.startswith(("f", "<f")):
        values[~np.isfinite(values)] = np.nan
    return values


def named_values(names: Mapping[str, Numbers], chosen: Numbers) -> dict[str, Numbers]:
    """Return a part of several arrays."""
    return {name: values[chosen] for name, values in names.items()}
