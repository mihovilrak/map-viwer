"""Point clouds: what is in a file, conversion, joining and dividing."""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import math
from collections.abc import Callable, Sequence
from typing import Any

import laspy
import numpy as np
import pyproj

from mapviewer.context import RunContext
from mapviewer.data import File, Report, ReportTable
from mapviewer.errors import ToolError
from mapviewer.library import _point_clouds as pc
from mapviewer.library._point_clouds import CLOUD, RESULT, Cloud, Numbers, Points
from mapviewer.library._point_math import cell_numbers
from mapviewer.library._raster import crs_name
from mapviewer.library._raster_math import split_list
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

RESULTS = Port("results", "point_cloud", many=True)
MOST_FILES = 200
"""Most files that a tool makes. All are open at the same time."""
_WEEK = 604_800
_GPS_START = datetime.date(1980, 1, 6)
_ADJUSTED = 1_000_000_000

# --- reports


def _number(value: float) -> float:
    """Return a number for a report, without rounding errors."""
    return float(f"{float(value):.12g}")


@tools.tool(
    "point_cloud_information",
    "Point cloud information",
    inputs=[CLOUD],
    outputs=[Port("result", "report")],
)
def point_cloud_information(context: RunContext, cloud: File) -> Report:
    """Show what is in a point cloud file.

    The report has the number of points, the extent, the coordinate system, how many
    points there are of each class and return, and the fields. The extent and the
    numbers are counted, because those in the header of a file can be wrong. The density
    is the number of points per square metre of the cells of 1 m that have any.
    """
    found = pc.open_cloud(cloud)
    values: dict[str, Any] = {
        "Points": found.count,
        "Format": f"{'LAZ' if found.compressed else 'LAS'}"
        f" {found.version[0]}.{found.version[1]}, point format {found.number}",
        "Coordinate system": "Not known",
    }
    if found.crs is not None and found.system is not None:
        code = crs_name(found.crs)
        name = found.system.name
        values["Coordinate system"] = name if code == name else f"{name} ({code})"
    if found.height_unit:
        values["Metres of a unit of height"] = _number(found.height_unit)
    for text in found.remarks:
        context.log(text, "warning")
    tables = [_field_table(found)]
    if found.count:
        bounds = pc.bounds_of(found, context, 0, 0.3)
        for axis, low, high in zip("xyz", *bounds, strict=True):
            values[f"Lowest {axis}"] = _number(low)
            values[f"Highest {axis}"] = _number(high)
        tables = [*_count_tables(context, found, bounds, values), *tables]
    for label, text in zip(("Made on", "Made with"), found.made_by, strict=True):
        if text:
            values[label] = text
    values["Steps of x, y and z"] = ", ".join(f"{s:g}" for s in found.scales)
    return Report(values, tables)


def _count_tables(
    context: RunContext, cloud: Cloud, bounds: pc.Bounds, values: dict[str, Any]
) -> list[ReportTable]:
    """Count classes, returns and cells with points."""
    classes = np.zeros(256, np.int64)
    returns = np.zeros((16, 16), np.int64)
    withheld = 0
    first, last = math.inf, -math.inf
    frame, cells = None, None
    # Only the density needs metres.
    with contextlib.suppress(ToolError):
        frame = pc.frame_of(cloud, RunContext(), bounds)
        x, y = frame.place(
            np.array([bounds[0][0], bounds[1][0]]),
            np.array([bounds[0][1], bounds[1][1]]),
        )
        size = 1 / frame.unit
        west, south = cell_numbers(np.array([x.min(), y.min()]), size) - 2
        east, north = cell_numbers(np.array([x.max(), y.max()]), size) + 3
        if (east - west) * (north - south) <= 400_000_000:
            cells = np.zeros((int(north - south), int(east - west)), bool)
    for points in cloud.chunks(context, 0.3):
        classes += np.bincount(points["classification"], minlength=256)
        pairs = points["number_of_returns"].astype(int) * 16 + points["return_number"]
        returns += np.bincount(pairs, minlength=256).reshape(16, 16)
        withheld += int(points["withheld"].sum())
        if "gps_time" in cloud.fields:
            times = points["gps_time"]
            times = times[np.isfinite(times)]
            if len(times):
                first, last = min(first, times.min()), max(last, times.max())
        if frame is not None and cells is not None:
            x, y = frame.place(points["x"], points["y"])
            row, column = cell_numbers(y, size) - south, cell_numbers(x, size) - west
            row = row.clip(0, cells.shape[0] - 1)
            cells[row, column.clip(0, cells.shape[1] - 1)] = True
    if cells is not None:
        values["Points per square metre"] = round(cloud.count / int(cells.sum()), 3)
    if withheld:
        values["Points marked as deleted"] = withheld
    if last > first:
        values["GPS time"] = f"{_number(first):.12g} to {_number(last):.12g}"
        values["GPS time is"] = (
            "seconds of the week" if cloud.gps_weeks else "adjusted standard time"
        )
    by_class = [
        [number, pc.class_name(number), int(count), _share(count, cloud.count)]
        for number, count in enumerate(classes)
        if count
    ]
    by_return = [
        [of, number, int(returns[of, number]), _share(returns[of, number], cloud.count)]
        for of, number in np.argwhere(returns).tolist()
    ]
    return [
        ReportTable("Classes", ["Class", "Name", "Points", "Percent"], by_class),
        ReportTable(
            "Returns",
            ["Returns of the pulse", "Number of the return", "Points", "Percent"],
            by_return,
        ),
    ]


def _share(count: int, total: int) -> float:
    return round(100 * int(count) / total, 2)


def _field_table(cloud: Cloud) -> ReportTable:
    names = {"u": "whole number, not negative", "i": "whole number", "f": "number"}
    rows = [
        [
            field.name,
            names[field.type.lstrip("<|")[0]] if field.type else "several values",
            "LAS" if field.standard else "extra",
            field.description,
        ]
        for field in cloud.fields.values()
    ]
    return ReportTable("Fields", ["Field", "Kind", "Origin", "Description"], rows)


@tools.tool(
    "point_cloud_statistics",
    "Point cloud statistics",
    inputs=[CLOUD],
    outputs=[Port("result", "report")],
    params=[
        Param(
            "fields",
            "text",
            "",
            help="Field names, separated by commas, such as z, intensity. Empty: all",
        ),
        pc.classes_param("classes", "", "Only points of these classes; empty for all"),
    ],
)
def point_cloud_statistics(
    context: RunContext, cloud: File, fields: str, classes: str
) -> Report:
    """Show the lowest, highest and mean value of each field, and the spread.

    x, y and z are in the units of the coordinate system. The spread is the standard
    deviation. Values that are no number are left out and counted. Points that are
    marked as deleted are left out too.
    """
    found = pc.open_cloud(cloud)
    wanted = [name.strip('"') for name in split_list(fields)]
    chosen = [found.field(name) for name in dict.fromkeys(wanted)] or [
        field for field in found.fields.values() if field.type
    ]
    numbers = pc.read_classes(classes) if classes.strip() else None
    totals = {field.name: _Total() for field in chosen}
    count = 0
    for points in found.chunks(context):
        use = points.usable
        if numbers is not None:
            use &= np.isin(points["classification"], numbers)
        count += int(use.sum())
        for field in chosen:
            totals[field.name].add(pc.field_values(points, field)[use])
    if not count:
        raise ToolError("There are no points to describe")
    rows = [
        [name, total.count, *total.values(), count - total.count]
        for name, total in totals.items()
    ]
    return Report(
        {"Points": count},
        [
            ReportTable(
                "Fields",
                ["Field", "Values", "Lowest", "Highest", "Mean", "Spread", "Without"],
                rows,
            )
        ],
    )


class _Total:
    """Statistics of values that come in parts."""

    def __init__(self) -> None:
        self.count = 0
        self.low, self.high = math.inf, -math.inf
        self.mean = self.squares = 0.0

    def add(self, values: Numbers) -> None:
        values = values[~np.isnan(values)]
        if not len(values):
            return
        self.low = min(self.low, float(values.min()))
        self.high = max(self.high, float(values.max()))
        with np.errstate(over="ignore", invalid="ignore"):
            mean = float(values.mean())
            change = mean - self.mean
            count = self.count + len(values)
            self.squares += float(((values - mean) ** 2).sum())
            self.squares += change**2 * self.count * len(values) / count
            self.mean += change * len(values) / count
        self.count = count

    def values(self) -> list[float | None]:
        if not self.count:
            return [None] * 4
        spread = math.sqrt(self.squares / self.count) if self.squares >= 0 else math.nan
        found = (self.low, self.high, self.mean, spread)
        return [_number(v) if math.isfinite(v) else None for v in found]


# --- conversion


@tools.tool(
    "convert_point_cloud",
    "Convert point cloud",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param(
            "format",
            "choice",
            "LAZ",
            choices=("LAZ", "LAS", "text"),
            help="LAZ files are compressed without loss. Text is a table with commas"
            " that other tools for point clouds cannot read",
        ),
        Param(
            "version",
            "choice",
            "as it is",
            choices=("as it is", "LAS 1.2", "LAS 1.4"),
            help="Old programs only read LAS 1.2. Classes above 31 and more than 7"
            " returns need LAS 1.4",
        ),
        Param(
            "crs",
            "crs",
            None,
            help="Only if the file does not say its coordinate system, or a wrong one."
            " Coordinates are not changed",
        ),
    ],
)
def convert_point_cloud(
    context: RunContext, cloud: File, format: str, version: str, crs: int | str | None
) -> File:
    """Save a point cloud in another format, or give it a coordinate system.

    All points, fields and stored coordinates stay as they are. Waveforms are left out.
    LAS 1.2 has no scanner channels and no near infrared.
    """
    found = pc.open_cloud(cloud)
    system = None if crs is None else pc.read_system(crs)
    ws = Workspace.of(context)
    if format == "text":
        return _as_text(ws, context, found)
    if "wave" in " ".join(d.name for d in found.format.dimensions):
        context.log("The waveforms are left out", "warning")
    if version == "LAS 1.2" and found.number >= 8:
        context.log("The near infrared values are left out", "warning")
    new_format = {"LAS 1.2": False, "LAS 1.4": True}.get(version)
    name = pc.title(found, "").strip()
    suffix = f".{format.lower()}"
    with pc.create(
        ws, found, name, new_format=new_format, system=system, suffix=suffix
    ) as output:
        for points in found.chunks(context):
            output.write(points)
    return output.file


def _as_text(ws: Workspace, context: RunContext, cloud: Cloud) -> File:
    """Write all fields that hold one number to a table."""
    fields = [field for field in cloud.fields.values() if field.type]
    decimals = [max(0, -math.floor(math.log10(s) + 1e-9)) for s in cloud.scales]
    formats = []
    for field in fields:
        if field.name in ("x", "y", "z"):
            formats.append(f"%.{decimals['xyz'.index(field.name)]}f")
        elif field.type.lstrip("<|")[0] == "f":
            formats.append("%.9g" if field.type.endswith("4") else "%.15g")
        else:
            formats.append("%d")
    path = ws.new_file(".csv")
    with path.open("w", encoding="utf-8", newline="") as file:
        names = [_quoted(field.name) for field in fields]
        file.write(",".join(names) + "\n")
        for points in cloud.chunks(context, size=200_000):
            columns = [
                (form, points[field.name].tolist())
                for form, field in zip(formats, fields, strict=True)
            ]
            texts = [[form % value for value in values] for form, values in columns]
            file.writelines(
                ",".join(row).replace("nan", "") + "\n"
                for row in zip(*texts, strict=True)
            )
    return File(path, f"{pc.title(cloud, '').strip()}.csv")


def _quoted(name: str) -> str:
    if any(c in name for c in ',"\n'):
        return '"' + name.replace('"', '""') + '"'
    return name


@tools.tool(
    "reproject_point_cloud",
    "Reproject point cloud",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param("crs", "crs", help="New coordinate system of x and y"),
        Param(
            "source_crs",
            "crs",
            None,
            help="Only if the file does not say its coordinate system, or a wrong one",
        ),
    ],
)
def reproject_point_cloud(
    context: RunContext, cloud: File, crs: int | str, source_crs: int | str | None
) -> File:
    """Convert x and y to another coordinate system.

    Heights stay as they are. Only if the file does not say their unit, and the old
    system is in feet, they are taken as feet and converted with it. New coordinates are
    rounded to a millimetre, or to about a centimetre in degrees, or more finely if the
    file had finer steps.
    """
    found = pc.open_cloud(cloud)
    target = pc.read_system(crs)
    if target.is_compound:
        context.log("Only the part of the new system for x and y is used")
    plane = pc.horizontal(target)
    if source_crs is not None:
        found = with_system(found, pc.read_system(source_crs))
    found.require_system()
    source = pc.horizontal(found.system)
    if plane is None or source is None:
        raise ToolError("The coordinate system cannot be used for positions on a map")
    convert = pyproj.Transformer.from_crs(source, plane, always_xy=True)
    factor = 1.0
    if found.height_unit is None:
        old, new = (pc.length_unit(s) for s in (source, plane))
        factor = old / new
        if abs(factor - 1) > 1e-9:
            context.log(
                "The file does not say the unit of its heights; they are converted from"
                f" the unit of x and y, by {factor:.6g}"
            )
    vertical = _vertical(found.system)
    system = plane
    if vertical is not None:
        system = pyproj.crs.CompoundCRS(
            f"{plane.name} + {vertical.name}", [plane, vertical]
        )

    def moved(points: Points) -> tuple[Numbers, Numbers, Numbers]:
        x, y = convert.transform(points["x"], points["y"])
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ToolError(
                f"Some points are outside of the area of {plane.name}, or their"
                " coordinates do not fit their system"
            )
        return x, y, points["z"] * factor

    step = 1e-7 if plane.is_geographic else 0.001 / pc.length_unit(plane)
    fine = found.scales
    if source.is_geographic == plane.is_geographic:
        step = min(step, *fine[:2])
    scales = (step, step, fine[2] if abs(factor - 1) < 1e-9 else min(0.001, fine[2]))
    return _rewritten(context, found, "reprojected", moved, scales, system)


def with_system(cloud: Cloud, system: pyproj.CRS) -> Cloud:
    """Return a cloud whose coordinates have another meaning."""
    return dataclasses.replace(
        cloud,
        system=system,
        crs=pc.plane_of(system),
        height_unit=pc.height_unit_of(system),
        remarks=(),
    )


def _vertical(system: pyproj.CRS | None) -> pyproj.CRS | None:
    if system is not None and system.is_bound:
        system = system.source_crs
    if system is None or not system.is_compound:
        return None
    return next((part for part in system.sub_crs_list if part.is_vertical), None)


def _rewritten(
    context: RunContext,
    cloud: Cloud,
    what: str,
    move: Callable[[Points], tuple[Numbers, Numbers, Numbers]],
    scales: Sequence[float],
    system: pyproj.CRS | None = None,
) -> File:
    """Write a cloud with other coordinates."""
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for points in cloud.chunks(context, 0, 0.4):
        for axis, values in enumerate(move(points)):
            low[axis] = min(low[axis], values.min())
            high[axis] = max(high[axis], values.max())
    if not cloud.count:
        low = high = np.zeros(3)
    if max(np.abs(low).max(), np.abs(high).max()) > 1e12:
        raise ToolError("The new coordinates are too large")
    scales, offsets = pc.scaling_for(low, high, scales, cloud)
    with pc.create(
        Workspace.of(context),
        cloud,
        pc.title(cloud, what),
        system=system,
        scales=scales,
        offsets=offsets,
    ) as output:
        for points in cloud.chunks(context, 0.4):
            x, y, z = move(points)
            output.write(points, x=x, y=y, z=z)
    return output.file


@tools.tool(
    "transform_point_cloud",
    "Transform point cloud",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param("east", "number", 0.0, help="Metres; negative values move west"),
        Param("north", "number", 0.0, help="Metres; negative values move south"),
        Param("up", "number", 0.0, help="Metres; negative values move down"),
        Param(
            "turn",
            "number",
            0.0,
            minimum=-360,
            maximum=360,
            help="Degrees, against the clock, around the middle of the points",
        ),
        Param(
            "scale",
            "number",
            1.0,
            minimum=1e-6,
            maximum=1e6,
            help="Makes the cloud larger or smaller around its middle, also in height",
        ),
        Param(
            "matrix",
            "text",
            "",
            help="Instead of the settings above: 12 or 16 numbers row by row, separated"
            " by commas or spaces, for coordinates in the units of the file",
        ),
    ],
)
def transform_point_cloud(
    context: RunContext,
    cloud: File,
    east: float,
    north: float,
    up: float,
    turn: float,
    scale: float,
    matrix: str,
) -> File:
    """Move, turn and scale a point cloud.

    It is scaled and turned around its middle first, and moved after that. A matrix can
    describe any linear change; coordinates are multiplied with it as columns. The
    cloud keeps its coordinate system.
    """
    found = pc.open_cloud(cloud)
    found.require_points()
    if matrix.strip():
        if (east, north, up, turn, scale) != (0, 0, 0, 0, 1):
            raise ToolError("Give either a matrix or the other settings, not both")
        change = _matrix(matrix)
        origin = np.zeros(3)
    else:
        bounds = pc.bounds_of(found, context)
        frame = pc.frame_of(found, context, bounds)
        if frame.convert is not None:
            raise ToolError(
                "The coordinates of this cloud are not in metres or feet; reproject it"
                " first"
            )
        angle = math.radians(turn)
        cos, sin = math.cos(angle), math.sin(angle)
        change = np.eye(4)
        change[:3, :3] = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]]) * scale
        change[:3, 3] = (
            east / frame.unit,
            north / frame.unit,
            up / frame.height_unit,
        )
        origin = (bounds[0] + bounds[1]) / 2

    def moved(points: Points) -> tuple[Numbers, Numbers, Numbers]:
        place = np.column_stack([points[axis] for axis in "xyz"]) - origin
        with np.errstate(over="ignore", invalid="ignore"):
            new = place @ change[:3, :3].T + change[:3, 3] + origin
        if not np.isfinite(new).all():
            raise ToolError("The new coordinates are too large")
        return new[:, 0], new[:, 1], new[:, 2]

    return _rewritten(context, found, "moved", moved, found.scales)


def _matrix(text: str) -> Numbers:
    try:
        numbers = [float(part) for part in text.replace(",", " ").split()]
    except ValueError:
        numbers = []
    if len(numbers) not in (12, 16) or not all(map(math.isfinite, numbers)):
        raise ToolError("The matrix needs 12 or 16 numbers")
    if len(numbers) == 16 and numbers[12:] != [0, 0, 0, 1]:
        raise ToolError("The last row of the matrix has to be 0, 0, 0, 1")
    change = np.eye(4)
    change[:3] = np.reshape(numbers[:12], (3, 4))
    stretch = np.linalg.svd(change[:3, :3], compute_uv=False)
    if stretch.min() <= 1e-12 * min(1, stretch.max()):
        raise ToolError("The matrix would press all points into a plane")
    return change


# --- joining


@tools.tool(
    "merge_point_clouds",
    "Merge point clouds",
    inputs=[
        Port("clouds", "point_cloud", many=True, help="LAS or LAZ files, in order")
    ],
    outputs=[RESULT],
    params=[
        Param(
            "number_files",
            "boolean",
            False,
            help='Write to the extra field "file_number" which file a point is from,'
            " from 1",
        )
    ],
)
def merge_point_clouds(
    context: RunContext, clouds: list[File], number_files: bool
) -> File:
    """Join several point clouds to one file.

    The result has the coordinate system of the first file; others are converted to it.
    It has all fields that any of the files has; points without one get 0. Points that
    are in several files are kept several times.
    """
    if len(clouds) < 2:
        raise ToolError("Choose at least two point clouds")
    opened = [pc.open_cloud(file) for file in clouds]
    first = opened[0]
    if any((c.crs is None) != (first.crs is None) for c in opened):
        missing = next(c.name for c in opened if c.crs is None)
        raise ToolError(
            f"{missing} does not say which coordinate system it has, but others do;"
            ' give it one with "Convert point cloud"'
        )
    if first.crs is None:
        context.log(
            "The files do not say which coordinate system they have; it is taken as the"
            " same",
            "warning",
        )
    moves = [_to_first(context, first, cloud) for cloud in opened]
    if len({c.gps_weeks for c in opened if "gps_time" in c.fields}) > 1:
        context.log(
            "The files have two kinds of GPS time; convert them first if you need the"
            " times",
            "warning",
        )
    low, high = _common_bounds(context, opened, moves)
    scales = np.min([c.scales for c in opened], axis=0)
    scales, offsets = pc.scaling_for(low, high, scales, first)
    model = dataclasses.replace(first, format=_common_format(opened))
    extra = [pc.Extra("file_number", "u2", "Number of the file")] * number_files
    total = sum(c.count for c in opened) or 1
    done = 0
    with pc.create(
        Workspace.of(context),
        model,
        pc.title(first, "merged"),
        extra=extra,
        scales=scales,
        offsets=offsets,
    ) as output:
        for number, (cloud, move) in enumerate(zip(opened, moves, strict=True), 1):
            share = cloud.count / total
            span = (0.3 + 0.7 * done, 0.3 + 0.7 * min(1.0, done + share))
            for points in cloud.chunks(context, *span):
                values: dict[str, Any] = {} if move is None else move(points)
                if number_files:
                    values["file_number"] = number
                output.write(points, **values)
            done = min(1.0, done + share)
    context.log(f"{output.count:,} points from {len(opened)} files")
    return output.file


Move = Callable[[Points], dict[str, Any]]


def _to_first(context: RunContext, first: Cloud, cloud: Cloud) -> Move | None:
    """Return how to convert a cloud to the system of the first; ``None`` if equal."""
    if first.crs is None or cloud.crs is None:
        return None
    units = [
        c.height_unit or pc.length_unit(pc.horizontal(c.system)) for c in (first, cloud)
    ]
    factor = units[1] / units[0]
    same = first.crs == cloud.crs
    if same and abs(factor - 1) < 1e-9:
        return None
    convert = pc.converter(cloud.crs, first.crs)
    context.log(f"{cloud.name} is converted to the system of {first.name}")

    def move(points: Points) -> dict[str, Any]:
        values = {}
        if not same:
            x, y = convert(points["x"], points["y"])
            if not (np.isfinite(x).all() and np.isfinite(y).all()):
                raise ToolError(
                    f"{cloud.name} is outside of the area of the system of {first.name}"
                )
            values = {"x": x, "y": y}
        if abs(factor - 1) >= 1e-9:
            values["z"] = points["z"] * factor
        return values

    return move


def _common_bounds(
    context: RunContext, clouds: Sequence[Cloud], moves: Sequence[Move | None]
) -> pc.Bounds:
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for cloud, move in zip(clouds, moves, strict=True):
        for points in cloud.chunks(context, 0, 0):
            values = {} if move is None else move(points)
            for axis, name in enumerate("xyz"):
                found = values[name] if name in values else points[name]
                low[axis] = min(low[axis], found.min())
                high[axis] = max(high[axis], found.max())
    if np.isinf(low).any():
        return np.zeros(3), np.zeros(3)
    return low, high


def _common_format(clouds: Sequence[Cloud]) -> laspy.PointFormat:
    """Return a point format that holds the fields of all clouds."""
    names = {name for cloud in clouds for name in cloud.fields}
    colours, times = "red" in names, "gps_time" in names
    if any(cloud.number >= 6 for cloud in clouds):
        number = 8 if "nir" in names else 7 if colours else 6
    else:
        number = 2 * colours + times
    format_ = laspy.PointFormat(number)
    extras: dict[str, list[Any]] = {}
    for cloud in clouds:
        for dimension in cloud.format.extra_dimensions:
            extras.setdefault(dimension.name, []).append(dimension)
    for name, found in extras.items():
        first = found[0]
        kinds = {(d.num_elements, d.type_str(), d.is_scaled) for d in found}
        if len(kinds) == 1 and not (first.is_scaled and _other_scales(found)):
            format_.add_extra_dimension(pc.copied(first))
            continue
        if any(d.num_elements != 1 for d in found):
            raise ToolError(f'The field "{name}" is not the same in all files')
        whole = np.result_type(*(d.type_str() for d in found if not d.is_scaled), "u1")
        kind = "f8" if any(d.is_scaled for d in found) else whole.str[1:]
        format_.add_extra_dimension(
            laspy.ExtraBytesParams(name, kind, first.description)
        )
    return format_


def _other_scales(found: Sequence[Any]) -> bool:
    scales = {(tuple(d.scales), tuple(d.offsets)) for d in found}
    return len(scales) > 1


# --- dividing


def divided(
    context: RunContext,
    cloud: Cloud,
    names: Sequence[str],
    number_of: Callable[[Points], Numbers],
    start: float,
) -> list[File]:
    """Write each point to one of several files.

    Args:
        context: The run.
        cloud: The input.
        names: What to add to the name of each file.
        number_of: Returns the number of the file for each point; -1 for none.
        start: Progress before writing.
    """
    ws = Workspace.of(context)
    with contextlib.ExitStack() as stack:
        outputs = [
            stack.enter_context(pc.create(ws, cloud, pc.title(cloud, name)))
            for name in names
        ]
        for points in cloud.chunks(context, start):
            numbers = number_of(points)
            for number in np.unique(numbers[numbers >= 0]).tolist():
                outputs[number].write(points.take(numbers == number))
    return [output.file for output in outputs]


def _check_files(count: int, advice: str) -> None:
    if count > MOST_FILES:
        raise ToolError(
            f"This would make {count:,} files; at most {MOST_FILES} are possible."
            f" {advice}"
        )


@tools.tool(
    "tile_point_cloud",
    "Tile point cloud",
    inputs=[CLOUD],
    outputs=[RESULTS],
    params=[
        Param("size", "number", 1000, minimum=0.001, help="Side of a tile in metres"),
        Param(
            "margin",
            "number",
            0,
            minimum=0,
            help="Metres; points this close to a tile are also in its file, so that"
            " other tools do not have edges there. At most half of the size",
        ),
    ],
)
def tile_point_cloud(
    context: RunContext, cloud: File, size: float, margin: float
) -> list[File]:
    """Divide a point cloud into square tiles, one file for each.

    The corners of the tiles are at multiples of the size, so tiles of several clouds
    in the same system fit together. The file names have the lower left corner. A point
    on a border belongs to the tile to the east or north. Clouds in degrees are divided
    in the UTM zone in their middle, but keep their coordinates.
    """
    if margin > size / 2:
        raise ToolError("The margin can be at most half of the size")
    found = pc.open_cloud(cloud)
    frame = pc.frame_of(found, context, pc.bounds_of(found, context))
    side, reach = size / frame.unit, margin / frame.unit

    def tiles_of(points: Points) -> list[Numbers]:
        """Return the tiles of each point; the first one is its own."""
        x, y = frame.place(points["x"], points["y"])
        own = np.column_stack([cell_numbers(x, side), cell_numbers(y, side)])
        result = [own]
        if reach:
            for dx in (-reach, 0, reach):
                for dy in (-reach, 0, reach):
                    if dx or dy:
                        other = np.column_stack(
                            [cell_numbers(x + dx, side), cell_numbers(y + dy, side)]
                        )
                        result.append(other)
        return result

    counts: dict[tuple[int, int], int] = {}
    for points in found.chunks(context, 0.05, 0.4):
        corners, amounts = np.unique(tiles_of(points)[0], axis=0, return_counts=True)
        for corner, amount in zip(corners.tolist(), amounts.tolist(), strict=True):
            key = (corner[0], corner[1])
            counts[key] = counts.get(key, 0) + amount
            _check_files(len(counts), "Choose a larger size")
    places = {corner: number for number, corner in enumerate(sorted(counts))}
    ws = Workspace.of(context)
    with contextlib.ExitStack() as stack:
        outputs = [
            stack.enter_context(
                pc.create(ws, found, pc.title(found, _corner(corner, side)))
            )
            for corner in places
        ]
        for points in found.chunks(context, 0.4):
            seen: list[Numbers] = []
            for tiles in tiles_of(points):
                new = np.ones(len(points), bool)
                for earlier in seen:
                    new &= (tiles != earlier).any(axis=1)
                seen.append(tiles)
                for corner in np.unique(tiles[new], axis=0).tolist():
                    number = places.get((corner[0], corner[1]))
                    if number is not None:
                        inside = new & (tiles == corner).all(axis=1)
                        outputs[number].write(points.take(inside))
    context.log(f"{len(outputs)} tiles")
    return [output.file for output in outputs]


def _corner(corner: tuple[int, int], side: float) -> str:
    return " ".join(f"{float(f'{number * side:.9g}'):.12g}" for number in corner)


@tools.tool(
    "split_by_point_count",
    "Split by point count",
    inputs=[CLOUD],
    outputs=[RESULTS],
    params=[
        Param(
            "most",
            "integer",
            1_000_000,
            minimum=1,
            help="Most points of a file",
        )
    ],
)
def split_by_point_count(context: RunContext, cloud: File, most: int) -> list[File]:
    """Divide a point cloud into compact blocks with about the same number of points.

    The cloud is cut in the middle across its longer side, with as many points on both
    sides, and so are the parts, until no part has more points than wanted. All files
    have the same number of points, or one more or less.
    """
    found = pc.open_cloud(cloud)
    count = -(-found.count // most)
    _check_files(count, "Allow more points in each file")
    data = pc.load(found, context, end=0.3)
    labels = np.empty(len(data), np.int64)
    _divide(np.column_stack([data.x, data.y]), np.arange(len(data)), 0, count, labels)
    return divided(
        context,
        found,
        [f"part {number}" for number in range(1, count + 1)],
        lambda points: labels[points.first : points.first + len(points)],
        0.4,
    )


def _divide(
    places: Numbers, members: Numbers, first: int, count: int, labels: Numbers
) -> None:
    """Give points the numbers of ``count`` parts of equal size."""
    if count == 1:
        labels[members] = first
        return
    inside = places[members]
    axis = int(np.argmax(np.ptp(inside, axis=0)))
    left = count // 2
    # So many points that the parts of both sides get as many, or one more.
    cut = len(members) * left // count
    order = np.lexsort((members, inside[:, 1 - axis], inside[:, axis]))
    _divide(places, members[order[:cut]], first, left, labels)
    _divide(places, members[order[cut:]], first + left, count - left, labels)


@tools.tool(
    "split_by_field_value",
    "Split by field value",
    inputs=[CLOUD],
    outputs=[RESULTS],
    params=[
        Param(
            "field",
            "field",
            "classification",
            help="Such as classification, point_source_id for flight lines, or an extra"
            " field",
        )
    ],
)
def split_by_field_value(context: RunContext, cloud: File, field: str) -> list[File]:
    """Make one file for each value of a field.

    The file names have the value, and the name of the class. Points whose value is no
    number are in a file of their own.
    """
    found = pc.open_cloud(cloud)
    found.require_points()
    used = found.field(field)
    values: set[float] = set()
    empty = False
    for points in found.chunks(context, 0, 0.4):
        numbers = np.unique(pc.field_values(points, used))
        empty |= bool(np.isnan(numbers).any())
        values |= set(numbers[~np.isnan(numbers)].tolist())
        _check_files(len(values) + empty, "Choose a field with fewer values")
    ordered = np.array(sorted(values))
    names = [f"{used.name} {value:.12g}" for value in ordered.tolist()]
    if used.name == "classification":
        names = [
            f"{int(value)} {pc.class_name(int(value))}" for value in ordered.tolist()
        ]
    names += [f"{used.name} without a value"] * empty

    def number_of(points: Points) -> Numbers:
        numbers = pc.field_values(points, used)
        missing = np.isnan(numbers)
        places = np.searchsorted(ordered, np.where(missing, 0, numbers))
        return np.where(missing, len(ordered), places)

    return divided(context, found, names, number_of, 0.4)


_RETURNS = ("first", "last", "intermediate", "only")


@tools.tool(
    "split_by_return",
    "Split by return",
    inputs=[CLOUD],
    outputs=[RESULTS],
    params=[
        Param(
            "single_returns",
            "choice",
            "own file",
            choices=("own file", "with the first", "with the last"),
            help="Where points go whose pulse came back only once",
        )
    ],
)
def split_by_return(
    context: RunContext, cloud: File, single_returns: str
) -> list[File]:
    """Make files with the first, the last and the points between them of each pulse.

    A laser pulse can come back several times: first from a tree top, last from the
    ground. A file is only made if it has points. Points whose return numbers make no
    sense, such as 0, go where they fit best.
    """
    found = pc.open_cloud(cloud)
    found.require_points()
    single = {"own file": 3, "with the first": 0, "with the last": 1}[single_returns]

    def kinds(points: Points) -> Numbers:
        number, of = points["return_number"], points["number_of_returns"]
        return np.select([of <= 1, number <= 1, number >= of], [single, 0, 1], 2)

    counts = np.zeros(4, np.int64)
    for points in found.chunks(context, 0, 0.4):
        counts += np.bincount(kinds(points), minlength=4)
    used = np.flatnonzero(counts)
    places = np.full(4, -1)
    places[used] = np.arange(len(used))
    names = [f"{_RETURNS[kind]} returns" for kind in used]
    return divided(context, found, names, lambda points: places[kinds(points)], 0.4)


# --- times

WEEKS, ADJUSTED = "seconds of the week", "adjusted standard time"


@tools.tool(
    "convert_gps_time",
    "Convert GPS time",
    inputs=[CLOUD],
    outputs=[RESULT],
    params=[
        Param("to", "choice", ADJUSTED, choices=(ADJUSTED, WEEKS), help="New kind"),
        Param(
            "date",
            "text",
            "",
            help="A day in the week of the flight, such as 2026-05-01; only needed to"
            " convert from seconds of the week",
        ),
        Param(
            "source",
            "choice",
            "as the file says",
            choices=("as the file says", ADJUSTED, WEEKS),
            help="Change it if the file is wrong about its times",
        ),
    ],
)
def convert_gps_time(
    context: RunContext, cloud: File, to: str, date: str, source: str
) -> File:
    """Convert the times of the points between the two kinds of the LAS format.

    Seconds of the week start again at 0 every Sunday at midnight, GPS time. Adjusted
    standard time counts the seconds since 6 January 1980, less 1,000,000,000. GPS time
    has no leap seconds, so it is not the same as UTC.
    """
    found = pc.open_cloud(cloud)
    if "gps_time" not in found.fields:
        raise ToolError(f"{found.name} has no GPS times")
    old = {"as the file says": WEEKS if found.gps_weeks else ADJUSTED}.get(
        source, source
    )
    shift = 0.0
    if old == WEEKS and to == ADJUSTED:
        shift = _week_start(date) - _ADJUSTED
    elif old == to:
        context.log("The times are of this kind already", "warning")
    elif found.count:
        # One week for the whole file, so that times stay in order over midnight.
        first = min(
            float(np.nanmin(np.append(points["gps_time"], np.nan)))
            if np.isfinite(points["gps_time"]).any()
            else math.inf
            for points in found.chunks(context, 0, 0.4)
        )
        if not math.isfinite(first) or abs(first) > 1e12:
            raise ToolError("The times in the file are not valid")
        shift = -math.floor((first + _ADJUSTED) / _WEEK) * _WEEK + _ADJUSTED
    with pc.create(
        Workspace.of(context),
        found,
        pc.title(found, "with other times"),
        gps_weeks=to == WEEKS,
    ) as output:
        for points in found.chunks(context, 0.4):
            output.write(points, gps_time=points["gps_time"] + shift)
    return output.file


def _week_start(date: str) -> int:
    """Return the GPS time of the start of a week."""
    if not date.strip():
        raise ToolError("Seconds of the week need a date in the week of the flight")
    try:
        day = datetime.date.fromisoformat(date.strip())
    except ValueError:
        raise ToolError(f'"{date[:30]}" is not a date such as 2026-05-01') from None
    days = (day - _GPS_START).days
    if days < 0:
        raise ToolError("GPS time starts on 6 January 1980")
    return days // 7 * _WEEK
