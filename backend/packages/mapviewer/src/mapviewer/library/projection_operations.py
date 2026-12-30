"""Projections: chosen ways to move coordinates to another system."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterator, Sequence
from typing import Any, LiteralString

import numpy as np
import pyproj
from psycopg import sql
from pyproj.exceptions import CRSError, ProjError
from pyproj.transformer import TransformerGroup

from mapviewer.context import RunContext
from mapviewer.data import File, Report, ReportTable, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _systems as s
from mapviewer.library._files import local_path
from mapviewer.library._raster_math import Cells
from mapviewer.library._shapes import (
    LAYER,
    RESULT,
    is_geographic,
    numeric_field,
    reshape,
    srid_of,
    total,
)
from mapviewer.library._shift_grids import read_grid
from mapviewer.library._vertices import Kind, Paths, change_parts, store_shapes, stream
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

TARGET = Param("crs", "crs", help="Coordinate system of the result")
Move = Callable[[Cells, Cells], tuple[Cells, Cells]]


def _moved_layer(
    context: RunContext, layer: Vector, srid: int, move: Move, reason: str
) -> Vector:
    """Store a layer with other coordinates; features without a geometry stay.

    Args:
        context: The run.
        layer: The layer.
        srid: Coordinate system of the result.
        move: Gets x and y, and returns new ones; NaN if that is not possible.
        reason: Why a feature cannot be moved, for the message.
    """
    ws = Workspace.of(context)
    bad: set[int] = set()

    def changed() -> Iterator[list[tuple[int, bytes, tuple[float | None, ...]]]]:
        for rows in stream(context, layer, layer.srid):
            result = []
            for fid, shape in rows:

                def change(kind: Kind, paths: Paths, fid: int = fid) -> Paths:
                    new = []
                    for path in paths:
                        x, y = move(path[:, 0], path[:, 1])
                        if not (np.isfinite(x).all() and np.isfinite(y).all()):
                            bad.add(fid)
                        new.append(np.column_stack([x, y, path[:, 2:]]))
                    return new

                moved = change_parts(shape, change)
                if moved is not None and fid not in bad:
                    result.append((fid, moved, ()))
            yield result

    shapes = store_shapes(context, changed())
    if bad:
        noun = "feature" if len(bad) == 1 else "features"
        raise ToolError(f"{len(bad)} {noun} {reason}")
    attributes, _ = ws.attributes(layer, "a")
    return ws.create_vector(
        sql.SQL(
            "SELECT a.fid, ST_SetSRID(s.shape, {}) AS geom {} FROM {} AS a"
            " LEFT JOIN {} AS s ON s.id = a.fid"
        ).format(sql.Literal(srid), attributes, ws.relation(layer), shapes),
        srid=srid,
        name=f"{layer.name} EPSG {srid}",
        context=context,
        keep_empty=True,
    )


def _check_place(
    context: RunContext,
    source: pyproj.CRS,
    target: pyproj.CRS,
    places: s.Places,
    move: Move,
    what: str,
) -> None:
    """Compare the new positions with those of the usual conversion.

    Raises:
        ToolError: If they are far away, so that something was mixed up.
    """
    usual = s.to_degrees(target, *s.move(source, target, places.xs, places.ys))
    found = s.to_degrees(target, *move(places.xs, places.ys))
    good = np.isfinite(usual[0]) & np.isfinite(found[0])
    if not good.any():
        return
    gaps = [
        s.distance((a, b), (c, d))
        for a, b, c, d in zip(
            *(v[good][:: max(1, good.sum() // 200)] for v in (*usual, *found)),
            strict=True,
        )
    ]
    gap = float(np.median(gaps))
    if gap > 1000:
        raise ToolError(
            f"{what} puts the features {gap / 1000:.4g} km away from where they should"
            " be in the chosen system; check both systems, and the direction"
        )
    context.log(f"Difference to the usual conversion: about {gap:.3g} m")


# --- a chosen operation

_TOKEN = re.compile(r"\+?[A-Za-z][\w-]*(=[\w.,+@-]*)?")
_FORBIDDEN = ("init", "file", "wktext")


def _safe_pipeline(text: str) -> str:
    """Return a PROJ operation that cannot open files or addresses.

    Raises:
        ToolError: If it has something else than plain numbers and names.
    """
    tokens = text.split()
    for token in tokens:
        name = token.lstrip("+").split("=")[0].lower()
        if not _TOKEN.fullmatch(token) or name in _FORBIDDEN or ".." in token:
            raise ToolError(f'"{token[:60]}" is not allowed in the operation')
    return " ".join(tokens)


def _steps(transformer: pyproj.Transformer) -> str:
    """Return the names of the changes of the datum, without projections."""
    names = [op.name for op in transformer.operations or () if " to " in op.name]
    names += [
        op.name for op in transformer.operations or () if op.name.startswith("Ballpark")
    ]
    return " + ".join(dict.fromkeys(names)) or "no change of the datum"


def _accuracy(transformer: pyproj.Transformer) -> str:
    if transformer.accuracy < 0:
        return "accuracy not known"
    return f"about {transformer.accuracy:g} m"


def _choose(
    context: RunContext,
    source: pyproj.CRS,
    target: pyproj.CRS,
    box: s.Box | None,
    operation: str,
) -> pyproj.Transformer:
    """Return the operation that the user typed, or the best one."""
    if "proj=" in operation:
        try:
            return pyproj.Transformer.from_pipeline(_safe_pipeline(operation))
        except (ProjError, CRSError):
            raise ToolError(
                "PROJ does not understand this operation, or a grid file that it needs"
                " is not installed"
            ) from None
    try:
        group = TransformerGroup(
            source,
            target,
            always_xy=True,
            area_of_interest=box.area() if box else None,
        )
    except (ProjError, CRSError):
        group = None
    found = list(group.transformers) if group else []
    if not found:
        raise ToolError(f"There is no way from {source.name} to {target.name}")
    for place, transformer in enumerate(found[:30], 1):
        context.log(f"{place}: {_steps(transformer)} ({_accuracy(transformer)})")
    if group and group.unavailable_operations:
        context.log(
            f"{len(group.unavailable_operations)} more need grid files that are not on"
            " this server"
        )
    if not operation:
        return found[0]
    if operation.isdecimal():
        if not 1 <= int(operation) <= len(found):
            raise ToolError(f"operation: there are only {len(found)}, see the log")
        return found[int(operation) - 1]
    wanted = operation.casefold()
    same = [t for t in found if wanted in _steps(t).casefold()]
    if not same:
        listed = "; ".join(_steps(t) for t in found[:10])
        raise ToolError(
            f'There is no operation "{operation[:60]}"; there are: {listed}'
        )
    return same[0]


@tools.tool(
    "transform_with_pipeline",
    "Transform with pipeline",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[
        TARGET,
        Param(
            "operation",
            "text",
            "",
            help="Its number or name in the list that the log shows, such as 2 or"
            " MGI 1901 to ETRS89 (2); or a PROJ text that starts with +proj=pipeline."
            " The first one of the list if empty",
        ),
    ],
)
def transform_with_pipeline(
    context: RunContext, layer: Vector, crs: int | str, operation: str
) -> Vector:
    """Convert a layer to another system in a chosen way.

    There are often several ways between two old and new systems, each with other
    numbers for the change of the datum, and they differ by some metres. "Reproject
    vector" takes the usual one. Use this tool if a rule or an office demands a certain
    one: run it once to see the list in the log, and then choose.

    - A PROJ text must work with x and y as they are in the layer, east or longitude
      first, and give those of the new system. Degrees need the step
      +proj=unitconvert +xy_in=deg +xy_out=rad. It cannot name files with a folder or
      web addresses.
    - The result is compared with the usual conversion. The tool stops if it is more
      than 1 km away.

    Heights and measures stay as they are.
    """
    ws = Workspace.of(context)
    srid = srid_of(ws, crs)
    source, target = s.system_of(ws, layer.srid), s.system_of(ws, srid)
    places = s.places_of(ws, layer)
    box = s.box_of(*s.to_degrees(source, places.xs, places.ys))
    transformer = _choose(context, source, target, box, operation.strip())
    context.log(f"Used: {transformer.definition}")

    def move(xs: Cells, ys: Cells) -> tuple[Cells, Cells]:
        x, y = transformer.transform(np.array(xs, float), np.array(ys, float))
        return np.asarray(x, float), np.asarray(y, float)

    _check_place(context, source, target, places, move, "The operation")
    return _moved_layer(
        context, layer, srid, move, "cannot be converted with this operation"
    )


# --- a grid file


@tools.tool(
    "grid_shift_transformation",
    "Grid shift transformation",
    inputs=[
        LAYER,
        Port("grid", "file", help="Grid file in the format NTv2 (.gsb)"),
    ],
    outputs=[RESULT],
    params=[
        TARGET,
        Param(
            "direction",
            "choice",
            "as in the file",
            choices=("as in the file", "backwards"),
            help="The file leads from one datum, mostly the old one, to another; the"
            " log shows their names. Choose backwards for a layer in the other one",
        ),
    ],
)
def grid_shift_transformation(
    context: RunContext, layer: Vector, grid: File, crs: int | str, direction: str
) -> Vector:
    """Convert a layer to another system with the grid file of a country.

    Offices for maps publish such files. They hold the shift between the old and the
    new datum for many places, and are accurate to some centimetres or decimetres, while
    the usual conversion is off by a metre or more.

    First the coordinates are turned into degrees in the datum of the layer, then they
    are shifted, and then projected to the new system. The datum of the layer and that
    of the new system must be those of the file: the tool can not check this, but it
    stops if the result is more than 1 km away from the usual conversion, or if a
    feature lies outside of the grid.
    """
    ws = Workspace.of(context)
    shifts = read_grid(local_path(grid, (".gsb",)))
    srid = srid_of(ws, crs)
    source, target = s.system_of(ws, layer.srid), s.system_of(ws, srid)
    names = [shifts.source or "?", shifts.target or "?"]
    change = shifts.forward
    if direction == "backwards":
        change, names = shifts.backward, names[::-1]
    context.log(f"From {names[0]} to {names[1]}")
    before, after = pyproj.CRS(source.geodetic_crs), pyproj.CRS(target.geodetic_crs)
    first, last = s.degrees_per_unit(before), s.degrees_per_unit(after)

    def move(xs: Cells, ys: Cells) -> tuple[Cells, Cells]:
        lon, lat = s.move(source, before, xs, ys)
        lon, lat = change(lon * first, lat * first)
        good = np.isfinite(lon) & np.isfinite(lat)
        x, y = np.full(len(lon), np.nan), np.full(len(lon), np.nan)
        x[good], y[good] = s.move(after, target, lon[good] / last, lat[good] / last)
        return x, y

    _check_place(context, source, target, s.places_of(ws, layer), move, "The grid file")
    return _moved_layer(
        context, layer, srid, move, "lie outside of the grid or of the new system"
    )


# --- control points

_SHIFT, _SIMILAR, _AFFINE = "shift", "shift, rotation and scale", "affine"
_LEAST = {_SHIFT: 1, _SIMILAR: 2, _AFFINE: 3}


def _solve(method: str, old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Return the matrix for centred coordinates with the smallest squared errors.

    Raises:
        ToolError: If the points do not suffice.
    """
    if method == _SHIFT:
        return np.eye(2)
    size = float(np.abs(old).max())
    if size == 0:
        raise ToolError("All control points are at the same place")
    if method == _AFFINE:
        if np.linalg.matrix_rank(old / size, tol=1e-6) < 2:
            raise ToolError(
                "The control points lie on one line; add one beside it, or choose"
                f' "{_SIMILAR}"'
            )
        return np.linalg.lstsq(old / size, new, rcond=None)[0].T / size
    x, y = old.T
    u, v = new.T
    total = float((old**2).sum())
    a = float(x @ u + y @ v) / total
    b = float(x @ v - y @ u) / total
    if math.hypot(a, b) == 0:
        raise ToolError("All control points have the same new place")
    return np.array([[a, -b], [b, a]])


@tools.tool(
    "fit_coordinates_to_control_points",
    "Fit coordinates to control points",
    inputs=[
        LAYER,
        Port(
            "points",
            "table",
            help="One row for each point: its place in the layer, and its true place",
        ),
    ],
    outputs=[RESULT, Port("errors", "report")],
    params=[
        Param("x_field", "field", help="Field of the points: x as in the layer"),
        Param("y_field", "field", help="Field of the points: y as in the layer"),
        Param("to_x_field", "field", help="Field of the points: the true x"),
        Param("to_y_field", "field", help="Field of the points: the true y"),
        Param(
            "method",
            "choice",
            _SIMILAR,
            choices=tuple(_LEAST),
            help="Shift needs one point; with rotation and one scale (Helmert) two; an"
            " affine fit, which can also stretch and slant the layer, three",
        ),
        Param(
            "crs",
            "crs",
            None,
            help="Coordinate system of the true places; that of the layer if empty",
        ),
    ],
)
def fit_coordinates_to_control_points(
    context: RunContext,
    layer: Vector,
    points: Table,
    x_field: str,
    y_field: str,
    to_x_field: str,
    to_y_field: str,
    method: str,
    crs: int | str | None,
) -> dict[str, Any]:
    """Move a drawing or an old survey to its true place with known points.

    For layers in local coordinates, or that are a little off. If there are more points
    than the method needs, the result is the one with the smallest squared errors, and
    the report tells how far each point is off. A large error at one point is often a
    typing mistake. Without more points there are no errors to see, so give at least two
    more than needed.

    Heights and measures stay as they are. The layer and the true places have to be in
    metres or another length: rotations do not work in degrees.
    """
    ws = Workspace.of(context)
    srid = layer.srid if crs is None else srid_of(ws, crs)
    for code in {layer.srid, srid}:
        if is_geographic(ws, code):
            raise ToolError(
                "This does not work in degrees; choose systems in metres, and convert"
                ' the layer with "Reproject vector" first'
            )
    columns = [
        numeric_field(ws, points, "p", field)
        for field in (x_field, y_field, to_x_field, to_y_field)
    ]
    with ws.connection() as conn:
        rows = conn.execute(
            sql.SQL("SELECT p.fid, {} FROM {} AS p ORDER BY p.fid LIMIT 100001").format(
                sql.SQL(", ").join(columns), ws.relation(points)
            ),
            {},
        ).fetchall()
    if len(rows) > 100_000:
        raise ToolError("There can be at most 100,000 control points")
    used = [row for row in rows if None not in row]
    if len(used) < len(rows):
        context.log(
            f"{len(rows) - len(used)} points without all four numbers are left out",
            "warning",
        )
    if len(used) < _LEAST[method]:
        raise ToolError(
            f'"{method}" needs at least {_LEAST[method]} control points; there are'
            f" {len(used)}"
        )
    data = np.array([row[1:] for row in used], float)
    if float(np.abs(data).max()) > s.FARTHEST:
        raise ToolError("The control points have coordinates that are too large")
    old, new = data[:, :2], data[:, 2:]
    from_, to = old.mean(axis=0), new.mean(axis=0)
    matrix = _solve(method, old - from_, new - to)
    if abs(float(np.linalg.det(matrix))) < 1e-12:
        raise ToolError("The new places lie on one line, so the layer would be flat")
    a, b, d, e = (float(v) for v in matrix.ravel())
    shift = to - matrix @ from_
    offsets = (old - from_) @ matrix.T + to - new
    lengths = np.hypot(*offsets.T)
    free = 2 * len(used) - 2 * _LEAST[method]
    values: dict[str, Any] = {
        "Control points": len(used),
        "Mean error (root mean square)": float(np.sqrt((lengths**2).mean())),
        "Largest error": float(lengths.max()),
    }
    if free:
        values["Standard deviation of a coordinate"] = float(
            math.sqrt(float((offsets**2).sum()) / free)
        )
    else:
        context.log(
            "There are only as many points as needed, so the errors are not known",
            "warning",
        )
    if method == _SIMILAR:
        values["Scale"] = math.hypot(a, d)
        values["Rotation (degrees, counterclockwise)"] = math.degrees(math.atan2(d, a))
    values |= {
        "New x": f"{a:.12g} * x + {b:.12g} * y + {shift[0]:.12g}",
        "New y": f"{d:.12g} * x + {e:.12g} * y + {shift[1]:.12g}",
    }
    order: Sequence[int] = np.argsort(-lengths, kind="stable")[:1000].tolist()
    report = Report(
        values=values,
        tables=[
            ReportTable(
                "Errors, the largest first",
                ["Row", "Error in x", "Error in y", "Distance"],
                [
                    [used[i][0], *map(float, offsets[i]), float(lengths[i])]
                    for i in order
                ],
            )
        ],
    )
    # Around the middle, so that large coordinates do not cost digits.
    result = reshape(
        context,
        layer,
        "fitted",
        "ST_Translate(ST_Affine(ST_Translate({g}, {left}, {down}),"
        " {a}, {b}, {d}, {e}, 0, 0), {x}, {y})",
        left=-float(from_[0]),
        down=-float(from_[1]),
        a=a,
        b=b,
        d=d,
        e=e,
        x=float(to[0]),
        y=float(to[1]),
    )
    if srid != layer.srid:
        attributes, _ = ws.attributes(result, "a")
        result = ws.create_vector(
            sql.SQL(
                "SELECT a.fid, ST_SetSRID(a.geom, {}) AS geom {} FROM {} AS a"
            ).format(sql.Literal(srid), attributes, ws.relation(result)),
            srid=srid,
            name=result.name,
        )
    return {"result": result, "errors": report}


# --- the 180th meridian


def _jumps(shape: LiteralString) -> LiteralString:
    """Return the test for a segment that is longer than 180 degrees."""
    return (
        "(SELECT coalesce(max(ST_XMax(s.geom) - ST_XMin(s.geom)), 0) > 180"  # noqa: S608
        " FROM ST_Dump(" + shape + ") AS d CROSS JOIN LATERAL ST_DumpSegments("
        "CASE WHEN ST_Dimension(d.geom) > 0 THEN d.geom END) AS s)"
    )


@tools.tool(
    "split_at_antimeridian",
    "Split at antimeridian",
    inputs=[Port("layer", "vector", help="Layer in degrees")],
    outputs=[RESULT],
)
def split_at_antimeridian(context: RunContext, layer: Vector) -> Vector:
    """Cut lines and polygons where they cross the 180th meridian (date line).

    A line from Fiji at 179 to Samoa at -172 degrees is drawn around the whole world on
    many maps. After the cut, it has two parts: one ends at 180, and the other starts at
    -180. GeoJSON demands this too.

    A segment that is longer than 180 degrees is taken for one that goes the short way
    across the meridian. Longitudes above 180 or below -180 are moved into the usual
    range, and cut there too. Shapes around a pole cannot be cut like this; they stay as
    they are, and the log counts them.
    """
    ws = Workspace.of(context)
    if not is_geographic(ws, layer.srid):
        raise ToolError("The layer is not in degrees")
    joins: LiteralString = (
        "CROSS JOIN LATERAL (SELECT CASE WHEN " + _jumps("{g}") + " THEN"
        " ST_ShiftLongitude({g}) ELSE {g} END AS geom) AS m"
        " CROSS JOIN LATERAL (SELECT CASE WHEN " + _jumps("m.geom") + " THEN {g}"
        " WHEN ST_XMin(m.geom) >= -180 AND ST_XMax(m.geom) <= 180 THEN m.geom"
        " ELSE ST_CollectionHomogenize("
        "ST_WrapX(ST_WrapX(m.geom, -180, 360), 180, -360))"
        " END AS geom) AS w"
    )
    result = reshape(context, layer, "split", "w.geom", joins=joins)
    left = total(ws, result, layer.srid, _jumps("{g}") + "::integer")
    if left:
        context.log(f"{left:.0f} features go around a pole and were not cut", "warning")
    return result
