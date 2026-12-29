"""Projections: move data to another coordinate system, or correct a wrong one.

Finding a suitable system is in ``projection_search``.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import psycopg
import pyproj
import rasterio
import rasterio.warp
from psycopg import sql
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.enums import ColorInterp
from rasterio.errors import RasterioError

from mapviewer.context import RunContext
from mapviewer.data import Raster, Table, Vector
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library import _systems as s
from mapviewer.library._fields import RESULT as SAME
from mapviewer.library._fields import ROWS, check_name
from mapviewer.library._raster import (
    Grid,
    crs_name,
    keep_layout,
    metres_per_unit,
    named,
    open_raster,
    read_crs,
    stage,
    write,
)
from mapviewer.library._raster_math import Cells, Window
from mapviewer.library._shapes import LAYER, RESULT, numeric_field, srid_of, transformed
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

RASTER = Port("raster", "raster", help="Raster to process")
RASTER_RESULT = Port("result", "raster")

_MOST_CELLS = 4_000_000_000
_ROWS = 100_000
"""Rows of a table that are converted at once."""


# --- vector layers


def _count_misfits(ws: Workspace, layer: Vector, srid: int, *, move: bool) -> int:
    """Count the features whose coordinates a system can not show.

    They are converted to degrees and back, or to the system and from there to
    degrees. Only the latitude, or north coordinate, is compared, because the other
    one may start again at the 180th meridian.

    Args:
        ws: Where the layer is.
        layer: The layer.
        srid: The system.
        move: Move the features to the system. Otherwise their coordinates are
            taken as coordinates in it.

    Raises:
        ToolError: If the database can not even convert them.
    """
    geometry = sql.Identifier("a", "geom")
    if move:
        there = transformed(geometry, layer.srid, srid)
        first = transformed(geometry, layer.srid, 4326)
        second = transformed(there, srid, 4326)
        near = sql.Literal(0.01)
    else:
        there = transformed(
            sql.SQL("ST_SetSRID({}, {})").format(geometry, sql.Literal(srid)),
            srid,
            4326,
        )
        first = geometry
        second = transformed(there, 4326, srid)
        near = sql.SQL("(0.001 + 0.00001 * abs(ST_YMin(q.first)))")
    with ws.connection() as conn:
        row = conn.execute(
            sql.SQL(
                "SELECT count(*) FROM (SELECT {first} AS first, {there} AS there,"
                " {second} AS second FROM {layer} AS a"
                " WHERE NOT ST_IsEmpty(a.geom) OFFSET 0) AS q WHERE NOT ("
                "abs(ST_YMin(q.first) - ST_YMin(q.second)) < {near}"
                " AND abs(ST_YMax(q.first) - ST_YMax(q.second)) < {near}"
                " AND ST_XMin(q.there) > -{far} AND ST_YMin(q.there) > -{far}"
                " AND ST_XMax(q.there) < {far} AND ST_YMax(q.there) < {far})"
            ).format(
                first=first,
                there=there,
                second=second,
                layer=ws.relation(layer),
                near=near,
                far=sql.Literal(s.FARTHEST),
            ),
            {},
        ).fetchone()
    return row[0] if row else 0


def _is_projection_error(error: ToolError) -> bool:
    """Whether the database could not convert coordinates."""
    return isinstance(error.__cause__, psycopg.errors.InternalError_)


def _store(ws: Workspace, layer: Vector, srid: int, name: str, *, move: bool) -> Vector:
    """Store a layer in another system, with all its rows."""
    attributes, _ = ws.attributes(layer, "a")
    geometry: sql.Composable = sql.Identifier("a", "geom")
    if move:
        geometry = transformed(geometry, layer.srid, srid)
    return ws.create_vector(
        sql.SQL("SELECT a.fid, {} AS geom {} FROM {} AS a").format(
            geometry, attributes, ws.relation(layer)
        ),
        srid=srid,
        name=name,
        keep_empty=True,
    )


def _has_shapes(ws: Workspace, layer: Vector) -> bool:
    with ws.connection() as conn:
        row = conn.execute(
            sql.SQL(
                "SELECT EXISTS (SELECT 1 FROM {} AS a WHERE NOT ST_IsEmpty(a.geom))"
            ).format(ws.relation(layer))
        ).fetchone()
    return bool(row and row[0])


@tools.tool(
    "reproject_vector",
    "Reproject vector",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[Param("crs", "crs", help="Coordinate system of the result")],
)
def reproject_vector(context: RunContext, layer: Vector, crs: int | str) -> Vector:
    """Convert a layer to another coordinate system.

    The features stay at the same place on the earth, but get other coordinates. If
    they are at the wrong place now, use "Assign vector projection" instead.

    Only vertices are converted. Long straight lines can therefore pass at another
    place than before; use "Densify by interval" first if that matters. Heights and
    measures are kept. If the systems have different datums, the log says how
    accurate the conversion is; grid files for a higher accuracy are not downloaded.

    The tool stops if the system can not show some of the features. The log has a
    warning if the layer reaches out of the area that the system is made for.
    """
    ws = Workspace.of(context)
    srid = srid_of(ws, crs)
    target = s.system_of(ws, srid)
    name = f"{layer.name} EPSG {srid}"
    if srid == layer.srid:
        context.log(f"The layer is in EPSG:{srid} already", "warning")
        return _store(ws, layer, srid, name, move=False)
    if not _has_shapes(ws, layer):
        context.log("The layer has no features with a geometry", "warning")
        return _store(ws, layer, srid, name, move=True)
    source = s.system_of(ws, layer.srid)
    places = s.places_of(ws, layer)
    box = s.box_of(*s.to_degrees(source, places.xs, places.ys))
    problem = (
        f"can not be shown in EPSG:{srid} ({target.name}), which is made for"
        f" {s.area_text(target) or 'another area'}. Choose a system for the area of"
        ' the layer; "Best local projection" suggests some'
    )
    context.progress(0.1)
    try:
        misfits = _count_misfits(ws, layer, srid, move=True)
        if misfits:
            raise ToolError(f"{misfits} features {problem}")
        context.progress(0.4)
        result = _store(ws, layer, srid, name, move=True)
    except ToolError as error:
        if _is_projection_error(error):
            raise ToolError(f"Some features {problem} ({error})") from error
        raise
    if box is not None:
        s.tell_accuracy(context, source, target, box)
        s.tell_area(context, f"EPSG:{srid}", target, box)
    return result


@tools.tool(
    "assign_vector_projection",
    "Assign vector projection",
    inputs=[LAYER],
    outputs=[RESULT],
    params=[Param("crs", "crs", help="System that the coordinates are really in")],
)
def assign_vector_projection(
    context: RunContext, layer: Vector, crs: int | str
) -> Vector:
    """Correct the coordinate system of a layer that is at the wrong place.

    The coordinates stay as they are; only the system that is written down for them
    changes, so the layer moves on the map. The log says where it is then. To
    convert a layer that is at the right place, use "Reproject vector".

    If you do not know the system, "Find projection" can help. The tool stops if the
    system can not have such coordinates.
    """
    ws = Workspace.of(context)
    srid = srid_of(ws, crs)
    system = s.system_of(ws, srid)
    name = f"{layer.name} EPSG {srid}"
    if srid == layer.srid:
        context.log(f"EPSG:{srid} is the system of the layer already", "warning")
    if not _has_shapes(ws, layer):
        context.log("The layer has no features with a geometry", "warning")
        return _store(ws, layer, srid, name, move=False)
    problem = (
        f"coordinates that EPSG:{srid} ({system.name}) can not have, so this is not"
        ' the system of the layer; "Find projection" can help'
    )
    places = s.places_of(ws, layer)
    lon, lat = s.to_degrees(system, places.xs, places.ys)
    box = s.box_of(lon, lat)
    if box is None or (system.is_geographic and np.isnan(lat).any()):
        raise ToolError(f"The features have {problem}")
    try:
        misfits = _count_misfits(ws, layer, srid, move=False)
        if misfits:
            raise ToolError(f"{misfits} features have {problem}")
        context.progress(0.4)
        result = _store(ws, layer, srid, name, move=False)
    except ToolError as error:
        if _is_projection_error(error):
            raise ToolError(f"Some features have {problem} ({error})") from error
        raise
    context.log(f"The layer is now at {box}")
    s.tell_area(context, f"EPSG:{srid}", system, box)
    return result


# --- rasters


def _system(crs: CRS) -> pyproj.CRS:
    """Return the definition of a raster's system.

    Raises:
        ToolError: If it is not for maps.
    """
    code = crs.to_epsg()
    return s.read_system(code or crs.to_wkt())


def _points(
    bounds: tuple[float, float, float, float], across: int, up: int
) -> tuple[Cells, Cells]:
    """Return points at regular distances in a rectangle, also on its edges."""
    west, south, east, north = bounds
    xs, ys = np.meshgrid(
        np.linspace(west, east, across + 1), np.linspace(south, north, up + 1)
    )
    return xs.ravel(), ys.ravel()


def _default_grid(
    old: Grid, crs: CRS, bounds: tuple[float, float, float, float]
) -> Grid | None:
    """Return a grid with cells of about the same size, if there can be one."""
    west, south, east, north = bounds
    dx, dy = old.size
    try:
        transform, width, height = rasterio.warp.calculate_default_transform(
            old.crs,
            crs,
            max(1, round((east - west) / dx)),
            max(1, round((north - south) / dy)),
            west,
            south,
            east,
            north,
        )
    except (RasterioError, ValueError, OverflowError):
        return None
    if not width or not height or not all(map(math.isfinite, transform)):
        return None
    grid = Grid(crs, transform, int(width), int(height))
    # A projection stretches places far out of its area without end.
    before = math.prod(metres_per_unit(old)) * dx * dy
    after = math.prod(metres_per_unit(grid)) * math.prod(grid.size)
    if math.isfinite(before) and not after <= 16 * before:
        return None
    return grid


def _fitting_grid(context: RunContext, old: Grid, crs: CRS) -> Grid:
    """Return the cells of a raster in another system.

    A raster that reaches much too far for the system is cut to its area.
    """
    source, target = _system(old.crs), _system(crs)
    name = crs_name(crs)
    lon, lat = s.to_degrees(source, *_points(old.bounds, 20, 20))
    box = s.box_of(lon, lat)
    if box is None:
        raise ToolError(
            "The raster is not at a place on the earth, so its coordinate system is"
            ' wrong; correct it with "Assign raster projection"'
        )
    moved, _ = s.move(source, target, *_points(old.bounds, 20, 20))
    grid = _default_grid(old, crs, old.bounds)
    if grid is None or (np.isnan(moved) & np.isfinite(lat)).any():
        xs, ys = _points(old.bounds, min(old.width, 1000), min(old.height, 1000))
        moved, _ = s.move(source, target, xs, ys)
        inside = np.isfinite(moved) & s.in_area(target, *s.to_degrees(source, xs, ys))
        grid = None
        if inside.any():
            west, east = float(xs[inside].min()), float(xs[inside].max())
            south, north = float(ys[inside].min()), float(ys[inside].max())
            if west < east and south < north:
                grid = _default_grid(old, crs, (west, south, east, north))
        if grid is None and box.east > 180 and inside.any():
            raise ToolError(
                f"The raster crosses the 180th meridian, where maps in {name} are cut."
                " Choose a system for its area, or clip it to one side first"
            )
        if grid is None:
            raise ToolError(
                f"{name} ({target.name}) can not show the area of the raster; it is"
                f" made for {s.area_text(target) or 'another area'}"
            )
        context.log(
            f"The raster reaches too far for {name}, so it is cut to the area that"
            f" the system is made for ({s.area_text(target)})",
            "warning",
        )
    else:
        s.tell_area(context, name, target, box)
    s.tell_accuracy(context, source, target, box)
    return grid


def _with_cells(grid: Grid, size: float, metres: bool) -> Grid:
    """Return a grid for the same area with cells of another size."""
    dx = dy = size
    if metres:
        east, north = metres_per_unit(grid)
        dx, dy = size / east, size / north
    west, south, east, north = grid.bounds
    # As numbers, because cells may be so small that there are far too many.
    width, height = (east - west) / dx, (north - south) / dy
    if width * height > _MOST_CELLS:
        raise ToolError("The cells are too small: the result would be too large")
    return Grid(
        grid.crs,
        Affine(dx, 0, west, 0, -dy, north),
        max(1, math.ceil(width - 1e-6)),
        max(1, math.ceil(height - 1e-6)),
    )


@tools.tool(
    "reproject_raster",
    "Reproject raster",
    inputs=[RASTER],
    outputs=[RASTER_RESULT],
    params=[
        Param("crs", "crs", help="Coordinate system of the result"),
        Param(
            "method",
            "choice",
            "bilinear",
            choices=(
                "nearest",
                "bilinear",
                "cubic",
                "cubic_spline",
                "lanczos",
                "average",
                "mode",
            ),
            help="How new cells get their value: nearest or mode for classes, bilinear"
            " or cubic for heights and images, average for much larger cells",
        ),
        Param(
            "cell_size",
            "number",
            None,
            minimum=1e-9,
            help="Size of the new cells; about the same as before if left empty",
        ),
        Param(
            "cell_unit",
            "choice",
            "metres",
            choices=("metres", "units of the new system"),
            help="Unit of the cell size. The units of a system can be degrees or feet",
        ),
    ],
)
def reproject_raster(
    context: RunContext,
    raster: Raster,
    crs: int | str,
    method: str,
    cell_size: float | None,
    cell_unit: str,
) -> Raster:
    """Convert a raster to another coordinate system.

    The cells of the result lie at other places than those of the input, so their
    values are calculated from the cells around them. This loses some detail; do it
    only once, and start from the original. Corners that the input does not cover
    become empty. If the raster is at the wrong place now, use "Assign raster
    projection" instead.

    A cell size in metres is exact in the middle of the raster if the new system is in
    degrees or a Mercator projection. Rasters with a colour table are always read with
    the nearest cell, unless the method is mode. A raster that reaches much too far for
    the system, such as the whole world for a national one, is cut to the area of the
    system.
    """
    ws = Workspace.of(context)
    target = read_crs(crs)
    _system(target)
    with open_raster(raster) as reader:
        old = reader.grid
        paletted = reader.colormap is not None
    if paletted and method not in ("nearest", "mode"):
        context.log("The raster holds classes, so the nearest cell is used", "warning")
        method = "nearest"
    grid = old
    if target == old.crs:
        context.log(f"The raster is in {crs_name(target)} already", "warning")
    else:
        grid = _fitting_grid(context, old, target)
    if cell_size is not None:
        grid = _with_cells(grid, cell_size, cell_unit == "metres")
    if grid.cells > _MOST_CELLS:
        raise ToolError("The result would be too large; choose larger cells")
    dx, dy = grid.size
    context.log(
        f"{old.width} x {old.height} cells become {grid.width} x {grid.height},"
        f" each {dx:.6g} x {dy:.6g} in units of the new system"
    )
    source = raster
    if not grid.matches(old):
        source = _warped(context, raster, grid, method)
        context.progress(0.6)
    with open_raster(raster) as reader:
        is_image = reader.is_image
    with open_raster(source) as reader:
        reader.is_image = is_image  # the band that marks empty cells is not one
        layout = keep_layout([reader], context, gaps=False)

        def part(window: Window) -> tuple[Cells, Cells]:
            return reader.raw(window)

        return write(
            ws,
            context,
            reader.grid,
            layout,
            part,
            name=named(raster, crs_name(target).replace(":", " ")),
            start=0.6,
        )


def _warped(context: RunContext, raster: Raster, grid: Grid, method: str) -> Raster:
    """Convert a raster to other cells, in a temporary file.

    ``gdalwarp`` is used because, unlike a warped view of the file, it can handle
    rasters in degrees that cross the 180th meridian.
    """
    ws = Workspace.of(context)
    with rasterio.open(raster.path) as dataset:
        marked = dataset.nodata is not None or ColorInterp.alpha in dataset.colorinterp
    path = ws.new_file(".tif")
    west, south, east, north = grid.bounds
    ws.run_program(
        [
            "gdalwarp",
            "-q",
            # Maps of the world do not fill a rectangle. Without this option, places
            # from the other side of the earth are repeated in its corners.
            "--config",
            "CHECK_WITH_INVERT_PROJ",
            "YES",
            "-t_srs",
            _definition(grid.crs),
            "-te",
            *(repr(float(value)) for value in (west, south, east, north)),
            "-ts",
            str(grid.width),
            str(grid.height),
            "-r",
            {"nearest": "near", "cubic_spline": "cubicspline"}.get(method, method),
            "-ovr",
            "NONE",
            *([] if marked else ["-dstalpha"]),
            "-of",
            "GTiff",
            "-co",
            "TILED=YES",
            "-co",
            "COMPRESS=DEFLATE",
            "-co",
            "ZLEVEL=1",
            "-co",
            "BIGTIFF=IF_SAFER",
            str(raster.path),
            str(path),
        ],
        context,
    )
    return Raster(path, raster.name)


def _definition(crs: CRS) -> str:
    """Return a system for a GDAL program."""
    code = crs.to_epsg()
    return f"EPSG:{code}" if code else crs.to_wkt()


@tools.tool(
    "assign_raster_projection",
    "Assign raster projection",
    inputs=[RASTER],
    outputs=[RASTER_RESULT],
    params=[Param("crs", "crs", help="System that the coordinates are really in")],
)
def assign_raster_projection(
    context: RunContext, raster: Raster, crs: int | str
) -> Raster:
    """Correct the coordinate system of a raster that is at the wrong place.

    Cells and coordinates stay as they are; only the system that is written down for
    them changes, so the raster moves on the map. The log says where it is then. The
    raster may also have no system yet. To convert a raster that is at the right
    place, use "Reproject raster".
    """
    ws = Workspace.of(context)
    target = read_crs(crs)
    system = _system(target)
    name = crs_name(target)
    try:
        with rasterio.open(raster.path) as dataset:
            t, old = dataset.transform, dataset.crs
            columns, rows = _points((0, 0, dataset.width, dataset.height), 20, 20)
    except RasterioError as exc:
        raise ToolError(f"The raster cannot be read: {exc}") from exc
    if old == target:
        context.log(f"{name} is the system of the raster already", "warning")
    lon, lat = s.to_degrees(
        system,
        t.a * columns + t.b * rows + t.c,
        t.d * columns + t.e * rows + t.f,
    )
    box = s.box_of(lon, lat)
    # Corners may be off the earth in some projections, and half a cell beyond a pole.
    if box is None or (system.is_geographic and np.isnan(lat).mean() > 0.2):
        raise ToolError(
            f"The raster has coordinates that {name} ({system.name}) can not have, so"
            " this is not its system"
        )
    path = ws.new_file(".tif")
    ws.run_program(
        [
            "gdal_translate",
            "-q",
            "-of",
            "GTiff",
            "-co",
            "TILED=YES",
            "-co",
            "COMPRESS=DEFLATE",
            "-co",
            "BIGTIFF=IF_SAFER",
            "-a_srs",
            _definition(target),
            str(raster.path),
            str(path),
        ],
        context,
    )
    context.log(f"The raster is now at {box}")
    s.tell_area(context, name, system, box)
    return Raster(path, named(raster, name.replace(":", " ")))


# --- tables


@dataclasses.dataclass(slots=True)
class _Converted:
    """Rows of a table with their new coordinates."""

    fids: list[Cells]
    xs: list[Cells]
    ys: list[Cells]
    numbers: int = 0
    misfits: int = 0


def _convert_rows(
    context: RunContext,
    ws: Workspace,
    rows: Table,
    x: sql.Composable,
    y: sql.Composable,
    systems: tuple[pyproj.CRS, pyproj.CRS],
) -> tuple[_Converted, s.Box | None]:
    """Convert the coordinates of all rows that have them."""
    source, target = systems
    found = _Converted([], [], [])
    boxes: list[tuple[float, float]] = []
    last: int | None = None
    while True:
        context.check_cancelled()
        with ws.connection() as conn:
            part = conn.execute(
                sql.SQL(
                    "SELECT q.fid, q.x, q.y FROM (SELECT a.fid, {} AS x, {} AS y"
                    " FROM {} AS a {} ORDER BY a.fid LIMIT {}) AS q"
                ).format(
                    x,
                    y,
                    ws.relation(rows),
                    sql.SQL("")
                    if last is None
                    else sql.SQL("WHERE a.fid > {}").format(sql.Literal(last)),
                    sql.Literal(_ROWS),
                ),
                {},
            ).fetchall()
        if not part:
            break
        last = part[-1][0]
        full = [row for row in part if row[1] is not None and row[2] is not None]
        if not full:
            continue
        fids, xs, ys = (np.array(column) for column in zip(*full, strict=True))
        new_x, new_y = s.move(source, target, xs, ys)
        good = np.isfinite(new_x)
        found.numbers += len(full)
        found.misfits += int((~good).sum())
        found.fids.append(fids[good])
        found.xs.append(new_x[good])
        found.ys.append(new_y[good])
        if box := s.box_of(*s.to_degrees(source, xs[good], ys[good])):
            boxes += [(box.west, box.south), (box.east, box.north)]
    corners = np.array(boxes, float).reshape(-1, 2)
    return found, s.box_of(corners[:, 0], corners[:, 1])


@tools.tool(
    "transform_coordinate_table",
    "Transform coordinate table",
    inputs=[ROWS],
    outputs=[SAME],
    params=[
        Param("x_field", "field", help="Field with the easting or longitude"),
        Param("y_field", "field", help="Field with the northing or latitude"),
        Param(
            "from_crs",
            "crs",
            4326,
            help="System of these coordinates; EPSG:4326 is longitude and latitude",
        ),
        Param("to_crs", "crs", help="System of the new coordinates"),
        Param(
            "new_x_field",
            "text",
            "new_x",
            help="Name of the field to add for the easting or longitude",
        ),
        Param(
            "new_y_field",
            "text",
            "new_y",
            help="Name of the field to add for the northing or latitude",
        ),
    ],
)
def transform_coordinate_table(
    context: RunContext,
    rows: Table,
    x_field: str,
    y_field: str,
    from_crs: int | str,
    to_crs: int | str,
    new_x_field: str,
    new_y_field: str,
) -> Table:
    """Convert two fields with coordinates to two new fields in another system.

    X is always the easting or longitude and Y the northing or latitude, also for
    systems that are usually written the other way round. A decimal comma is
    understood, but not degrees with minutes and seconds.

    Rows without numbers, or with coordinates that do not fit the systems, get empty
    fields; the log has their number. Geometries of a layer are not used or changed.
    If the systems have different datums, the log says how accurate the conversion is.
    """
    ws = Workspace.of(context)
    source, target = s.read_system(from_crs), s.read_system(to_crs)
    names = [column.name for column in ws.columns(rows)]
    check_name(new_x_field, names)
    check_name(new_y_field, [*names, new_x_field])
    x = numeric_field(ws, rows, "a", x_field)
    y = numeric_field(ws, rows, "a", y_field)
    found, box = _convert_rows(context, ws, rows, x, y, (source, target))
    if found.numbers and found.misfits == found.numbers:
        raise ToolError(
            f"No row has coordinates that fit {source.name} and {target.name}; check"
            " the systems, and that X and Y are not swapped"
        )
    if found.misfits:
        context.log(
            f"{found.misfits} rows have coordinates that do not fit the systems; their"
            " new fields are empty",
            "warning",
        )
    if box is not None:
        s.tell_accuracy(context, source, target, box)
        s.tell_area(context, target.name, target, box)
    context.progress(0.6)
    converted, count = stage(
        ws,
        ["bigint", "double precision", "double precision"],
        (
            row
            for part in zip(found.fids, found.xs, found.ys, strict=True)
            for row in zip(*(column.tolist() for column in part), strict=True)
        ),
    )
    attributes, _ = ws.attributes(rows, "a")
    result = ws.create_like(
        rows,
        sql.SQL(
            "SELECT a.fid {} {}, c.c1 AS {}, c.c2 AS {} FROM {} AS a"
            " LEFT JOIN {} AS c ON c.c0 = a.fid"
        ).format(
            ws.geometry(rows, "a"),
            attributes,
            identifier(new_x_field),
            identifier(new_y_field),
            ws.relation(rows),
            converted,
        ),
        name=f"{rows.name} converted",
    )
    with ws.connection() as conn:
        row = conn.execute(
            sql.SQL("SELECT count(*) FROM {} AS a").format(ws.relation(rows))
        ).fetchone()
    missing = (row[0] if row else 0) - count - found.misfits
    if missing:
        context.log(
            f"{missing} rows have no numbers in these fields; their new fields are"
            " empty",
            "warning",
        )
    return result
