"""Projections: what a coordinate system is, and how much it distorts."""

from __future__ import annotations

import json
import math
import warnings
from typing import Any

import numpy as np
import pyproj
import rasterio
from pyproj.enums import WktVersion
from pyproj.exceptions import CRSError, ProjError
from rasterio import Affine
from rasterio.errors import RasterioError

from mapviewer.context import RunContext
from mapviewer.data import File, Raster, Report, ReportTable, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _systems as s
from mapviewer.library._exports import file_stem
from mapviewer.library._fields import REPORT
from mapviewer.library._raster import Grid, Layout, read_crs, write
from mapviewer.library._raster_math import Cells, Window
from mapviewer.library._shapes import LAYER
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools


def _any_system(value: int | str) -> pyproj.CRS:
    """Read any system that the user typed, also one that is not for maps."""
    text = str(value).strip()
    try:
        if text.isdecimal():
            return pyproj.CRS.from_epsg(int(text))
        return pyproj.CRS.from_user_input(text)
    except CRSError:
        raise ToolError(f"Unknown coordinate system {text[:100]}") from None


def _code(crs: pyproj.CRS) -> str | None:
    found = crs.to_authority()
    return ":".join(found) if found else None


def _definitions(crs: pyproj.CRS) -> list[list[str]]:
    """Return the system in the languages of other programs, if it exists there."""
    rows = []
    for name, version in (
        ("WKT 2", WktVersion.WKT2_2019),
        ("WKT 1", WktVersion.WKT1_GDAL),
        ("WKT of ESRI", WktVersion.WKT1_ESRI),
    ):
        try:
            rows.append([name, crs.to_wkt(version)])
        except CRSError:
            continue
    proj = _proj_text(crs)
    if proj:
        rows.append(["PROJ", proj])
    return [row for row in rows if row[1]]


def _proj_text(crs: pyproj.CRS) -> str:
    # The definition from the database of EPSG has details that PROJ texts lack; the
    # warning about it is for programmers.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return crs.to_proj4() or ""
        except (CRSError, ProjError):
            return ""


@tools.tool(
    "projection_details",
    "Projection details",
    outputs=[REPORT],
    params=[
        Param(
            "crs",
            "crs",
            help="Such as 3765 or EPSG:3765, or a definition as WKT or PROJ text",
        )
    ],
)
def projection_details(context: RunContext, crs: int | str) -> Report:
    """Show what is behind a coordinate system, such as EPSG:3765.

    The report has the name, the units, the area that the system is made for, the datum
    (which model of the earth it uses), the projection with its numbers, and the
    definition for other programs. It also tells if the system was withdrawn, and what
    to use instead.
    """
    system = _any_system(crs)
    values: dict[str, Any] = {
        "Name": system.name,
        "Code": _code(system),
        "Kind": system.type_name,
    }
    if system.is_deprecated:
        better = ", ".join(
            f"{_code(other)} ({other.name})" for other in system.get_non_deprecated()
        )
        values["Withdrawn"] = f"Yes; use {better} instead" if better else "Yes"
        context.log("This system was withdrawn", "warning")
    units = dict.fromkeys(axis.unit_name for axis in system.axis_info)
    area = system.area_of_use
    ellipsoid, meridian = system.ellipsoid, system.prime_meridian
    values |= {
        "Units": ", ".join(units) or None,
        "Area": (area.name or None) if area else None,
        "Longitude": f"{area.west:g} to {area.east:g}" if area else None,
        "Latitude": f"{area.south:g} to {area.north:g}" if area else None,
        "Datum": system.datum.name if system.datum else None,
        "Ellipsoid": ellipsoid.name if ellipsoid else None,
        "Zero meridian": meridian.name if meridian else None,
        "Use": system.scope,
        "Remarks": system.remarks,
    }
    tables = [
        ReportTable(
            "Axes",
            ["Axis", "Abbreviation", "Direction", "Unit"],
            [[a.name, a.abbrev, a.direction, a.unit_name] for a in system.axis_info],
        )
    ]
    operation = system.coordinate_operation
    if operation is not None:
        values["Projection"] = operation.method_name
        tables.append(
            ReportTable(
                "Numbers of the projection",
                ["Name", "Value", "Unit"],
                [[p.name, _plain(p.value), p.unit_name] for p in operation.params],
            )
        )
    if ellipsoid is not None:
        tables.append(
            ReportTable(
                "Ellipsoid",
                ["Name", "Value", "Unit"],
                [
                    ["Half of the longest axis", ellipsoid.semi_major_metre, "metre"],
                    ["Half of the shortest axis", ellipsoid.semi_minor_metre, "metre"],
                    ["Inverse flattening", _plain(ellipsoid.inverse_flattening), ""],
                ],
            )
        )
    tables.append(
        ReportTable("Definitions", ["Language", "Text"], _definitions(system))
    )
    return Report(values=values, tables=tables)


def _plain(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


_FORMATS = {
    "WKT 2": (WktVersion.WKT2_2019, ".wkt"),
    "WKT 1": (WktVersion.WKT1_GDAL, ".wkt"),
    "WKT of ESRI (.prj)": (WktVersion.WKT1_ESRI, ".prj"),
    "PROJ text": (None, ".txt"),
    "JSON": (None, ".json"),
}


@tools.tool(
    "extract_raster_projection",
    "Extract raster projection",
    inputs=[Port("raster", "raster", help="Raster whose system is wanted")],
    outputs=[Port("result", "file")],
    params=[
        Param(
            "format",
            "choice",
            "WKT of ESRI (.prj)",
            choices=tuple(_FORMATS),
            help="A .prj file next to a picture or Shapefile tells other programs the"
            " system. PROJ text leaves out details such as the datum",
        ),
        Param("line_breaks", "boolean", False, help="Easier to read; for WKT and JSON"),
    ],
)
def extract_raster_projection(
    context: RunContext, raster: Raster, format: str, line_breaks: bool
) -> File:
    """Write the coordinate system of a raster to a small text file.

    The file only names the system. For the position of a picture, use "World file".
    """
    try:
        with rasterio.open(raster.path) as source:
            crs = source.crs
    except RasterioError as exc:
        raise ToolError(f"The raster cannot be read: {exc}") from exc
    if crs is None:
        raise ToolError("The raster has no coordinate system")
    code = crs.to_epsg()
    system = pyproj.CRS.from_epsg(code) if code else pyproj.CRS.from_wkt(crs.to_wkt())
    context.log(f"{_code(system) or 'Without a code'}: {system.name}")
    version, suffix = _FORMATS[format]
    if format == "JSON":
        text = json.dumps(
            system.to_json_dict(), ensure_ascii=False, indent=2 if line_breaks else None
        )
    elif version is None:
        text = _proj_text(system)
    else:
        try:
            text = system.to_wkt(version, pretty=line_breaks) or ""
        except CRSError:
            text = ""
    if not text:
        raise ToolError(f'The system "{system.name}" cannot be written in this format')
    path = Workspace.of(context).new_file(suffix)
    path.write_text(text + "\n", encoding="utf-8")
    return File(path, file_stem(raster.name or "raster") + suffix)


_AREA, _LONGEST, _SHORTEST = "areas", "lengths, longest", "lengths, shortest"
_NORTH, _EAST, _ANGLES = "lengths to the north", "lengths to the east", "angles"
_FACTORS = {
    _AREA: "areal_scale",
    _LONGEST: "tissot_semimajor",
    _SHORTEST: "tissot_semiminor",
    _NORTH: "meridional_scale",
    _EAST: "parallel_scale",
    _ANGLES: "angular_distortion",
}


@tools.tool(
    "scale_distortion_raster",
    "Scale distortion raster",
    inputs=[LAYER],
    outputs=[Port("result", "raster")],
    params=[
        Param(
            "crs",
            "crs",
            None,
            help="Projection to look at; that of the layer if empty",
        ),
        Param(
            "measure",
            "choice",
            _AREA,
            choices=tuple(_FACTORS),
            help="What is distorted. Lengths can be different in each direction;"
            " longest and shortest are the two extremes",
        ),
        Param(
            "cells",
            "integer",
            200,
            minimum=2,
            maximum=5000,
            help="Number of cells along the longer side of the raster",
        ),
    ],
)
def scale_distortion_raster(
    context: RunContext, layer: Vector, crs: int | str | None, measure: str, cells: int
) -> Raster:
    """Show how much a projection distorts sizes in the area of a layer.

    Every flat map stretches or shrinks. The values are percent: 0.04 means that a
    length of 1 km is 40 cm too long on the map, and -50 that an area is only half as
    large as in reality. For angles, the largest error in degrees is given; it is 0 for
    projections that keep shapes, such as UTM.

    The raster covers the extent of the layer, or at least one kilometre, and is in the
    projection itself. Cells outside of what the projection can show are empty.
    """
    ws = Workspace.of(context)
    system = s.system_of(ws, layer.srid) if crs is None else s.read_system(crs)
    if not system.is_projected:
        raise ToolError(
            f"{system.name} is in degrees and not a projection; choose another system"
        )
    places = s.places_of(ws, layer)
    xs, ys = s.move(s.system_of(ws, layer.srid), system, places.xs, places.ys)
    if np.isnan(xs).all():
        raise ToolError(f"The layer cannot be shown in {system.name}")
    unit = float(system.axis_info[0].unit_conversion_factor)
    west, east = float(np.nanmin(xs)), float(np.nanmax(xs))
    south, north = float(np.nanmin(ys)), float(np.nanmax(ys))
    least = 1000 / unit
    if east - west < least:
        west, east = (west + east - least) / 2, (west + east + least) / 2
    if north - south < least:
        south, north = (south + north - least) / 2, (south + north + least) / 2
    size = max(east - west, north - south) / cells
    grid = Grid(
        read_crs(system.to_wkt()),
        Affine(size, 0, west, 0, -size, north),
        max(1, math.ceil((east - west) / size - 1e-9)),
        max(1, math.ceil((north - south) / size - 1e-9)),
    )
    try:
        projection = pyproj.Proj(system)
    except (ProjError, CRSError):
        raise ToolError(f"The distortion of {system.name} is not known") from None
    degrees = pyproj.CRS(system.geodetic_crs)
    found: list[tuple[float, float]] = []

    def part(window: Window) -> Cells:
        top, bottom, left, right = window
        columns, rows = np.meshgrid(
            np.arange(left, right, dtype=float), np.arange(top, bottom, dtype=float)
        )
        x, y = grid.centres(rows, columns)
        lon, lat = s.move(system, degrees, x.ravel(), y.ravel())
        # Factors are for longitudes from Greenwich, in degrees.
        turn = s.degrees_per_unit(degrees)
        lon, lat = lon * turn, lat * turn
        if degrees.prime_meridian is not None:
            lon = lon + degrees.prime_meridian.longitude * math.degrees(
                degrees.prime_meridian.unit_conversion_factor
            )
        result = np.full(lon.shape, np.nan)
        good = np.isfinite(lon)
        if good.any():
            try:
                factors = projection.get_factors(lon[good], lat[good], errcheck=False)
            except (ProjError, CRSError):
                raise ToolError(
                    f"The distortion of {system.name} is not known"
                ) from None
            values = np.asarray(getattr(factors, _FACTORS[measure]), float)
            if measure != _ANGLES:
                values = (values - 1) * 100
            values[~np.isfinite(values) | (np.abs(values) > 1e9)] = np.nan
            result[good] = values
        if np.isfinite(result).any():
            found.append((float(np.nanmin(result)), float(np.nanmax(result))))
        return result.reshape(x.shape)

    raster = write(
        ws,
        context,
        grid,
        Layout(descriptions=(f"Distortion of {measure}",)),
        part,
        name=f"{layer.name} distortion",
        size=512,
    )
    if not found:
        raise ToolError(f"The distortion of {system.name} is not known here")
    unit_name = "degrees" if measure == _ANGLES else "%"
    low, high = min(v for v, _ in found), max(v for _, v in found)
    context.log(f"{system.name}: {low:.6g} to {high:.6g} {unit_name}")
    return raster
