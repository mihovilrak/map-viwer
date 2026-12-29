"""Raster management: mirror, turn and move rasters."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from rasterio import Affine

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.errors import ToolError
from mapviewer.library import _systems as systems
from mapviewer.library._images import move_image
from mapviewer.library._raster import (
    Grid,
    crs_name,
    keep_layout,
    metres_per_unit,
    named,
    open_raster,
    write,
)
from mapviewer.library._raster_math import Cells, Window
from mapviewer.library._stacks import RASTER, RESULT, block_size
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, tools


@tools.tool(
    "flip_raster",
    "Flip raster",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "direction",
            "choice",
            "east and west",
            choices=("east and west", "north and south"),
            help="Which sides change places",
        )
    ],
)
def flip_raster(context: RunContext, raster: Raster, direction: str) -> Raster:
    """Mirror a raster, for example if a scan or an export is the wrong way round.

    The cells change places within the same rectangle; their values do not change.
    """
    with open_raster(raster) as reader:
        height, width = reader.grid.height, reader.grid.width

        def part(window: Window) -> tuple[Cells, Cells]:
            top, bottom, left, right = window
            if direction == "east and west":
                data, valid = reader.raw((top, bottom, width - right, width - left))
                return data[..., ::-1], valid[..., ::-1]
            data, valid = reader.raw((height - bottom, height - top, left, right))
            return data[:, ::-1], valid[:, ::-1]

        return write(
            Workspace.of(context),
            context,
            reader.grid,
            keep_layout([reader], context, gaps=False),
            part,
            name=named(raster, "flipped"),
            size=block_size(2 * len(reader.bands)),
        )


@tools.tool(
    "rotate_raster",
    "Rotate raster",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "angle",
            "number",
            minimum=-360,
            maximum=360,
            help="Degrees clockwise; negative numbers turn to the left",
        ),
        Param(
            "method",
            "choice",
            "bilinear",
            choices=("nearest", "bilinear"),
            help="Nearest keeps the exact values; bilinear is smoother. Classes with a"
            " colour table always use nearest",
        ),
        Param(
            "keep_extent",
            "boolean",
            False,
            help="Cut off what is outside of the old rectangle, instead of making the"
            " raster larger",
        ),
    ],
)
def rotate_raster(
    context: RunContext, raster: Raster, angle: float, method: str, keep_extent: bool
) -> Raster:
    """Turn a raster around its middle, for example a scan that is not straight.

    The cells of the result point north again and have the same size, so the values are
    read between the old cells. Corners without data are empty.
    """
    with open_raster(raster) as reader:
        grid = reader.grid
        dx, dy = grid.size
        east, north = metres_per_unit(grid)
        # Sides of a cell in metres: in degrees, turning must not squeeze the image.
        across, along = dx * east, dy * north
        turn = math.radians(angle % 360)
        cosine, sine = math.cos(turn), math.sin(turn)
        if angle % 90 == 0:
            cosine, sine = float(round(cosine)), float(round(sine))
        height, width = grid.height, grid.width
        if not keep_extent:
            wide, high = width * across, height * along
            new_wide = abs(wide * cosine) + abs(high * sine)
            new_high = abs(wide * sine) + abs(high * cosine)
            width = max(1, math.ceil(new_wide / across - 1e-6))
            height = max(1, math.ceil(new_high / along - 1e-6))
        x, _, _, y = grid.bounds
        turned = Grid(
            grid.crs,
            Affine(
                dx,
                0,
                x + (grid.width - width) / 2 * dx,
                0,
                -dy,
                y - (grid.height - height) / 2 * dy,
            ),
            width,
            height,
        )

        def source(rows: Cells, columns: Cells) -> tuple[Cells, Cells]:
            right = (columns - width / 2) * across
            down = (rows - height / 2) * along
            return (
                (down * cosine - right * sine) / along + grid.height / 2,
                (right * cosine + down * sine) / across + grid.width / 2,
            )

        return move_image(
            context,
            raster,
            reader,
            turned,
            "rotated",
            source,
            smooth=method == "bilinear",
        )


def _moved(context: RunContext, raster: Raster, grid: Grid, what: str) -> Raster:
    """Copy a raster to another place."""
    with open_raster(raster) as reader:
        return write(
            Workspace.of(context),
            context,
            grid,
            keep_layout([reader], context, gaps=False),
            reader.raw,
            name=named(raster, what),
            size=block_size(2 * len(reader.bands)),
        )


def _check_place(context: RunContext, grid: Grid) -> None:
    """Tell where a raster is now.

    Raises:
        ToolError: If its middle or all of its corners are not on the earth.
    """
    west, south, east, north = grid.bounds
    middle = (west + east) / 2, (south + north) / 2
    system = systems.read_system(grid.crs.to_epsg() or grid.crs.to_wkt())
    lon, lat = systems.to_degrees(
        system,
        np.array([middle[0], west, west, east, east]),
        np.array([middle[1], south, north, south, north]),
    )
    box = systems.box_of(lon, lat)
    known = box is not None and not np.isnan(lat[0])
    if known:
        # Coordinates that are far too large start again on the other side.
        back = systems.move(systems.WGS84, system, lon[:1], lat[:1])
        off = math.hypot(back[0][0] - middle[0], back[1][0] - middle[1])
        known = off <= max(east - west, north - south) / 2
    if not known:
        raise ToolError(
            f"The raster would be at a place that {crs_name(grid.crs)} cannot have"
        )
    context.log(f"The raster is now at {box}")


@tools.tool(
    "shift_raster",
    "Shift raster",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param("east", "number", 0, help="Metres to the east; negative for the west"),
        Param("north", "number", 0, help="Metres to the north; negative for the south"),
    ],
)
def shift_raster(
    context: RunContext, raster: Raster, east: float, north: float
) -> Raster:
    """Move a raster without changing its cells, for example to correct an offset.

    The distances are true metres in the middle of the raster, also if it is in degrees
    or Web Mercator.
    """
    with open_raster(raster) as reader:
        grid = reader.grid
    across, along = metres_per_unit(grid)
    dx, dy = grid.size
    x, _, _, y = grid.bounds
    moved = dataclasses.replace(
        grid, transform=Affine(dx, 0, x + east / across, 0, -dy, y + north / along)
    )
    _check_place(context, moved)
    return _moved(context, raster, moved, "shifted")


@tools.tool(
    "set_raster_extent",
    "Set raster extent",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param("west", "number", help="Left edge, in the system of the raster"),
        Param("south", "number", help="Lower edge"),
        Param("east", "number", help="Right edge"),
        Param("north", "number", help="Upper edge"),
    ],
)
def set_raster_extent(
    context: RunContext,
    raster: Raster,
    west: float,
    south: float,
    east: float,
    north: float,
) -> Raster:
    """Place a raster on a rectangle whose coordinates you know.

    For example, for a scan of a map sheet with a wrong or missing position. The numbers
    are those of the outer edges, in the coordinate system of the raster, not of the
    middle of the cells. The cells and their number stay the same; only their size and
    place change. Use "Assign raster projection" first if the system is wrong too.
    """
    if west >= east or south >= north:
        raise ToolError("West must be less than east, and south less than north")
    with open_raster(raster) as reader:
        grid = reader.grid
    dx, dy = (east - west) / grid.width, (north - south) / grid.height
    if not (west + dx > west and north - dy < north):
        raise ToolError("The rectangle is too small for the coordinates")
    placed = dataclasses.replace(grid, transform=Affine(dx, 0, west, 0, -dy, north))
    across, along = metres_per_unit(placed)
    ratio = dx * across / (dy * along)
    if not 0.99 < ratio < 1.01:
        context.log(
            f"The cells are not square: {dx * across:.4g} x {dy * along:.4g} m",
            "warning",
        )
    _check_place(context, placed)
    return _moved(context, raster, placed, "placed")
