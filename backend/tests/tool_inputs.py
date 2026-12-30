"""Valid inputs and settings for every tool, for ``test_library_contract.py``.

Every registered tool has to run in the contract test. Most new tools need nothing
here: inputs are chosen by their type and name, settings by their default, and fields
by :data:`FIELDS`. Add to one of these tables if a tool needs more:

* :data:`SETTINGS`: settings without a default, or for which the default does not suit
  the test data. ``{num}`` is the name of the field ``num`` of the test data (see
  :data:`COLUMNS`), ``{num:q}`` the same in double quotes, for lists and expressions.
* :data:`INPUTS`: which test data an input gets, such as ``lines`` or ``classes``.
* :data:`TOGETHER`: settings that a choice needs, such as x and y for "point".
* :data:`SLOW`: values to try for a setting that takes too long with extreme ones.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import warnings
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import rasterio.warp
from cloud_files import save_cloud
from mapviewer import File, Param, Port, Raster, RunContext, Table, Tool, Vector, tools
from mapviewer.expressions import identifier
from mapviewer.library._fields import STATISTICS
from mapviewer.library.attribute_numbers import UNITS
from mapviewer.postgis import Workspace
from mapviewer.tools import REQUIRED
from photo_files import Position, photo
from psycopg import sql
from rasterio import Affine
from rasterio.crs import CRS  # ty: ignore[import-not-found]
from rasterio.io import MemoryFile
from shift_grid_files import ntv2
from web_server import WebServer

SRID = 3765
X, Y = 500_000, 5_000_000
NAN = math.nan
INF = math.inf


# --- attributes

COLUMNS: dict[str, tuple[str, list[Any]]] = {
    "name": (
        "text",
        ["Ana", "Čakovec", "Žuti", "O'Brien", 'a "b"', "100 %", " x_y\\  z", "ana"],
    ),
    "grp": ("text", ["B", "A", "B", "A", "A", "B", "B", "B"]),
    "num": ("double precision", [3.5, -1.25, 10, 4, 6, None, 4, 22]),
    "whole": ("integer", [5, 3, 8, 1, 7, 2, 6, 4]),
    "money": ("numeric(12,2)", [10, 20.5, 3.33, 0, -4.1, 100, 7, 8]),
    "day": (
        "timestamp",
        [f"2026-0{1 + i // 3}-{10 + 5 * (i % 3)} 1{i}:30" for i in range(8)],
    ),
    "until": ("date", [f"2027-0{i + 1}-28" for i in range(8)]),
    "clock": ("text", ["12:30", "0:05", "23:59:59", "7:00", "8:00", "9", "x", ""]),
    "flag": ("boolean", [True, False, True, True, False, False, True, False]),
    "csv": ("text", ["a,b", "a", "b, c,d", "", ",", "x,,y", "č,ž", "1,2"]),
    "digits": ("text", ["12.5 m", "3", "-4", "1e3", "a7b8", "0", "1,5", "x"]),
    "plain": ("text", ["1.5", "3", "-4", "1000", "7", "0", "2", ".5"]),
    "dates": (
        "text",
        ["01.02.2026", "31.12.2025", "1.1.2024", "29.2.2024", *["05.06.2026"] * 4],
    ),
    "json": ("text", ['{"a": 1, "b": {"c": "ž"}}', '{"a": "x", "d": null}'] * 4),
    "jsons": ("text", ["[1, 2]", '[{"a": 1}]', "[]", '["ž"]', "5", *["[3]"] * 3]),
    "list": ("text[]", [["a", "b"], ["č"], [], ["x"], None, ["y"], ["z"], ["q"]]),
    "id": ("integer", [1, 2, 3, 4, 5, 6, 7, 8]),
    "parent": ("integer", [None, 1, 1, 2, 3, 99, 8, 7]),
    "x": ("double precision", [X + 10.0 * i for i in range(8)]),
    "y": ("double precision", [Y + 7.0 * i * i for i in range(8)]),
    "x2": ("double precision", [X + 50.0 + 3 * i for i in range(8)]),
    "y2": ("double precision", [Y + 90.0 - i for i in range(8)]),
    "wkt": ("text", [f"POLYGON((0 0, {i} 0, {i} 5, 0 0))" for i in range(1, 9)]),
    "wkb": ("text", ["0101000000000000000000F03F0000000000000040"] * 8),
    "geojson": (
        "text",
        [f'{{"type":"Point","coordinates":[16.{i},45]}}' for i in range(8)],
    ),
    "angles": (
        "text",
        [
            *("45° 48' 36\" N, 15° 58' E", "45.8, 15.9", "N45 48.6 E15 58.7", "x"),
            *("45 48 36 15 58 40", "-45,8 -15,9", "", "45.8N 15.9W"),
        ],
    ),
    "polyline": ("text", ["_p~iF~ps|U_ulLnnqC_mqNvxq`@", "??AA", "x", ""] * 2),
    "geohash": ("text", ["u24", "u2", "u24q", "u25", "u26", "u27", "u28", "u29"]),
    "bearing": ("double precision", [0, 90, 45, 180, 270, 10, 359, 123]),
    "length": ("double precision", [10, 20, 5, 12, 40, 1, 7, 33]),
    "oneway": ("text", ["yes", "yes", "yes", None, "-1", "-1", "-1", "yes"]),
    "tags": (
        "text",
        [
            *('"a"=>"1", "b c"=>"ž"', '"a"=>NULL', "", "x"),
            *('"q"=>"\\"\\\\"', "a=>2,b=>3", '"a"=>"', '"a"=>""'),
        ],
    ),
    "low": ("double precision", [0, 5, 10, 1, 2, 3, 4, 5]),
    "high": ("double precision", [5, 10, 40, 9, 12, 13, 44, 15]),
}
"""The fields of all test layers and tables: type and the values of eight rows."""

EXTREMES: dict[str, list[Any]] = {
    "text": ["", " ", "NaN", "\t\n", "%s {} %(a)s", "'; --", "ž" * 3000, None],
    "double precision": [NAN, INF, -INF, 1e308, -1e308, 5e-324, 0.0, None],
    "integer": [2**31 - 1, -(2**31), 0, 0, 1, -1, 2**31 - 1, None],
    "numeric(12,2)": [NAN, 9999999999.99, -9999999999.99, 0, 0.01, -0.01, 1, None],
    "timestamp": [
        *("9999-12-31 23:59:59", "0001-01-01", "2026-03-29 02:30", "1970-01-01"),
        *("2024-02-29", "1900-01-01", "2000-01-01", None),
    ],
    "date": [
        *("9999-12-31", "0001-01-01", "2024-02-29", "1970-01-01"),
        *("2026-01-01", "1900-02-28", "2000-01-01", None),
    ],
    "boolean": [True, None, True, None, False, None, None, None],
    "text[]": [[], [None], ["", ""], None, ["a"], ["%"], ['"'], ["ž"]],
}
"""Values that are allowed in a table, but hard to calculate with."""


def odd_name(key: str) -> str:
    """Return a field name with everything that can go wrong in a query."""
    return f'{key.upper()} "x", %s {{0}} č\''


# --- geometries


def _box(x: float, y: float, width: float, height: float) -> str:
    west, south, east, north = X + x, Y + y, X + x + width, Y + y + height
    return (
        f"({west} {south}, {west} {north}, {east} {north}, {east} {south},"
        f" {west} {south})"
    )


def _path(*points: tuple[float, float]) -> str:
    return f"({', '.join(f'{X + x} {Y + y}' for x, y in points)})"


def _pyramid(x: float, y: float, size: float, height: float, bend: float = 0) -> str:
    """Return a solid with four corners at the bottom, one of them higher."""
    x, y = X + x, Y + y
    corners = [
        (x, y, 0),
        (x + size, y, 0),
        (x + size, y + size, bend),
        (x, y + size, 0),
    ]
    top = (x + size / 2, y + size / 2, height)
    faces = [corners[::-1]]
    faces += [[corners[i], corners[(i + 1) % 4], top] for i in range(4)]
    texts = (
        ",".join(" ".join(map(str, corner)) for corner in [*face, face[0]])
        for face in faces
    )
    return f"MULTIPOLYGON Z({','.join(f'(({text}))' for text in texts)})"


SHAPES: dict[str, list[str]] = {
    "points": [
        f"POINT{_path(p)}"
        for p in (
            *((12, 9), (120, 35), (150, 160), (60, 150)),
            *((280, 40), (260, 160), (12, 9), (330, 20)),
        )
    ],
    "lines": [
        f"LINESTRING{_path((0, 0), (100, 0), (200, 50))}",
        f"LINESTRING{_path((200, 50), (300, 50))}",
        f"LINESTRING{_path((50, -20), (50, 120))}",
        f"LINESTRING{_path((10, 150), (60, 200), (110, 150), (10, 150))}",
        f"MULTILINESTRING({_path((0, 220), (90, 220))}, {_path((120, 220), (150, 9))})",
        f"LINESTRING{_path((160, 160), (170, 170), (180, 160), (190, 170))}",
        f"LINESTRING{_path((305, 50), (390, 80))}",
        f"LINESTRING{_path((20, 0), (80, 0))}",
    ],
    "polygons": [
        f"POLYGON({_box(0, 0, 100, 100)})",
        f"POLYGON({_box(100, 0, 100, 100)})",
        f"POLYGON({_box(0, 100, 100, 100)})",
        f"POLYGON({_box(100, 100, 100, 100)}, {_box(130, 130, 20, 20)})",
        f"POLYGON({_box(250, 0, 60, 60)})",
        f"MULTIPOLYGON(({_box(250, 150, 30, 30)}), ({_box(300, 150, 20, 50)}))",
        f"POLYGON({_box(80, 20, 50, 40)})",
        f"POLYGON({_path((330, 0), (390, 0), (330, 90), (330, 0))})",
    ],
    "coverage": [
        f"POLYGON({_box(100.0 * (i % 4), 100.0 * (i // 4), 100, 100)})"
        for i in range(8)
    ],
    "ring": [
        f"POLYGON({_box(100.0 * (i % 3), 100.0 * (i // 3), 100, 100)})"
        for i in range(9)
        if i != 4
    ],
    "borders": [
        f"POLYGON({_box(100.0 * (i // 2), 70.0 * (i % 2), 100, 70 * (1 + i // 6))})"
        for i in range(8)
        if i != 7
    ],
    "strips": [f"POLYGON({_box(0, 20.0 * i, 300, 1 + i)})" for i in range(8)],
    "routes": [
        f"LINESTRING{_path((0, 40 * i), (100, 40 * i), (200 + i, 40 * i + 9))}"
        for i in range(8)
    ],
    "solids": [
        _pyramid(45 * i, 30 * (i % 3), 20 + 3 * i, 10 + 4 * i, 3 if i % 4 == 1 else 0)
        for i in range(8)
    ],
}
"""Ordinary layers of eight features. "coverage" are polygons without overlaps,
"ring" are eight squares around a gap, "borders" have neighbours that lack vertices,
"strips" are long and thin, and "routes" are lines with one part that do not touch each
other."""

SHAPES["streets"] = [
    f"LINESTRING{_path(start, end)}"
    for start, end in (
        *(((0, 0), (100, 0)), ((100, 0), (213, 0)), ((213, 0), (207, 90))),
        *(((100, 0), (104, 90)), ((104, 90), (207, 90)), ((0, 0), (0, 90))),
        *(((0, 90), (104, 90)), ((150, 0), (155, 130))),
    )
]
SHAPES["one point"] = SHAPES["points"][:1]
SHAPES["two points"] = SHAPES["points"][:2]
SHAPES["many points"] = [
    f"POINT{_path((i * 37 % 300, i * i * 7 % 211))}" for i in range(30)
]
"""Layers for networks and surfaces. "streets" form two blocks, and a street that
starts in the middle of another one and crosses a second one."""

INVALID: dict[str, list[str]] = {
    "points": [
        f"MULTIPOINT{_path((5, 5), (5, 5), (9, 9))}",
        f"MULTIPOINT({X} {Y}, EMPTY)",
        f"POINT{_path((10, 10))}",
        f"POINT{_path((10, 10))}",
    ],
    "lines": [
        f"LINESTRING{_path((5, 5), (5, 5))}",
        f"MULTILINESTRING({_path((0, 0), (0, 0))}, {_path((0, 0), (50, 5))})",
        f"LINESTRING{_path((0, 0), (90, 0), (30, 0), (30, 0), (60, 0))}",
        f"LINESTRING{_path((0, 0), (90, 90), (0, 90), (90, 0))}",
        f"LINESTRING{_path((10, 5), (60, 70))}",
    ],
    "polygons": [
        f"POLYGON({_path((0, 0), (100, 100), (100, 0), (0, 100), (0, 0))})",
        f"POLYGON({_box(200, 0, 50, 50)}, {_box(300, 0, 10, 10)})",
        f"POLYGON({_path((0, 0), (50, 0), (90, 0), (0, 0))})",
        f"MULTIPOLYGON(({_box(0, 100, 90, 90)}), ({_box(10, 110, 20, 20)}))",
        f"POLYGON({_path((5, 5), (5, 5), (5, 5), (5, 5))})",
        "POLYGON("
        + _path((0, 200), (90, 200), (90, 290), (40, 290), (40, 200), (0, 200))
        + ")",
        f"POLYGON({_box(210, 210, 40, 40)})",
    ],
}

_EMPTY = {
    "points": "POINT EMPTY",
    "lines": "LINESTRING EMPTY",
    "polygons": "POLYGON EMPTY",
}

_LIKE = {
    "solids": "polygons",
    "coverage": "polygons",
    "ring": "polygons",
    "borders": "polygons",
    "strips": "polygons",
    "routes": "lines",
    "streets": "lines",
    "one point": "points",
    "two points": "points",
    "many points": "points",
}

KINDS = ("polygons", "lines", "points", "coverage", "routes")
"""Layers that are tried until one suits the first input of a tool."""

VARIANTS = (
    *("empty", "nothing", "one", "invalid", "mixed", "z", "m", "zm"),
    *("degrees", "date line", "empty values", "extreme values"),
)
"""Difficult layers; see :meth:`Data.vector`."""

TABLE_VARIANTS = ("empty", "one", "empty values", "extreme values")

SECOND_VARIANTS = ("empty", "nothing", "invalid", "mixed", "zm", "degrees")
"""Difficult layers for all inputs but the first, where fewer things can go wrong."""


def _shapes(kind: str, variant: str) -> list[str | None]:
    """Return the geometries of a layer as WKT."""
    base = _LIKE.get(kind, kind)
    match variant:
        case "nothing":
            return [None, _EMPTY[base], None, _EMPTY[base]]
        case "invalid":
            return [*INVALID[base], None]
        case "mixed":
            point, line, polygon = (
                SHAPES[k][0] for k in ("points", "lines", "polygons")
            )
            return [
                *(SHAPES[base][1], point, line, polygon),
                f"GEOMETRYCOLLECTION({point}, {line}, {polygon})",
                *("GEOMETRYCOLLECTION EMPTY", None, SHAPES[base][2]),
            ]
        case "one":
            return [SHAPES[kind][0]]
        case _:
            return list(SHAPES[kind])


# --- rasters

ROWS, COLS = 40, 45
CELL = 10.0
CORNER = (X - 53.0, Y + 347.0)

RASTER_VARIANTS = (
    *("no data", "nan", "infinite", "constant", "cell", "row", "column", "bytes"),
    *("small integers", "large integers", "integers with gaps", "degrees", "palette"),
    *("south up", "whole world"),
)
"""Difficult rasters; see :meth:`Data.raster`. Most have four bands."""


def _surface() -> np.ndarray:
    """Return heights that fall to the south-east, with hills and a hollow."""
    row, column = np.mgrid[0:ROWS, 0:COLS]
    waves = 6 * np.sin(row / 4) * np.cos(column / 5)
    return 200 - 1.5 * row - 1.1 * column + waves


def _drawing() -> np.ndarray:
    """Return a picture with squares of many shades, a disc, and marks like letters."""
    shades = np.random.default_rng(3).integers(40, 180, (25, 25))
    image = np.kron(shades, np.ones((8, 8), int)).astype("uint8")
    row, column = np.mgrid[0:200, 0:200]
    image[(row - 50) ** 2 + (column - 50) ** 2 < 25**2] = 20
    image[(row - 50) ** 2 + (column - 50) ** 2 < 15**2] = 250
    image[140:180, 20:180] = 240
    for start in range(40, 160, 12):
        image[152:164, start : start + 6] = 10
    return image


def _bands(base: np.ndarray, dtype: str = "float32") -> np.ndarray:
    return np.stack([base, base * 0.8 + 3, base[::-1] * 1.3, base[:, ::-1]]).astype(
        dtype
    )


# --- point clouds

CLOUD_VARIANTS = (
    *("empty", "one", "same place", "no system", "degrees", "feet", "old format"),
    *("noise", "damaged", "cut off"),
)


def _landscape() -> tuple[np.ndarray, np.ndarray]:
    """Return points on 150 by 100 m of made-up land, and their classes."""
    rng = np.random.default_rng(4)
    x, y = (a.ravel() * 2.5 + 0.4 for a in np.mgrid[0:60.0, 0:40.0])
    x, y = x + rng.uniform(0, 1, x.size), y + rng.uniform(0, 1, x.size)
    z = 100 + 0.02 * x + rng.normal(0, 0.02, x.size)
    classes = np.where(np.arange(x.size) % 50, 2, 1)
    roof = (x > 40) & (x < 65) & (y > 30) & (y < 55)
    tree = np.hypot(x - 105, y - 50) < 11
    z[roof] += 8
    z[tree] += 12 - np.hypot(x - 105, y - 50)[tree]
    classes[roof], classes[tree] = 6, 5
    # A bird, and points that a wrong echo put below the ground.
    z[[5, 1200, 1201]] += (60, -40, -50)
    classes[[5, 1200, 1201]] = 1, 7, 1
    return np.column_stack([x + X, y + Y, z]), classes


# --- which data and settings a tool gets

FIELDS: dict[str, str] = {
    "field": "num",
    "field_name": "num",
    "group_field": "grp",
    "order_field": "whole",
    "other_field": "whole",
    "weight_field": "whole",
    "value_field": "num",
    "date_field": "day",
    "start_field": "day",
    "end_field": "until",
    "time_field": "day",
    "object_field": "grp",
    "x_field": "x",
    "y_field": "y",
    "z_field": "num",
    "start_x_field": "x",
    "start_y_field": "y",
    "end_x_field": "x2",
    "end_y_field": "y2",
    "wkt_field": "wkt",
    "wkb_field": "wkb",
    "geojson_field": "geojson",
    "geohash_field": "geohash",
    "latitude_field": "angles",
    "polyline_field": "polyline",
    "bearing_field": "bearing",
    "azimuth_field": "bearing",
    "rotation_field": "bearing",
    "distance_field": "length",
    "width_field": "length",
    "height_field": "length",
    "amount_field": "whole",
    "origin_field": "whole",
    "destination_field": "whole",
    "customers_field": "whole",
    "store_field": "whole",
    "count_field": "whole",
    "label_field": "grp",
    "text_field": "name",
    "answer_field": "grp",
    "name_field": "csv",
    "description_field": "csv",
    "category_field": "grp",
    "row_field": "grp",
    "column_field": "flag",
    "zone_field": "name",
    "class_field": "grp",
    "key_field": "id",
    "layer_key": "id",
    "updates_key": "id",
    "other_key": "id",
    "layer_field": "id",
    "hub_field": "parent",
    "line_field": "id",
    "event_line_field": "id",
    "offset_field": "low",
    "from_field": "low",
    "to_field": "high",
    "other_date_field": "until",
    "code_field": "whole",
    "id_field": "id",
    "parent_field": "parent",
    "priority_field": "num",
    "point_id": "id",
    "point_line_field": "id",
    "measure_field": "whole",
    "cost_field": "whole",
    "capacity_field": "whole",
    "direction_field": "oneway",
    "street_field": "name",
    "number_field": "whole",
    "postcode_field": "id",
    "city_field": "grp",
    "country_field": "csv",
}
"""Field of the test data by the name of a setting of the kind ``field``."""

EXTENT = (1_836_828.0, 5_643_641.0, 1_837_111.0, 5_643_783.0)
"""200 by 100 m, 40 m from the south-west corner of the layers, in EPSG:3857."""
_POINT = "'POINT(' || \"{x:s}\" || ' ' || \"{y:s}\" || ')'"

AROUND = {"around": "point", "x": X, "y": Y}
ONE_WAY = {"direction_field": "{oneway}"}
NAMES = {"field": "{name}", "other_field": "{name}"}

SETTINGS: dict[str, dict[str, Any]] = {
    "fuzzy_match": {
        **{"field": "{csv}", "other_field": "{name}", "minimum_similarity": 0.05},
    },
    "group_similar_values": {"field": "{name}", "minimum_similarity": 0.05},
    "edit_distance": {"field": "{name}", "other_field": "{csv}"},
    "phonetic_code": {"field": "{name}"},
    "format_address": {
        **{"street_field": "{name}", "number_field": "{whole}"},
        "city_field": "{grp}",
    },
    "fields_to_json": {"new_field": "as_json"},
    "smooth_values": {"window": 3},
    "season_or_quarter": {"field": "{day}"},
    "sun_position": {"date_and_time": "2026-06-21 12:30"},
    "moon_position": {"date_and_time": "2026-06-21 12:30"},
    "expand_hstore_field": {"field": "{tags}"},
    "reproject_point_cloud": {"crs": 4326},
    "filter_by_expression": {"condition": '"classification" = 2 AND "z" > 101'},
    "assign_point_values": {"value": "9"},
    "tile_point_cloud": {"size": 60},
    "split_by_point_count": {"most": 700},
    "farthest_point_sampling": {"count": 60},
    "align_point_clouds_cpd": {"points": 60, "iterations": 10},
    "cluster_points": {"distance": 3},
    "cluster_points_dbscan": {"distance": 4, "minimum_points": 5},
    "point_density_field": {"radius": 5},
    "neighbour_distance": {"neighbours": 4},
    "convert_gps_time": {"date": "2026-05-01"},
    "point_density_raster": {"cell_size": 6},
    "surface_model_from_points": {"cell_size": 2},
    "intensity_image": {"cell_size": 2},
    "point_cloud_profile": {"width": 5},
    **{
        name: {"cell_size": 5}
        for name in (
            *("classify_ground_smrf", "classify_ground_pmf", "classify_ground_cloth"),
            *("terrain_model_from_points", "triangulated_terrain_model"),
            "contours_from_points",
            *("building_footprints_from_points", "thin_by_grid", "segment_trees"),
        )
    },
    "fill_empty_values": {"fill_with": "mean", "value": "5"},
    "fill_from_previous_row": {"field": "{num}"},
    "delete_duplicate_rows": {"fields": "{grp:q}"},
    "text_to_date": {"field": "{dates}"},
    "date_difference": {"end_field": "{until}"},
    "clamp_values": {"minimum": 1, "maximum": 5},
    "convert_time_zone": {"field": "{day}"},
    "date_to_text": {"field": "{day}"},
    "extract_date_parts": {"field": "{day}"},
    "truncate_dates": {"field": "{day}"},
    "add_time_to_dates": {"field": "{day}"},
    "fill_missing_dates": {"field": "{day}"},
    "time_bins": {"field": "{day}"},
    "combine_date_and_time": {"time_field": "{clock}"},
    "field_calculator": {"field_name": "novo", "expression": "{num:q} * 2"},
    "drop_fields": {"fields": "{num:q}"},
    "keep_fields": {"fields": "{num:q}, {name:q}"},
    "rename_fields": {"names": "{num:q} = novo ime"},
    "refactor_fields": {"fields": "{name:q}; twice: decimal = {num:q} * 2"},
    "change_field_type": {"fields": "{num:q}", "type": "text"},
    "copy_field": {"to_field": "copy"},
    "row_statistics": {"fields": "{num:q}, {whole:q}"},
    "custom_breaks": {"limits": "2, 4"},
    "reclassify_values": {"rules": "..5 = low; 5..9 = high"},
    "category_codes": {"field": "{grp}"},
    "find_and_replace": {"find": "a"},
    "replace_with_pattern": {"field": "{name}", "pattern": "[a-c]+"},
    "extract_with_pattern": {"field": "{name}", "pattern": "[a-c]+"},
    "validate_with_pattern": {"field": "{name}", "pattern": "a.*"},
    "split_text_to_fields": {"field": "{csv}"},
    "split_text_to_rows": {"field": "{csv}"},
    "join_fields": {"fields": "{name:q}, {num:q}"},
    "pad_text": {"length": 5},
    "extract_part_of_text": {"field": "{name}"},
    "text_length": {"field": "{name}", "new_field": "letters"},
    "text_to_number": {"field": "{digits}"},
    "extract_numbers_from_text": {"field": "{digits}"},
    "expand_json_field": {"field": "{json}"},
    "json_list_to_rows": {"field": "{jsons}"},
    "get_json_value": {"field": "{json}", "path": "b.c"},
    "list_to_rows": {"field": "{list}"},
    "subtotals": {"group_fields": "{grp:q}, {flag:q}", "fields": "{num:q}"},
    "unique_values": {"fields": "{grp:q}"},
    "frequency_table": {"field": "{grp}"},
    "most_common_value": {"field": "{grp}"},
    "concatenate_per_group": {"field": "{name}"},
    "select_by_attribute": {"field": "{name}", "value": "ana"},
    "extract_by_attribute": {"field": "{name}", "value": "ana"},
    "select_by_expression": {"expression": "{num:q} > 3"},
    "extract_by_expression": {"expression": "{num:q} > 3"},
    "select_within_distance": {"distance": 20},
    "extract_within_distance": {"distance": 20},
    "select_duplicates": {"fields": "{grp:q}"},
    "random_selection_within_groups": {"group_field": "{grp}"},
    "extract_by_extent": {"extent": EXTENT},
    "clip_by_extent": {"extent": EXTENT},
    "clip_raster_by_extent": {"extent": EXTENT},
    "extract_by_geometry_type": {"geometry_type": "polygons"},
    "split_layer_by_field": {"field": "{grp}"},
    "split_table_by_field": {"field": "{grp}"},
    "traverse_from_bearings": {"x": X, "y": Y, "crs": SRID},
    "bearing_and_distance_to_line": {"crs": SRID},
    "points_from_table": {"crs": SRID},
    "lines_from_start_and_end_columns": {"crs": SRID},
    "geometry_from_wkt_column": {"crs": SRID},
    "geometry_from_wkb_column": {"crs": SRID},
    "point_from_coordinates": {"x": 16.5, "y": 45.0},
    "polygon_from_extent": {"extent": (16.0, 45.0, 17.0, 46.0)},
    "check_undershoots": {"distance": 10},
    "check_coordinates_in_range": {"extent": EXTENT},
    "check_small_angles": {"angle": 50},
    "remove_spikes": {"angle": 50},
    "check_overshoots": {"distance": 30},
    "trim_overshoots": {"distance": 30},
    "extend_to_nearest_line": {"distance": 10},
    "delete_short_line_ends": {"length": 121},
    "check_small_segments": {"minimum_length": 20},
    "check_small_polygons": {"minimum_area": 3000},
    "erase_inside_buffer": {"distance": 5},
    "areal_interpolation": {"source_fields": "{num:q}"},
    "snap_line_ends_together": {"distance": 10},
    "simplify_coverage": {"tolerance": 5},
    "flood_extent_by_water_level": {"level": 180},
    "stream_network": {"limit": 5},
    "resample_raster": {"cell_size": 15},
    "rearrange_bands": {"order": "4, 1, 3, 2"},
    "set_nodata_value": {"value": -1},
    "values_to_nodata": {"minimum": 0, "maximum": 100},
    "change_data_type": {"type": "whole numbers, 8 bit (0 to 255)"},
    "tile_coverage": {"highest_zoom": 14},
    "vector_to_web_tiles": {"highest_zoom": 14},
    "vector_to_mbtiles": {"highest_zoom": 14},
    "find_projection": {"longitude": 16.5, "latitude": 45.1},
    "reproject_vector": {"crs": 32633},
    "transform_with_pipeline": {"crs": 32633},
    "grid_shift_transformation": {"crs": 32633},
    "fit_coordinates_to_control_points": {"to_x_field": "{x2}", "to_y_field": "{y}"},
    "projection_details": {"crs": 3765},
    "scale_distortion_raster": {"crs": 32633, "cells": 20},
    "assign_vector_projection": {"crs": 32633},
    "reproject_raster": {"crs": 32633},
    "assign_raster_projection": {"crs": 32633},
    "transform_coordinate_table": {"from_crs": SRID, "to_crs": 4326},
    "near_table": {"distance": 20},
    "export_to_csv": {"coordinates": "x and y"},
    "export_to_excel": {"coordinates": True},
    "export_to_opendocument": {"coordinates": True},
    "convert_raster_format": {"format": "JPEG"},
    "compress_raster": {"method": "JPEG"},
    "moving_average_interpolation": {"radius": 300, "second_radius": 100},
    "data_metrics_grid": {"radius": 100, "second_radius": 30},
    "join_by_nearest": {"maximum_distance": 20},
    "digital_numbers_to_reflectance": {"gain": 0.01},
    "line_substring": {"start": 10, "end": 40},
    "snap_to_layer": {"distance": 20},
    "service_areas_by_straight_distance": {"distance": 50},
    "collect_values_in_polygons": {"value_field": "{grp}"},
    "raster_calculator": {"formula": "A * 2 + B"},
    "conditional_raster": {"condition": "A > B"},
    "reclassify_by_layer": {
        "from_field": "{id}",
        "value_field": "{num}",
        "other_values": "keep",
    },
    "accuracy_assessment": {"field": "{whole}"},
    "rotate_raster": {"angle": 30},
    "attach_colour_table": {"colours": "1=red; 3=#00ff00"},
    "set_band_names": {"names": "a, b, c"},
    "edit_raster_metadata": {"changes": "SOURCE = Survey"},
    "xyz_to_raster": {"crs": SRID},
    "set_colour_interpretation": {"colours": "red, green, blue"},
    "set_raster_extent": {"west": X, "south": Y, "east": X + 400, "north": Y + 400},
    "expand_raster_canvas": {"north": 3, "west": -2},
    "least_cost_corridor": {"tolerance": 300},
    "expand_regions": {"classes": "3"},
    "shrink_regions": {"classes": "1"},
    "pixel_trend_over_time": {"least_values": 2},
    "pixel_correlation": {"least_pairs": 2},
    "compare_with_value": {"value": 100},
    "weighted_sum": {"weights": "2, 1"},
    "weighted_overlay": {"weights": "60, 40"},
    "reclassify_by_table": {"table": ":100=1; 100:=2"},
    "replace_values": {"replacements": "1=10; 2=nodata"},
    "inverse_distance_weighting": {"field": "{num}"},
    "dbscan_clustering": {"distance": 100, "minimum_features": 2},
    "cluster_within_distance": {"distance": 30},
    "k_means_clustering": {"clusters": 2},
    "global_morans_i": {"neighbours": 3},
    "local_morans_i": {"neighbours": 3},
    "hot_spot_analysis_gi_star": {"neighbours": 3},
    "repeat_rows": {"new_field": "copy_number"},
    "paired_t_test": {"field": "{num}", "other_field": "{whole}"},
    "mann_whitney_test": {"field": "{num}", "group_field": "{grp}"},
    "kolmogorov_smirnov_test": {"field": "{num}", "group_field": "{grp}"},
    "confidence_interval": {"repetitions": 200},
    "fit_distribution": {"field": "{length}"},
    "curve_fitting": {"x_field": "{x}", "y_field": "{num}"},
    "linear_regression": {"x_field": "{num}", "y_field": "{whole}"},
    "pearson_correlation": {"x_field": "{num}", "y_field": "{whole}"},
    "spearman_correlation": {"x_field": "{num}", "y_field": "{whole}"},
    "box_plot": {"field": "{length}", "whiskers": 0.5},
    "polar_plot": {"direction_field": "{bearing}"},
    "scatter_plot": {"x_field": "{num}", "y_field": "{whole}"},
    "chi_square_test": {"x_field": "{grp}", "y_field": "{flag}"},
    "ndvi": {"red": 1, "near_infrared": 2},
    "evi": {"blue": 1, "red": 2, "near_infrared": 3},
    "savi": {"red": 1, "near_infrared": 2},
    "ndwi": {"green": 1, "near_infrared": 2},
    "mndwi": {"green": 1, "shortwave_infrared": 2},
    "ndmi": {"near_infrared": 1, "shortwave_infrared": 2},
    "ndbi": {"shortwave_infrared": 1, "near_infrared": 2},
    "nbr": {"near_infrared": 1, "shortwave_infrared": 2},
    "custom_normalized_difference": {"first_band": 1, "second_band": 2},
    "evi2": {"red": 1, "near_infrared": 2},
    "msavi2": {"red": 1, "near_infrared": 2, "scale": 1000},
    "osavi": {"red": 1, "near_infrared": 2, "scale": 1000},
    "gndvi": {"green": 1, "near_infrared": 2},
    "ndre": {"red_edge": 1, "near_infrared": 2},
    "arvi": {"blue": 1, "red": 2, "near_infrared": 3},
    "vari": {"red": 1, "green": 2, "blue": 3},
    "excess_green": {"red": 1, "green": 2, "blue": 3},
    "gli": {"red": 1, "green": 2, "blue": 3},
    "dvi": {"red": 1, "near_infrared": 2},
    "ratio_vegetation_index": {"red": 1, "near_infrared": 2},
    "cigreen": {"green": 1, "near_infrared": 2},
    "cirededge": {"red_edge": 1, "near_infrared": 2},
    "lai_from_evi": {"blue": 1, "red": 2, "near_infrared": 3, "scale": 200},
    "fractional_vegetation_cover": {"red": 2, "near_infrared": 1},
    "awei": {
        **{"blue": 1, "green": 2, "near_infrared": 3, "shortwave_infrared": 4},
        "second_shortwave_infrared": 5,
    },
    "msi": {"near_infrared": 1, "shortwave_infrared": 2},
    "ndsi": {
        **{"green": 1, "near_infrared": 2, "shortwave_infrared": 3},
        **{"result": "snow", "limit": 0.1, "scale": 1000},
    },
    "ndti": {"red": 1, "green": 2},
    "ndci": {"red": 1, "red_edge": 2},
    "bsi": {"blue": 1, "red": 2, "near_infrared": 3, "shortwave_infrared": 4},
    "urban_index": {"near_infrared": 1, "shortwave_infrared": 2},
    "iron_oxide_ratio": {"blue": 1, "red": 2},
    "clay_minerals_ratio": {
        **{"shortwave_infrared": 1, "second_shortwave_infrared": 2},
    },
    "bai": {"red": 1, "near_infrared": 2, "scale": 1000},
    "best_pixel_composite": {"red": 1, "near_infrared": 2},
    "minimum_distance_classification": {"most_distance": 30},
    "spectral_angle_mapper": {"most_degrees": 10},
    "neural_network_classification": {"layers": "5", "iterations": 20},
    "regression_from_samples": {"trees": 5},
    "object_based_classification": {"size": 4},
    "tasseled_cap": {
        **{"blue": 1, "green": 2, "red": 3, "near_infrared": 4},
        **{"shortwave_infrared": 5, "second_shortwave_infrared": 6, "scale": 1000},
    },
    "spectral_unmixing": {"material_field": "{grp}"},
    "change_vector_analysis": {"least": 1},
    "change_detection_pca": {"result": "classes"},
    "brightness_temperature": {"gain": 0.05},
    "land_surface_temperature": {"unit": "kelvin"},
    "dnbr_burn_severity": {"near_infrared": 1, "shortwave_infrared": 2},
    "join_by_field": NAMES,
    "join_by_several_fields": {"fields": "{name:q}"},
    "flatten_relationship": NAMES,
    "keep_matching_rows": NAMES,
    "find_unmatched_rows": NAMES,
    "full_join": NAMES,
    "check_relationship": NAMES,
    "lookup_values": {"field": "{name}", "code_field": "{name}"},
    "pivot": {"row_fields": "{grp:q}"},
    "unpivot": {"fields": "{num:q}, {whole:q}", "keep_fields": "{name:q}"},
    "date_series": {"start": "2026-01-31", "end": "2026-04-01"},
    "common_rows": {"fields": "{grp:q}, {flag:q}"},
    "sort_table": {"fields": "{grp:q}, {num:q} desc"},
    "create_table": {"fields": "name: text; pop: integer", "empty_rows": 2},
    "delete_rows_by_condition": {"condition": "{num:q} > 3"},
    "remove_small_patches": {"size": 2},
    "densify_by_interval": {"interval": 20},
    "snap_points_to_grid": {"size": 25},
    "reduce_precision": {"size": 1},
    "remove_small_parts": {"width": 25, "height": 25},
    "rotate": {"angle": 30},
    "scale": {"x_factor": 2, "y_factor": 0.5},
    "array_of_translated_features": {"east": 50},
    "extend_lines": {"start": 10},
    "connect_points_by_table": {"from_field": "{id}", "to_field": "{parent}"},
    "offset_lines": {"distance": 5},
    "array_of_offset_lines": {"spacing": 5},
    "buffer": {"distance": 10},
    "single_sided_buffer": {"distance": 10},
    "wedge_buffer": {"radius": 50},
    "square_grid": {"size": 70},
    "rectangular_grid": {"width": 70, "height": 40},
    "hexagon_grid": {"side": 50},
    "point_grid": {"width": 100, "height": 50},
    "line_grid": {"width": 70, "height": 40},
    "graticule": {"interval": 0.001},
    "map_tile_grid": {"zoom": 18},
    "split_lines_by_maximum_length": {"length": 30},
    "points_along_lines": {"spacing": 25},
    "eliminate_small_polygons": {"area": 3000},
    "locate_by_measure": {"measure": 3},
    "segments_by_measure_range": {"lowest": 2, "highest": 6},
    "reduce_to_two_dimensions": {"fields": "{num:q}, {whole:q}, {length:q}, {low:q}"},
    "find_number_of_clusters": {"fields": "{num:q}, {whole:q}, {length:q}, {low:q}"},
    "detect_local_outliers": {"fields": "{num:q}, {whole:q}, {length:q}, {low:q}"},
    "filter_vertices_by_m": {"lowest": 1},
    "random_points_with_minimum_spacing": {"spacing": 30},
    "triangle_grid": {"side": 60},
    "map_sheet_index": {"scale": 150},
    "strip_map_index": {"scale": 300, "height": 100},
    "letters_as_polygons": {"text": "Čazma 1", "x": 16.5, "y": 45.0},
    "split_layer_by_grid": {"width": 150, "height": 130},
    "split_tracks_at_gaps": {"maximum_distance": 110},
    "detect_stops": {"distance": 300},
    "tracks_within_distance": {"distance": 80, "minimum_time": 1},
    "segments_by_elevation_range": {"lowest": 102, "highest": 105},
    "calibrate_measures": {"maximum_distance": 50},
    "quantize_coordinates": {"digits": 0},
    "wrap_around_x": {"x": X + 200, "move": 1000},
    "filter_vertices_by_z": {"lowest": 103},
    "build_tracks_from_points": {"time_field": "{day}"},
    "regular_points": {"spacing": 50},
    "regular_points_in_polygons": {"spacing": 20},
    "dot_density": {"amount_per_dot": 1},
    "geometry_by_expression": {"wkt": _POINT},
    "indicator_kriging": {"limit": 5},
    "isochrone_contours": {**ONE_WAY, "interval": 50},
    "one_way_dead_ends": ONE_WAY,
    "service_area_lines": {**ONE_WAY, "limits": "150"},
    "service_area_polygons": {**ONE_WAY, "limits": "150"},
    "closest_facility": ONE_WAY,
    "location_allocation": ONE_WAY,
    "assign_points_to_facilities": {**ONE_WAY, "capacity": 3},
    "correct_lens_distortion": {"k1": 0.1},
    "georeference_image": {
        "points": f"0, 0, {X}, {Y + 2000}; 200, 0, {X + 2000}, {Y + 2000};"
        f" 0, 200, {X}, {Y}; 200, 200, {X + 2000}, {Y}",
        "crs": SRID,
        "cell_size": 7,
    },
    "perspective_correction": {
        "corners": f"{X}, {Y}; {X + 300}, {Y + 20}; {X + 290}, {Y - 300}; {X},"
        f" {Y - 290}"
    },
    "import_dxf": {"crs": SRID},
    "import_from_url": {"url": "/towns.geojson"},
    "import_from_ogc_api": {"url": "/ogc", "collection": "towns"},
    "import_from_arcgis_service": {"url": "/x/FeatureServer/0"},
    "import_from_wms": {"url": "/wms", "layer_name": "roads", "width": 200},
    "import_from_wmts": {"url": "/tiles/{{z}}/{{x}}/{{y}}.png", "width": 200},
    "import_from_wcs": {"url": "/wcs", "coverage": "dem"},
    "import_from_wfs": {"url": "/wfs", "layer_name": "towns"},
    "split_samples_by_area": {"size": 100, "parts": 2},
    "encode_categories": {"fields": "{grp:q}, {flag:q}"},
    "interaction_features": {"fields": "{num:q}, {whole:q}"},
    "neighbourhood_features": {"fields": "{num:q}, {whole:q}"},
    "train_random_forest_classifier": {
        "fields": "{num:q}, {whole:q}, {length:q}",
        "trees": 5,
    },
    "train_extra_trees_classifier": {
        "fields": "{num:q}, {whole:q}, {length:q}",
        "trees": 5,
    },
    "train_random_forest_regression": {"trees": 5},
    "random_forest_classification": {"trees": 5},
    "train_gradient_boosting_classifier": {
        "fields": "{num:q}, {whole:q}, {length:q}",
        "rounds": 5,
        "min_leaf": 1,
    },
    "train_gradient_boosting_regression": {"rounds": 5, "min_leaf": 1},
    "train_neural_network_classifier": {
        "fields": "{num:q}, {whole:q}, {length:q}",
        "iterations": 20,
        "layers": "5",
    },
    "train_neural_network_regression": {"iterations": 20, "layers": "5"},
    "train_forecast_model": {"value_field": "{num}", "steps_back": 2},
    "cross_validation": {"parts": 2},
    "spatial_cross_validation": {"size": 50, "parts": 2},
    "learning_curve": {"parts": 2},
    "tune_model_settings": {"parts": 2, "tries": 2},
    "compare_models": {"parts": 2},
    "gaussian_mixture_clusters": {"clusters": 2, "fields": "{num:q}, {whole:q}"},
    "hdbscan_clustering": {"smallest_cluster": 2},
    "optics_clustering": {"minimum_features": 2, "distance": 500},
    "regions_of_similar_neighbours": {"regions": 2, "fields": "{num:q}, {whole:q}"},
    "factorize_into_parts": {"fields": "{whole:q}, {length:q}, {low:q}", "parts": 2},
    "find_similar_places": {"size": 5},
    "export_training_chips": {"size": 8},
    "detect_anomalies": {"fields": "{num:q}, {whole:q}, {length:q}, {low:q}"},
    "train_decision_tree": {"fields": "{num:q}, {whole:q}, {length:q}"},
    "train_support_vector_classifier": {"fields": "{num:q}, {whole:q}, {length:q}"},
    "train_logistic_regression": {"fields": "{num:q}, {whole:q}, {length:q}"},
    "train_naive_bayes_classifier": {"fields": "{num:q}, {whole:q}, {length:q}"},
    "train_nearest_neighbour_classifier": {
        "fields": "{num:q}, {whole:q}, {length:q}",
        "neighbours": 2,
    },
    "change_detection_difference": {"limit": 0.5},
    "peaks_and_pits": {"radius": 2, "at_edge": True},
    "filter_terrain_model": {"slope": 8},
    "cast_shadows": {"date": "2026-01-15", "time": "15:15"},
    "horizon_angle": {"direction": 300},
    "hours_of_sunlight": {"date": "2026-01-15", "minutes": 60},
    "solar_radiation": {
        "date": "2026-01-15",
        "end_date": "2026-02-20",
        "minutes": 60,
    },
    "flood_depth": {"level": 160},
    "3d_within_distance": {"distance": 60},
    "3d_distance": {"maximum_distance": 500},
    "3d_shortest_line": {"maximum_distance": 500},
    "drape_on_triangles": {"missing": -5},
    **{
        tool: {"neighbours": 3}
        for tool in (
            *("global_gearys_c", "join_count_statistics", "local_entropy"),
            *("spatial_weights_table", "spatial_lag", "bivariate_morans_i"),
        )
    },
    "getis_ord_general_g": {"neighbours": 3, "field": "{whole}"},
    "space_time_dbscan": {"distance": 200, "time_distance": 60, "minimum_features": 2},
    "hierarchical_clustering": {"clusters": 3},
    "k_means_on_attributes": {"clusters": 3},
    "ordinary_least_squares": {"field": "{whole}", "fields": "{num:q}"},
    "geographically_weighted_regression": {"field": "{whole}", "fields": "{num:q}"},
    "principal_components_of_fields": {"fields": "{num:q}, {whole:q}"},
    "location_quotient": {"field": "{whole}", "total_field": "{id}"},
    "diversity_index": {"fields": "{whole:q}, {id:q}"},
    "weighted_overlay_of_fields": {"weights": "{whole:q}=2; {num:q}=-1"},
}

PICTURE, DRAWING = {"raster": "picture"}, {"raster": "drawing"}
MANY = {"points": "many points"}

INPUTS: dict[str, dict[str, str]] = {
    "flow_accumulation": {"direction": "@direction"},
    "buffer": {"layer": "lines"},
    "select_within_distance": {"other": "two points"},
    "extract_within_distance": {"other": "two points"},
    "distance_to_nearest_feature": {"near": "two points"},
    "bearing_to_nearest_feature": {"near": "two points"},
    "closest_points": {"near": "two points"},
    "canny_edges": DRAWING,
    "fix_geometries": {"layer": "polygons:invalid"},
    "join_by_location": {"join": "points"},
    "join_by_location_summary": {"join": "points"},
    "join_by_nearest": {"join": "points"},
    "change_data_type": {"raster": "four bands"},
    "raster_band_scatter_plot": {"raster": "four bands"},
    "simplify_coverage": {"layer": "coverage"},
    "dissolve_coverage": {"layer": "coverage"},
    "locate_by_measure": {"layer": "routes:m"},
    "segments_by_measure_range": {"layer": "routes:m"},
    "extract_z_values": {"layer": "lines:z"},
    "climb_along_line": {"layer": "lines:z"},
    "3d_length": {"layer": "lines:z"},
    "3d_perimeter": {"layer": "polygons:z"},
    "shift_longitude": {"layer": "polygons:degrees"},
    "split_at_antimeridian": {"layer": "polygons:degrees"},
    "grid_shift_transformation": {"grid": "shifts.gsb"},
    "orthogonalize": {"layer": "lines"},
    "polygon_centerlines": {"layer": "strips"},
    "coverage_edges": {"layer": "coverage"},
    "check_degenerate_polygons": {"layer": "polygons:invalid"},
    "check_small_angles": {"layer": "lines"},
    "remove_spikes": {"layer": "lines"},
    "check_missing_border_vertices": {"layer": "borders"},
    "add_missing_border_vertices": {"layer": "borders"},
    "check_polygon_has_one_label_point": {"points": "points"},
    "frechet_distance": {"layer": "routes", "other": "lines"},
    "3d_slope_of_lines": {"layer": "lines:z"},
    "extract_m_values": {"layer": "routes:m"},
    "check_trajectories": {"layer": "routes:zm"},
    "split_tracks_at_gaps": {"layer": "lines:m"},
    "closest_point_of_approach": {"layer": "routes:m", "other": "routes:m"},
    "tracks_within_distance": {"layer": "routes:m", "other": "routes:m"},
    "segments_by_elevation_range": {"layer": "routes:z"},
    "interpolate_measure_at_points": {"lines": "routes:m"},
    "variable_width_buffer_by_m": {"layer": "routes:m"},
    "filter_vertices_by_m": {"layer": "routes:m"},
    "filter_vertices_by_z": {"layer": "routes:z"},
    "homogenize_collections": {"layer": "polygons:mixed"},
    "swap_ordinates": {"layer": "lines:zm"},
    "geodesic_line": {"layer": "lines:degrees"},
    "extract_selected_features": {"layer": "polygons:selected"},
    "delete_selected_features": {"layer": "polygons:selected"},
    "check_validity": {"layer": "polygons:invalid"},
    "check_self_intersections": {"layer": "polygons:invalid"},
    "check_duplicate_vertices": {"layer": "lines:invalid"},
    "check_empty_geometries": {"layer": "polygons:mixed"},
    "check_gaps": {"layer": "ring"},
    "fill_gaps": {"layer": "ring"},
    "check_sliver_polygons": {"layer": "strips"},
    "line_intersections": {"other": "lines"},
    "shared_paths": {"overlay": "lines:in place"},
    "hash_values": {"rows": "points"},
    "export_to_csv": {"rows": "points"},
    "export_to_excel": {"rows": "points"},
    "export_to_opendocument": {"rows": "points"},
    "export_to_sql": {"rows": "points"},
    "export_to_gpx": {"layer": "routes:m"},
    "convert_raster_format": {"raster": "picture"},
    "compress_raster": {"raster": "picture"},
    "rearrange_bands": {"raster": "four bands"},
    "remove_small_patches": {"raster": "classes"},
    "group_regions": {"raster": "classes"},
    "patch_area": {"raster": "classes"},
    "raster_to_polygons": {"raster": "classes"},
    "cross_tabulate_rasters": {"raster": "classes", "second": "classes"},
    "change_matrix": {"before": "classes", "after": "classes"},
    "zonal_histogram": {"raster": "classes"},
    "zonal_majority": {"raster": "classes"},
    "unique_values_report": {"raster": "classes"},
    "replace_values": {"raster": "classes"},
    "weighted_overlay": {"rasters": "classes"},
    "import_csv_with_coordinates": {"file": "points.csv"},
    "import_table": {"file": "points.csv"},
    "georeference_image": {"file": "photo.png"},
    "stitch_photos": {"photos": "photo.png"},
    "import_geotagged_photos": {"photos": "photo.jpg"},
    "contrast_stretch": PICTURE,
    "connected_components": {"raster": "classes"},
    "count_objects": {"raster": "classes"},
    "white_balance": PICTURE,
    "decorrelation_stretch": PICTURE,
    "colour_space_conversion": PICTURE,
    "haze_removal": PICTURE,
    "keypoints_orb": DRAWING,
    "line_detection": DRAWING,
    "circle_detection": DRAWING,
    "find_text_areas": DRAWING,
    "template_matching": {"raster": "drawing", "template": "piece"},
    "register_by_keypoints": {"raster": "drawing", "reference": "drawing"},
    "align_image_to_reference": {"raster": "drawing", "reference": "drawing"},
    "perspective_correction": {"raster": "drawing"},
    "bivariate_spline": MANY,
    "regression_kriging": MANY,
    "ordinary_kriging": MANY,
    "universal_kriging": MANY,
    "indicator_kriging": MANY,
    "variogram": MANY,
    "interpolation_cross_validation": MANY,
    "alternative_paths": {"points": "two points"},
    "closest_facility": {"facilities": "two points"},
    "assign_points_to_facilities": {"facilities": "two points"},
    "maximum_flow": {"points": "two points"},
    "import_dxf": {"file": "lines.dxf"},
    "import_gpx": {"file": "trip.gpx"},
    "import_openstreetmap_file": {"file": "town.osm"},
    "import_raster_file": {"file": "heights.tif"},
    # Bands that say the same cannot be used, so the images must not be equal.
    "maximum_likelihood_classification": {"images": "picture+heights"},
    "mahalanobis_classification": {"images": "picture+heights"},
    "augment_training_chips": {"file": "chips.zip"},
    "cluster_large_rasters": {"raster": "four bands"},
    "awei": {"image": "six bands"},
    "tasseled_cap": {"image": "six bands"},
    "minimum_noise_fraction": {"image": "picture"},
    "independent_components": {"image": "picture"},
    "spectral_unmixing": {"images": "picture+heights"},
    "best_pixel_composite": {"images": "four bands"},
    "land_surface_temperature": {"temperature": "heights", "ndvi": "index"},
    "export_training_chips": {"image": "picture"},
    "combine_classifiers": {"models": "classifiers"},
    "compare_models": {"models": "classifiers"},
    "evaluate_regression": {"model": "regression"},
    "forecast_time_series": {"model": "forecast"},
    "predict_to_raster": {"model": "bands"},
    "prediction_uncertainty_raster": {"model": "bands"},
    "area_where_the_model_applies": {"model": "bands"},
    "xyz_to_raster": {"file": "grid.xyz"},
    "reclassify_by_layer": {"raster": "classes"},
    "clean_near_black_collar": {"raster": "picture"},
    "add_alpha_band": {"raster": "picture"},
    "attach_colour_table": {"raster": "classes"},
    "palette_to_rgb": {"raster": ":palette"},
    "rgb_to_palette": {"raster": "picture"},
    "set_band_names": {"raster": "picture"},
    "set_colour_interpretation": {"raster": "picture"},
    "raster_boundary_lines": {"raster": "classes"},
    "raster_to_lines": {"raster": "classes"},
    "expand_regions": {"raster": "classes"},
    "boundary_clean": {"raster": "classes"},
    "edge_density": {"raster": "classes"},
    "landscape_diversity": {"raster": "classes"},
    "zonal_fill": {"zones": "classes"},
    "zonal_statistics_by_raster_zones": {"zones": "classes"},
    "least_cost_corridor": {"ends": "lines:one"},
    "shrink_regions": {"raster": "classes"},
    "core_area": {"raster": "classes"},
    "patch_density": {"raster": "classes"},
    "connectivity_of_patches": {"raster": "classes"},
    "accuracy_assessment": {"raster": "classes"},
    "raster_sampling": {"raster": "classes"},
    "band_correlation": {"raster": "four bands"},
    "fuzzy_overlay": {"rasters": "@membership"},
    "cross_sections": {"lines": "lines"},
    "intervisibility": {"targets": "points"},
    "visible_area_in_2d": {"points": "points", "obstacles": "polygons"},
    "burn_streams": {"streams": "lines"},
    "identify_sinks": {"heights": "hollows"},
    "breach_depressions": {"heights": "hollows"},
    "height_above_nearest_drainage": {"heights": "hollows"},
    "runoff_curve_number": {"curve_numbers": "curve numbers"},
    **{
        tool: {"layer": "solids"}
        for tool in (
            *("volume", "3d_area", "make_solid", "check_planar"),
            *("triangulate_surface", "3d_convex_hull", "export_3d_model"),
        )
    },
    "drape_on_triangles": {"layer": "lines", "triangles": "solids"},
    "3d_centroid": {"layer": "solids"},
    "rotate_in_3d": {"layer": "solids"},
    "3d_line_interpolation": {"layer": "lines"},
    "linear_directional_mean": {"layer": "lines"},
    "directional_histogram": {"layer": "lines"},
    "huff_model": {"customers": "polygons", "stores": "points"},
    **{
        tool: {"layer": "solids", "overlay": "solids"}
        for tool in ("3d_intersection", "3d_difference", "3d_union")
    },
}

PORTS: dict[tuple[str, str], str] = {
    ("vector", "points"): "points",
    ("vector", "lines"): "lines",
    ("vector", "sources"): "points",
    ("vector", "network"): "streets",
    ("vector", "facilities"): "points",
    ("vector", "candidates"): "points",
    ("vector", "origins"): "points",
    ("vector", "destinations"): "points",
    ("vector", "destination"): "one point",
    ("vector", "start"): "one point",
    ("raster", "image"): "four bands",
    ("raster", "images"): "four bands",
    ("raster", "before"): "four bands",
    ("raster", "after"): "four bands",
    ("raster", "quality"): "classes",
    ("raster", "direction"): "@direction",
    ("raster", "accumulation"): "@accumulation",
    ("raster", "streams"): "@streams",
    ("raster", "slope"): "@slope",
    ("file", "file"): "towns.geojson",
    ("model", "model"): "classifier",
    ("raster", "rasters"): "heights",
    ("point_cloud", "clouds"): "cloud",
    ("vector", "line"): "lines:one",
}
"""Test data by the type and name of an input."""

TOGETHER: dict[tuple[str | None, str, Any], dict[str, Any]] = {
    ("season_or_quarter", "hemisphere", "southern"): {"period": "season"},
    ("season_or_quarter", "season_starts", "equinoxes and solstices"): {
        "period": "season"
    },
    ("hausdorff_distance", "layer_key", "id"): {"other_key": "{parent}"},
    ("hausdorff_distance", "other_key", "id"): {"layer_key": "{parent}"},
    ("frechet_distance", "layer_key", "id"): {"other_key": "{parent}"},
    ("frechet_distance", "other_key", "id"): {"layer_key": "{parent}"},
    ("calibrate_measures", "line_field", "id"): {"point_line_field": "{parent}"},
    ("calibrate_measures", "point_line_field", "id"): {"line_field": "{id}"},
    # For all tools with these settings.
    (None, "cost", "time"): {"default_speed": 50},
    (None, "around", "point"): AROUND,
    (None, "cost", "field"): {"cost_field": "{whole}"},
    (None, "cost_field", "whole"): {"cost": "field"},
    ("isochrone_contours", "cost", "time"): {"default_speed": 1, "interval": 0.5},
    ("isochrone_contours", "cost", "field"): {
        "cost_field": "{whole}",
        "interval": 1,
    },
    ("isochrone_contours", "cost_field", "whole"): {"cost": "field", "interval": 1},
    ("fill_empty_values", "fill_with", "other field"): {"other_field": "{whole}"},
    ("change_field_type", "type", "date"): {"fields": "{day:q}"},
    ("change_field_type", "type", "datetime"): {"fields": "{until:q}"},
    ("field_calculator", "type", "boolean"): {"expression": "{num:q} > 3"},
    ("field_calculator", "type", "date"): {"expression": "{until:q}"},
    ("field_calculator", "type", "datetime"): {"expression": "{day:q}"},
    ("number_to_text", "thousands_separator", "point"): {"decimal_separator": "comma"},
    ("export_to_csv", "decimal_comma", True): {"delimiter": "semicolon"},
    ("import_from_url", "format", "Shapefile (zip)"): {"url": "/towns.zip"},
    ("import_from_url", "format", "CSV"): {"url": "/points.csv"},
    ("import_from_url", "format", "GPX"): {"url": "/trip.gpx"},
    ("global_morans_i", "neighbourhood", "within distance"): {"distance": 200},
    ("local_morans_i", "neighbourhood", "within distance"): {"distance": 200},
    ("hot_spot_analysis_gi_star", "neighbourhood", "within distance"): {
        "distance": 200
    },
    ("cloud_mask_from_quality_band", "kind", "other: list of values"): {
        "numbers": "1, 2"
    },
    ("cloud_mask_from_quality_band", "kind", "other: list of bits"): {"numbers": "1"},
    **{
        (tool, "neighbourhood", "within distance"): {"distance": 200}
        for tool in (
            *("global_gearys_c", "getis_ord_general_g", "join_count_statistics"),
            *("local_entropy", "spatial_weights_table", "spatial_lag"),
            "bivariate_morans_i",
        )
    },
    ("cluster_by_relation", "relation", "own pattern"): {"pattern": "T********"},
}
"""Settings that a choice of another setting needs, by tool, setting and value."""

for _tool, _field in (
    ("cross_table", "value_field"),
    ("bar_chart", "value_field"),
    ("polar_plot", "value_field"),
    ("time_series_chart", "value_field"),
):
    for _statistic in STATISTICS:
        TOGETHER[_tool, "statistic", _statistic] = {_field: "{whole}"}

for _unit, (_kind, *_) in UNITS.items():
    _same = next(u for u, (k, *_) in UNITS.items() if k == _kind and u != _unit)
    TOGETHER["unit_conversion", "from_unit", _unit] = {"to_unit": _same}
    TOGETHER["unit_conversion", "to_unit", _unit] = {"from_unit": _same}

BANDS_OF_AN_IMAGE: dict[str | tuple[str, str], str] = {
    **dict.fromkeys(
        (
            *("burn_features_into_raster", "align_image_to_reference"),
            "register_by_keypoints",
        ),
        "the result has all bands",
    ),
    "template_matching": "the piece has to have the same bands",
    "raster_histogram": "the number of the band is in the result",
    "raster_band_scatter_plot": "the numbers of the bands are in the result",
    "pansharpening": "the band is that of the second raster",
    "change_detection_difference": "the band is that of both rasters",
    "pansharpening_ihs": "the band is that of the second raster",
    "fill_mask_holes": "there are no holes",
    **dict.fromkeys(
        ("unique_values_report", "raster_surface_volume", "landscape_diversity"),
        "the other band has the same values",
    ),
    **dict.fromkeys(
        (
            ("canopy_height_model", "ground_band"),
            ("topographic_correction", "heights_band"),
            ("raster_difference", "subtract_band"),
            ("phase_correlation_shift", "second_band"),
            ("displacement_field", "second_band"),
        ),
        "with several bands, GDAL also fills empty cells that touch others",
    ),
}
"""Tools for which a raster with one band cannot give the same result, and why."""

NEEDS_OTHER_DATA: dict[tuple[str, str], str] = {
    ("georeference_image", "transformation"): "some need more points",
    ("alternative_paths", "connect"): "with line ends only, parts are not connected",
    ("round_trip", "connect"): "with line ends only, parts are not connected",
    ("round_trip", "direction_field"): "one street has no way back",
    ("maximum_flow", "connect"): "with line ends only, parts are not connected",
    ("import_from_url", "format"): "the test server has GeoJSON, CSV and GPX only",
    ("time_series_chart", "period"): "the dates are too far apart for minutes",
    ("import_vector_file", "encoding"): "only for Shapefiles",
    ("import_csv_with_coordinates", "delimiter"): "the file has commas",
    ("evaluate_regression", "answer_field"): "the shared field has classes",
    ("reclassify_by_layer", "to_field"): "the ranges of the test table overlap",
    ("peaks_and_pits", "at_edge"): "there are no peaks inside of the raster",
}
"""Settings with choices that are refused with the test data, and why. The tests of the
tool have to try these choices."""

NO_EFFECT: dict[tuple[str, str], str] = {
    ("fill_empty_values", "other_field"): "only used with another choice",
    ("fuzzy_match", "ignore_case"): "the texts have small letters only",
    ("export_to_gpx", "time_field"): "only used for points",
    ("export_to_svg", "colour_field"): "there is no field with colours",
    ("map_to_image", "point_size"): "there are no points",
    ("find_outliers", "group_field"): "there are few values",
    ("import_dxf", "blocks"): "there are no blocks in the drawing",
    ("import_dxf", "encoding"): "there are no special letters in the drawing",
    ("simplify_coverage", "outer_border"): "the squares cannot be simpler",
    ("flood_extent_by_water_level", "diagonal"): "all low cells share edges",
    ("reproject_raster", "cell_unit"): "only used with a cell size",
    ("join_by_largest_overlap", "keep_unmatched"): "all polygons overlap others",
    ("create_cloud_optimized_geotiff", "overviews"): "the raster is too small",
    ("build_overviews", "method"): "the raster is too small",
    ("local_morans_i", "correct_for_many_tests"): "nothing is significant",
    ("cloud_mask_from_quality_band", "hide_water"): "there is no water",
    ("cloud_mask_from_quality_band", "hide_snow"): "there is no snow",
    ("line_of_sight", "curvature"): "the lines are too short",
    ("fast_simplify", "keep_small"): "no shape disappears",
    ("concave_hull", "holes"): "there are no holes",
    ("origin_and_destination_matrix", "keep_unreachable"): "all can be reached",
    ("fill_mask_holes", "diagonal"): "there are no holes in the mask",
    ("remove_small_objects", "diagonal"): "there is one object",
    ("flood_fill", "diagonal"): "there is one area",
    ("k_means_colours", "same_weight"): "the bands have about the same range",
    ("register_by_keypoints", "movement"): "the images are the same",
    ("register_by_keypoints", "resampling"): "the images are the same",
    ("merge_rasters", "resampling"): "the second is only used at the border",
    ("translate", "up"): "the layer has no heights",
    ("wkt_field", "decimals"): "the coordinates are whole numbers",
    ("betweenness_centrality", "seed"): "all nodes are used",
    **{
        (tool, name): "only used to turn or scale around a point"
        for tool in ("rotate", "scale")
        for name in ("x", "y")
    },
    ("find_projection", "limit"): "few systems fit",
    ("import_from_ogc_api", "extent"): "the test server ignores it",
    ("import_from_wfs", "extent"): "the test server ignores it",
    ("import_from_arcgis_service", "extent"): "the test server ignores it",
    ("import_from_arcgis_service", "layer_name"): "the address names the layer",
    ("import_from_wmts", "layer_name"): "the address has no layers",
    ("import_from_wcs", "extent"): "the test server ignores it",
    ("import_from_wcs", "width"): "the test server ignores it",
    ("check_polygon_coverage", "gap_width"): "there is no gap",
    **dict.fromkeys(
        (
            ("global_morans_i", "distance"),
            ("local_morans_i", "distance"),
            ("hot_spot_analysis_gi_star", "distance"),
        ),
        "only used for one way to find neighbours",
    ),
    ("drape_on_raster", "missing"): "the raster covers the layer",
    ("set_m_from_raster", "missing"): "the raster covers the layer",
    ("shift_longitude", "to"): "all longitudes are positive",
    ("3d_slope_of_lines", "unit"): "each line has the same height everywhere",
    ("white_balance", "percent"): "only used with another method",
    ("template_matching", "count"): "there is one match",
    ("inpaint_gaps", "damaged_value"): "the raster has no such value",
    ("register_by_keypoints", "tolerance"): "the images are the same",
    ("displacement_field", "levels"): "the image is small",
    ("k_means_colours", "seed"): "the same groups are always found",
    ("grabcut_foreground", "rounds"): "one round is enough",
    ("grabcut_foreground", "seed"): "the same area is always found",
    ("bivariate_spline", "error"): "the surface cannot get nearer to the points",
    ("interpolation_cross_validation", "seed"): "all points are used",
    ("merge_lines", "keep_direction"): "all lines go the same way",
    **dict.fromkeys(
        (
            ("train_random_forest_classifier", "test_share"),
            ("train_gradient_boosting_classifier", "test_share"),
            ("train_extra_trees_classifier", "test_share"),
            ("train_decision_tree", "test_share"),
            ("train_support_vector_classifier", "test_share"),
            ("train_nearest_neighbour_classifier", "test_share"),
            ("train_logistic_regression", "test_share"),
            ("train_naive_bayes_classifier", "test_share"),
            ("train_neural_network_classifier", "test_share"),
        ),
        "there are too few samples to keep some back",
    ),
    ("evaluate_classifier", "answer_field"): "it is the field that the model predicts",
    ("confusion_matrix", "answer_field"): "it is the field that the model predicts",
    ("roc_curve", "answer_field"): "it is the field that the model predicts",
    (
        "map_of_prediction_errors",
        "answer_field",
    ): "it is the field that the model predicts",
    ("predict_to_raster", "match_by"): "the bands have the right names and order",
    (
        "prediction_uncertainty_raster",
        "match_by",
    ): "the bands have the right names and order",
    (
        "area_where_the_model_applies",
        "match_by",
    ): "the bands have the right names and order",
    ("hdbscan_clustering", "prefer"): "there are only a few features",
    ("reduce_to_two_dimensions", "neighbours"): "there are only a few rows",
    ("regions_of_similar_neighbours", "nearest"): "only used with another choice",
    ("cluster_large_rasters", "passes"): "all cells are used in the first pass",
    ("cell_statistics", "skip_empty"): "all rasters have the same gaps",
    ("cell_percentile", "skip_empty"): "all rasters have the same gaps",
    ("cell_majority", "skip_empty"): "all rasters have the same gaps",
    ("cell_variety", "skip_empty"): "all rasters have the same gaps",
    ("highest_position", "skip_empty"): "all rasters have the same gaps",
    ("lowest_position", "skip_empty"): "all rasters have the same gaps",
    ("fill_gaps_in_time_series", "method"): "all rasters have the same gaps",
    ("fill_gaps_in_time_series", "extend"): "all rasters have the same gaps",
    ("highest_position", "tie"): "no two rasters have the same value",
    ("lowest_position", "tie"): "no two rasters have the same value",
    **dict.fromkeys(
        (
            ("count_of_values_equal", "value"),
            ("count_of_values_above", "value"),
            ("count_of_values_below", "value"),
        ),
        "the limits come from the second input",
    ),
    ("fill_gaps_in_time_series", "longest_gap"): "all rasters have the same gaps",
    ("add_alpha_band", "transparent_value"): "no cell has one of the values",
    **dict.fromkeys(
        (
            *(
                ("random_raster_other_distribution", name)
                for name in ("shape", "attempts", "probability")
            ),
            *(
                ("fuzzy_membership", name)
                for name in ("midpoint", "width", "steepness")
            ),
            ("fuzzy_overlay", "gamma"),
        ),
        "only used with another choice than the usual one",
    ),
    ("pixel_correlation", "method"): "two pairs are always on a line",
    ("pixel_correlation", "resampling"): "two pairs are always on a line",
    ("fuzzy_overlay", "resampling"): "the rasters have the same cells",
    ("edit_raster_metadata", "remove_others"): "the raster has no other entries",
    ("zonal_minimum_and_maximum_points", "all_equal"): "all values are different",
    ("split_raster_into_tiles", "skip_empty"): "there is one tile",
    ("split_raster_by_polygons", "name_field"): "it changes only the names",
    ("clean_near_black_collar", "colour"): "the picture has no border",
    ("attach_colour_table", "blend"): "it changes only the colours",
    **dict.fromkeys(
        (
            *(
                ("soil_loss_rusle", name)
                for name in (
                    *("rainfall_value", "soil_value"),
                    *("cover_value", "practice_value"),
                )
            ),
            ("runoff_curve_number", "rain_value"),
            ("flood_depth", "level"),
        ),
        "there is a raster instead",
    ),
    **{
        (tool, "distance"): "only used for one way to find neighbours"
        for tool in (
            *("global_gearys_c", "getis_ord_general_g", "join_count_statistics"),
            *("local_entropy", "spatial_weights_table", "spatial_lag"),
            "bivariate_morans_i",
        )
    },
    ("classify_ground_cloth", "terrain"): "the ground is flat",
    ("classify_ground_cloth", "steep_edges"): "the ground is flat",
    ("classify_ground_skewness", "clear_classes"): "a low point makes all ground",
    **dict.fromkeys(
        (
            *(("align_point_clouds_icp", n) for n in ("compare", "start")),
            *(("align_point_clouds_icp", n) for n in ("only_shift", "iterations")),
            *(("align_point_clouds_cpd", n) for n in ("change", "outliers")),
        ),
        "the second cloud is the same, only at another place",
    ),
    ("align_point_clouds_cpd", "stiffness"): "only used to deform",
    ("align_point_clouds_cpd", "reach"): "only used to deform",
    ("remove_outliers", "radius"): "only used with another method",
    ("segment_trees", "spacing"): "there is one tree",
    ("cluster_by_relation", "pattern"): "only used with another choice",
    ("hierarchical_clustering", "fields"): "only used with another choice",
    ("hierarchical_clustering", "method"): "there are only a few features",
}
"""Settings that change nothing with the test data, and why. The tests of the tool have
to show what they do."""

UNITS_OF_THE_LAYER: dict[str, str] = {
    **dict.fromkeys(("find_projection", "best_local_projection"), "lists systems"),
    "transform_with_pipeline": "gives the coordinates of another system",
    "grid_shift_transformation": "gives the coordinates of another system",
    "assign_vector_projection": "gives the coordinates another meaning",
    "swap_x_and_y": "swaps other coordinates",
    "feature_extent_fields": "writes the coordinates of the layer",
    "check_coordinates_in_range": "writes the coordinates of the layer",
    "reduce_precision": "rounds the coordinates of the layer",
    "quantize_coordinates": "rounds the coordinates of the layer",
    **dict.fromkeys(
        ("random_points_with_minimum_spacing", "transect_sampling_points"),
        "the random places are others in another system",
    ),
    "monotone_partition": "level sides are not level in degrees",
    "main_orientation": "squares have two directions that are as good",
    "concave_hull_of_layer": "chooses among triangles that are as good",
    **dict.fromkeys(
        (
            *("square_grid", "rectangular_grid", "hexagon_grid", "line_grid"),
            *("split_layer_by_grid", "triangle_grid", "map_sheet_index"),
        ),
        "the extent has other corners in another system",
    ),
    **dict.fromkeys(
        ("transects", "points_along_lines", "regular_points_in_polygons"),
        "some places are exactly at the end of a line, or on a border",
    ),
    "assign_points_to_facilities": "several assignments are as good",
    "isochrone_contours": "the cells are at other places",
    **dict.fromkeys(
        ("split_with_lines", "node_lines", "constrained_triangulation"),
        "places on a line are a tiny bit beside it in another system",
    ),
    **dict.fromkeys(
        ("voronoi_polygons", "voronoi_lines", "home_range_kernel"),
        "the rectangle around the points is another one",
    ),
    "hub_lines": "the point inside a polygon can be another one",
    "snap_to_layer": "of two corners that are as near, the other one can be used",
    **dict.fromkeys(
        ("create_stationing", "strip_map_index"), "0 degrees can also be 359"
    ),
    **dict.fromkeys(
        ("trace_downstream", "longest_flow_path"),
        "a point is exactly between two cells",
    ),
    "rotate_in_3d": "east is a little different in another system",
    **dict.fromkeys(
        ("ripleys_k_function", "quadrat_count_test"),
        "the rectangle around the features is another one",
    ),
    "incremental_autocorrelation": "some pairs are exactly at one of the distances",
}
"""Tools that measure differently in a layer in degrees, and why."""

SLOW: dict[tuple[str, str], tuple[float, float]] = {
    ("find_projection", "within"): (0, 100),
    ("scale_distortion_raster", "cells"): (2, 300),
    ("raster_to_web_tiles", "highest_zoom"): (0, 17),
    ("raster_to_mbtiles", "highest_zoom"): (0, 17),
    ("split_into_equal_areas", "area"): (200, 1e308),
    ("random_points_in_extent", "count"): (1, 10_000),
    ("rectangular_grid", "width"): (2, 1e308),
    ("split_layer_by_grid", "width"): (2, 1e308),
    ("sobol_points", "count"): (1, 1000),
    ("stratified_random_points", "count"): (1, 10_000),
    ("stratified_random_points", "minimum"): (0, 1_000_000),
    ("random_points_with_minimum_spacing", "spacing"): (2, 1e308),
    ("split_layer_by_grid", "height"): (2, 1e308),
    ("rectangular_grid", "height"): (2, 1e308),
    ("point_grid", "width"): (2, 1e308),
    ("point_grid", "height"): (2, 1e308),
    ("line_grid", "width"): (2, 1e308),
    ("line_grid", "height"): (2, 1e308),
}
"""The range of values to try, for settings that take too long with others. The smallest
value that is allowed is always tried: tools have to refuse too much work at once."""


class Name(str):
    """A field name; ``{name:q}`` puts it in quotes, ``{name:s}`` only doubles them."""

    __slots__ = ()

    def __format__(self, spec: str) -> str:
        if not spec:
            return str(self)
        doubled = self.replace('"', '""')
        return f'"{doubled}"' if spec == "q" else doubled


def field_names(odd: bool = False) -> dict[str, Name]:
    """Return the names of the fields of the test data, ordinary or odd ones."""
    return {key: Name(odd_name(key) if odd else key) for key in COLUMNS}


def filled(value: Any, names: Mapping[str, Name]) -> Any:
    """Put field names into a setting."""
    if isinstance(value, str) and "{" in value:
        return value.format_map(names)
    return value


def field_for(param: Param) -> str:
    """Return the test field for a setting of the kind ``field``."""
    return f"{{{FIELDS.get(param.name, 'num')}}}"


def settings_for(tool: Tool) -> dict[str, Any]:
    """Return settings with which a tool runs, with field names to fill in.

    Raises:
        KeyError: If there is no value for a setting without a default; the text
            says which.
    """
    chosen = dict(SETTINGS.get(tool.id, {}))
    for param in tool.params:
        if param.name in chosen:
            continue
        if param.name == "seed":
            chosen["seed"] = 7
        elif param.default is not REQUIRED:
            continue
        elif param.kind == "field":
            chosen[param.name] = field_for(param)
        else:
            raise KeyError(
                f'add a value for "{param.name}" to SETTINGS["{tool.id}"] in'
                " tests/tool_inputs.py"
            )
    return chosen


@dataclasses.dataclass(frozen=True)
class Source:
    """Which test data an input gets."""

    kind: str
    variant: str = ""

    @classmethod
    def read(cls, text: str) -> Source:
        kind, _, variant = text.partition(":")
        return cls(kind, variant)


def sources_for(tool: Tool, first: str = "polygons") -> dict[str, Source]:
    """Return the test data for each input.

    Args:
        tool: The tool.
        first: Kind of layer for the first input, if it can be any.
    """
    chosen: dict[str, Source] = {}
    for number, port in enumerate(tool.inputs):
        text = INPUTS.get(tool.id, {}).get(port.name) or PORTS.get(
            (port.type, port.name)
        )
        if text is None:
            match port.type:
                case "vector":
                    text = first if number == 0 else "polygons"
                case "raster":
                    text = "heights"
                case "table":
                    text = "rows"
                case "point_cloud":
                    text = "cloud"
                case _:
                    raise KeyError(
                        f'say which data "{port.name}" gets in INPUTS["{tool.id}"] in'
                        " tests/tool_inputs.py"
                    )
        chosen[port.name] = Source.read(text)
    return chosen


# --- the data itself


class Data:
    """Test data, made when it is needed and shared by all tests of a module."""

    def __init__(self, workspace: Workspace, folder: Path, site: WebServer) -> None:
        self.ws = workspace
        self.folder = folder
        self.site = site
        self.made: dict[tuple[Any, ...], Any] = {}
        self._routes()

    def _cached(self, key: tuple[Any, ...], make: Callable[[], Any]) -> Any:
        if key not in self.made:
            self.made[key] = make()
        return self.made[key]

    def context(self) -> RunContext:
        return RunContext(resources={"workspace": self.ws})

    def get(
        self,
        port: Port,
        source: Source,
        extra: Sequence[str] = (),
        number: int = 0,
        *,
        odd: bool = False,
    ) -> Any:
        """Return the data for an input; two data sets if it takes several.

        Args:
            port: The input.
            source: Which data.
            extra: Names of more text fields.
            number: Position of the input; layers of later ones are moved a little.
            odd: Give the fields odd names.
        """
        kind, variant = source.kind, source.variant
        if port.type == "vector":
            more: Any = {
                "extra": extra,
                "odd": odd,
                "moved": number > 0 and variant != "in place",
            }
            if variant == "in place":
                variant = ""
            if variant == "selected":
                return dataclasses.replace(self.vector(kind, **more), fids=(2, 3))
            one = self.vector(kind, variant, **more)
            return [one, self.vector(kind, moved=True)] if port.many else one
        if port.type == "table":
            if kind != "rows":
                return self.vector(kind, variant, extra=extra, odd=odd)
            one = self.table(variant, extra=extra, moved=number > 0, odd=odd)
            return [one, self.table(moved=True)] if port.many else one
        if port.type == "raster":
            kind, _, second = kind.partition("+")
            one = self.raster(kind, variant, moved=number > 0 and not port.many)
            other = self.raster(second or kind, moved=True) if port.many else None
            return [one, other] if port.many else one
        if port.type == "point_cloud":
            one = self.cloud(variant, moved=number > 0)
            return [one, self.cloud(moved=True)] if port.many else one
        if port.type == "model":
            if kind == "classifiers":
                kinds = ("classifier", "decision tree")
                return [self.model(k, odd=odd) for k in kinds]
            return self.model(kind, odd=odd)
        one = self.file(kind)
        return [one, self.file(f"second {kind}")] if port.many else one

    # --- layers and tables

    def _rows(
        self, variant: str, count: int, extra: Sequence[str], moved: bool, odd: bool
    ) -> sql.Composable:
        """Return ``SELECT``: attributes of the first rows, with the number ``i``."""
        names = field_names(odd)
        columns: list[sql.Composable] = []
        for key, (type_, values) in COLUMNS.items():
            if variant == "empty values":
                values = [None] * 8
            elif variant == "extreme values":
                values = EXTREMES[type_]
            elif moved and key in ("num", "whole", "id"):
                values = [None if value is None else value + 3 for value in values]
            elif moved and key == "name":
                values = [value.lower() for value in values]
            texts = [_text(value) for value in values]
            columns.append(
                sql.SQL("({}::text[])[(i - 1) %% 8 + 1] AS {}").format(
                    _literal(texts), identifier(names[key])
                )
            )
        rows = sql.SQL("SELECT i, {} FROM generate_series(1, {}) AS i").format(
            sql.SQL(", ").join(columns), sql.Literal(count)
        )
        typed: list[sql.Composable] = [
            sql.SQL("{}::{} AS {}").format(
                identifier(names[key]),
                sql.SQL(type_),  # ty: ignore[invalid-argument-type]
                identifier(names[key]),
            )
            for key, (type_, _) in COLUMNS.items()
        ]
        typed += [sql.SQL("'keep' AS {}").format(identifier(n)) for n in extra]
        return sql.SQL("SELECT i, {} FROM ({}) AS v").format(
            sql.SQL(", ").join(typed), rows
        )

    def table(
        self,
        variant: str = "",
        *,
        extra: Sequence[str] = (),
        moved: bool = False,
        odd: bool = False,
    ) -> Table:
        """Return a table without geometries; ``moved`` changes some numbers."""
        count = {"empty": 0, "one": 1}.get(variant, 8)

        def make() -> Table:
            query = sql.SQL(
                "SELECT i AS fid, * FROM ({}) AS s"  # i goes away below
            ).format(self._rows(variant, count, extra, moved, odd))
            table = self.ws.create_table(query, name="Tablica")
            with self.ws.connection() as conn:
                conn.execute(
                    sql.SQL("ALTER TABLE {} DROP COLUMN i").format(
                        sql.Identifier(self.ws.schema, table.table)
                    )
                )
            return table

        return self._cached(("table", variant, moved, odd, *extra), make)

    def vector(
        self,
        kind: str,
        variant: str = "",
        *,
        extra: Sequence[str] = (),
        moved: bool = False,
        odd: bool = False,
    ) -> Vector:
        """Return a layer.

        Args:
            kind: One of :data:`SHAPES`.
            variant: One of :data:`VARIANTS`; an ordinary layer if empty.
            extra: Names of more text fields.
            moved: Move it 31 m to the east and 17 m to the north.
            odd: Give the fields odd names.
        """

        def make() -> Vector:
            shapes = _shapes(kind, "" if variant == "empty" else variant)
            srid = 4326 if variant in ("degrees", "date line") else SRID
            geometry = sql.SQL("ST_GeomFromText(w, {})").format(sql.Literal(SRID))
            if moved:
                geometry = sql.SQL("ST_Translate({}, 31, 17)").format(geometry)
            if variant in ("z", "zm"):
                geometry = sql.SQL("ST_Force3DZ({}, 100 + i)").format(geometry)
            if variant in ("m", "zm"):
                geometry = sql.SQL(
                    "CASE WHEN ST_Dimension(w) = 1 THEN ST_AddMeasure({g}, 0, 10)"
                    " ELSE ST_Force3DM({g}, 5) END"
                    if variant == "m"
                    else "ST_Force4D({g}, 100 + i, 5)"
                ).format(g=geometry)
            if variant == "date line":
                # 0.005 degrees for a metre; from both sides of 180 degrees.
                geometry = sql.SQL(
                    "ST_SetSRID(ST_Affine({}, 5e-3, 0, 0, 5e-3,"
                    " CASE WHEN i %% 2 = 0 THEN 179 ELSE -181 END - {} * 5e-3,"
                    " 10 - {} * 5e-3), 4326)"
                ).format(geometry, sql.Literal(X), sql.Literal(Y))
            elif srid != SRID:
                geometry = sql.SQL("ST_Transform({}, 4326)").format(geometry)
            query = sql.SQL(
                "SELECT i AS fid, {} AS geom, s.* FROM ({}) AS s"
                " JOIN unnest({}::text[]) WITH ORDINALITY AS u(w, n) ON n = i"
            ).format(
                geometry,
                self._rows(variant, len(shapes), extra, moved, odd),
                sql.Literal(shapes),
            )
            layer = self.ws.create_vector(
                query, srid=srid, name="Sloj", keep_empty=True
            )
            target = sql.Identifier(self.ws.schema, layer.table)
            with self.ws.connection() as conn:
                conn.execute(sql.SQL("ALTER TABLE {} DROP COLUMN i").format(target))
                if variant == "empty":
                    conn.execute(sql.SQL("DELETE FROM {}").format(target))
            return layer

        return self._cached(("vector", kind, variant, moved, odd, *extra), make)

    # --- rasters

    def raster(
        self, kind: str = "heights", variant: str = "", *, moved: bool = False
    ) -> Raster:
        """Return a raster.

        Args:
            kind: ``heights``, ``hollows``, ``curve numbers``, ``four bands``,
                ``drawing``, ``classes``, ``picture``,
                or ``@`` and the name of an input of the hydrology tools.
            variant: One of :data:`RASTER_VARIANTS`; an ordinary raster if empty.
            moved: Move the cells of an ordinary raster 7 m to the east.
        """
        if kind.startswith("@"):
            return self._cached(
                ("derived", kind, variant), self._derived(kind, variant)
            )
        if variant:
            kind = ""
        moved = moved and not variant
        return self._cached(
            ("raster", kind, variant, moved),
            lambda: self._write(kind, variant, 7 if moved else 0),
        )

    def _derived(self, kind: str, variant: str) -> Callable[[], Raster]:
        def make() -> Raster:
            context = self.context()
            if kind == "@slope":
                return tools.slope(self.raster("heights", variant), context=context)
            if kind == "@membership":
                return tools.fuzzy_membership(
                    self.raster("heights", variant), context=context
                )
            if kind == "@direction":
                return tools.flow_direction_d8(
                    self.raster("heights", variant), context=context
                )
            if kind == "@accumulation":
                return tools.flow_accumulation(
                    self.raster("@direction", variant), context=context
                )
            return tools.stream_network(
                self.raster("@accumulation", variant), limit=5, context=context
            )

        return make

    def _write(self, kind: str, variant: str, east: float) -> Raster:
        base = _surface()
        options: dict[str, Any] = {"nodata": None}
        colours: dict[int, Any] | None = None
        transform = Affine(CELL, 0, CORNER[0] + east, 0, -CELL, CORNER[1])
        crs = CRS.from_epsg(SRID)
        cells: np.ndarray = _bands(base)
        match kind or variant:
            case "heights":
                cells = base[None].astype("float32")
                if east:
                    cells[0] += 40 * np.sin(np.arange(COLS) / 3)
                cells[0, 12:15, 20:23] = -9999
                options["nodata"] = -9999
            case "four bands":
                pass
            case "curve numbers":
                cells = (base / 2.1)[None].astype("float32")
            case "hollows":
                cells = base[None].astype("float32")
                cells[0, 8:11, 8:12] -= 12
                cells[0, 25, 30] -= 4
                cells[0, 30:33, 15:18] -= 20
            case "index":
                cells = (_surface() / 200 - 0.5)[None].astype("float32")
            case "six bands":
                cells = np.concatenate([cells, cells[:2, ::-1, ::-1]])
            case "drawing" | "piece":
                cells = _drawing()[None]
                if kind == "piece":
                    cells = cells[:, 60:90, 60:90]
            case "picture":
                cells = np.stack(
                    [base, base[::-1] * 0.7, base[:, ::-1] * 0.5 + 20]
                ).astype("uint8")
            case "classes" | "palette":
                cells = (base[None] // 20 % 5).astype("uint8")
                # Two cells that only touch at a corner.
                cells[0, 30:34, 5:9] = 0
                cells[0, 31, 6] = cells[0, 32, 7] = 3
                if variant == "palette":
                    colours = {i: (40 * i, 0, 255 - 40 * i, 255) for i in range(5)}
                else:
                    options["nodata"] = 4
            case "no data":
                cells = np.full((4, ROWS, COLS), -9999, "float32")
                options["nodata"] = -9999
            case "nan":
                cells = _bands(base, "float64")
                cells[:, 5:20, 10:40] = NAN
            case "infinite":
                cells[:, 3, 4], cells[:, 8, 8] = INF, -INF
            case "constant":
                cells = np.full((4, ROWS, COLS), 7, "float32")
            case "cell":
                cells = cells[:, :1, :1]
            case "row":
                cells = cells[:, :1, :]
            case "column":
                cells = cells[:, :, :1]
            case "bytes":
                cells = _bands(
                    np.arange(ROWS * COLS).reshape(ROWS, COLS) % 256, "int64"
                )
                cells = (cells % 256).astype("uint8")
            case "small integers":
                cells = _bands(base, "int16")
                cells[:, 0, 0], cells[:, 1, 1] = -32768, 32767
            case "large integers":
                cells = _bands(base * 1e7, "int64").clip(0, 2**32 - 1).astype("uint32")
                cells[:, 0, 0] = 2**32 - 1
            case "integers with gaps":
                cells = _bands(base, "int16")
                cells[:, 10:20, 5:25] = -32768
                cells[1, 30] = -32768
                options["nodata"] = -32768
            case "degrees":
                box = rasterio.warp.transform_bounds(
                    *(crs, CRS.from_epsg(4326)),
                    *(CORNER[0], CORNER[1] - ROWS * CELL),
                    *(CORNER[0] + COLS * CELL, CORNER[1]),
                )
                crs = CRS.from_epsg(4326)
                dx, dy = (box[2] - box[0]) / COLS, (box[3] - box[1]) / ROWS
                transform = Affine(dx, 0, box[0], 0, -dy, box[3])
            case "south up":
                transform = Affine(CELL, 0, CORNER[0], 0, CELL, CORNER[1] - ROWS * CELL)
            case "whole world":
                crs = CRS.from_epsg(4326)
                transform = Affine(360 / COLS, 0, -180, 0, -180 / ROWS, 90)
            case _:
                raise KeyError(f"no raster {kind or variant}")
        path = self.folder / f"raster{len(self.made)}.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            count=cells.shape[0],
            height=cells.shape[1],
            width=cells.shape[2],
            dtype=cells.dtype,
            crs=crs,
            transform=transform,
            alpha="UNSPECIFIED",
            photometric="palette" if colours else "minisblack",
            **options,
        ) as file:
            if colours:
                file.write_colormap(1, colours)
            file.write(cells)
        return Raster(path, "Raster")

    # --- models

    def model(self, kind: str, *, odd: bool = False) -> File:
        """Return a trained model.

        Args:
            kind: ``classifier`` and ``decision tree`` (which find ``grp``),
                ``regression``, ``forecast`` or ``bands`` (for two rasters).
            odd: The fields have odd names.
        """
        names = field_names(odd)
        fields = "{num:q}, {whole:q}, {flag:q}".format_map(names)
        common: Any = {"context": self.context(), "test_share": 0, "seed": 1}

        def make() -> File:
            rows = self.table(odd=odd)
            match kind:
                case "classifier":
                    return tools.train_logistic_regression(
                        rows, class_field=names["grp"], fields=fields, **common
                    )
                case "decision tree":
                    return tools.train_decision_tree(
                        rows, class_field=names["grp"], fields=fields, **common
                    )
                case "regression":
                    return tools.train_ridge_or_lasso_regression(
                        rows, target_field=names["length"], fields=fields, **common
                    )
                case "forecast":
                    return tools.train_forecast_model(
                        rows,
                        time_field=names["day"],
                        value_field=names["num"],
                        steps_back=2,
                        method="straight",
                        **common,
                    )
            pixels = tools.extract_training_pixels(
                [self.raster("heights")] * 2,
                self.vector("polygons"),
                label_field="grp",
                context=self.context(),
                seed=1,
            )
            return tools.train_random_forest_classifier(
                pixels, class_field="grp", trees=5, **common
            )

        return self._cached(("model", kind, odd), make)

    def with_other_band(self, raster: Raster, *, number: int) -> Raster:
        """Return the first band of a raster as number 1 or 2, and another band."""

        def make() -> Raster:
            with rasterio.open(raster.path) as source:
                cells = source.read(1)
                profile = {
                    key: source.profile[key]
                    for key in ("driver", "dtype", "nodata", "width", "height", "crs")
                } | {"transform": source.transform}
            path = self.folder / f"bands{len(self.made)}.tif"
            other = np.roll(cells, (3, 5), axis=(0, 1))
            with rasterio.open(
                path, "w", **{**profile, "count": 2, "alpha": "UNSPECIFIED"}
            ) as target:
                target.write(cells, number)
                target.write(other, 3 - number)
            return Raster(path, "Bands")

        return self._cached(("bands", str(raster.path), number), make)

    # --- point clouds

    def cloud(self, variant: str = "", *, moved: bool = False) -> File:
        """Return a point cloud over the layers; ``moved`` shifts it a little."""
        return self._cached(
            ("cloud", variant, moved), lambda: self._cloud(variant, moved)
        )

    def _cloud(self, variant: str, moved: bool) -> File:
        xyz, classes = _landscape()
        if moved:
            xyz += (0.4, -0.3, 0.5)
        count = {"empty": 0, "one": 1}.get(variant, len(xyz))
        xyz, classes = xyz[:count], classes[:count]
        number = np.arange(count)
        settings: dict[str, Any] = {"crs": SRID, "point_format": 7}
        if variant == "same place":
            xyz[:] = xyz[0]
        elif variant == "no system":
            settings["crs"] = None
        elif variant == "degrees":
            xs, ys = rasterio.warp.transform(
                CRS.from_epsg(SRID), CRS.from_epsg(4326), xyz[:, 0], xyz[:, 1]
            )
            xyz = np.column_stack([xs, ys, xyz[:, 2]])
            settings |= {"crs": 4326, "scales": (1e-8, 1e-8, 0.01)}
            settings["offsets"] = (16, 45, 0)
        elif variant == "feet":
            xyz = (xyz - (X, Y, 0)) * 3937 / 1200 + (2_000_000, 300_000, 0)
            settings["crs"] = 2272
        elif variant == "old format":
            settings["point_format"] = 3
        elif variant == "noise":
            classes[:] = 7
        name = f"{'second ' if moved else ''}cloud{len(self.made)}.laz"
        file = save_cloud(
            self.folder / name,
            xyz,
            classification=classes,
            intensity=number * 13 % 700,
            return_number=1 + number % 2,
            number_of_returns=1 + (number % 4 > 0),
            point_source_id=1 + number // 1000,
            gps_time=1000 + number * 7 % 501,
            red=number % 256 * 256,
            extra={
                "num": np.where(number == 3, NAN, number % 17 / 2).astype("f4"),
                "whole": (number % 11).astype("i2"),
            },
            **settings,
        )
        content = bytearray(file.path.read_bytes())
        if variant == "damaged":
            # LAZ files have no checksums, so this can also give wrong points.
            content[-3000:-2000] = bytes(1000)
        elif variant == "cut off":
            del content[-3000:]
        file.path.write_bytes(content)
        return dataclasses.replace(file, name="Oblak.laz")

    # --- files and web addresses

    def file(self, name: str) -> File:
        """Return a file to import."""
        return self._cached(("file", name), lambda: self._file(name))

    def _file(self, name: str) -> File:
        path = self.folder / name
        if name == "lines.dxf":
            made = tools.export_to_dxf(self.vector("lines"), context=self.context())
            path.write_bytes(made.path.read_bytes())
        elif name.endswith("photo.jpg"):
            place = Position((45, 48, 36.0), (15, 58, 40.0))
            path.write_bytes(photo(place, taken="2026:05:01 10:20:30"))
        elif name.endswith("photo.png"):
            start = 40 if name.startswith("second") else 0
            with rasterio.open(self.raster("drawing").path) as source:
                cells = source.read(1)[None, :, start : start + 160]
            with (
                warnings.catch_warnings(action="ignore"),  # it has no position
                rasterio.open(
                    path,
                    "w",
                    driver="PNG",
                    count=1,
                    height=200,
                    width=160,
                    dtype="uint8",
                ) as target,
            ):
                target.write(cells)
        elif name.endswith(".gsb"):
            return ntv2(path)
        elif name == "heights.tif":
            path.write_bytes(self.raster("heights").path.read_bytes())
        elif name == "chips.zip":
            made = tools.export_training_chips(
                self.raster("picture"),
                self.vector("polygons"),
                class_field="grp",
                size=16,
                context=self.context(),
            )
            path.write_bytes(made.path.read_bytes())
        elif name == "towns.zip":
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("towns.geojson", TOWNS)
        else:
            path.write_text(FILES[name], encoding="utf-8")
        return File(path, name)

    def _routes(self) -> None:
        from web_server import Answer

        towns = Answer(TOWNS.encode(), "application/geo+json")
        self.site.routes |= {
            f"/{name}": Answer(text.encode(), "text/plain")
            for name, text in FILES.items()
        }
        self.site.routes |= {
            "/towns.geojson": towns,
            "/ogc": Answer(
                json.dumps(
                    {"links": [{"rel": "data", "href": "/ogc/collections"}]}
                ).encode()
            ),
            "/ogc/collections": Answer(
                json.dumps(
                    {"collections": [{"id": "towns", "title": "Towns"}]}
                ).encode()
            ),
            "/ogc/collections/towns": Answer(
                json.dumps({"id": "towns", "title": "Towns"}).encode()
            ),
            "/ogc/collections/towns/items": towns,
            "/x/FeatureServer/0": Answer(ARCGIS.encode()),
            "/x/FeatureServer/0/query": towns,
        }
        self.site.routes["/wms"] = lambda query: (
            Answer(WMS.encode(), "text/xml")
            if query.get("request", "").lower() == "getcapabilities"
            else Answer(_picture(int(query["width"]), int(query["height"])))
        )
        self.site.routes |= {
            f"/tiles/{z}/{x}/{y}.png": Answer(_picture(256, 256))
            for z in range(3)
            for x in range(2**z)
            for y in range(2**z)
        }
        self.site.routes["/wcs"] = lambda query: (
            Answer(WCS.encode(), "text/xml")
            if query.get("request", "").lower() == "getcapabilities"
            else Answer(COVERAGE.encode(), "text/xml")
            if query.get("request", "").lower() == "describecoverage"
            else Answer(self.raster("heights").path.read_bytes(), "image/tiff")
        )
        self.site.routes["/wfs"] = lambda query: (
            Answer(CAPABILITIES.encode(), "text/xml")
            if query.get("request", "").lower() == "getcapabilities"
            else towns
        )


def _literal(value: Any) -> sql.Composable:
    """Return a value for a query that is run with parameters."""
    return sql.SQL(sql.Literal(value).as_string(None).replace("%", "%%"))  # ty: ignore[invalid-argument-type]


def _text(value: Any) -> str | None:
    """Return a value as PostgreSQL reads it from text."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, list):
        items = [
            "NULL"
            if v is None
            else '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
            for v in value
        ]
        return f"{{{','.join(items)}}}"
    if isinstance(value, float) and math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return str(value)


TOWNS = json.dumps(
    {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": i,
                "geometry": {"type": "Point", "coordinates": [16 + i / 10, 45]},
                "properties": {"name": name, "n": i},
            }
            for i, name in enumerate(["Čazma", "Žminj", "O'Brien"], 1)
        ],
    }
)

ARCGIS = json.dumps(
    {
        "name": "Towns",
        "geometryType": "esriGeometryPoint",
        "objectIdField": "id",
        "supportedQueryFormats": "JSON, geoJSON",
        "advancedQueryCapabilities": {"supportsPagination": True},
    }
)
WMS = """<WMS_Capabilities version="1.3.0" xmlns="http://www.opengis.net/wms">
<Capability><Layer><Name>roads</Name><Title>Roads</Title><CRS>EPSG:3857</CRS>
<CRS>EPSG:4326</CRS><CRS>EPSG:32633</CRS><EX_GeographicBoundingBox>
<westBoundLongitude>13</westBoundLongitude><eastBoundLongitude>20</eastBoundLongitude>
<southBoundLatitude>42</southBoundLatitude><northBoundLatitude>47</northBoundLatitude>
</EX_GeographicBoundingBox></Layer></Capability></WMS_Capabilities>"""
WCS = """<Capabilities version="2.0.1" xmlns="http://www.opengis.net/wcs/2.0"><Contents>
<CoverageSummary><CoverageId>dem</CoverageId></CoverageSummary></Contents>
</Capabilities>"""
COVERAGE = """<CoverageDescriptions><CoverageDescription><boundedBy>
<Envelope srsName="EPSG:3765" axisLabels="E N"><lowerCorner>400000 4900000</lowerCorner>
<upperCorner>600000 5100000</upperCorner></Envelope></boundedBy></CoverageDescription>
</CoverageDescriptions>"""


def _picture(width: int, height: int) -> bytes:
    """Return a picture with some colours as PNG."""
    cells = np.zeros((3, height, width), "uint8")
    cells[0] = np.arange(width) % 256
    cells[1] = np.arange(height)[:, None] % 256
    with warnings.catch_warnings(action="ignore"), MemoryFile() as memory:
        with memory.open(
            driver="PNG", width=width, height=height, count=3, dtype="uint8"
        ) as file:
            file.write(cells)
        return memory.read()


CAPABILITIES = """<?xml version="1.0"?>
<wfs:WFS_Capabilities version="2.0.0" xmlns:wfs="http://www.opengis.net/wfs/2.0"
 xmlns:ows="http://www.opengis.net/ows/1.1">
<ows:OperationsMetadata><ows:Operation name="GetFeature">
<ows:Parameter name="outputFormat"><ows:AllowedValues>
<ows:Value>application/json</ows:Value>
</ows:AllowedValues></ows:Parameter></ows:Operation></ows:OperationsMetadata>
<wfs:FeatureTypeList><wfs:FeatureType><wfs:Name>towns</wfs:Name>
<wfs:DefaultCRS>urn:ogc:def:crs:EPSG::4326</wfs:DefaultCRS>
</wfs:FeatureType></wfs:FeatureTypeList></wfs:WFS_Capabilities>"""

FILES = {
    "towns.geojson": TOWNS,
    "grid.xyz": "0 0 1\n10 0 2.5\n0 10 3\n10 10 -4\n",
    "points.csv": "name,x,y\nČazma,16.6,45.7\nŽminj,13.9,45.1\n",
    "trip.gpx": """<?xml version="1.0"?>
<gpx version="1.1" creator="x" xmlns="http://www.topografix.com/GPX/1/1">
<wpt lat="45.1" lon="16.1"><ele>12</ele><name>Vrh</name></wpt>
<rte><name>Put</name><rtept lat="45" lon="16"/><rtept lat="45.1" lon="16.2"/></rte>
<trk><name>Izlet</name><trkseg><trkpt lat="45" lon="16"><ele>1</ele></trkpt>
<trkpt lat="45.1" lon="16.1"><ele>2</ele></trkpt></trkseg></trk></gpx>""",
    "town.osm": """<?xml version="1.0"?><osm version="0.6">
<node id="1" lat="45" lon="16" version="1"><tag k="name" v="Trg"/></node>
<node id="2" lat="45.1" lon="16" version="1"/>
<node id="3" lat="45.1" lon="16.1" version="1"/>
<way id="4" version="1"><nd ref="1"/><nd ref="2"/><nd ref="3"/>
<tag k="highway" v="path"/></way>
<way id="5" version="1"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="1"/>
<tag k="building" v="yes"/></way>
<relation id="6" version="1"><member type="way" ref="4" role=""/>
<tag k="type" v="route"/><tag k="route" v="bus"/></relation>
<relation id="7" version="1"><member type="way" ref="4" role=""/>
<tag k="type" v="other"/></relation></osm>""",
}


@functools.cache
def is_random(tool: Tool) -> bool:
    """Whether a tool gives other results without a seed."""
    return any(p.name == "seed" for p in tool.params)
