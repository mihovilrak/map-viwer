"""Integration: M values, filters by height or measure, and plain types."""

from __future__ import annotations

import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from mapviewer import Raster, RunContext, ToolError, Vector, library, tools
from mapviewer.library._vertices import change_parts, read_parts, write_part
from mapviewer.postgis import Workspace
from psycopg import sql
from rasterio.transform import from_origin

from conftest import approx, read_rows

library.load()

MakeVector = Callable[..., Vector]
Rows = list[tuple[Any, ...]]

TEXT = "ST_AsText(geom)"
RING = "0 0 0, 0 9 1, 9 9 2, 9 5 3, 9 0 4, 0 0 0"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("tool", "shapes", "settings", "expected"),
    [
        (
            "homogenize_collections",
            [
                "GEOMETRYCOLLECTION(POLYGON((0 0,9 0,9 9,0 0)),"
                "GEOMETRYCOLLECTION(POLYGON((20 0,29 0,29 9,20 0))))",
                "POLYGON((40 0,49 0,49 9,40 0))",
            ],
            {},
            [
                ("MULTIPOLYGON(((0 0,9 0,9 9,0 0)),((20 0,29 0,29 9,20 0)))",),
                ("MULTIPOLYGON(((40 0,49 0,49 9,40 0)))",),
            ],
        ),
        (
            "homogenize_collections",
            [
                "GEOMETRYCOLLECTION(POINT(1 2),LINESTRING(0 0,5 5))",
                "GEOMETRYCOLLECTION(POINT(3 4))",
            ],
            {},
            [
                ("GEOMETRYCOLLECTION(POINT(1 2),LINESTRING(0 0,5 5))",),
                ("POINT(3 4)",),
            ],
        ),
        # Rings start at the lowest corner and outer ones run clockwise; parts are
        # sorted from the highest to the lowest.
        (
            "normalize_geometries",
            [
                "POLYGON((9 9,0 9,0 0,9 0,9 9),(2 2,2 3,3 3,3 2,2 2))",
                "POLYGON((9 0,9 9,0 9,0 0,9 0),(3 3,3 2,2 2,2 3,3 3))",
            ],
            {},
            [("MULTIPOLYGON(((0 0,0 9,9 9,9 0,0 0),(2 2,3 2,3 3,2 3,2 2)))",)] * 2,
        ),
        (
            "normalize_geometries",
            ["MULTIPOINT((1 1),(5 5))", "MULTIPOINT((5 5),(1 1))"],
            {},
            [("MULTIPOINT((5 5),(1 1))",)] * 2,
        ),
        (
            "add_m_dimension",
            ["POLYGON((0 0,9 0,9 9,0 0))"],
            {"m": -2.5},
            [("MULTIPOLYGON M (((0 0 -2.5,9 0 -2.5,9 9 -2.5,0 0 -2.5)))",)],
        ),
        ("add_m_dimension", ["POINT Z (1 2 3)"], {}, [("MULTIPOINT ZM ((1 2 3 0))",)]),
        (
            "add_m_dimension",
            ["LINESTRING M (0 0 1, 5 5 2)"],
            {"m": 7},
            [("MULTILINESTRING M ((0 0 1,5 5 2))",)],
        ),
        (
            "add_m_dimension",
            ["LINESTRING ZM (0 0 8 1, 5 5 9 2)"],
            {"m": 7},
            [("MULTILINESTRING ZM ((0 0 8 1,5 5 9 2))",)],
        ),
        *(
            ("swap_ordinates", [f"POINT ZM ({x} {y} 3 4)"], {"swap": swap}, [(text,)])
            for x, y, swap, text in (
                (1, 2, "X and Z", "MULTIPOINT ZM ((3 2 1 4))"),
                (1, 2, "Y and Z", "MULTIPOINT ZM ((1 3 2 4))"),
                (1, 2, "X and M", "MULTIPOINT ZM ((4 2 3 1))"),
                (1, 2, "Y and M", "MULTIPOINT ZM ((1 4 3 2))"),
                (1, 2, "Z and M", "MULTIPOINT ZM ((1 2 4 3))"),
            )
        ),
        (
            "swap_ordinates",
            ["POLYGON Z ((0 0 5, 9 0 6, 9 9 7, 0 0 5))"],
            {"swap": "Y and Z"},
            [("MULTIPOLYGON Z (((0 5 0,9 6 0,9 7 9,0 5 0)))",)],
        ),
        # --- filters
        (
            "filter_vertices_by_m",
            ["LINESTRING M (0 0 0, 1 0 1, 2 0 2, 3 0 9, 4 0 4)"],
            {"lowest": 1, "highest": 4},
            [("MULTILINESTRING M ((1 0 1,2 0 2,4 0 4))",)],
        ),
        (
            "filter_vertices_by_m",
            ["LINESTRING ZM (0 0 7 0, 1 0 8 1, 2 0 9 2)"],
            {"lowest": 1},
            [("MULTILINESTRING ZM ((1 0 8 1,2 0 9 2))",)],
        ),
        (
            "filter_vertices_by_z",
            ["LINESTRING ZM (0 0 7 0, 1 0 8 1, 2 0 9 2)"],
            {"highest": 8},
            [("MULTILINESTRING ZM ((0 0 7 0,1 0 8 1))",)],
        ),
        # a part with one vertex left goes away, and so does the second feature
        (
            "filter_vertices_by_z",
            [
                "MULTILINESTRING Z ((0 0 1,5 0 1,9 0 5),(0 9 1,5 9 5,9 9 5))",
                "LINESTRING Z (0 0 5,1 1 1,2 2 5)",
            ],
            {"highest": 1},
            [("MULTILINESTRING Z ((0 0 1,5 0 1))",)],
        ),
        ("filter_vertices_by_z", ["POINT Z (1 2 3)"], {"lowest": 4}, []),
        (
            "filter_vertices_by_z",
            ["MULTIPOINT Z ((1 1 3),(2 2 4),(3 3 5))"],
            {"lowest": 4, "highest": 4},
            [("MULTIPOINT Z ((2 2 4))",)],
        ),
        # the first vertex of the ring goes, and the ring stays closed
        (
            "filter_vertices_by_m",
            [f"POLYGON M (({RING}))"],
            {"lowest": 1},
            [("MULTIPOLYGON M (((0 9 1,9 9 2,9 5 3,9 0 4,0 9 1)))",)],
        ),
        ("filter_vertices_by_m", [f"POLYGON M (({RING}))"], {"lowest": 3}, []),
        # a hole goes away, the outer ring stays
        (
            "filter_vertices_by_z",
            ["POLYGON Z ((0 0 1,0 9 1,9 9 1,9 0 1,0 0 1),(2 2 1,3 2 7,3 3 7,2 2 1))"],
            {"highest": 1},
            [("MULTIPOLYGON Z (((0 0 1,0 9 1,9 9 1,9 0 1,0 0 1)))",)],
        ),
    ],
)
def test_shapes(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    tool: str,
    shapes: list[str],
    settings: dict[str, Any],
    expected: Rows,
) -> None:
    result = tools[tool](make_vector(*shapes), context=context, **settings)
    assert read_rows(workspace, result, TEXT) == expected


@pytest.mark.integration
def test_ids_and_fields_stay(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    lines = [f"LINESTRING Z ({i} 0 {i}, {i} 5 {i}, {i} 9 {i})" for i in range(2100)]
    result = tools.filter_vertices_by_z(make_vector(*lines), lowest=5, context=context)
    rows = read_rows(workspace, result, "fid, name, value, ST_ZMin(geom)")
    assert rows == [(i + 1, f"f{i + 1}", i + 1, i) for i in range(5, 2100)]


@pytest.mark.integration
def test_homogenized_layer_gets_a_type(
    make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("GEOMETRYCOLLECTION(POINT(3 4))", "POINT(1 1)")
    assert layer.geom_type == "Geometry"
    result = tools.homogenize_collections(layer, context=context)
    assert result.geom_type == "MultiPoint"


@pytest.mark.integration
def test_extract_m_values(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        "MULTILINESTRING ZM ((0 0 50 1, 5 5 50 2), (9 9 50 9, 8 8 50 -4))",
        "LINESTRING ZM (0 0 50 3, 5 5 50 3)",
    )
    result = tools.extract_m_values(layer, context=context)
    columns = "name, m_minimum, m_maximum, m_mean, ST_AsText(geom)"
    assert read_rows(workspace, result, columns) == approx(
        [
            (
                *("f1", -4, 9, 2),
                "MULTILINESTRING ZM ((0 0 50 1,5 5 50 2),(9 9 50 9,8 8 50 -4))",
            ),
            ("f2", 3, 3, 3, "MULTILINESTRING ZM ((0 0 50 3,5 5 50 3))"),
        ]
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("tool", "shape", "settings", "message"),
    [
        ("extract_m_values", "POINT Z (1 1 1)", {}, "no M values"),
        ("filter_vertices_by_m", "POINT Z (1 1 1)", {"lowest": 0}, "no M values"),
        ("filter_vertices_by_z", "POINT M (1 1 1)", {"lowest": 0}, "no Z values"),
        ("filter_vertices_by_z", "POINT Z (1 1 1)", {}, "Enter the lowest"),
        (
            "filter_vertices_by_z",
            "POINT Z (1 1 1)",
            {"lowest": 2, "highest": 1},
            "less than",
        ),
        ("swap_ordinates", "POINT Z (1 1 1)", {}, "no M values"),
        ("swap_ordinates", "POINT M (1 1 1)", {}, "no Z values"),
        ("swap_ordinates", "POINT (1 1)", {"swap": "X and Z"}, "no Z values"),
    ],
)
def test_wrong_use(
    make_vector: MakeVector,
    context: RunContext,
    tool: str,
    shape: str,
    settings: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ToolError, match=message):
        tools[tool](make_vector(shape), context=context, **settings)


# --- measures from a raster


def make_raster(folder: Path, bands: list[np.ndarray], **options: Any) -> Raster:
    """Write cells of 10 m whose north-west corner is at 0, 30."""
    path = folder / "values.tif"
    height, width = bands[0].shape
    profile = {
        "crs": "EPSG:3765",
        "transform": from_origin(0, 30, 10, 10),
        "nodata": -9999,
        "dtype": "float32",
        **options,
    }
    with rasterio.open(
        path, "w", "GTiff", width, height, len(bands), **profile
    ) as file:
        for number, band in enumerate(bands, 1):
            file.write(band.astype(file.dtypes[0]), number)
    return Raster(path, "values")


CELLS = np.array([[1, 2, 3], [4, -9999, 6], [7, 8, 9]], "float32")


@pytest.mark.integration
@pytest.mark.parametrize(
    ("shape", "settings", "expected"),
    [
        # outside, no data, and two cells; heights stay
        (
            "LINESTRING Z (5 25 50, 15 15 51, 25 5 52, 95 5 53)",
            {},
            "MULTILINESTRING ZM ((5 25 50 1,15 15 51 0,25 5 52 9,95 5 53 0))",
        ),
        (
            "LINESTRING M (5 25 50, 15 15 51)",
            {"missing": -1, "factor": 2},
            "MULTILINESTRING M ((5 25 2,15 15 -1))",
        ),
        ("POINT(5 5)", {"band": 2}, "MULTIPOINT M ((5 5 107))"),
        (
            "POLYGON((5 25,5 5,25 5,5 25),(7 7,6 7,6 6,7 7))",
            {},
            "MULTIPOLYGON M (((5 25 1,5 5 7,25 5 9,5 25 1),(7 7 7,6 7 7,6 6 7,7 7 7)))",
        ),
    ],
)
def test_set_m_from_raster(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    tmp_path: Path,
    shape: str,
    settings: dict[str, Any],
    expected: str,
) -> None:
    raster = make_raster(tmp_path, [CELLS, CELLS + 100])
    result = tools.set_m_from_raster(
        make_vector(shape), raster, context=context, **settings
    )
    assert read_rows(workspace, result, f"fid, name, {TEXT}") == [(1, "f1", expected)]


@pytest.mark.integration
def test_set_m_from_raster_in_another_system(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, tmp_path: Path
) -> None:
    """Each vertex gets the cell that it lies in, also in degrees; NaN is no value."""
    cells = np.arange(400, dtype="float32").reshape(20, 20)
    cells[0, 0] = np.nan
    raster = make_raster(
        tmp_path, [cells], transform=from_origin(500_000, 5_000_200, 10, 10)
    )
    rng = np.random.default_rng(5)
    places = rng.integers(0, 20, (60, 2))
    points = [f"POINT({500_005 + 10 * c} {5_000_195 - 10 * r})" for r, c in places]
    flat = make_vector("POINT(500005 5000195)", *points)
    degrees = workspace.create_vector(
        sql.SQL("SELECT fid, ST_Transform(geom, 4326) AS geom FROM {}").format(
            workspace.relation(flat)
        ),
        srid=4326,
    )
    result = tools.set_m_from_raster(degrees, raster, missing=-5, context=context)
    found = [row[0] for row in read_rows(workspace, result, "ST_MMax(geom)")]
    wanted = [cells[r, c] if (r, c) != (0, 0) else -5 for r, c in places]
    assert found == [-5, *wanted]


@pytest.mark.integration
def test_set_m_from_raster_wrong_band(
    make_vector: MakeVector, context: RunContext, tmp_path: Path
) -> None:
    raster = make_raster(tmp_path, [CELLS])
    with pytest.raises(ToolError, match="only 1 bands"):
        tools.set_m_from_raster(
            make_vector("POINT(1 1)"), raster, band=2, context=context
        )


# --- reading and writing geometries, without a database


def _point(*values: float, code: int = 1) -> bytes:
    return struct.pack(f"<BI{len(values)}d", 1, code, *values)


def test_geometries_are_read_and_written() -> None:
    ring = np.array([[0, 0], [5, 0], [5, 5], [0, 0.0]])
    polygon = write_part("polygon", [ring, ring[::-1]])
    nested = struct.pack("<BII", 1, 7, 2) + _point(1, 2)
    nested += struct.pack("<BII", 1, 6, 1) + polygon
    parts = read_parts(nested)
    assert [kind for kind, _ in parts] == ["point", "polygon"]
    assert [path.tolist() for path in parts[1][1]] == [
        ring.tolist(),
        ring[::-1].tolist(),
    ]
    assert change_parts(nested, lambda _, paths: paths) == nested


def test_big_endian_and_system_number() -> None:
    shape = struct.pack(">BIIIdddd", 0, 2 | 0x20000000, 3765, 2, 1, 2, 3, 4)
    [(kind, [line])] = read_parts(shape)
    assert (kind, line.tolist()) == ("line", [[1, 2], [3, 4]])


@pytest.mark.parametrize(
    "shape",
    [
        _point(float("nan"), float("nan")),
        struct.pack("<BII", 1, 2, 0),
        struct.pack("<BII", 1, 3, 0),
        struct.pack("<BII", 1, 7, 0),
        struct.pack("<BII", 1, 4, 1) + _point(float("nan"), float("nan")),
    ],
)
def test_empty_geometries_have_no_parts(shape: bytes) -> None:
    assert read_parts(shape) == []
    assert change_parts(shape, lambda _, paths: paths) is None


def test_curves_are_refused() -> None:
    with pytest.raises(ToolError, match="Curved"):
        read_parts(struct.pack("<BII", 1, 8, 0))
