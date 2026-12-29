"""Tools for parts, geometry types and heights."""

from __future__ import annotations

import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from affine import Affine
from mapviewer import Raster, RunContext, Vector, library, tools
from mapviewer.library import vector_types
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import approx, read_rows

library.load()

MakeVector = Callable[..., Vector]
Rows = list[tuple[Any, ...]]


SQUARE = "POLYGON((0 0, 0 100, 100 100, 100 0, 0 0))"
TWO_PARTS = "MULTILINESTRING((0 10, 30 10), (40 10, 60 10))"
MIXED = "GEOMETRYCOLLECTION(POINT(1 1), LINESTRING(0 0, 9 0), POINT(2 2))"
HILL = "LINESTRING Z (0 0 0, 3 0 4, 6 0 5)"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("tool", "shapes", "settings", "columns", "expected"),
    [
        (
            "multipart_to_singleparts",
            [TWO_PARTS, "LINESTRING(0 0, 5 0)"],
            {},
            "name, part, ST_Length(geom), ST_NumGeometries(geom)",
            [("f1", 1, 30, 1), ("f1", 2, 20, 1), ("f2", 1, 5, 1)],
        ),
        (
            "collect_to_multipart",
            [TWO_PARTS, "LINESTRING(0 0, 5 0)"],
            {},
            "count, GeometryType(geom), ST_NumGeometries(geom)",
            [(2, "MULTILINESTRING", 3)],
        ),
        (
            "collect_to_multipart",
            ["POINT(0 0)", "POINT(1 1)"],
            {"field": "value"},
            "value, count, ST_X(ST_GeometryN(geom, 1))",
            [(1, 1, 0), (2, 1, 1)],
        ),
        (
            "extract_geometry_type",
            [MIXED, SQUARE],
            {"keep": "points"},
            "fid, GeometryType(geom), ST_NumGeometries(geom)",
            [(1, "MULTIPOINT", 2)],
        ),
        (
            "extract_geometry_type",
            [MIXED, SQUARE],
            {},
            "fid, ST_Area(geom)",
            [(2, 10_000)],
        ),
        (
            "drop_z_and_m_values",
            [HILL],
            {},
            "fid, ST_NDims(geom), ST_NPoints(geom)",
            [(1, 2, 3)],
        ),
        (
            "add_z_dimension",
            ["POINT(1 2)"],
            {"z": 7},
            "ST_ZMin(geom), ST_NDims(geom)",
            [(7, 3)],
        ),
        (
            "set_z_from_field",
            ["POINT(1 2)", "LINESTRING Z (0 0 9, 1 1 9)"],
            {"z_field": "value"},
            "ST_ZMin(geom), ST_ZMax(geom)",
            [(1, 1), (2, 2)],
        ),
        ("extract_z_values", [HILL], {}, "z_minimum, z_maximum, z_mean", [(0, 5, 3)]),
        (
            "geometry_by_expression",
            ["POINT(0 0)", "POINT(0 0)"],
            {"wkt": "'POINT(' || \"value\" || ' 5)'"},
            "fid, name, ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1))",
            [(1, "f1", 1, 5), (2, "f2", 2, 5)],
        ),
    ],
)
def test_values(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    tool: str,
    shapes: list[str],
    settings: dict[str, Any],
    columns: str,
    expected: Rows,
) -> None:
    result = tools[tool](make_vector(*shapes), context=context, **settings)
    assert read_rows(workspace, result, columns) == approx(expected)


@pytest.mark.integration
def test_drop_geometries(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    result = tools.drop_geometries(make_vector("POINT(0 0)"), context=context)
    assert not isinstance(result, Vector)
    assert read_rows(workspace, result, "*") == [(1, "f1", 1.0)]


@pytest.mark.integration
def test_remove_null_geometries(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("POINT(0 0)", "POINT(1 1)")
    with workspace.connection() as conn:
        conn.execute(
            sql.SQL("UPDATE {} SET geom = NULL WHERE fid = 1").format(
                workspace.relation(layer)
            )
        )
    result = tools.remove_null_geometries(layer, context=context)
    assert read_rows(workspace, result, "fid") == [(2,)]
    assert context.entries[-1].message.startswith("1 features")


def write_raster(path: Path, crs: str, transform: Affine) -> Raster:
    """Write 10 x 10 cells with the values 0 to 99; 99 means no data."""
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=10,
        height=10,
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=99,
    ) as dataset:
        dataset.write(np.arange(100, dtype=np.float32).reshape(1, 10, 10))
    return Raster(path)


@pytest.mark.integration
def test_drape_on_raster(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, tmp_path: Path
) -> None:
    raster = write_raster(
        tmp_path / "heights.tif", "EPSG:3765", Affine(10, 0, 0, 0, -10, 100)
    )
    layer = make_vector(
        "LINESTRING(5 95, 25 95, 25 75)",
        "MULTILINESTRING((95 5, 100 100), (500 5, 0 0))",
        "LINESTRING Z (0 100 7, 9 1 7)",
    )
    result = tools.drape_on_raster(layer, raster, missing=-5, factor=2, context=context)
    heights = "ARRAY(SELECT ST_Z(p.geom) FROM ST_DumpPoints(t.geom) AS p)"
    assert read_rows(workspace, result, f"fid, name, {heights}") == [
        (1, "f1", [0, 4, 44]),
        (2, "f2", [-5, 18, -5, 180]),
        (3, "f3", [0, 180]),
    ]
    assert context.entries[-1].message == "2 vertices have no raster value"


@pytest.mark.integration
def test_drape_on_raster_in_another_system(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, tmp_path: Path
) -> None:
    raster = write_raster(
        tmp_path / "heights.tif", "EPSG:4326", Affine(1, 0, 10, 0, -1, 50)
    )
    layer = make_vector("POINT(459000 5074000)")  # about 15.97 E, 45.80 N
    result = tools.drape_on_raster(layer, raster, context=context)
    assert read_rows(workspace, result, "ST_ZMax(geom)") == [(45.0,)]


@pytest.mark.integration
def test_drape_on_raster_from_0_to_360_degrees(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, tmp_path: Path
) -> None:
    raster = write_raster(
        tmp_path / "heights.tif", "EPSG:4326", Affine(36, 0, 0, 0, -18, 90)
    )
    layer = make_vector("POINT(-10 80)", "POINT(10 80)", srid=4326)
    result = tools.drape_on_raster(layer, raster, context=context)
    assert read_rows(workspace, result, "ST_ZMax(geom)") == [(9,), (0,)]


def test_heights_in_wkb() -> None:
    def point(x: float, y: float) -> bytes:
        return struct.pack("<BIdd", 1, 1, x, y)

    ring = struct.pack("<I6d", 3, 1, 2, 3, 4, 5, 6)
    polygon = struct.pack("<BII", 1, 3, 2) + ring + ring
    line = struct.pack("<BI", 1, 2) + ring
    shape = struct.pack("<BII", 1, 7, 3) + point(1, 2) + polygon + line
    types, vertices = vector_types.find_vertices(shape)
    assert len(vertices) == 10
    assert [struct.unpack_from("<d", shape, at)[0] for at in vertices] == [
        *(1, 1, 3, 5, 1, 3, 5, 1, 3, 5)
    ]
    result = vector_types.with_heights(shape, types, vertices, np.arange(10.0))
    assert len(result) == len(shape) + 80
    assert result.startswith(
        struct.pack("<BII", 1, 1007, 3)
        + struct.pack("<BIddd", 1, 1001, 1, 2, 0)
        + struct.pack("<BIII", 1, 1003, 2, 3)
        + struct.pack("<ddd", 1, 2, 1)
    )
    assert result.endswith(struct.pack("<ddd", 5, 6, 9))
