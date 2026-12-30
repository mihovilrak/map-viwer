"""Integration: chosen ways to move coordinates to another system."""

from __future__ import annotations

import math
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import pytest
from mapviewer import File, RunContext, Table, ToolError, library, tools
from mapviewer.library import _shift_grids as grids
from mapviewer.library import projection_operations as operations
from mapviewer.postgis import Workspace
from psycopg import sql
from shift_grid_files import moved, ntv2

from conftest import approx, read_rows

library.load()
integration = pytest.mark.integration

XY = "ST_X(ST_Centroid(geom)), ST_Y(ST_Centroid(geom))"


def log(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


# --- grid files


@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize("unit", ["SECONDS", "MINUTES", "DEGREES"])
def test_read_grid(tmp_path: Path, order: str, unit: str) -> None:
    grid = grids.read_grid(
        ntv2(tmp_path / "a.gsb", order=order, unit=unit, fine=True).path
    )
    assert (grid.source, grid.target) == ("MGI", "ETRS")
    lon = np.array([13.0, 20.0, 17.123, 15.4, 15.0, 12.99, 17.0, np.nan])
    lat = np.array([42.0, 47.0, 43.456, 45.3, 46.0, 45.0, 47.01, 45.0])
    x, y = grid.forward(lon, lat)
    expected = [
        moved(a, b, 0.5 if i in (3, 4) else 0)
        for i, (a, b) in enumerate(zip(lon, lat, strict=True))
    ]
    assert x[:5] == pytest.approx([p[0] for p in expected[:5]], abs=1e-9)
    assert y[:5] == pytest.approx([p[1] for p in expected[:5]], abs=1e-9)
    assert np.isnan(x[5:]).all()
    back = grid.backward(x[2:4], y[2:4])
    assert back[0] == pytest.approx(lon[2:4], abs=1e-11)
    assert back[1] == pytest.approx(lat[2:4], abs=1e-11)


def test_read_grid_as_proj_does(tmp_path: Path) -> None:
    """The same file, read by PROJ."""
    file = ntv2(tmp_path / "a.gsb", fine=True)
    usual = pyproj.Transformer.from_pipeline(
        "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad"
        f" +step +proj=hgridshift +grids={file.path}"
        " +step +proj=unitconvert +xy_in=rad +xy_out=deg"
    )
    source = np.random.default_rng(1)
    lon, lat = source.uniform(13, 20, 200), source.uniform(42, 47, 200)
    expected = usual.transform(lon, lat)
    found = grids.read_grid(file.path).forward(lon, lat)
    assert found[0] == pytest.approx(expected[0], abs=1e-10)
    assert found[1] == pytest.approx(expected[1], abs=1e-10)


def test_grid_at_the_date_line(tmp_path: Path) -> None:
    """A file with longitudes up to 184 degrees finds a place at -178."""

    def east(data: bytearray) -> None:
        for name, value in ((b"E_LONG  ", -184.0), (b"W_LONG  ", -177.0)):
            struct.pack_into("<d", data, data.index(name) + 8, value * 3600)

    grid = grids.read_grid(ntv2(tmp_path / "a.gsb", change=east).path)
    x, _ = grid.shift(np.array([-178.0, 179.0, 0.0]), np.array([45.0, 45.0, 45.0]))
    # 182 and 179 degrees are where 18 and 15 were.
    assert x[:2] == pytest.approx([-1.6 / 3600, -1.0 / 3600], abs=1e-9)
    assert np.isnan(x[2])


def _set(name: bytes, kind: str, value: Any) -> Callable[[bytearray], None]:
    def change(data: bytearray) -> None:
        struct.pack_into(kind, data, data.index(name) + 8, value)

    return change


def _cut(data: bytearray) -> None:
    del data[-2000:]


@pytest.mark.parametrize(
    "change",
    [
        _cut,
        _set(b"NUM_OREC", "<i", 12),
        _set(b"NUM_FILE", "<i", 0),
        _set(b"NUM_FILE", "<i", 2),
        _set(b"NUM_FILE", "<i", 2**31 - 1),
        _set(b"GS_TYPE ", "8s", b"METRES  "),
        _set(b"GS_COUNT", "<i", 2**31 - 1),
        _set(b"GS_COUNT", "<i", -5),
        _set(b"LAT_INC ", "<d", 0.0),
        _set(b"LAT_INC ", "<d", 1e-300),
        _set(b"LONG_INC", "<d", math.nan),
        _set(b"W_LONG  ", "<d", -1e308),
        _set(b"N_LAT   ", "<d", 0.0),
        lambda data: data.__setitem__(slice(0, 8), b"SOMETHIN"),
        lambda data: data.clear(),
    ],
)
def test_damaged_grid(tmp_path: Path, change: Callable[[bytearray], None]) -> None:
    file = ntv2(tmp_path / "a.gsb", change=change)
    with pytest.raises(ToolError, match="not a grid file in the format NTv2"):
        grids.read_grid(file.path)


@integration
def test_grid_shift(
    tmp_path: Path, workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    """From MGI in degrees to ETRS89 in degrees, and back."""
    file = ntv2(tmp_path / "hr.gsb")
    layer = make_vector(
        "POINT(16 45)", "LINESTRING(15 44, 17.3 46.2)", "POINT(19 43)", srid=4312
    )
    result = tools.grid_shift_transformation(layer, file, crs=4258, context=context)
    assert result.srid == 4258
    found = read_rows(
        workspace,
        result,
        "name, ST_XMin(geom), ST_YMin(geom), ST_XMax(geom), ST_YMax(geom)",
    )
    assert found[0][1:3] == pytest.approx(moved(16, 45), abs=1e-9)
    assert found[1][1:] == pytest.approx((*moved(15, 44), *moved(17.3, 46.2)), abs=1e-9)
    assert "From MGI to ETRS" in log(context)
    assert "Difference to the usual conversion" in log(context)
    back = tools.grid_shift_transformation(
        result, file, crs=4312, direction="backwards", context=context
    )
    assert read_rows(workspace, back, XY)[2] == pytest.approx((19, 43), abs=1e-9)
    assert "From ETRS to MGI" in log(context)


@integration
def test_grid_shift_of_projected_layers(
    tmp_path: Path, workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    """The same as projecting the coordinates before and after by hand."""
    file = ntv2(tmp_path / "hr.gsb")
    first = pyproj.Transformer.from_crs(4312, 31255, always_xy=True)
    x, y = first.transform(15.5, 45.5)
    layer = make_vector(f"POINT Z ({x} {y} 7)", "POINT EMPTY", srid=31255)
    result = tools.grid_shift_transformation(layer, file, crs=3765, context=context)
    last = pyproj.Transformer.from_crs(4258, 3765, always_xy=True)
    expected = last.transform(*moved(15.5, 45.5))
    found = read_rows(workspace, result, f"name, {XY}, ST_Z(ST_GeometryN(geom, 1))")
    assert found[0] == ("f1", *(pytest.approx(v, abs=1e-3) for v in expected), 7)


@integration
def test_grid_shift_errors(
    tmp_path: Path, context: RunContext, make_vector: Any
) -> None:
    file = ntv2(tmp_path / "hr.gsb")
    outside = make_vector("POINT(16 45)", "POINT(12 45)", "POINT(16 48)", srid=4312)
    with pytest.raises(ToolError, match="2 features lie outside of the grid"):
        tools.grid_shift_transformation(outside, file, crs=4258, context=context)
    other = File(tmp_path / "hr.gsb.txt")
    other.path.write_text("x")
    layer = make_vector("POINT(16 45)", srid=4312)
    with pytest.raises(ToolError, match=r"cannot read hr\.gsb\.txt"):
        tools.grid_shift_transformation(layer, other, crs=4258, context=context)

    def far(data: bytearray) -> None:
        # A step to the north of three degrees at every point.
        start = data.index(b"GS_COUNT") + 16
        for place in range(start, len(data) - 16, 16):
            struct.pack_into("<f", data, place, 10800.0)

    wrong = ntv2(tmp_path / "far.gsb", change=far)
    with pytest.raises(ToolError, match="km away from where they should be"):
        tools.grid_shift_transformation(layer, wrong, crs=4258, context=context)


# --- a chosen operation

GAUSS = (5_500_000.0, 5_000_000.0)
"""A place in zone 5 of the old system of Croatia (EPSG:3907)."""


@integration
def test_operations_from_the_list(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    """Each way gives what PROJ gives for it, and they are not the same."""
    layer = make_vector(f"POINT({GAUSS[0]} {GAUSS[1]})", srid=3907)
    result = tools.transform_with_pipeline(layer, crs=3765, context=context)
    [first] = read_rows(workspace, result, XY)
    listed = [e.message for e in context.entries if e.message[:1].isdigit()]
    assert len(listed) > 1
    assert "about" in listed[0]
    second = tools.transform_with_pipeline(
        layer, crs=3765, operation="2", context=context
    )
    [other] = read_rows(workspace, second, XY)
    assert 0.01 < math.dist(first, other) < 100
    name = listed[1].partition(": ")[2].rpartition(" (")[0]
    named = tools.transform_with_pipeline(
        layer, crs=3765, operation=name.upper(), context=context
    )
    assert read_rows(workspace, named, XY)[0] == pytest.approx(other)


def helmert_by_hand(lon: float, lat: float) -> tuple[float, float]:
    """Shift by 100, -50 and 30 m in space, between the ellipsoids of 1841 and 1980."""
    a, f = 6377397.155, 1 / 299.1528128
    e2 = f * (2 - f)
    x, y = math.radians(lon), math.radians(lat)
    n = a / math.sqrt(1 - e2 * math.sin(y) ** 2)
    point = [
        n * math.cos(y) * math.cos(x) + 100,
        n * math.cos(y) * math.sin(x) - 50,
        n * (1 - e2) * math.sin(y) + 30,
    ]
    a, f = 6378137.0, 1 / 298.257222101
    e2 = f * (2 - f)
    flat = math.hypot(point[0], point[1])
    y = math.atan2(point[2], flat * (1 - e2))
    for _ in range(10):
        n = a / math.sqrt(1 - e2 * math.sin(y) ** 2)
        y = math.atan2(point[2] + e2 * n * math.sin(y), flat)
    return math.degrees(math.atan2(point[1], point[0])), math.degrees(y)


@integration
def test_a_typed_pipeline(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    layer = make_vector("LINESTRING Z (16 45 9, 16.5 45.5 8)", srid=4312)
    text = """+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad
        +step +proj=cart +ellps=bessel +step +proj=helmert +x=100 +y=-50 +z=30
        +step +inv +proj=cart +ellps=GRS80
        +step +proj=unitconvert +xy_in=rad +xy_out=deg"""
    result = tools.transform_with_pipeline(
        layer, crs=4258, operation=text, context=context
    )
    line = "ST_GeometryN(geom, 1)"
    [found] = read_rows(
        workspace,
        result,
        f"ST_X(ST_StartPoint({line})), ST_Y(ST_StartPoint({line})),"
        f" ST_X(ST_EndPoint({line})), ST_Z(ST_StartPoint({line})), ST_SRID(geom)",
    )
    expected = helmert_by_hand(16, 45)
    assert found[:2] == pytest.approx(expected, abs=1e-9)
    assert found[2] == pytest.approx(helmert_by_hand(16.5, 45.5)[0], abs=1e-9)
    assert found[3:] == (9, 4258)


@integration
@pytest.mark.parametrize(
    ("operation", "message"),
    [
        ("99", "there are only"),
        ("0", "there are only"),
        ("something", 'no operation "something"; there are: '),
        ("+proj=nothing", "does not understand"),
        (
            "+proj=pipeline +step +proj=hgridshift +grids=none.gsb",
            "does not understand",
        ),
        ("+proj=hgridshift +grids=/etc/passwd", "is not allowed"),
        ("+proj=hgridshift +grids=../x.gsb", "is not allowed"),
        ("+proj=hgridshift +grids=https://example.com/a", "is not allowed"),
        ("+proj=longlat +init=epsg:4326", "is not allowed"),
        ("+proj=longlat +file=x", "is not allowed"),
        ("+proj=merc", "km away from where they should be|cannot be converted"),
        ("+proj=noop", "km away from where they should be|cannot be converted"),
    ],
)
def test_operations_that_are_refused(
    context: RunContext, make_vector: Any, operation: str, message: str
) -> None:
    layer = make_vector(f"POINT({GAUSS[0]} {GAUSS[1]})", srid=3907)
    with pytest.raises(ToolError, match=message):
        tools.transform_with_pipeline(
            layer, crs=3765, operation=operation, context=context
        )


# --- control points


def table(ws: Workspace, rows: list[tuple[float | None, ...]]) -> Table:
    return ws.create_table(
        sql.SQL("SELECT * FROM unnest({}, {}, {}, {}) AS s(x, y, e, n)").format(
            *(
                sql.SQL("{}::float8[]").format(
                    sql.Literal([None if v is None else float(v) for v in column])
                )
                for column in zip(*rows, strict=True)
            )
        ),
        name="points",
    )


FIELDS = {"x_field": "x", "y_field": "y", "to_x_field": "e", "to_y_field": "n"}


@integration
def test_similarity(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    """A drawing turned by 90 degrees and twice as large, at a far place."""
    points = table(
        workspace,
        [
            *((0, 0, 5e5, 5e6), (10, 0, 5e5, 5e6 + 20), (0, 10, 5e5 - 20, 5e6)),
            (None, 1, 2, 3),
        ],
    )
    layer = make_vector("POINT(1 2)", "POLYGON((0 0, 1 0, 1 1, 0 0))")
    found = tools.fit_coordinates_to_control_points(
        layer, points, **FIELDS, crs=32633, context=context
    )
    result, values = found["result"], found["errors"].values
    assert result.srid == 32633
    assert read_rows(workspace, result, f"name, {XY}, ST_Area(geom)") == approx(
        [
            ("f1", 5e5 - 4, 5e6 + 2, 0),
            ("f2", 5e5 - 2 / 3, 5e6 + 4 / 3, 2),
        ]
    )
    assert values["Scale"] == pytest.approx(2)
    assert values["Rotation (degrees, counterclockwise)"] == pytest.approx(90)
    assert values["Largest error"] == pytest.approx(0, abs=1e-6)
    assert "1 points without all four numbers" in log(context)


@integration
def test_errors_are_reported(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    """A shift by (100, 200), with one point that is 4 m off to the east."""
    points = table(
        workspace,
        [(0, 0, 100, 200), (10, 0, 114, 200), (0, 9, 100, 209), (7, 7, 107, 207)],
    )
    found = tools.fit_coordinates_to_control_points(
        make_vector("POINT(0 0)"), points, **FIELDS, method="shift", context=context
    )
    values, [errors] = found["errors"].values, found["errors"].tables
    # The mean shift is 101, so three points are 1 m off, and one is 3 m.
    assert values["Mean error (root mean square)"] == pytest.approx(math.sqrt(12 / 4))
    assert values["Standard deviation of a coordinate"] == pytest.approx(
        math.sqrt(12 / 6)
    )
    assert errors.rows[0] == [2, pytest.approx(-3), 0, pytest.approx(3)]
    assert sorted(row[0] for row in errors.rows[1:]) == [1, 3, 4]
    assert read_rows(workspace, found["result"], XY) == approx([(101, 200)])


@integration
def test_least_squares_by_the_book(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    """The affine fit solves the normal equations, and no similarity is better."""
    source = np.random.default_rng(3)
    old = source.uniform(0, 1000, (12, 2)) + np.array([5e5, 5e6])
    new = (old - [5e5, 5e6]) @ np.array([[1.1, 0.1], [-0.3, 0.9]]) + [7e5, 4e6]
    new += source.normal(0, 2, new.shape)
    points = table(workspace, [tuple(r) for r in np.hstack([old, new]).tolist()])
    layer = make_vector("POINT(500100 5000200)")
    results = {}
    for method in ("affine", "shift, rotation and scale"):
        found = tools.fit_coordinates_to_control_points(
            layer, points, **FIELDS, method=method, context=context
        )
        error = found["errors"].values["Mean error (root mean square)"]
        results[method] = (read_rows(workspace, found["result"], XY)[0], error)
    system = np.column_stack([old - [5e5, 5e6], np.ones(12)])
    factors = np.linalg.solve(system.T @ system, system.T @ (new - [7e5, 4e6]))
    expected = np.array([100, 200, 1]) @ factors + [7e5, 4e6]
    assert results["affine"][0] == pytest.approx(tuple(expected), abs=1e-6)
    rest = system @ factors - (new - [7e5, 4e6])
    assert results["affine"][1] == pytest.approx(math.sqrt((rest**2).sum() / 12))
    # As complex numbers, a similarity is z -> a * z + b.
    z, w = old @ [1, 1j], new @ [1, 1j]
    z, w = z - (5e5 + 5e6j), w - (7e5 + 4e6j)
    a, b = np.linalg.lstsq(np.column_stack([z, np.ones(12)]), w, rcond=None)[0]
    place = a * (100 + 200j) + b + (7e5 + 4e6j)
    assert results["shift, rotation and scale"][0] == pytest.approx(
        (place.real, place.imag), abs=1e-6
    )
    assert results["shift, rotation and scale"][1] > results["affine"][1]


@integration
def test_heights_stay(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    points = table(workspace, [(0, 0, 5, 5), (1, 0, 6, 5)])
    found = tools.fit_coordinates_to_control_points(
        make_vector("LINESTRING ZM (0 0 7 1, 1 1 8 2)"),
        points,
        **FIELDS,
        context=context,
    )
    assert read_rows(workspace, found["result"], "ST_AsText(geom)") == [
        ("MULTILINESTRING ZM ((5 5 7 1,6 6 8 2))",)
    ]
    assert "only as many points as needed" in log(context)


@integration
@pytest.mark.parametrize(
    ("rows", "method", "message"),
    [
        ([(0, 0, 1, 1)], "shift, rotation and scale", "at least 2 control points"),
        ([(0, 0, 1, 1), (1, 1, 2, 2)], "affine", "at least 3 control points"),
        ([(None, 0, 1, 1)], "shift", "at least 1 control points"),
        ([(i, i, i, i) for i in range(4)], "affine", "lie on one line"),
        (
            [(3, 3, 1, 1), (3, 3, 2, 2)],
            "shift, rotation and scale",
            "at the same place",
        ),
        ([(0, 0, 1, 1), (3, 3, 1, 1)], "shift, rotation and scale", "same new place"),
        ([(0, 0, 1, 1), (3, 3, 2, 2), (0, 3, 3, 3)], "affine", "would be flat"),
        ([(0, 0, 1, 1), (3, 3, 1e12, 2)], "shift", "too large"),
    ],
)
def test_control_points_that_do_not_suffice(
    workspace: Workspace,
    context: RunContext,
    make_vector: Any,
    rows: list[Any],
    method: str,
    message: str,
) -> None:
    with pytest.raises(ToolError, match=message):
        tools.fit_coordinates_to_control_points(
            make_vector("POINT(0 0)"),
            table(workspace, rows),
            **FIELDS,
            method=method,
            context=context,
        )


@integration
def test_not_in_degrees(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    points = table(workspace, [(0, 0, 1, 1), (1, 1, 2, 2)])
    for srid, crs in ((4326, None), (3765, 4326)):
        with pytest.raises(ToolError, match="does not work in degrees"):
            tools.fit_coordinates_to_control_points(
                make_vector("POINT(0 0)", srid=srid),
                points,
                **FIELDS,
                crs=crs,
                context=context,
            )


# --- the date line


@integration
@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        (
            "LINESTRING(170 10, -170 20)",
            "MULTILINESTRING((170 10,180 15),(-180 15,-170 20))",
        ),
        ("LINESTRING(10 10, 20 20)", "MULTILINESTRING((10 10,20 20))"),
        # Longitudes that go beyond the usual range.
        (
            "LINESTRING(170 0, 190 20)",
            "MULTILINESTRING((170 0,180 10),(-180 10,-170 20))",
        ),
        (
            "LINESTRING(-190 20, -170 0)",
            "MULTILINESTRING((170 20,180 10),(-180 10,-170 0))",
        ),
        ("POINT(190 5)", "MULTIPOINT(-170 5)"),
        ("POINT(-190 5)", "MULTIPOINT(170 5)"),
        ("POINT(180 5)", "MULTIPOINT(180 5)"),
        (
            "POLYGON((175 0, -175 0, -175 10, 175 10, 175 0))",
            "MULTIPOLYGON(((175 0,180 0,180 10,175 10,175 0)),"
            "((-180 0,-175 0,-175 10,-180 10,-180 0)))",
        ),
        # A hole on the meridian becomes a part of both borders.
        (
            "POLYGON((175 0, -175 0, -175 10, 175 10, 175 0),"
            " (178 4, 178 6, -178 6, -178 4, 178 4))",
            "MULTIPOLYGON(((175 0,180 0,180 4,178 4,178 6,180 6,180 10,175 10,175 0)),"
            "((-180 0,-175 0,-175 10,-180 10,-180 6,-178 6,-178 4,-180 4,-180 0)))",
        ),
    ],
)
def test_split_at_antimeridian(
    workspace: Workspace,
    context: RunContext,
    make_vector: Any,
    shape: str,
    expected: str,
) -> None:
    result = tools.split_at_antimeridian(make_vector(shape, srid=4326), context=context)
    [(same, valid, name)] = read_rows(
        workspace,
        result,
        f"ST_Equals(geom, ST_GeomFromText('{expected}', 4326)), ST_IsValid(geom), name",
    )
    text = read_rows(workspace, result, "ST_AsText(geom)")
    assert (same, valid, name) == (True, True, "f1"), text


@integration
def test_heights_and_poles(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    result = tools.split_at_antimeridian(
        make_vector("LINESTRING Z (170 10 100, -170 20 200)", srid=4326),
        context=context,
    )
    assert read_rows(workspace, result, "ST_AsText(geom)") == [
        ("MULTILINESTRING Z ((170 10 100,180 15 150),(-180 15 150,-170 20 200))",)
    ]
    ring = "POLYGON((-120 80, 0 80, 120 80, -120 80))"
    around = make_vector(ring, "LINESTRING(1 1, 2 2)", srid=4326)
    result = tools.split_at_antimeridian(around, context=context)
    assert read_rows(workspace, result, "ST_XMin(geom), ST_XMax(geom)") == [
        *((-120, 120), (1, 2)),
    ]
    assert "1 features go around a pole" in log(context)
    with pytest.raises(ToolError, match="not in degrees"):
        tools.split_at_antimeridian(make_vector("POINT(0 0)"), context=context)


def test_plain_names() -> None:
    """Only simple parts are let through to PROJ."""
    good = "+proj=pipeline +step +inv +proj=tmerc +lat_0=0 +k=0.9999 +ellps=GRS80"
    assert operations._safe_pipeline(f"  {good}\n") == good
