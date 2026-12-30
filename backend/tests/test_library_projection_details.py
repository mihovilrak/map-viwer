"""Integration: what coordinate systems are, and how much they distort."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import pytest
import rasterio
from mapviewer import Raster, Report, RunContext, ToolError, library, tools
from mapviewer.postgis import Workspace
from rasterio import Affine

pytestmark = [
    pytest.mark.integration,
    pytest.mark.filterwarnings("ignore:You will likely lose:UserWarning"),
]
library.load()


def log(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


def rows(report: Report, title: str) -> dict[str, Any]:
    table = next(t for t in report.tables if t.title == title)
    return {row[0]: row[1] for row in table.rows}


# --- details


@pytest.mark.parametrize("crs", [3765, "3765", "EPSG:3765", " epsg:3765 "])
def test_details_of_a_projection(context: RunContext, crs: int | str) -> None:
    """The numbers of HTRS96/TM, as the office for maps publishes them."""
    report = tools.projection_details(crs=crs, context=context)
    values = report.values
    assert values["Name"] == "HTRS96 / Croatia TM"
    assert values["Code"] == "EPSG:3765"
    assert values["Units"] == "metre"
    assert values["Ellipsoid"] == "GRS 1980"
    assert values["Projection"] == "Transverse Mercator"
    assert values["Area"].startswith("Croatia")
    assert "Withdrawn" not in values
    numbers = rows(report, "Numbers of the projection")
    assert numbers == {
        "Latitude of natural origin": 0,
        "Longitude of natural origin": 16.5,
        "Scale factor at natural origin": 0.9999,
        "False easting": 500000,
        "False northing": 0,
    }
    assert rows(report, "Ellipsoid")["Half of the longest axis"] == 6378137
    texts = rows(report, "Definitions")
    assert set(texts) == {"WKT 2", "WKT 1", "WKT of ESRI", "PROJ"}
    for name, text in texts.items():
        again = pyproj.CRS.from_user_input(text)
        assert again.equals(pyproj.CRS.from_epsg(3765), ignore_axis_order=True) or (
            name in ("WKT of ESRI", "PROJ")
        )
        assert again.to_dict()["lon_0"] == 16.5


def test_details_of_other_systems(context: RunContext) -> None:
    degrees = tools.projection_details(crs=4326, context=context)
    assert degrees.values["Units"] == "degree"
    assert degrees.values["Longitude"] == "-180 to 180"
    assert "Projection" not in degrees.values
    heights = tools.projection_details(crs="EPSG:5773", context=context)
    assert heights.values["Kind"] == "Vertical CRS"
    assert heights.values["Ellipsoid"] is None
    typed = tools.projection_details(
        crs="+proj=laea +lat_0=45 +lon_0=16 +units=km +ellps=GRS80", context=context
    )
    assert typed.values["Code"] is None
    assert typed.values["Area"] is None
    assert typed.values["Units"] == "kilometre"


def test_withdrawn_system(context: RunContext) -> None:
    """HTRS96 / Croatia LCC is in use; EPSG:2192 was replaced by EPSG:2213."""
    report = tools.projection_details(crs=2192, context=context)
    assert report.values["Withdrawn"].startswith("Yes")
    assert "was withdrawn" in log(context)


@pytest.mark.parametrize("crs", [0, -1, 999_999, "nonsense", "", "/etc/passwd"])
def test_unknown_system(context: RunContext, crs: int | str) -> None:
    with pytest.raises(ToolError, match="Unknown coordinate system"):
        tools.projection_details(crs=crs, context=context)


# --- system of a raster


def raster_in(folder: Path, crs: Any, name: str = "Visine č/1") -> Raster:
    path = folder / "in.tif"
    with rasterio.open(
        path,
        "w",
        **{"driver": "GTiff", "width": 2, "height": 2, "count": 1, "dtype": "uint8"},
        crs=crs,
        transform=Affine(10, 0, 0, 0, -10, 0),
    ) as file:
        file.write(np.zeros((1, 2, 2), "uint8"))
    return Raster(path, name)


@pytest.mark.parametrize(
    ("format", "suffix", "start"),
    [
        ("WKT of ESRI (.prj)", ".prj", 'PROJCS["'),
        ("WKT 1", ".wkt", 'PROJCS["HTRS96 / Croatia TM"'),
        ("WKT 2", ".wkt", 'PROJCRS["HTRS96 / Croatia TM"'),
        ("PROJ text", ".txt", "+proj=tmerc"),
        ("JSON", ".json", "{"),
    ],
)
@pytest.mark.parametrize("line_breaks", [False, True])
def test_extract_raster_projection(
    tmp_path: Path,
    context: RunContext,
    format: str,
    suffix: str,
    start: str,
    line_breaks: bool,
) -> None:
    raster = raster_in(tmp_path, "EPSG:3765")
    file = tools.extract_raster_projection(
        raster, format=format, line_breaks=line_breaks, context=context
    )
    assert file.name == f"Visine č_1{suffix}"
    text = file.path.read_text(encoding="utf-8")
    assert text.startswith(start)
    assert (text.count("\n") > 1) == (line_breaks and "PROJ" not in format)
    found = pyproj.CRS.from_user_input(
        json.loads(text) if format == "JSON" else text.strip()
    )
    assert found.to_dict()["lon_0"] == 16.5
    assert found.to_dict()["k"] == 0.9999
    assert "EPSG:3765: HTRS96 / Croatia TM" in log(context)


def test_raster_without_a_known_system(tmp_path: Path, context: RunContext) -> None:
    own = "+proj=laea +lat_0=45 +lon_0=16 +ellps=GRS80 +units=m"
    file = tools.extract_raster_projection(
        raster_in(tmp_path, own), format="PROJ text", context=context
    )
    assert "+lat_0=45 +lon_0=16" in file.path.read_text()
    with pytest.raises(ToolError, match="has no coordinate system"):
        tools.extract_raster_projection(raster_in(tmp_path, None), context=context)
    broken = tmp_path / "broken.tif"
    broken.write_bytes(b"x")
    with pytest.raises(ToolError, match="cannot be read"):
        tools.extract_raster_projection(Raster(broken), context=context)


# --- distortion


def read(raster: Raster) -> tuple[np.ndarray, Any]:
    with rasterio.open(raster.path) as file:
        return file.read(1, masked=True).filled(np.nan), file.profile


def test_distortion_of_utm(context: RunContext, make_vector: Any) -> None:
    """-0.04 % on the middle meridian; k = 0.9996 * (1 + x² / 2 / R² / 0.9996²)."""
    layer = make_vector(
        "LINESTRING(500000 5000000, 740000 5000000)", srid=32633, name="Linija"
    )
    raster = tools.scale_distortion_raster(
        layer, measure="lengths, longest", cells=240, context=context
    )
    cells, profile = read(raster)
    assert profile["crs"].to_epsg() == 32633
    assert cells.shape == (1, 240)
    x = np.arange(240) * 1000 + 500.0
    radius = 6381000  # mean radius of the ellipsoid at 45 degrees
    k = 0.9996 * (1 + (x / 0.9996) ** 2 / 2 / radius**2)
    assert cells[0] == pytest.approx((k - 1) * 100, abs=0.0002)
    assert raster.name == "Linija distortion"


@pytest.mark.parametrize(
    ("measure", "expected"),
    [
        ("lengths to the east", lambda c: 1 / c),
        ("lengths to the north", lambda c: 1 / c),
        ("lengths, longest", lambda c: 1 / c),
        ("lengths, shortest", lambda c: 1 / c),
        ("areas", lambda c: 1 / c**2),
        ("angles", lambda _c: 0),
    ],
)
def test_distortion_of_mercator(
    context: RunContext, make_vector: Any, measure: str, expected: Any
) -> None:
    """On a sphere, Mercator stretches everything by 1 / cos(latitude)."""
    layer = make_vector("LINESTRING(16 40, 16.1 60)", srid=4326)
    raster = tools.scale_distortion_raster(
        layer,
        **{"crs": "+proj=merc +R=6371000", "measure": measure, "cells": 50},
        context=context,
    )
    cells, profile = read(raster)
    y = profile["transform"].f - (np.arange(50) + 0.5) * profile["transform"].a
    latitude = 2 * np.arctan(np.exp(y / 6371000)) - np.pi / 2
    factor = expected(np.cos(latitude))
    wanted = factor if measure == "angles" else (factor - 1) * 100
    assert cells[:, 0] == pytest.approx(wanted + 0 * latitude, abs=1e-3)


def test_distortion_of_an_equal_area_projection(
    context: RunContext, make_vector: Any
) -> None:
    """Areas are right, and lengths and angles are not."""
    layer = make_vector("POLYGON((0 40, 30 40, 30 60, 0 60, 0 40))", srid=4326)
    found = {
        measure: read(
            tools.scale_distortion_raster(
                layer, crs=3035, measure=measure, cells=20, context=context
            )
        )[0]
        for measure in ("areas", "angles", "lengths, longest", "lengths, shortest")
    }
    assert np.abs(found["areas"]).max() < 1e-4
    assert found["angles"].max() > 0.3
    long, short = found["lengths, longest"], found["lengths, shortest"]
    assert (long >= short).all()
    assert (1 + long / 100) * (1 + short / 100) == pytest.approx(1, abs=1e-5)
    # The largest error of an angle: sin(w / 2) = (a - b) / (a + b).
    a, b = 1 + long / 100, 1 + short / 100
    angle = 2 * np.degrees(np.arcsin((a - b) / (a + b)))
    assert found["angles"] == pytest.approx(angle, abs=1e-3)


def test_small_layers_and_feet(context: RunContext, make_vector: Any) -> None:
    """A point gives a square kilometre, also if the system has feet."""
    raster = tools.scale_distortion_raster(
        make_vector("POINT(-74 40.7)", srid=4326), crs=2263, cells=10, context=context
    )
    cells, profile = read(raster)
    assert cells.shape == (10, 10)
    assert profile["transform"].a * 10 == pytest.approx(1000 / 0.3048006096)


def test_whole_world(context: RunContext, make_vector: Any) -> None:
    """Corners that are outside of a round projection stay empty."""
    layer = make_vector(
        "POLYGON((-179 -89, 179 -89, 179 89, -179 89, -179 -89))", srid=4326
    )
    raster = tools.scale_distortion_raster(
        layer, crs="ESRI:54009", cells=60, context=context
    )
    cells, _ = read(raster)
    assert np.isnan(cells[0, 0])
    assert np.isfinite(cells[15, 30])
    assert np.nanmax(np.abs(cells)) < 0.01  # Mollweide keeps areas


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"crs": 4326}, "in degrees and not a projection"),
        ({"crs": 999999}, "Unknown coordinate system"),
        ({"crs": 3765, "cells": 1}, "at least 2"),
        ({"crs": 32633, "measure": "x"}, "expected one of"),
    ],
)
def test_distortion_errors(
    context: RunContext, make_vector: Any, settings: dict[str, Any], message: str
) -> None:
    with pytest.raises(ToolError, match=message):
        tools.scale_distortion_raster(
            make_vector("POINT(16 45)", srid=4326), **settings, context=context
        )


def test_layers_that_cannot_be_used(
    workspace: Workspace, context: RunContext, make_vector: Any
) -> None:
    empty = tools.extract_by_expression(
        make_vector("POINT(1 1)"), expression="false", context=context
    )
    with pytest.raises(ToolError, match="has no features"):
        tools.scale_distortion_raster(empty, context=context)
