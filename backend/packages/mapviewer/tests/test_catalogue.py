"""Checks of the tool catalogue, the list the tools sidebar is built from."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import pytest

from mapviewer import Registry, catalogue

CATALOGUE = Path(__file__).parents[1] / "src" / "mapviewer" / "catalogue.csv"
COLUMNS = [
    "id",
    "name",
    "category",
    "group",
    "engine",
    "functions",
    "inputs",
    "output",
    "delivery",
    "stage",
    "description",
]
ENGINES = {
    "gdal",
    "laspy",
    "numexpr",
    "numpy",
    "ogr",
    "onnxruntime",
    "opencv",
    "pillow",
    "postgis",
    "postgresql",
    "pyproj",
    "python",
    "rasterio",
    "scipy",
    "sfcgal",
    "sklearn",
}
DATA = {"vector", "raster", "table", "point_cloud", "file", "model"}
LAYERS = {"vector", "raster", "table"}


@pytest.fixture(scope="module")
def tools() -> list[dict[str, str]]:
    with CATALOGUE.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, strict=True)
        assert reader.fieldnames == COLUMNS
        return list(reader)


def test_every_column_is_filled(tools: list[dict[str, str]]) -> None:
    assert tools
    for tool in tools:
        assert all(tool[column] for column in COLUMNS), tool


def test_ids_and_names_are_unique(tools: list[dict[str, str]]) -> None:
    ids = [tool["id"] for tool in tools]
    names = [tool["name"].casefold() for tool in tools]
    assert len(set(ids)) == len(ids)
    assert len(set(names)) == len(names)
    assert all(re.fullmatch(r"[a-z0-9]+(_[a-z0-9]+)*", id_) for id_ in ids)


def test_values_are_known(tools: list[dict[str, str]]) -> None:
    for tool in tools:
        inputs = {part.removesuffix("+") for part in tool["inputs"].split("|")}
        output = tool["output"].removesuffix("+")
        assert tool["engine"] in ENGINES, tool
        assert inputs <= DATA | {"url", "none"}, tool
        assert output in DATA | {"selection", "report"}, tool
        assert tool["stage"] in {"1", "2", "3"}, tool


def test_delivery_fits_the_output(tools: list[dict[str, str]]) -> None:
    for tool in tools:
        delivery = set(tool["delivery"].split("|"))
        output = tool["output"].removesuffix("+")
        if output in LAYERS:
            assert delivery in (
                {"new", "export"},
                {"new", "in_place", "export"},
                {"in_place"},
            ), tool
        else:
            expected = {
                "file": {"export"},
                "model": {"export"},
                "point_cloud": {"export"},
                "report": {"report", "export"},
                "selection": {"selection"},
            }
            assert delivery == expected[output], tool


def test_groups_are_contiguous(tools: list[dict[str, str]]) -> None:
    keys = [(tool["category"], tool["group"]) for tool in tools]
    starts = [key for i, key in enumerate(keys) if i == 0 or keys[i - 1] != key]
    assert len(starts) == len(set(starts))


def test_entries_are_parsed() -> None:
    by_id = {entry.id: entry for entry in catalogue()}
    clip = by_id["clip"]
    assert clip.inputs == ("vector", "vector")
    assert clip.functions == ("ST_Intersection",)
    assert clip.delivery == ("new", "in_place", "export")
    assert by_id["number_series"].inputs == ()
    assert by_id["predict_to_raster"].inputs == ("raster+", "model")


def test_every_id_can_be_an_attribute_of_the_registry() -> None:
    for entry in catalogue():
        assert not hasattr(Registry, entry.id), entry.id
