"""Integration: files with 3D models, read back with the rules of their formats."""

from __future__ import annotations

import dataclasses
import json
import math
import struct
import xml.etree.ElementTree as ET
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from image_files import log
from mapviewer import File, RunContext, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql
from test_library_solids import WALL, X, Y, pyramid

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]
Model = dict[str, np.ndarray]
"""Triangles by the name of the part, by triangle, corner and axis: x, y and z."""
NAMES = ["Zgrada čž 1", 'a "b" & <c>\n v 0 0 0', "back\\"]


def read_obj(file: File) -> Model:
    points: list[list[float]] = []
    model: dict[str, list[Any]] = {}
    name = ""
    for text in file.path.read_text(encoding="utf-8").splitlines():
        kind, _, rest = text.partition(" ")
        if kind == "v":
            points.append([float(v) for v in rest.split()])
        elif kind == "o":
            name = rest
            model[name] = []
        elif kind == "f":
            model[name].append([points[int(i) - 1] for i in rest.split()])
        else:
            assert kind == "#"
    return {key: np.array(value) for key, value in model.items()}


def read_stl(file: File) -> Model:
    data = file.path.read_bytes()
    assert not data.startswith(b"solid")
    (count,) = struct.unpack_from("<I", data, 80)
    assert len(data) == 84 + 50 * count
    corners = []
    for number in range(count):
        values = struct.unpack_from("<12fH", data, 84 + 50 * number)
        found = np.array(values[3:12]).reshape(3, 3)
        looks = np.cross(found[1] - found[0], found[2] - found[0])
        normal = looks / np.linalg.norm(looks)
        np.testing.assert_allclose(values[:3], normal, atol=1e-4)
        corners.append(found)
    return {"": np.array(corners)}


def read_glb(file: File) -> Model:
    data = file.path.read_bytes()
    magic, version, size = struct.unpack_from("<4sII", data)
    assert (magic, version, size) == (b"glTF", 2, len(data))
    length, kind = struct.unpack_from("<I4s", data, 12)
    assert kind == b"JSON"
    assert length % 4 == 0
    content = json.loads(data[20 : 20 + length])
    binary_length, kind = struct.unpack_from("<I4s", data, 20 + length)
    assert kind == b"BIN\0"
    binary = data[28 + length :]
    assert len(binary) == binary_length == content["buffers"][0]["byteLength"]

    def numbers(index: int) -> np.ndarray:
        accessor = content["accessors"][index]
        assert (accessor["componentType"], accessor["type"]) == (5126, "VEC3")
        view = content["bufferViews"][accessor["bufferView"]]
        assert view["byteLength"] == 12 * accessor["count"]
        found = np.frombuffer(
            binary, "<f4", 3 * accessor["count"], view["byteOffset"]
        ).reshape(-1, 3)
        if "min" in accessor:
            assert found.min(axis=0).tolist() == accessor["min"]
            assert found.max(axis=0).tolist() == accessor["max"]
        return found

    model = {}
    for number in content["scenes"][0]["nodes"]:
        node = content["nodes"][number]
        [primitive] = content["meshes"][node["mesh"]]["primitives"]
        assert primitive["mode"] == 4
        assert primitive["material"] < len(content["materials"])
        places = numbers(primitive["attributes"]["POSITION"]).astype(float)
        normals = numbers(primitive["attributes"]["NORMAL"])
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, rtol=1e-6)
        model[node["name"]] = (places + node["translation"]).reshape(-1, 3, 3)
    return {key: level(value) for key, value in model.items()}


def read_x3d(file: File) -> Model:
    model = {}
    for group in ET.parse(file.path).getroot().iter("Group"):  # noqa: S314
        surface = next(group.iter("IndexedFaceSet"))
        text = next(surface.iter("Coordinate")).attrib["point"]
        points = np.array([list(map(float, p.split())) for p in text.split(",")])
        index = np.array(surface.attrib["coordIndex"].split(), int).reshape(-1, 4)
        assert (index[:, 3] == -1).all()
        value = next(group.iter("MetadataString")).attrib["value"]
        name = value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        model[name] = level(points[index[:, :3]])
    return model


def level(corners: np.ndarray) -> np.ndarray:
    """Turn from the axes of glTF to east, north and up."""
    return np.stack([corners[..., 0], -corners[..., 2], corners[..., 1]], axis=-1)


READ = {
    "glTF (glb)": read_glb,
    "Wavefront OBJ": read_obj,
    "STL": read_stl,
    "X3D": read_x3d,
}


def volume(corners: np.ndarray) -> float:
    """Return the volume in triangles that look outwards."""
    return float(np.linalg.det(corners - corners.mean(axis=(0, 1))).sum() / 6)


@pytest.fixture
def layer(make_vector: MakeVector, context: RunContext, workspace: Workspace) -> Vector:
    """A pyramid, a wall with a window, and a block of 10 by 10 by 3 m."""
    shapes = make_vector(pyramid(), WALL, pyramid())
    with workspace.connection() as conn:
        for number, name in enumerate(NAMES, 1):
            conn.execute(
                sql.SQL("UPDATE {} SET name = %s WHERE fid = %s").format(
                    sql.Identifier(workspace.schema, shapes.table)
                ),
                (name, number),
            )
    return shapes


@pytest.mark.parametrize("format_", READ)
def test_read_back(layer: Vector, context: RunContext, format_: str) -> None:
    file = tools.export_3d_model(
        layer, format=format_, name_field="name", context=context
    )
    model = READ[format_](file)
    assert file.name.startswith("layer.")
    if format_ == "STL":
        [corners] = model.values()
        assert len(corners) == 6 + 8 + 6
        first, wall = corners[:6], corners[6:14]
    else:
        clean = ["Zgrada čž 1", 'a "b" & <c>  v 0 0 0', "back\\"]
        if format_ == "Wavefront OBJ":
            clean[2] = "back_"
        assert [name.split() for name in model] == [name.split() for name in clean]
        first, wall, last = model.values()
        np.testing.assert_allclose(last, first)
    # The pyramid has its middle at 5, 5 and its bottom at 0.
    assert volume(first) == pytest.approx(200, rel=1e-5)
    np.testing.assert_allclose(first.min(axis=(0, 1)), (-5, -5, 0), atol=1e-5)
    np.testing.assert_allclose(first.max(axis=(0, 1)), (5, 5, 6), atol=1e-5)
    sides = np.cross(wall[:, 1] - wall[:, 0], wall[:, 2] - wall[:, 0])
    assert np.linalg.norm(sides, axis=1).sum() / 2 == pytest.approx(45, rel=1e-5)
    text = log(context)
    assert f"0, 0, 0 in the model is {X + 5}, {Y + 5}, 0 in EPSG:3765" in text
    assert "3 parts with 20 triangles" in text


@pytest.mark.parametrize("format_", READ)
def test_at_the_true_place(layer: Vector, context: RunContext, format_: str) -> None:
    file = tools.export_3d_model(
        layer, format=format_, move_to_origin=False, context=context
    )
    corners = next(iter(READ[format_](file).values()))[:6]
    # Numbers of 32 bits are half a metre apart there.
    exact = 0.5 if format_ == "STL" else 1e-5
    np.testing.assert_allclose(corners.min(axis=(0, 1)), (X, Y, 0), atol=exact)
    np.testing.assert_allclose(
        corners.max(axis=(0, 1)), (X + 10, Y + 10, 6), atol=exact
    )
    assert ("room for about 7 digits" in log(context)) == (format_ == "STL")


def test_names_without_a_field(layer: Vector, context: RunContext) -> None:
    file = tools.export_3d_model(layer, format="Wavefront OBJ", context=context)
    assert list(read_obj(file)) == ["Feature 1", "Feature 2", "Feature 3"]
    one = dataclasses.replace(layer, fids=(2,))
    file = tools.export_3d_model(one, format="Wavefront OBJ", context=context)
    assert list(read_obj(file)) == ["Feature 2"]


def test_from_degrees(
    make_vector: MakeVector, context: RunContext, workspace: Workspace
) -> None:
    layer = tools.reproject_vector(make_vector(pyramid()), crs=4326, context=context)
    file = tools.export_3d_model(layer, format="Wavefront OBJ", context=context)
    [corners] = read_obj(file).values()
    assert volume(corners) == pytest.approx(200, rel=2e-3)
    size = corners.max(axis=(0, 1)) - corners.min(axis=(0, 1))
    # The square is turned a little in the other system.
    assert size[2] == pytest.approx(6)
    assert 9.9 < size[0] < 10 * math.sqrt(2)


def test_wrong_use(make_vector: MakeVector, context: RunContext) -> None:
    with pytest.raises(ToolError, match="not a polygon layer"):
        tools.export_3d_model(make_vector(f"POINT({X} {Y})"), context=context)
    with pytest.raises(ToolError, match="no surfaces to save"):
        tools.export_3d_model(
            make_vector(f"POINT({X} {Y})", "POLYGON EMPTY", f"LINESTRING({X} {Y},0 0)"),
            context=context,
        )
