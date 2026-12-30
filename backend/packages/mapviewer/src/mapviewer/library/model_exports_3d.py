"""3D: files for viewers, 3D printing and design programs."""

from __future__ import annotations

import dataclasses
import json
import math
import re
import struct
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import File, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _relations as r
from mapviewer.library import _solids as solids
from mapviewer.library._exports import file_stem
from mapviewer.library._fields import MAX_NEW_ROWS
from mapviewer.library._shapes import check_type, metric_of
from mapviewer.library._solids import Points
from mapviewer.library.solids import SURFACES
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

GLB, OBJ, STL, X3D = "glTF (glb)", "Wavefront OBJ", "STL", "X3D"
_ENDINGS = {GLB: ".glb", OBJ: ".obj", STL: ".stl", X3D: ".x3d"}
_COLOUR = (0.8, 0.78, 0.74)
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff\ufffe\uffff]+")
"""Line ends, and what XML does not allow."""


@dataclasses.dataclass(slots=True, frozen=True)
class Part:
    """A feature in a model.

    Attributes:
        name: Name for the user.
        corners: Its triangles, by triangle, corner and axis: east, north and up in
            metres.
    """

    name: str
    corners: Points


@tools.tool(
    "export_3d_model",
    "Export 3D model",
    inputs=[SURFACES],
    outputs=[Port("result", "file")],
    params=[
        Param(
            "format",
            "choice",
            GLB,
            choices=(GLB, OBJ, STL, X3D),
            help="glTF for viewers and web pages; OBJ for design programs; STL for 3D"
            " printing, without names; X3D for older viewers",
        ),
        Param(
            "name_field",
            "field",
            None,
            help="Field with the name of each part; the id if empty. STL has no names",
        ),
        Param(
            "move_to_origin",
            "boolean",
            True,
            help="Put the middle of the model at 0. Many programs cannot show places"
            " far from there exactly; the log says how far it was moved",
        ),
    ],
)
def export_3d_model(
    context: RunContext,
    layer: Vector,
    format: str,
    name_field: str | None,
    move_to_origin: bool,
) -> File:
    """Save surfaces and solids as a model that other programs for 3D can open.

    The layer needs polygons with heights in metres, such as from "Extrude" or
    "Triangulate surface". Each feature is a part with its own name, made of triangles.
    Lengths are in metres. In OBJ and STL, up is the third axis (Z); in glTF and X3D it
    is the second one (Y), as those formats want.

    Layers in degrees or Web Mercator are converted to the UTM zone in their middle. The
    fields are not in the file. At most 1 million triangles.
    """
    check_type(layer, "polygon")
    ws = Workspace.of(context)
    metric = metric_of(context, layer)
    names = _names(ws, layer, name_field)
    parts: list[Part] = []
    count = 0
    bodies = solids.read_bodies(ws, layer, metric)
    for body in solids.counted(context, layer, bodies):
        found = solids.triangulate(ws, body.faces, f"Feature {body.fid}")
        corners = np.concatenate([np.empty((0, 3, 3)), *found])
        corners = corners[solids.triangle_areas(corners) > 0]
        if len(corners):
            parts.append(Part(names.get(body.fid) or f"Feature {body.fid}", corners))
            count += len(corners)
        if count > MAX_NEW_ROWS:
            raise ToolError(
                f"There are more than {MAX_NEW_ROWS:,} triangles; select fewer features"
            )
    if not parts:
        raise ToolError(f"{r.label(layer, 'The layer')} has no surfaces to save")
    origin = np.zeros(3)
    if move_to_origin:
        low = np.min([part.corners.min(axis=(0, 1)) for part in parts], axis=0)
        high = np.max([part.corners.max(axis=(0, 1)) for part in parts], axis=0)
        origin = np.array([*np.round((low + high) / 2)[:2], math.floor(low[2])])
        parts = [Part(part.name, part.corners - origin) for part in parts]
        east, north, up = origin.tolist()
        context.log(
            f"0, 0, 0 in the model is {east:.0f}, {north:.0f}, {up:.0f} in"
            f" EPSG:{metric}"
        )
    elif format == STL:
        context.log(
            "STL has room for about 7 digits, so places far from 0 are moved by up to"
            " half a metre",
            "warning",
        )
    folder = ws.new_file("")
    folder.mkdir()
    path = folder / f"{file_stem(layer.name)}{_ENDINGS[format]}"
    {GLB: _write_glb, OBJ: _write_obj, STL: _write_stl, X3D: _write_x3d}[format](
        path, parts
    )
    context.log(f"{len(parts):,} parts with {count:,} triangles")
    return File(path, path.name)


def _names(ws: Workspace, layer: Vector, field: str | None) -> dict[int, str]:
    """Return a name for each feature, without control characters."""
    if field is None:
        return {}
    ws.column(layer, field)
    rows = r.fetch(
        ws,
        sql.SQL("SELECT t.fid, left({}::text, 200) FROM {} AS t").format(
            r.identifier("t", field), ws.relation(layer)
        ),
    )
    return {fid: _CONTROL.sub(" ", name).strip() for fid, name in rows if name}


def _corners_of(corners: Points) -> tuple[Points, Any]:
    """Return the different corners, and for each triangle the numbers of its three."""
    points, index = np.unique(corners.reshape(-1, 3), axis=0, return_inverse=True)
    return points, index.reshape(-1, 3)


def _normals(corners: Points) -> Points:
    looks = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return looks / np.linalg.norm(looks, axis=1)[:, None]


def _upright(points: Points) -> Points:
    """Turn east, north, up to the axes of glTF and X3D: right, up, towards you."""
    return np.stack([points[..., 0], points[..., 2], -points[..., 1]], axis=-1)


def _write_obj(path: Path, parts: Sequence[Part]) -> None:
    """Write a text file with corners and faces, which are counted from 1."""
    first = 1
    with path.open("w", encoding="utf-8", newline="\n") as file:
        file.write("# Metres; east, north, up\n")
        for part in parts:
            # The name is the rest of the line, unless a backslash is at its end.
            file.write(f"o {part.name.replace(chr(92), '_')}\n")
            points, faces = _corners_of(part.corners)
            file.writelines(f"v {x!r} {y!r} {z!r}\n" for x, y, z in points.tolist())
            file.writelines(f"f {a} {b} {c}\n" for a, b, c in (faces + first).tolist())
            first += len(points)


def _write_stl(path: Path, parts: Sequence[Part]) -> None:
    """Write triangles in the binary form of STL."""
    corners = np.concatenate([part.corners for part in parts])
    rows = np.zeros(
        len(corners),
        np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("extra", "<u2")]),
    )
    rows["normal"], rows["corners"] = _normals(corners), corners
    with path.open("wb") as file:
        # The text must not begin with "solid": that is the other form.
        file.write(b"Triangles in metres".ljust(80))
        file.write(struct.pack("<I", len(rows)))
        file.write(rows.tobytes())


def _write_glb(path: Path, parts: Sequence[Part]) -> None:
    """Write a glTF 2.0 file in its binary form.

    Numbers have 32 bits there, so each part is stored around its own middle, and the
    place of that is an exact number.
    """
    data = bytearray()
    views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    nodes, meshes = [], []
    for number, part in enumerate(parts):
        corners = _upright(part.corners)
        middle = np.round((corners.min(axis=(0, 1)) + corners.max(axis=(0, 1))) / 2, 3)
        normals = np.repeat(_normals(corners), 3, axis=0)
        attributes = {}
        for name, values in (
            ("POSITION", (corners - middle).reshape(-1, 3)),
            ("NORMAL", normals),
        ):
            stored = values.astype("<f4")
            accessor: dict[str, Any] = {
                "bufferView": len(views),
                "componentType": 5126,
                "count": len(stored),
                "type": "VEC3",
            }
            if name == "POSITION":
                accessor["min"] = stored.min(axis=0).tolist()
                accessor["max"] = stored.max(axis=0).tolist()
            attributes[name] = len(accessors)
            accessors.append(accessor)
            views.append(
                {
                    "buffer": 0,
                    "byteOffset": len(data),
                    "byteLength": stored.nbytes,
                    "target": 34962,
                }
            )
            data += stored.tobytes()
        meshes.append(
            {
                "name": part.name,
                "primitives": [{"attributes": attributes, "material": 0, "mode": 4}],
            }
        )
        nodes.append(
            {"name": part.name, "mesh": number, "translation": middle.tolist()}
        )
    text = json.dumps(
        {
            "asset": {"version": "2.0", "generator": "Map Viewer"},
            "scene": 0,
            "scenes": [{"nodes": list(range(len(nodes)))}],
            "nodes": nodes,
            "meshes": meshes,
            "materials": [
                {
                    "doubleSided": True,
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [*_COLOUR, 1.0],
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.9,
                    },
                }
            ],
            "accessors": accessors,
            "bufferViews": views,
            "buffers": [{"byteLength": len(data)}],
        },
        separators=(",", ":"),
    ).encode("ascii")
    text = text.ljust(-(-len(text) // 4) * 4, b" ")
    with path.open("wb") as file:
        size = 12 + 8 + len(text) + 8 + len(data)
        file.write(struct.pack("<4sII", b"glTF", 2, size))
        file.write(struct.pack("<I4s", len(text), b"JSON") + text)
        file.write(struct.pack("<I4s", len(data), b"BIN\0"))
        file.write(data)


def _write_x3d(path: Path, parts: Sequence[Part]) -> None:
    """Write an XML file with one shape for each part."""
    root = ET.Element("X3D", {"profile": "Interchange", "version": "3.3"})
    scene = ET.SubElement(root, "Scene")
    for part in parts:
        group = ET.SubElement(scene, "Group")
        ET.SubElement(
            group, "MetadataString", {"name": "name", "value": _x3d_text(part.name)}
        )
        shape = ET.SubElement(group, "Shape")
        look = ET.SubElement(shape, "Appearance")
        ET.SubElement(look, "Material", {"diffuseColor": " ".join(map(str, _COLOUR))})
        points, faces = _corners_of(_upright(part.corners))
        surface = ET.SubElement(
            shape,
            "IndexedFaceSet",
            {
                "solid": "false",
                "coordIndex": " ".join(f"{a} {b} {c} -1" for a, b, c in faces.tolist()),
            },
        )
        places = ", ".join(f"{x!r} {y!r} {z!r}" for x, y, z in points.tolist())
        ET.SubElement(surface, "Coordinate", {"point": places})
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _x3d_text(text: str) -> str:
    """Return a text as a list with one item; the quotes belong to the format."""
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'
