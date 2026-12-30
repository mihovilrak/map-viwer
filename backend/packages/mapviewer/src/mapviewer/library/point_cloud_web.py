"""Point clouds for the web: files from which programs load only what they show."""

from __future__ import annotations

import math
import struct
from itertools import pairwise
from pathlib import Path

import laspy
import lazrs
import numpy as np
from laspy.point.record import PackedPointRecord

from mapviewer.context import RunContext
from mapviewer.data import File
from mapviewer.errors import ToolError
from mapviewer.library import _point_clouds as pc
from mapviewer.library._point_clouds import CLOUD, RESULT, Cloud, Numbers
from mapviewer.library._point_math import first_of_each
from mapviewer.postgis import Workspace
from mapviewer.tools import tools

_GRID = 128
"""Points of a node are chosen on a grid with so many cells on each side."""
_LEAF = 10_000
"""Nodes with fewer points are not divided."""
_DEEPEST = 20
_INFO = 429
"""Place of the first record in the file, after the headers of file and record."""


@tools.tool(
    "create_cloud_optimized_point_cloud",
    "Create cloud optimized point cloud",
    inputs=[CLOUD],
    outputs=[RESULT],
)
def create_cloud_optimized_point_cloud(context: RunContext, cloud: File) -> File:
    """Save a point cloud as COPC, so that programs can show it straight from a server.

    COPC files are LAZ files with the points in an octree: a few points of the whole
    area come first, then more and more of smaller parts. Programs that do not know this
    can still read them. The order of the points changes, and the file always has the
    point formats of LAS 1.4. Of the information about the file, only the coordinate
    system and the extra fields are kept.
    """
    found = pc.open_cloud(cloud)
    found.require_points()
    if found.count > pc.IN_MEMORY:
        raise ToolError(
            f"{found.name} has {found.count:,} points; this tool can use at most"
            f" {pc.IN_MEMORY:,}. Divide it into tiles first"
        )
    ws = Workspace.of(context)
    name = pc.title(found, "").strip().removesuffix(".copc")
    with pc.create(ws, found, name, new_format=True, suffix=".las") as output:
        for points in found.chunks(context, 0, 0.2):
            output.write(points)
    plain = pc.open_cloud(output.file)
    path = ws.new_file(".laz")
    try:
        records = np.memmap(
            plain.path, plain.format.dtype(), "r", plain.start, plain.count
        )
        _write(context, plain, records, path)
        del records
    finally:
        plain.path.unlink(missing_ok=True)
    return File(path, f"{name}.copc.laz")


def _write(context: RunContext, cloud: Cloud, records: Numbers, path: Path) -> None:
    """Write the points of an uncompressed file as COPC."""
    places = np.column_stack(
        [
            records[axis] * scale + offset
            for axis, scale, offset in zip(
                "XYZ", cloud.scales, cloud.offsets, strict=True
            )
        ]
    )
    low, high = places.min(axis=0), places.max(axis=0)
    # A little larger, so that no point is on the upper border.
    half = max(float((high - low).max()) / 2, *(8 * s for s in cloud.scales)) * 1.0001
    centre = (low + high) / 2
    keys, order, starts = octree((places - centre) / (2 * half) + 0.5)
    del places
    header = _header(cloud)
    vlr = lazrs.LazVlr.new_for_compression(
        cloud.format.id, cloud.format.num_extra_bytes, True
    )
    first, last = math.inf, -math.inf
    with path.open("w+b") as file:
        _write_header(file, header, vlr, bytes(160))
        compressor = lazrs.LasZipCompressor(file, vlr)
        for node, (start, end) in enumerate(pairwise(starts.tolist())):
            context.progress(0.4 + 0.6 * node / len(keys))
            # The order in the file is kept, which often is that of the scanner.
            part = np.asarray(records[np.sort(order[start:end])])
            header.grow(PackedPointRecord(part, cloud.format))
            times = part["gps_time"][np.isfinite(part["gps_time"])]
            if len(times):
                first, last = min(first, times.min()), max(last, times.max())
            compressor.compress_many(np.frombuffer(part.tobytes(), np.uint8))
            compressor.finish_current_chunk()
        compressor.done()
        file.seek(header.offset_to_point_data)
        sizes = [size for _, size in lazrs.read_chunk_table(file, vlr)]
        entries = _entries(keys, starts, sizes, header.offset_to_point_data + 8)
        file.seek(0, 2)
        header.start_of_first_evlr = file.tell()
        header.number_of_evlrs = 1
        root = file.tell() + 60
        user, text = b"copc", b"EPT Hierarchy"
        file.write(struct.pack("<H16sHQ32s", 0, user, 1000, len(entries), text))
        file.write(entries)
        if math.isinf(first):
            first = last = 0.0
        numbers = (*centre, half, 2 * half / _GRID, root, len(entries), first, last)
        file.seek(0)
        _write_header(file, header, vlr, struct.pack("<5d2Q2d88x", *numbers))


def octree(share: Numbers) -> tuple[Numbers, Numbers, Numbers]:
    """Put points in the nodes of an octree.

    Each node gets the points of its part that are left, at most one for each cell of a
    grid; the others go to its eight parts. A node with few points keeps them all.

    Args:
        share: Positions in the cube of the root, from 0 to 1.

    Returns:
        Level, x, y and z of each node; the points in the order of the nodes; and where
        the points of each node start in that, with the end as the last number.
    """
    left = np.random.default_rng(1).permutation(len(share))
    keys, points, counts = [], [], []
    for level in range(_DEEPEST + 1):
        size = 2**level
        cells = np.minimum((share[left] * size).astype(np.int64), size - 1)
        nodes = (cells[:, 0] * size + cells[:, 1]) * size + cells[:, 2]
        names, inverse, amounts = np.unique(
            nodes, return_inverse=True, return_counts=True
        )
        if level == _DEEPEST:
            chosen = np.ones(len(left), bool)
        else:
            chosen = amounts[inverse] <= _LEAF
            inner = np.minimum(
                ((share[left] * size - cells) * _GRID).astype(np.int64), _GRID - 1
            )
            number = (inner[:, 0] * _GRID + inner[:, 1]) * _GRID + inner[:, 2]
            chosen[first_of_each(inverse * _GRID**3 + number)] = True
        order = np.argsort(inverse[chosen], kind="stable")
        points.append(left[chosen][order])
        counts.append(np.bincount(inverse[chosen], minlength=len(names)))
        z = names % size
        y = names // size % size
        x = names // size**2
        keys.append(np.column_stack([np.full(len(names), level), x, y, z]))
        left = left[~chosen]
        if not len(left):
            break
    starts = np.concatenate([[0], np.cumsum(np.concatenate(counts))])
    return np.concatenate(keys), np.concatenate(points), starts


def _entries(keys: Numbers, starts: Numbers, sizes: list[int], place: int) -> bytes:
    """Return the list of nodes: key, place and size in the file, number of points."""
    kind = [("key", "<i4", 4), ("place", "<u8"), ("size", "<i4"), ("count", "<i4")]
    entries = np.zeros(len(keys), kind)
    entries["key"] = keys
    entries["place"] = place + np.concatenate([[0], np.cumsum(sizes[:-1])])
    entries["size"] = sizes
    entries["count"] = np.diff(starts)
    return entries.tobytes()


def _header(cloud: Cloud) -> laspy.LasHeader:
    """Return the header of the plain file, to be filled again."""
    with cloud.path.open("rb") as file:
        header = laspy.LasHeader.read_from(file)
    header.partial_reset()
    header.set_compressed(True)
    return header


def _write_header(
    file: object, header: laspy.LasHeader, vlr: lazrs.LazVlr, info: bytes
) -> None:
    kept = [
        v
        for v in header.vlrs
        if v.user_id not in ("copc", "laszip encoded")
        and (v.user_id == "LASF_Projection" or v.record_id == 4)
    ]
    first = laspy.VLR("copc", 1, "COPC info VLR", info)
    packing = laspy.VLR("laszip encoded", 22204, "lazrs", vlr.record_data())
    header.vlrs.clear()
    header.vlrs.extend([first, packing, *kept])
    header.write_to(file, encoding_errors="replace")  # ty: ignore[invalid-argument-type]
