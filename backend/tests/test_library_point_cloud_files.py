"""Point cloud files: reading what users send, and writing it again."""

from __future__ import annotations

import os
import struct
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import laspy
import numpy as np
import pyproj
import pytest
from cloud_files import (
    coordinates,
    everything,
    file_context,
    read_cloud,
    save_cloud,
    warnings_of,
)
from mapviewer import File, RunContext, ToolError
from mapviewer.library import _point_clouds as pc
from mapviewer.postgis import Workspace

XYZ = [[500000.12, 5000000.34, 100.56], [500010, 5000020, 101], [500005, 5000007, 99.5]]
FIELDS: dict[str, Any] = {
    "intensity": [1, 65535, 300],
    "return_number": [1, 2, 3],
    "number_of_returns": [1, 3, 3],
    "classification": [2, 31, 5],
    "withheld": [0, 1, 0],
    "synthetic": [1, 0, 0],
    "key_point": [0, 0, 1],
    "user_data": [9, 0, 255],
    "point_source_id": [7, 8, 9],
}
EXTRA = {"Height č": np.array([1.5, -2, 3], "f4"), "count": np.array([1, 2, 3], "u2")}


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    """A workspace without a database."""
    return Workspace.of(file_context(tmp_path))


def copy(ws: Workspace, file: File, **options: Any) -> File:
    """Read a cloud and write it again, one point at a time."""
    cloud = pc.open_cloud(file)
    with pc.create(ws, cloud, "copy", **options) as output:
        for points in cloud.chunks(RunContext(), size=1):
            output.write(points)
    return output.file


# --- ordinary files


@pytest.mark.parametrize("suffix", [".las", ".laz"])
@pytest.mark.parametrize("number", range(11))
def test_all_point_formats_are_read_and_written(
    ws: Workspace, tmp_path: Path, number: int, suffix: str
) -> None:
    file = save_cloud(
        tmp_path / f"a{suffix}", XYZ, point_format=number, extra=EXTRA, **FIELDS
    )
    cloud = pc.open_cloud(file)
    assert (cloud.count, cloud.number, cloud.compressed) == (
        3,
        number,
        suffix == ".laz",
    )
    assert cloud.crs is not None
    assert cloud.crs.to_epsg() == 32633
    found = everything(file)
    for name, values in (FIELDS | EXTRA).items():
        assert found[name].tolist() == list(values), name
    np.testing.assert_allclose(np.column_stack([found[a] for a in "xyz"]), XYZ)
    result = copy(ws, file)
    assert result.name == "copy.laz"
    # Without waveforms, the format of the points is the same.
    new = read_cloud(result)
    assert new.header.point_format.id == {4: 1, 5: 3, 9: 6, 10: 8}.get(number, number)
    assert new.header.version == read_cloud(file).header.version
    again = everything(result)
    assert again.keys() == found.keys()
    for name, values in found.items():
        assert again[name].tolist() == values.tolist(), name
    assert (new.X == read_cloud(file).X).all()
    assert pc.open_cloud(result).system == cloud.system


def test_scan_angles_are_degrees(tmp_path: Path) -> None:
    old = save_cloud(
        tmp_path / "a.laz", XYZ, point_format=1, scan_angle_rank=[-90, 0, 12]
    )
    new = save_cloud(
        tmp_path / "b.laz", XYZ, point_format=6, scan_angle=[-15000, 0, 2000]
    )
    assert everything(old)["scan_angle"].tolist() == [-90, 0, 12]
    np.testing.assert_allclose(everything(new)["scan_angle"], [-90, 0, 12])


def test_old_and_new_point_formats(ws: Workspace, tmp_path: Path) -> None:
    fields: dict[str, Any] = {
        **FIELDS,
        "classification": [2, 12, 5],
        "scan_angle_rank": [-90, 3, 0],
    }
    old = save_cloud(tmp_path / "a.las", XYZ, point_format=3, red=[1, 2, 3], **fields)
    new = copy(ws, old, new_format=True)
    las = read_cloud(new)
    assert (las.header.point_format.id, str(las.header.version)) == (7, "1.4")
    found = everything(new)
    # Class 12 is a flag since LAS 1.4.
    assert found["classification"].tolist() == [2, 1, 5]
    assert found["overlap"].tolist() == [0, 1, 0]
    assert found["scan_angle"].tolist() == [-90, 3, 0]
    assert found["red"].tolist() == [1, 2, 3]
    back = everything(copy(ws, new, new_format=False))
    for name, values in fields.items():
        name = name.removesuffix("_rank")
        assert back[name].tolist() == values, name


def test_a_class_above_31_needs_a_new_format(ws: Workspace, tmp_path: Path) -> None:
    file = save_cloud(tmp_path / "a.laz", XYZ, classification=[2, 64, 255])
    with pytest.raises(
        ToolError, match='"classification" holds whole numbers from 0 to 31'
    ):
        copy(ws, file, new_format=False)
    assert not list(ws.directory.iterdir())


def test_a_new_field_replaces_one_with_its_name(ws: Workspace, tmp_path: Path) -> None:
    file = save_cloud(tmp_path / "a.laz", XYZ, extra=EXTRA)
    cloud = pc.open_cloud(file)
    with pc.create(ws, cloud, "x", extra=[pc.Extra("Count", "f4", "ž")]) as output:
        for points in cloud.chunks(RunContext()):
            output.write(points, Count=2.5)
    found = everything(output.file)
    assert found["Count"].tolist() == [2.5] * 3
    assert "count" not in found
    assert found["Height č"].tolist() == [1.5, -2, 3]


def test_scaled_and_several_values_in_a_field(ws: Workspace, tmp_path: Path) -> None:
    header = laspy.LasHeader(point_format=6)
    header.add_extra_dim(
        laspy.ExtraBytesParams(
            "depth", "i2", scales=np.array([0.1]), offsets=np.array([5.0])
        )
    )
    header.add_extra_dim(laspy.ExtraBytesParams("way", "3f4"))
    las = laspy.LasData(header)
    las.x = las.y = las.z = np.arange(2.0)
    las["depth"] = [5.5, -1.2]
    las["way"] = [[1, 2, 3], [4, 5, 6]]
    las.write(str(tmp_path / "a.laz"))
    file = File(tmp_path / "a.laz", "a.laz")
    cloud = pc.open_cloud(copy(ws, file))
    [points] = cloud.chunks(RunContext())
    np.testing.assert_allclose(points["depth"], [5.5, -1.2])
    assert points.record["way"].tolist() == [[1, 2, 3], [4, 5, 6]]
    with pytest.raises(ToolError, match='"way" holds several values'):
        cloud.field("way")
    with pytest.raises(ToolError, match=r'no field "wey".*it has x, y, z, intensity'):
        cloud.field("wey")
    assert cloud.field("DEPTH").name == "depth"


def test_other_records_are_kept(ws: Workspace, tmp_path: Path) -> None:
    records = [
        laspy.VLR("LASF_Spec", 3, "text", b"hello"),
        laspy.VLR("mine", 77, "own", b"\x01\x02"),
        laspy.VLR("copc", 1, "", b"\0" * 160),
        laspy.VLR("LASF_Spec", 100, "waveform", b"\0" * 26),
    ]
    file = save_cloud(tmp_path / "a.las", XYZ, records=records)
    kept = [(r.user, r.number, r.data) for r in pc.open_cloud(copy(ws, file)).records]
    assert ("LASF_Spec", 3, b"hello") in kept
    assert ("mine", 77, b"\x01\x02") in kept
    assert not any(user == "copc" or number == 100 for user, number, _ in kept)


def test_an_empty_file(ws: Workspace, tmp_path: Path) -> None:
    for suffix in (".las", ".laz"):
        file = save_cloud(tmp_path / f"a{suffix}", [])
        assert pc.open_cloud(copy(ws, file)).count == 0
        with pytest.raises(ToolError, match="has no points"):
            pc.load(pc.open_cloud(file), RunContext())


def test_parts_and_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    xyz = np.random.default_rng(1).uniform(0, 100, (1000, 3))
    file = save_cloud(tmp_path / "a.laz", xyz, extra={"wide": np.zeros(1000, "u8")})
    cloud = pc.open_cloud(file)
    parts = list(cloud.chunks(RunContext(), size=300))
    assert [(p.first, len(p)) for p in parts] == [
        (0, 300),
        (300, 300),
        (600, 300),
        (900, 100),
    ]
    # Large records give smaller parts.
    monkeypatch.setattr(pc, "_CHUNK_BYTES", 100 * cloud.format.size)
    assert max(len(p) for p in cloud.chunks(RunContext())) == 100
    with pytest.raises(ToolError, match="1,000 points; this tool can use at most 999"):
        pc.load(cloud, RunContext(), limit=999)
    monkeypatch.setattr(pc, "MAX_POINTS", 999)
    with pytest.raises(ToolError, match="at most 999 can be used"):
        pc.open_cloud(file)
    context = RunContext()
    context.cancel()
    with pytest.raises(ToolError, match="Cancelled"):
        next(cloud.chunks(context))


def test_the_extent_is_not_that_of_the_header(tmp_path: Path) -> None:
    file = save_cloud(tmp_path / "a.las", XYZ)
    raw = bytearray(file.path.read_bytes())
    raw[179:227] = struct.pack("<6d", 1e9, -1e9, float("nan"), 0, float("inf"), 0)
    file.path.write_bytes(raw)
    low, high = pc.bounds_of(pc.open_cloud(file), RunContext())
    np.testing.assert_allclose(low, np.min(XYZ, axis=0))
    np.testing.assert_allclose(high, np.max(XYZ, axis=0))


# --- coordinate systems


@pytest.mark.parametrize(
    ("crs", "keys", "code", "height"),
    [
        (32633, False, 32633, None),
        (32633, True, 32633, None),
        (4326, True, 4326, None),
        ("EPSG:3765+5610", False, 3765, 1.0),
        ("EPSG:2272+6360", False, 2272, 1200 / 3937),
        ("EPSG:2272+5703", False, 2272, 1.0),
        ("EPSG:4979", False, 4326, 1.0),
    ],
)
def test_systems(tmp_path: Path, crs: Any, keys: bool, code: int, height: Any) -> None:
    if crs == "EPSG:4979":  # three axes only exist in the newer text form
        text = pyproj.CRS(crs).to_wkt().encode()
        record = laspy.VLR("LASF_Projection", 2112, "", text)
        file = save_cloud(tmp_path / "a.laz", XYZ, crs=None, records=[record])
    else:
        file = save_cloud(tmp_path / "a.laz", XYZ, crs=crs, keys=keys)
    cloud = pc.open_cloud(file)
    assert cloud.crs is not None
    assert cloud.crs.to_epsg() == code
    assert cloud.height_unit == (height if height is None else pytest.approx(height))


def geo_keys(*keys: tuple[int, int]) -> laspy.VLR:
    values = [1, 1, 0, len(keys)]
    for key, value in keys:
        values += [key, 0, 1, value]
    data = struct.pack(f"<{len(values)}H", *values)
    return laspy.VLR("LASF_Projection", 34735, "", data)


@pytest.mark.parametrize(
    ("keys", "code", "height", "remark"),
    [
        ([(3072, 32633), (4096, 5703)], 32633, 1.0, ""),
        ([(3072, 32633), (4099, 9002)], 32633, 0.3048, ""),
        ([(3072, 32767), (4099, 9001)], None, 1.0, "cannot be understood"),
        ([(3072, 32633), (3076, 9003)], None, None, "another unit of length"),
        ([(3072, 2272), (3076, 9003)], 2272, None, ""),
        ([(1024, 1)], None, None, "cannot be understood"),
        ([], None, None, "cannot be understood"),
    ],
)
def test_geotiff_keys(
    tmp_path: Path, keys: Any, code: Any, height: Any, remark: str
) -> None:
    file = save_cloud(tmp_path / "a.laz", XYZ, crs=None, records=[geo_keys(*keys)])
    cloud = pc.open_cloud(file)
    assert (cloud.crs.to_epsg() if cloud.crs else None) == code
    assert cloud.height_unit == height
    assert remark in " ".join(cloud.remarks)
    assert bool(cloud.remarks) == bool(remark)


@pytest.mark.parametrize(
    ("text", "remark"),
    [
        (b"", "cannot be understood"),
        (b"\xff\xfe PROJCS[", "cannot be understood"),
        (b"PROJCS[" * 9000, "cannot be understood"),
        (b'LOCAL_CS["Tunnel",UNIT["metre",1]]', "does not say where on a map"),
        (pyproj.CRS(4978).to_wkt().encode(), "does not say where on a map"),
    ],
)
def test_systems_that_do_not_help(tmp_path: Path, text: bytes, remark: str) -> None:
    record = laspy.VLR("LASF_Projection", 2112, "", text)
    file = save_cloud(tmp_path / "a.laz", XYZ, crs=None, records=[record])
    cloud = pc.open_cloud(file)
    assert cloud.crs is None
    assert remark in " ".join(cloud.remarks)
    with pytest.raises(ToolError, match="does not say which coordinate system"):
        cloud.require_system()


def test_a_system_after_the_points(tmp_path: Path) -> None:
    """LAS 1.4 can have such records there, and other large ones before them."""
    file = save_cloud(tmp_path / "a.laz", XYZ, crs=None)
    raw = bytearray(file.path.read_bytes())
    raw[235:247] = struct.pack("<QI", len(raw), 2)
    text = pyproj.CRS(3765).to_wkt("WKT1_GDAL").encode()
    for user, number, data in (
        (b"waves", 65535, b"\0" * 99),
        (b"LASF_Projection", 2112, text),
    ):
        raw += struct.pack("<H16sHQ32s", 0, user, number, len(data), b"") + data
    file.path.write_bytes(raw)
    crs = pc.open_cloud(file).crs
    assert crs is not None
    assert crs.to_epsg() == 3765


def test_measuring(tmp_path: Path) -> None:
    def frame(xyz: Any, crs: Any, scale: float = 0.01) -> tuple[pc.Frame, RunContext]:
        file = save_cloud(tmp_path / "a.laz", xyz, crs=crs, scales=(scale, scale, 0.01))
        context = RunContext()
        return pc.frame_of(pc.open_cloud(file), context), context

    metric, _ = frame(XYZ, 32633)
    assert (metric.unit, metric.height_unit, metric.convert) == (1, 1, None)
    feet, context = frame([[2_000_000, 300_000, 100]], 2272)
    assert feet.unit == feet.height_unit == pytest.approx(1200 / 3937)
    assert "in feet" in context.entries[0].message
    metres = feet.metres(*(np.array([3937.0]) for _ in range(3)))
    np.testing.assert_allclose(metres, [[1200, 1200, 1200]])
    # A degree of latitude at 45 degrees north is 111.13 km long.
    degrees, _ = frame([[15, 44.5, 10], [15, 45.5, 10]], 4326, 1e-7)
    assert degrees.crs is not None
    assert degrees.crs.to_epsg() == 32633
    ends = degrees.metres(
        np.array([15.0, 15]), np.array([44.5, 45.5]), np.array([1.0, 1])
    )
    assert abs(ends[1, 1] - ends[0, 1] - 111_132 * 0.9996) < 5
    south, _ = frame([[-179.9, -45, 10]], 4326, 1e-7)
    assert south.crs is not None
    assert south.crs.to_epsg() == 32701
    # Web Mercator stretches lengths 1.41 times at 45 degrees.
    web, _ = frame([[0, 5621521, 0], [1000, 5621521, 0]], 3857)
    ends = web.metres(np.array([0.0, 1000]), np.array([5621521.0] * 2), np.zeros(2))
    assert np.hypot(*(ends[1] - ends[0])[:2]) == pytest.approx(709, abs=2)
    with pytest.raises(ToolError, match="too wide to measure"):
        frame([[0, 45, 0], [13, 45, 0]], 4326, 1e-7)
    unknown, context = frame(XYZ, None)
    assert (unknown.crs, unknown.unit) == (None, 1)
    assert "taken as metres" in warnings_of(context)
    with pytest.raises(ToolError, match="seems to be in degrees"):
        frame([[15, 45, 100]], None, 1e-7)


def test_the_system_is_written_in_the_right_form(ws: Workspace, tmp_path: Path) -> None:
    """Point formats from 6 need the text form; older programs only read the keys."""
    file = save_cloud(tmp_path / "a.laz", XYZ, point_format=3, keys=True)
    new = read_cloud(copy(ws, file, new_format=True))
    assert new.header.global_encoding.wkt
    assert pc.open_cloud(copy(ws, file, new_format=True)).system == pyproj.CRS(32633)
    assert [v.record_id for v in new.header.vlrs if v.user_id == "LASF_Projection"] == [
        2112
    ]
    other = read_cloud(copy(ws, file, system=pyproj.CRS(3765)))
    assert not other.header.global_encoding.wkt
    assert str(other.header.parse_crs()) == "EPSG:3765"
    # The heights have no place in the keys that laspy writes.
    both = copy(ws, file, system=pyproj.CRS("EPSG:3765+5610"))
    assert str(read_cloud(both).header.version) == "1.4"
    assert pc.open_cloud(both).height_unit == 1


def test_the_old_form_of_text_is_written(ws: Workspace, tmp_path: Path) -> None:
    """The LAS format asks for it, and other programs need it."""
    file = save_cloud(tmp_path / "a.laz", XYZ, crs=None)
    result = copy(ws, file, system=pyproj.CRS(3765))
    [record] = [v for v in read_cloud(result).header.vlrs if v.record_id == 2112]
    assert record.string.startswith('PROJCS["HTRS96')


# --- files that are not what they seem


def damaged(tmp_path: Path, change: Callable[[bytearray], Any], suffix: str) -> File:
    file = save_cloud(tmp_path / f"a{suffix}", XYZ, extra=EXTRA)
    raw = bytearray(file.path.read_bytes())
    result = change(raw)
    file.path.write_bytes(raw if result is None else result)
    return file


def put(place: int, form: str, *values: Any) -> Callable[[bytearray], None]:
    def change(raw: bytearray) -> None:
        struct.pack_into("<" + form, raw, place, *values)

    return change


@pytest.mark.parametrize("suffix", [".las", ".laz"])
@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda raw: b"", "not a LAS or LAZ file"),
        (lambda raw: b"PK\3\4" + bytes(500), "not a LAS or LAZ file"),
        (lambda raw: raw[:200], "ends too early"),
        (lambda raw: raw[:500], "header is damaged"),
        (lambda raw: raw[:-9], "too early"),
        (put(24, "BB", 1, 7), "version 1.7 is not supported"),
        (put(94, "H", 100), "header is damaged"),
        (put(96, "I", 2**32 - 1), "header is damaged"),
        (put(104, "B", 11), "point format 11 is not known"),
        (put(105, "H", 10), "header is damaged"),
        (put(247, "Q", 10**12), "at most 500,000,000"),
        (put(247, "Q", 4), "too early|damaged"),
        (put(131, "d", 0.0), "scale of its coordinates"),
        (put(131, "d", -0.01), "scale of its coordinates"),
        (put(139, "d", float("nan")), "scale of its coordinates"),
        (put(147, "d", 1e300), "scale of its coordinates"),
        (put(155, "d", float("inf")), "scale of its coordinates"),
    ],
)
def test_damaged_headers(
    tmp_path: Path, change: Any, message: str, suffix: str
) -> None:
    if message.startswith("too early|") and suffix == ".laz":
        message = "points in it are damaged|header"
    file = damaged(tmp_path, change, suffix)
    with pytest.raises(ToolError, match=message) as error:
        everything(file)
    assert "a.la" in str(error.value)
    assert str(tmp_path) not in str(error.value)


def test_more_records_than_there_are(tmp_path: Path) -> None:
    """A count of four billion records must not keep the server busy."""
    file = damaged(tmp_path, put(100, "I", 2**32 - 1), ".laz")
    assert len(everything(file)["x"]) == 3


def _laszip(raw: bytearray) -> int:
    return raw.index(b"laszip encoded") - 2 + 54


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda raw, at: put(at, "H", 1)(raw), "kind of compression"),
        (lambda raw, at: put(at, "H", 2)(raw), "header is damaged"),
        (lambda raw, at: put(at + 12, "I", 0)(raw), "header is damaged"),
        (lambda raw, at: put(at + 12, "I", 1)(raw), "header is damaged"),
        (lambda raw, at: put(at + 32, "H", 500)(raw), "header is damaged"),
        (lambda raw, at: put(at + 36, "H", 31)(raw), "header is damaged"),
        (lambda raw, at: put(at + 34, "H", 77)(raw), "header is damaged"),
        (lambda raw, at: put(at - 36, "H", 1)(raw), "does not say how"),
    ],
)
def test_damaged_compression(tmp_path: Path, change: Any, message: str) -> None:
    file = damaged(tmp_path, lambda raw: change(raw, _laszip(raw)), ".laz")
    with pytest.raises(ToolError, match=message):
        everything(file)


@pytest.mark.parametrize("number", [3, 7])
def test_sizes_in_the_compressed_part(tmp_path: Path, number: int) -> None:
    """Sizes of parts and layers are checked before memory is reserved for them."""
    file = save_cloud(tmp_path / "a.laz", XYZ, point_format=number)
    raw = file.path.read_bytes()
    start = int.from_bytes(raw[96:100], "little")
    table = int.from_bytes(raw[start : start + 8], "little")
    changes = {table + 4: 2**32 - 1, start: 7, table + 8: 2**31}
    if number == 7:
        changes[start + 8 + 36 + 4] = 2**32 - 1
    for place, value in changes.items():
        broken = bytearray(raw)
        broken[place : place + 4] = value.to_bytes(4, "little")
        file.path.write_bytes(broken)
        with pytest.raises(ToolError, match=r"damaged|ends too early"):
            everything(file)


def test_errors_of_the_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Failed checks in lazrs are no ``Exception``; they must not get through."""

    class PanicException(BaseException):
        pass

    class Stop(BaseException):
        pass

    file = save_cloud(tmp_path / "a.laz", XYZ)
    for raised, expected in (
        (PanicException, ToolError),
        (ValueError, ToolError),
        (Stop, Stop),
        (MemoryError, MemoryError),
    ):

        def fail(*_: Any, error: Any = raised) -> None:
            raise error("index out of bounds")

        monkeypatch.setattr(pc.lazrs, "LasZipDecompressor", fail)
        with pytest.raises(expected) as found:
            everything(file)
        if expected is ToolError:
            assert (
                str(found.value) == "a.laz cannot be read: the points in it are damaged"
            )


FUZZ = """
import resource, sys
from pathlib import Path
import numpy as np
from cloud_files import everything
from mapviewer import File, ToolError
resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30,) * 2)
rng = np.random.default_rng(5)
path = Path(sys.argv[1])
raw = path.read_bytes()
good = bad = 0
for number in range(250):
    data = bytearray(raw)
    if number % 5 == 0:
        data = data[: rng.integers(0, len(data))]
    for _ in range(rng.integers(1, 6)):
        if data:
            low = int(rng.choice([0, 375, len(data) - 60]))
            data[rng.integers(max(0, low), max(len(data), low + 1)) % len(data)] = (
                rng.integers(0, 256)
            )
    path.write_bytes(data)
    try:
        everything(File(path, path.name))
        good += 1
    except ToolError:
        bad += 1
print(good, bad)
"""


@pytest.mark.parametrize("number", [3, 8])
def test_random_damage_does_not_end_the_process(tmp_path: Path, number: int) -> None:
    xyz = np.random.default_rng(2).uniform(0, 100, (500, 3))
    file = save_cloud(
        tmp_path / "a.laz",
        xyz,
        point_format=number,
        intensity=np.arange(500),
        extra={"h": np.arange(500.0)},
    )
    done = subprocess.run(
        [sys.executable, "-c", FUZZ, str(file.path)],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))},
    )
    assert done.returncode == 0, done.stderr[-2000:]
    good, bad = map(int, done.stdout.split())
    assert good + bad == 250
    assert good > 10
    assert bad > 50


def extra_record(*fields: tuple[int, int, bytes]) -> bytes:
    data = b""
    for kind, options, name in fields:
        data += struct.pack("<HBB32s", 0, kind, options, name) + bytes(156)
    return data


@pytest.mark.parametrize(
    ("data", "names"),
    [
        (extra_record((9, 0, b"a"), (3, 0, b"b")), ["a", "b"]),
        (extra_record((9, 0, b"a"), (3, 0, b"A")), ["a", "A_2"]),
        (extra_record((9, 0, b"intensity"), (3, 0, b"X")), ["intensity_2", "X_2"]),
        (extra_record((9, 0, b"")), ["extra", "extra_2"]),
        (extra_record((9, 0, b"\xff\xfe\n")), None),
        (extra_record((10, 0, b"too long")), ["extra"]),
        (extra_record((77, 0, b"new")), ["extra"]),
        (extra_record((0, 6, b"raw")), ["raw"]),
        (b"nonsense", ["extra"]),
    ],
)
def test_descriptions_of_extra_fields(
    ws: Workspace, tmp_path: Path, data: bytes, names: Any
) -> None:
    """The six extra bytes are kept, whatever the file says about them."""
    kept = np.arange(18, dtype="u1").reshape(3, 6)
    file = save_cloud(
        tmp_path / "a.las",
        XYZ,
        crs=None,
        extra={"a": np.zeros(3, "f4"), "b": np.zeros(3, "u2")},
    )
    raw = bytearray(file.path.read_bytes())
    start, width = struct.unpack_from("<I", raw, 96)[0], 36
    for row in range(3):
        raw[start + row * width + 30 : start + row * width + 36] = kept[row].tobytes()
    place = raw.index(b"LASF_Spec") - 2
    record = struct.pack("<H16sHH32s", 0, b"LASF_Spec", 4, len(data), b"") + data
    raw[place:start] = record
    struct.pack_into("<II", raw, 96, place + len(record), 1)
    file.path.write_bytes(raw)
    cloud = pc.open_cloud(file)
    found = [f.name for f in cloud.fields.values() if not f.standard]
    if names is not None:
        assert found == names
    again = pc.open_cloud(copy(ws, file))
    assert [f.name for f in again.fields.values() if not f.standard] == found
    [points] = again.chunks(RunContext())
    stored = np.frombuffer(points.record.array.tobytes(), "u1").reshape(3, -1)
    assert stored[:, 30:].tolist() == kept.tolist()


def test_other_files_are_not_opened(tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    path.write_text("x,y,z\n")
    with pytest.raises(
        ToolError, match=r"not a point cloud; this tool reads \.las and \.laz"
    ):
        pc.open_cloud(File(path, "a.csv"))
    with pytest.raises(ToolError, match=r"b\.laz does not exist"):
        pc.open_cloud(File(tmp_path / "b.laz"))


# --- small helpers


def test_read_classes() -> None:
    assert pc.read_classes("ground, 6,64-66, HIGH NOISE,,6") == [2, 6, 18, 64, 65, 66]
    for text in ("", " , ", "trees", "256", "5-3", "-1", "1.5"):
        with pytest.raises(ToolError, match=r"class"):
            pc.read_classes(text)
    assert [pc.class_name(n) for n in (2, 40, 64)] == [
        "Ground",
        "Reserved",
        "Own class",
    ]


def test_scaling(tmp_path: Path) -> None:
    cloud = pc.open_cloud(save_cloud(tmp_path / "a.laz", XYZ, offsets=(5, 0, 0)))
    # What fits is kept; otherwise the steps are as small as possible.
    assert pc.scaling_for([0] * 3, [9] * 3, (0.01, 1e-7, 0.01), cloud) == (
        [0.01, 1e-7, 0.01],
        [5, 4.5, 0],
    )
    scales, offsets = pc.scaling_for([1e9] * 3, [1.5e9] * 3, (0.01,) * 3, cloud)
    assert scales == pytest.approx([1] * 3)
    for low in (1e9, 1.5e9):
        assert abs(low - offsets[0]) / scales[0] < 2**31


def test_coordinates_that_do_not_fit(ws: Workspace, tmp_path: Path) -> None:
    cloud = pc.open_cloud(save_cloud(tmp_path / "a.laz", XYZ))
    [points] = cloud.chunks(RunContext())
    with (
        pytest.raises(ToolError, match="too large for the file"),
        pc.create(ws, cloud, "x") as output,
    ):
        output.write(points, x=np.full(3, 1e9))
    np.testing.assert_allclose(coordinates(File(cloud.path)), XYZ)
