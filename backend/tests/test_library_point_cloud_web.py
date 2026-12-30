"""Cloud optimized point clouds, read with the reader of laspy."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import laspy
import numpy as np
import pytest
from cloud_files import everything, file_context, read_cloud, save_cloud
from laspy.copc import Bounds
from mapviewer import RunContext, ToolError, library, tools
from mapviewer.library import _point_clouds as pc
from mapviewer.library import point_cloud_web as web

library.load()


@pytest.fixture
def ctx(tmp_path: Path) -> RunContext:
    """A run without a database."""
    return file_context(tmp_path)


@pytest.fixture
def small_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make trees with several levels from few points."""
    monkeypatch.setattr(web, "_LEAF", 50)
    monkeypatch.setattr(web, "_GRID", 4)


@pytest.mark.parametrize("point_format", [1, 3, 6, 7, 8])
@pytest.mark.usefixtures("small_nodes")
def test_copc(ctx: RunContext, tmp_path: Path, point_format: int) -> None:
    rng = np.random.default_rng(0)
    xyz = rng.uniform(
        (500_000, 5_000_000, 0), (500_100, 5_000_050, 20), (3000, 3)
    ).round(2)
    file = save_cloud(
        tmp_path / "Šuma.laz",
        xyz,
        point_format=point_format,
        intensity=np.arange(3000),
        gps_time=np.arange(3000) + 0.5,
        return_number=1,
        extra={"h": np.arange(3000, dtype="f4")},
    )
    result = tools.create_cloud_optimized_point_cloud(file, context=ctx)
    assert result.name == "Šuma.copc.laz"
    assert [p.name for p in ctx.resources["workspace"].directory.iterdir()] == [
        result.path.name
    ]
    raw = result.path.read_bytes()
    # The specification wants these at exactly this place.
    assert raw[375 + 2 : 375 + 6] == b"copc"
    assert struct.unpack_from("<BH", raw, 104) == (
        128 + {1: 6, 3: 7}.get(point_format, point_format),
        read_cloud(result).header.point_format.size,
    )
    # Our own reader and others see a usual LAZ file with the same points.
    old, new = everything(file), everything(result)
    order = np.argsort(new["intensity"])
    assert sorted(new["intensity"].tolist()) == list(range(3000))
    for name, values in old.items():
        np.testing.assert_array_equal(new[name][order], values, err_msg=name)
    assert pc.open_cloud(result).system == pc.open_cloud(file).system
    with laspy.CopcReader.open(result.path) as reader:
        info = reader.copc_info
        assert (info.gps_min, info.gps_max) == (0.5, 2999.5)
        assert info.spacing == pytest.approx(2 * info.halfsize / 4)
        everywhere = reader.query()
        assert sorted(everywhere["intensity"].tolist()) == list(range(3000))
        box = Bounds(np.array([500_020, 5_000_010]), np.array([500_040, 5_000_030]))
        inside = ((xyz[:, :2] >= box.mins) & (xyz[:, :2] <= box.maxs)).all(axis=1)
        some = reader.query(bounds=box)
        assert sorted(some["intensity"].tolist()) == np.flatnonzero(inside).tolist()
        # The root has points of the whole area; each level adds others.
        counts = [len(reader.query(level=level)) for level in range(3)]
        assert 0 < counts[0] <= 64
        assert counts[0] < counts[1] < counts[2]
        root = reader.query(level=0)
        assert np.ptp(np.asarray(root.x)) > 70


@pytest.mark.usefixtures("small_nodes")
def test_octree_rules() -> None:
    share = np.random.default_rng(1).uniform(0, 1, (2000, 3))
    keys, order, starts = web.octree(share)
    assert sorted(order.tolist()) == list(range(2000))
    assert len(starts) == len(keys) + 1
    assert len({tuple(k) for k in keys.tolist()}) == len(keys)
    nodes = {tuple(k) for k in keys.tolist()}
    for (level, *cell), start, end in zip(
        keys.tolist(), starts[:-1], starts[1:], strict=True
    ):
        inside = share[order[start:end]]
        assert len(inside)
        size = 2**level
        assert (np.floor(inside * size) == cell).all()
        if level:
            # A node always has its parent.
            assert (level - 1, *(c // 2 for c in cell)) in nodes


@pytest.mark.parametrize(
    "xyz",
    [[[1, 2, 3]], [[1, 2, 3]] * 500, [[i, 0, 0] for i in range(500)]],
    ids=["one", "copies", "line"],
)
@pytest.mark.usefixtures("small_nodes")
def test_copc_of_odd_clouds(ctx: RunContext, tmp_path: Path, xyz: Any) -> None:
    file = save_cloud(tmp_path / "a.laz", xyz, crs=None, point_format=0)
    result = tools.create_cloud_optimized_point_cloud(file, context=ctx)
    with laspy.CopcReader.open(result.path) as reader:
        assert len(reader.query()) == len(xyz)
    again = tools.create_cloud_optimized_point_cloud(result, context=ctx)
    assert again.name == "a.copc.laz"
    assert again.path.read_bytes() == result.path.read_bytes() or len(xyz) == 500


def test_copc_refuses(
    ctx: RunContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ToolError, match="no points"):
        tools.create_cloud_optimized_point_cloud(
            save_cloud(tmp_path / "a.laz", []), context=ctx
        )
    monkeypatch.setattr(pc, "IN_MEMORY", 1)
    file = save_cloud(tmp_path / "b.laz", [[0, 0, 0]] * 2)
    with pytest.raises(ToolError, match="2 points; this tool can use at most 1"):
        tools.create_cloud_optimized_point_cloud(file, context=ctx)
