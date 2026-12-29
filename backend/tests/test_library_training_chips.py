"""Integration: small images with labels for networks."""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from learning_data import make_raster, messages
from mapviewer import File, RunContext, ToolError, Vector, library, tools
from mapviewer.library import training_chips as t
from mapviewer.postgis import Workspace
from psycopg import sql
from rasterio.io import MemoryFile

pytestmark = pytest.mark.integration
library.load()

X, Y = 500_000, 5_000_000


def box(x: float, y: float, width: float, height: float) -> str:
    """Return WKT; the numbers are counted from the north-west, in cells of 10 m."""
    a, b, c, d = X + 10 * x, Y - 10 * y, X + 10 * (x + width), Y - 10 * (y + height)
    return f"POLYGON(({a} {b}, {c} {b}, {c} {d}, {a} {d}, {a} {b}))"


@pytest.fixture
def layer(workspace: Workspace) -> Callable[..., Vector]:
    def _make(*rows: tuple[str | None, str | None]) -> Vector:
        listed = sql.SQL(", ").join(
            sql.SQL("({}, {}::text)").format(sql.Literal(wkt), sql.Literal(value))
            for wkt, value in rows
        )
        return workspace.create_vector(
            sql.SQL(
                "SELECT ST_GeomFromText(w, 32633) AS geom, k AS kind FROM"
                " (VALUES {}) AS s(w, k)"
            ).format(listed),
            srid=32633,
            keep_empty=True,
        )

    return _make


def unpack(file: File) -> dict[str, Any]:
    """Return the images by name, and the other files as bytes."""
    result: dict[str, Any] = {}
    with zipfile.ZipFile(file.path) as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            content = archive.read(name)
            if name.endswith((".tif", ".png")):
                with MemoryFile(content) as memory, memory.open() as source:
                    result[name] = source.read()
            else:
                result[name] = content
    return result


def test_chips_by_hand(layer: Any, tmp_path: Path, context: RunContext) -> None:
    """An image of 10 by 17 cells gives pieces of 8 that are filled up with -1."""
    values = np.arange(170).reshape(10, 17)
    image = make_raster(tmp_path, [values, values + 1000], "int16", nodata=-1)
    areas = layer(
        (box(0, 0, 3, 2), "šuma"),
        (box(1, 0, 1, 1), "grad"),
        (box(16, 8, 1, 2), "grad"),
        (box(9, 1, 2, 2), None),
        (None, "ghost"),
    )
    file = tools.export_training_chips(
        image, areas, class_field="kind", size=8, context=context
    )
    assert file.name.endswith(" chips.zip")
    found = unpack(file)
    assert json.loads(found.pop("classes.json")) == {
        "0": "background",
        "1": "ghost",
        "2": "grad",
        "3": "šuma",
    }
    names = ["r000000_c000000.tif", "r000008_c000016.tif"]
    assert sorted(found) == [f"{f}/{n}" for f in ("images", "labels") for n in names]
    first = found["images/r000000_c000000.tif"]
    np.testing.assert_array_equal(first, [values[:8, :8], values[:8, :8] + 1000])
    truth = np.zeros((1, 8, 8), int)
    truth[0, :2, :3] = 3
    truth[0, 0, 1] = 2
    np.testing.assert_array_equal(found["labels/r000000_c000000.tif"], truth)
    last = np.full((2, 8, 8), -1)
    last[:, :2, 0] = values[8:, 16], values[8:, 16] + 1000
    np.testing.assert_array_equal(found["images/r000008_c000016.tif"], last)
    text = messages(context)
    assert "2 pieces of 6 are in the file" in text
    assert "2 = grad: 3 cells" in text
    whole = tools.export_training_chips(
        image, areas, class_field="kind", size=8, only_labelled=False, context=context
    )
    assert len(unpack(whole)) == 1 + 2 * 6


def test_position_and_overlap(layer: Any, tmp_path: Path, context: RunContext) -> None:
    image = make_raster(tmp_path, np.ones((12, 12)))
    areas = layer((box(0, 0, 12, 12), "a"))
    file = tools.export_training_chips(
        image, areas, class_field="kind", size=8, step=4, context=context
    )
    with zipfile.ZipFile(file.path) as archive:
        names = [n for n in archive.namelist() if n.startswith("images/")]
        assert names == [
            f"images/r00000{r}_c00000{c}.tif" for r in (0, 4) for c in (0, 4)
        ]
        with MemoryFile(archive.read(names[1])) as memory, memory.open() as source:
            assert source.crs.to_epsg() == 32633
            assert source.bounds == (X + 40, Y - 80, X + 120, Y)
    assert t._starts(12, 8, 8) == [0, 8]
    assert t._starts(8, 8, 8) == [0]
    assert t._starts(3, 8, 2) == [0]
    assert t._starts(100, 8, 50) == [0, 50]


@pytest.mark.parametrize(
    ("bands", "dtype"), [(1, "uint16"), (3, "uint8"), (4, "uint8")]
)
def test_png(
    bands: int, dtype: str, layer: Any, tmp_path: Path, context: RunContext
) -> None:
    values = np.random.default_rng(1).integers(1, 255, (bands, 8, 9))
    image = make_raster(tmp_path, values, dtype)
    file = tools.export_training_chips(
        image,
        layer((box(0, 0, 9, 9), "a")),
        class_field="kind",
        size=9,
        format="PNG",
        context=context,
    )
    found = unpack(file)["images/r000000_c000000.png"]
    # The fourth band of such an image says where it has data.
    values = values[:3]
    np.testing.assert_array_equal(found[:, :8], values)
    assert (found[:, 8] == 0).all()
    assert found.dtype == dtype


def test_chips_that_are_not_possible(
    layer: Any, tmp_path: Path, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = make_raster(tmp_path, np.ones((2, 9, 9)))
    empty = make_raster(tmp_path, np.full((9, 9), np.nan))
    good = layer((box(0, 0, 9, 9), "a"))
    for raster, areas, settings, match in (
        (image, good, {"format": "PNG"}, "cannot hold 2 bands of the type float32"),
        (image, layer((box(0, 0, 9, 9), None)), {}, "is empty in all rows"),
        (image, layer((None, "a")), {}, "No feature has a shape"),
        (image, layer((box(50, 0, 9, 9), "a")), {}, "No piece of the image"),
        (empty, good, {}, "No piece of the image"),
    ):
        with pytest.raises(ToolError, match=match):
            tools.export_training_chips(
                raster, areas, class_field="kind", size=8, context=context, **settings
            )
    monkeypatch.setattr(t, "MAX_BYTES", 1000)
    with pytest.raises(ToolError, match="too large together"):
        tools.export_training_chips(
            image, good, class_field="kind", size=8, context=context
        )
    monkeypatch.setattr(t, "MAX_CHIPS", 3)
    with pytest.raises(ToolError, match="would be 4 pieces, but at most 3"):
        tools.export_training_chips(
            image, good, class_field="kind", size=8, context=context
        )


# --- copies


def pack(tmp_path: Path, name: str = "chips.zip", **parts: Any) -> File:
    """Write a zip file; arrays become TIFF files. ``__`` stands for a folder."""
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as archive:
        for key, value in parts.items():
            if isinstance(value, np.ndarray):
                archive.writestr(
                    f"{key.replace('__', '/')}.tif", t.encode(value, "tif")
                )
            else:
                archive.writestr(key.replace("__", "/"), value)
    return File(path, name)


def augment(file: File, context: RunContext, **settings: Any) -> dict[str, Any]:
    chosen = {"seed": 1, "brightness": 0, "contrast": 0, **settings}
    return unpack(tools.augment_training_chips(file, context=context, **chosen))


def test_copies_are_turned_like_their_labels(
    tmp_path: Path, context: RunContext
) -> None:
    truth = np.arange(64).reshape(1, 8, 8).astype("uint8")
    image = np.stack([truth[0] * 2, truth[0] + 100]).astype("int16")
    file = pack(tmp_path, images__a=image, labels__a=truth, **{"classes.json": b"{}"})
    found = augment(file, context, copies=30)
    assert found["classes.json"] == b"{}"
    np.testing.assert_array_equal(found["images/a.tif"], image)
    np.testing.assert_array_equal(found["labels/a.tif"], truth)
    turned = [np.rot90(truth[0], k) for k in range(4)]
    turned += [x[:, ::-1] for x in turned]
    seen = set()
    for i in range(1, 31):
        label = found[f"labels/a_copy{i}.tif"]
        copy = found[f"images/a_copy{i}.tif"]
        np.testing.assert_array_equal(copy, [label[0] * 2, label[0] + 100])
        seen.add(next(k for k, x in enumerate(turned) if np.array_equal(x, label[0])))
    assert seen == set(range(8))
    plain = augment(file, context, copies=2, turn=False)
    np.testing.assert_array_equal(plain["images/a_copy2.tif"], image)
    assert len(plain) == 1 + 2 * 3


def test_other_angles(tmp_path: Path, context: RunContext) -> None:
    """The image shows the label, and still does after a turn."""
    truth = np.zeros((1, 40, 40), "uint8")
    truth[0, 10:30, 5:35] = 1
    image = truth.astype("float32") * 100
    found = augment(
        pack(tmp_path, images__a=image, labels__a=truth),
        context,
        copies=4,
        turn=False,
        most_degrees=45,
    )
    for i in range(1, 5):
        label, copy = found[f"labels/a_copy{i}.tif"], found[f"images/a_copy{i}.tif"]
        assert set(np.unique(label)) == {0, 1}
        assert not np.array_equal(label, truth)
        # Only cells at the border of the shape can differ.
        assert np.mean((copy > 50) != (label > 0)) < 0.03
        assert label.mean() == pytest.approx(truth.mean(), abs=0.05)


def test_a_turn_by_hand() -> None:
    """45 degrees move a cell to the right of the middle to the upper right."""
    cells = np.zeros((1, 9, 9))
    cells[0, 4, 7] = 1
    turned = t.moved(cells, t.Change(angle=45), smooth=False)
    row, column = np.argwhere(turned[0]).mean(axis=0)
    assert (row, column) == (pytest.approx(2, abs=0.6), pytest.approx(6, abs=0.6))
    assert t.moved(cells, t.Change(quarters=1), smooth=False)[0, 1, 4] == 1
    assert (
        t.moved(cells, t.Change(quarters=1, mirrored=True), smooth=False)[0, 1, 4] == 1
    )
    assert t.moved(cells, t.Change(mirrored=True), smooth=False)[0, 4, 1] == 1


def test_brightness_and_contrast_by_hand() -> None:
    """The average is 100 and the standard deviation 10."""
    cells = np.array([[[90, 110], [90, 110]]], "uint8")
    change = t.Change(brightness=0.5, contrast=1.5)
    assert t.changed_image(cells, None, change).tolist() == [[[90, 120], [90, 120]]]
    # Values that do not fit the type stop at its end.
    high = np.array([[[200, 250], [200, 250]]], "uint8")
    assert t.changed_image(high, None, t.Change(brightness=2)).tolist() == [
        [[250, 255], [250, 255]]
    ]


@pytest.mark.parametrize(
    ("dtype", "nodata"), [("float32", None), ("int16", -9999), ("float64", -1.0)]
)
def test_cells_without_data_stay_empty(dtype: str, nodata: float | None) -> None:
    cells = np.full((1, 6, 6), 50, dtype)
    cells[0, 2:4, 2:4] = np.nan if nodata is None else nodata
    changed = t.changed_image(
        cells, nodata, t.Change(angle=10, brightness=1, contrast=2)
    )
    empty = np.isnan(changed) if nodata is None else changed == nodata
    assert empty[0, 2:4, 2:4].all()
    assert 4 <= empty.sum() <= 8
    np.testing.assert_allclose(changed[~empty], 50)


def test_settings_of_copies(tmp_path: Path, context: RunContext) -> None:
    random = np.random.default_rng(1)
    image = random.normal(100, 10, (1, 16, 16)).astype("float32")
    file = pack(tmp_path, images__a=image)

    def shifts(**settings: Any) -> tuple[np.ndarray, np.ndarray]:
        found = augment(file, context, copies=20, turn=False, **settings)
        copies = np.array([found[f"images/a_copy{i}.tif"] for i in range(1, 21)])
        return (
            (copies.mean(axis=(1, 2, 3)) - image.mean()) / image.std(),
            copies.std(axis=(1, 2, 3)) / image.std(),
        )

    bright, same = shifts(brightness=0.5)
    assert 0.3 < np.abs(bright).max() <= 0.501
    np.testing.assert_allclose(same, 1, rtol=1e-4)
    none, contrast = shifts(contrast=0.5)
    np.testing.assert_allclose(none, 0, atol=1e-4)
    assert 0.5 <= contrast.min() < 0.7 < 1.3 < contrast.max() <= 1.5
    first, second = shifts(brightness=0.5)[0], shifts(brightness=0.5, seed=2)[0]
    np.testing.assert_array_equal(first, bright)
    assert not np.array_equal(first, second)


def test_pieces_that_are_not_square(tmp_path: Path, context: RunContext) -> None:
    found = augment(
        pack(tmp_path, images__a=np.arange(12, dtype="uint8").reshape(1, 3, 4)),
        context,
        copies=10,
    )
    assert {image.shape for image in found.values()} == {(1, 3, 4)}


def test_from_the_export_to_copies(
    layer: Any, tmp_path: Path, context: RunContext
) -> None:
    image = make_raster(
        tmp_path, np.random.default_rng(1).integers(0, 255, (3, 16, 16)), "uint8"
    )
    for format_ in ("PNG", "GeoTIFF"):
        file = tools.export_training_chips(
            image,
            layer((box(0, 0, 16, 9), "a")),
            class_field="kind",
            size=8,
            format=format_,
            context=context,
        )
        result = tools.augment_training_chips(file, copies=2, seed=1, context=context)
        assert result.name.endswith("chips with copies.zip")
        assert len(unpack(result)) == 1 + 2 * 4 * 3


def test_files_that_cannot_be_used(
    tmp_path: Path, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    chip = np.zeros((1, 4, 4), "uint8")
    vrt = b"<VRTDataset rasterXSize='1' rasterYSize='1'></VRTDataset>"
    (tmp_path / "x.zip").write_bytes(b"no zip")
    for file, match in (
        (File(tmp_path / "x.zip", "x.zip"), "not a valid zip"),
        (pack(tmp_path, "a.zip", other__a=chip), "no TIFF or PNG"),
        (pack(tmp_path, "b.zip", **{"images/a.tif": b"text"}), "not a readable image"),
        (pack(tmp_path, "c.zip", **{"images/a.tif": vrt}), "not a readable image"),
        (
            pack(tmp_path, "d.zip", **{"images/a.png": t.encode(chip, "tif")}),
            "not a readable image",
        ),
        (
            pack(tmp_path, "e.zip", images__a=chip, labels__a=chip[:, :2]),
            "do not have the same size",
        ),
        (
            pack(tmp_path, "f.zip", images__a=chip, images__a_copy1=chip),
            "is in the file already",
        ),
        (pack(tmp_path, "g.zip", images__a=chip.astype("complex64")), "of the type"),
    ):
        with pytest.raises(ToolError, match=match):
            tools.augment_training_chips(file, context=context)
    content = bytearray((tmp_path / "e.zip").read_bytes())
    content[content.index(b"II*\x00") + 5] ^= 255
    (tmp_path / "h.zip").write_bytes(content)
    with pytest.raises(ToolError, match="cannot be unpacked"):
        tools.augment_training_chips(File(tmp_path / "h.zip", "h.zip"), context=context)
    good = pack(tmp_path, "i.zip", images__a=chip)
    monkeypatch.setattr(t, "MAX_BYTES", 1500)
    with pytest.raises(ToolError, match="choose fewer copies"):
        tools.augment_training_chips(good, copies=50, context=context)
    monkeypatch.setattr(t, "_MAX_CELLS", 10)
    with pytest.raises(ToolError, match="too large for a training chip"):
        tools.augment_training_chips(good, copies=1, context=context)


def test_nothing_is_unpacked_to_the_disk(tmp_path: Path, context: RunContext) -> None:
    """Files whose name leads out of the folder are left out."""
    chip = np.zeros((1, 4, 4), "uint8")
    file = pack(tmp_path, images__a=chip, **{"../../evil.txt": b"x"})
    result = tools.augment_training_chips(file, copies=1, context=context)
    with zipfile.ZipFile(io.BytesIO(result.path.read_bytes())) as archive:
        assert not [n for n in archive.namelist() if n.startswith("..")]
    assert not (tmp_path.parent.parent / "evil.txt").exists()
