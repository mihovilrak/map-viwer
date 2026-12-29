"""Machine learning: small images with labels, to train networks elsewhere."""

from __future__ import annotations

import dataclasses
import json
import math
import re
import zipfile
import zlib
from typing import Any

import cv2
import numpy as np
from rasterio.errors import RasterioError
from rasterio.io import MemoryFile

from mapviewer.context import RunContext
from mapviewer.data import File, Raster, Vector
from mapviewer.errors import ToolError
from mapviewer.files import check_zip
from mapviewer.library import _samples as s
from mapviewer.library._exports import file_stem
from mapviewer.library._fields import SEED, Rows, random_seed
from mapviewer.library._models import SEEDS, quiet
from mapviewer.library._raster import Grid, burn, open_raster, read_shapes
from mapviewer.library._raster_math import Cells, to_type
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

MAX_CHIPS = 20_000
MAX_BYTES = 2 * 1024**3
"""Most bytes of all chips together, before they are compressed."""
_MAX_CELLS = 50_000_000
_CHIP = re.compile(r"(?:.*/)?images/([^/]+)\.(tif|tiff|png)", re.IGNORECASE)
_TYPES = (
    *("uint8", "int8", "uint16", "int16", "uint32", "int32"),
    *("float32", "float64"),
)
_DRIVERS = {"tif": "GTiff", "tiff": "GTiff", "png": "PNG"}


def encode(
    cells: Cells, suffix: str, grid: Grid | None = None, nodata: float | None = None
) -> bytes:
    """Return a small image as the content of a file.

    Args:
        cells: Values by band, row and column.
        suffix: ``tif`` or ``png``.
        grid: Position of the cells; PNG files have none.
        nodata: Value for "no data".
    """
    options: dict[str, Any] = {"driver": _DRIVERS[suffix]}
    if suffix != "png":
        options |= {"compress": "deflate", "nodata": nodata}
        if grid is not None:
            options |= {"crs": grid.crs, "transform": grid.transform}
    # A PNG and a copy have no position, which is no reason for a warning.
    with quiet, MemoryFile() as memory:
        with memory.open(
            count=cells.shape[0],
            height=cells.shape[1],
            width=cells.shape[2],
            dtype=cells.dtype,
            **options,
        ) as file:
            file.write(cells)
        return memory.read()


@tools.tool(
    "export_training_chips",
    "Export training chips",
    inputs=[
        Port("image", "raster", help="Image to cut into pieces; all bands are used"),
        Port("areas", "vector", help="Areas or other features with a known class"),
    ],
    outputs=[Port("result", "file")],
    params=[
        Param("class_field", "field", help="Field of the areas with the class"),
        Param(
            "size",
            "integer",
            256,
            minimum=8,
            maximum=4096,
            help="Width and height of the pieces in cells",
        ),
        Param(
            "step",
            "integer",
            None,
            minimum=1,
            maximum=4096,
            help="Cells from one piece to the next; less than the size makes them"
            " overlap. The same as the size if empty",
        ),
        Param(
            "format",
            "choice",
            "GeoTIFF",
            choices=("GeoTIFF", "PNG"),
            help="PNG is for images with 1, 3 or 4 bands of whole numbers, and has no"
            " position on the map",
        ),
        Param(
            "only_labelled",
            "boolean",
            True,
            help="Leave out pieces without any cell in an area",
        ),
    ],
)
def export_training_chips(
    context: RunContext,
    image: Raster,
    areas: Vector,
    class_field: str,
    size: int,
    step: int | None,
    format: str,
    only_labelled: bool,
) -> File:
    """Cut an image into small pieces with labels, to train a network elsewhere.

    The result is a zip file with two folders. ``images`` has the pieces of the image,
    and ``labels`` a file of the same name for each, with the number of the class in
    every cell. 0 is the background: everything outside of the areas. ``classes.json``
    says which number stands for which class; they count from 1 in the order of the
    names.

    A cell belongs to an area if its centre is in it. Where areas overlap, the one with
    the highest id counts. Areas without a class are left out and count as background.
    Pieces at the right and lower edge are filled up with 0, or the "no data" value of
    the image. Pieces without any data are left out.

    Files are named after the row and column of their first cell. There can be up to
    20,000 pieces and 255 classes.
    """
    ws = Workspace.of(context)
    t = Rows(context, areas)
    labels = s.labels_of_areas(t, class_field)
    numbers = {name: i for i, name in enumerate(labels.names, 1)}
    if len(numbers) > 255:
        raise ToolError("There can be at most 255 classes")
    step = step or size
    suffix = "png" if format == "PNG" else "tif"
    path = ws.new_file(".zip")
    counts = np.zeros(len(numbers) + 1, np.int64)
    made = 0
    with open_raster(image) as reader:
        grid = reader.grid
        dtype = np.dtype(reader.dtype)
        bands = len(reader.bands)
        if suffix == "png" and (
            str(dtype) not in ("uint8", "uint16") or bands not in (1, 3, 4)
        ):
            raise ToolError(
                f"A PNG cannot hold {bands} bands of the type {dtype}; choose GeoTIFF"
            )
        rows, columns = (
            _starts(grid.height, size, step),
            _starts(grid.width, size, step),
        )
        total = len(rows) * len(columns)
        if total > MAX_CHIPS:
            raise ToolError(
                f"There would be {total:,} pieces, but at most {MAX_CHIPS:,} are"
                " possible; choose a larger size or step"
            )
        if total * size * size * (bands * dtype.itemsize + 1) > MAX_BYTES:
            raise ToolError(
                "The pieces would be too large together; clip the image first or"
                " choose a larger step"
            )
        shapes = [
            (shape, numbers[labels.of[shape.fid]])
            for shape in read_shapes(ws, areas, grid.crs)
            if shape.fid in labels.of
        ]
        if not shapes:
            raise ToolError(f'No feature has a shape and a value in "{class_field}"')
        fill = reader.nodata if reader.nodata is not None else 0
        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
            for number, (row, column) in enumerate(
                (r, c) for r in rows for c in columns
            ):
                context.progress(number / total)
                window = (
                    row,
                    min(row + size, grid.height),
                    column,
                    min(column + size, grid.width),
                )
                part = grid.part(window)
                truth = np.zeros((size, size), np.uint8)
                truth[: part.height, : part.width] = burn(shapes, part)
                if only_labelled and not truth.any():
                    continue
                values, valid = reader.raw(window)
                if not valid.any():
                    continue
                chip = np.full((bands, size, size), fill, dtype)
                chip[:, : part.height, : part.width] = np.where(valid, values, fill)
                place = dataclasses.replace(part, width=size, height=size)
                name = f"r{row:06d}_c{column:06d}.{suffix}"
                archive.writestr(
                    f"images/{name}", encode(chip, suffix, place, reader.nodata)
                )
                archive.writestr(f"labels/{name}", encode(truth[None], suffix, place))
                counts += np.bincount(truth.ravel(), minlength=len(counts))
                made += 1
            listed = {"0": "background", **{str(i): n for n, i in numbers.items()}}
            archive.writestr(
                "classes.json", json.dumps(listed, ensure_ascii=False, indent=1)
            )
    if not made:
        raise ToolError("No piece of the image has data and an area in it")
    context.log(f"{made:,} pieces of {total:,} are in the file")
    for name, number in numbers.items():
        context.log(f"{number} = {name}: {counts[number]:,} cells")
    return File(path, f"{file_stem(image.name or 'image')} chips.zip")


def _starts(length: int, size: int, step: int) -> list[int]:
    """Return the first cells of the pieces that are needed to cover a length."""
    count = 1 + max(0, math.ceil((length - size) / step))
    return [i * step for i in range(count) if i * step < length]


# --- copies


@dataclasses.dataclass(slots=True, frozen=True)
class Change:
    """How a copy differs from its original.

    Attributes:
        quarters: Quarter turns.
        mirrored: Whether left and right are swapped, after the turns.
        angle: Further turn in degrees.
        brightness: Added to all bands, in standard deviations of the band.
        contrast: Factor for the distance from the average.
    """

    quarters: int = 0
    mirrored: bool = False
    angle: float = 0
    brightness: float = 0
    contrast: float = 1


def moved(cells: Cells, change: Change, *, smooth: bool) -> Cells:
    """Turn and mirror all bands of a chip.

    Args:
        cells: Decimal numbers by band, row and column.
        change: What to do.
        smooth: Interpolate; otherwise every cell takes the value of one other.
    """
    cells = np.rot90(cells, change.quarters, axes=(1, 2))
    if change.mirrored:
        cells = cells[:, :, ::-1]
    if not change.angle:
        return cells
    height, width = cells.shape[1:]
    matrix = cv2.getRotationMatrix2D(
        ((width - 1) / 2, (height - 1) / 2), change.angle, 1
    )
    return np.stack(
        [
            cv2.warpAffine(
                np.ascontiguousarray(band),
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR if smooth else cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            for band in cells
        ]
    )


def changed_image(cells: Cells, nodata: float | None, change: Change) -> Cells:
    """Return a changed copy of a chip in the same type."""
    values = cells.astype(np.float64)
    valid = np.isfinite(values)
    if nodata is not None:
        valid &= values != nodata
    for band, good in zip(values, valid, strict=True):
        middle, spread = 0.0, 0.0
        if good.any():
            middle, spread = float(band[good].mean()), float(band[good].std())
        band[~good] = middle
        band -= middle
        band *= change.contrast
        band += middle + change.brightness * spread
    values = moved(values, change, smooth=True)
    result, _ = to_type(values, cells.dtype)
    if not valid.all():
        empty = moved((~valid).astype(np.uint8), change, smooth=False) > 0
        if nodata is not None:
            result[empty] = nodata
        elif cells.dtype.kind == "f":
            result[empty] = np.nan
    return result


@tools.tool(
    "augment_training_chips",
    "Augment training chips",
    inputs=[
        Port(
            "file",
            "file",
            help="Zip file with the folders images and labels, as made by the export"
            " of training chips",
        )
    ],
    outputs=[Port("result", "file")],
    params=[
        Param(
            "copies",
            "integer",
            3,
            minimum=1,
            maximum=50,
            help="How many changed copies of each piece to add",
        ),
        Param(
            "turn",
            "boolean",
            True,
            help="Mirror copies and give them quarter turns, for images from above",
        ),
        Param(
            "most_degrees",
            "number",
            0,
            minimum=0,
            maximum=45,
            help="Turn copies by a random angle of up to this many degrees more",
        ),
        Param(
            "brightness",
            "number",
            0.2,
            minimum=0,
            maximum=2,
            help="Make copies brighter or darker by up to this, in standard deviations"
            " of the piece",
        ),
        Param(
            "contrast",
            "number",
            0.2,
            minimum=0,
            maximum=0.9,
            help="Make the contrast of copies up to this share stronger or weaker",
        ),
        SEED,
    ],
)
def augment_training_chips(
    context: RunContext,
    file: File,
    copies: int,
    turn: bool,
    most_degrees: float,
    brightness: float,
    contrast: float,
    seed: int | None,
) -> File:
    """Add changed copies of training chips, so that a network learns from more images.

    A house is still a house if the image is turned, mirrored, a little darker or has
    less contrast. Every copy gets random changes within the limits you set. The labels
    are turned and mirrored in the same way as the image, but keep their numbers.

    The originals stay in the file, and copies have ``_copy1``, ``_copy2`` and so on at
    the end of their name. They have no position on the map. Pieces that are not square
    get half turns only. Where a turned copy would be empty at its edge, the image is
    mirrored outwards. Files in other folders are kept as they are.

    Use copies only for the training, and split the chips into training and test before.
    """
    ws = Workspace.of(context)
    random = np.random.default_rng(random_seed(context, seed) % SEEDS)
    infos = check_zip(file.path, ws.limits)
    members = {i.filename: i for i in infos if _is_safe(i.filename)}
    chips = [name for name in members if _CHIP.fullmatch(name)]
    if not chips:
        raise ToolError(
            "The zip file has no TIFF or PNG images in a folder called images"
        )
    path = ws.new_file(".zip")
    written = 0
    with (
        zipfile.ZipFile(file.path) as source,
        zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as target,
    ):
        for name, info in members.items():
            written = _more(written, info.file_size)
            target.writestr(name, _content(source, info))
        for number, name in enumerate(chips):
            context.progress(number / len(chips))
            image, nodata = _decode(_content(source, members[name]), name)
            label_name = "labels/".join(name.rsplit("images/", 1))
            truth = None
            if label_name in members:
                truth, _ = _decode(_content(source, members[label_name]), label_name)
                if truth.shape[1:] != image.shape[1:]:
                    raise ToolError(f"{name} and its labels do not have the same size")
            square = image.shape[1] == image.shape[2]
            for copy in range(1, copies + 1):
                quarters = int(random.integers(4))
                if not square:
                    quarters -= quarters % 2
                change = Change(
                    quarters if turn else 0,
                    bool(random.integers(2)) and turn,
                    float(random.uniform(-most_degrees, most_degrees)),
                    float(random.uniform(-brightness, brightness)),
                    float(1 + random.uniform(-contrast, contrast)),
                )
                stem, _, suffix = name.rpartition(".")
                kind = suffix.lower()
                results = {
                    f"{stem}_copy{copy}.{suffix}": encode(
                        changed_image(image, nodata, change), kind, nodata=nodata
                    )
                }
                if truth is not None:
                    turned = moved(truth, change, smooth=False)
                    stem, _, suffix = label_name.rpartition(".")
                    results[f"{stem}_copy{copy}.{suffix}"] = encode(turned, kind)
                for new, content in results.items():
                    if new in members:
                        raise ToolError(f"{new} is in the file already")
                    written = _more(written, len(content))
                    target.writestr(new, content)
    context.log(f"{len(chips):,} pieces and {len(chips) * copies:,} copies")
    stem = file_stem(file.name.removesuffix(".zip") or "chips")
    return File(path, f"{stem} with copies.zip")


def _is_safe(name: str) -> bool:
    """Whether a program can unpack a file of this name without leaving its folder."""
    parts = name.split("/")
    return "\\" not in name and parts[0] != "" and ".." not in parts


def _more(written: int, size: int) -> int:
    if written + size > MAX_BYTES:
        raise ToolError("The result would be too large; choose fewer copies")
    return written + size


def _content(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
    try:
        with archive.open(info) as part:
            content = part.read(info.file_size + 1)
    except (
        OSError,
        RuntimeError,
        ValueError,
        zipfile.BadZipFile,
        NotImplementedError,
        zlib.error,
    ) as exc:
        raise ToolError(f"{info.filename} cannot be unpacked") from exc
    return content


def _decode(content: bytes, name: str) -> tuple[Cells, float | None]:
    """Read a small image, only as what its name says."""
    driver = _DRIVERS[name.rpartition(".")[2].lower()]
    try:
        with (
            quiet,
            MemoryFile(content) as memory,
            memory.open(driver=driver) as file,
        ):
            if file.count * file.width * file.height > _MAX_CELLS:
                raise ToolError(f"{name} is too large for a training chip")
            if file.dtypes[0] not in _TYPES:
                raise ToolError(f"{name} has values of the type {file.dtypes[0]}")
            return file.read(), file.nodata
    except RasterioError as exc:
        raise ToolError(f"{name} is not a readable image") from exc
