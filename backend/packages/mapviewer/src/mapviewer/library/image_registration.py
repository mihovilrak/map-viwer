"""Image processing: put images in their place, align and straighten them."""

from __future__ import annotations

import contextlib
import math
import re
import warnings
from collections.abc import Callable, Generator, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rasterio
import scipy.fft
from rasterio import Affine
from rasterio.enums import ColorInterp
from rasterio.errors import NotGeoreferencedWarning, RasterioError

from mapviewer.context import RunContext
from mapviewer.data import File, Raster, Report
from mapviewer.errors import ToolError
from mapviewer.files import input_driver, input_options
from mapviewer.library._files import FILE, Source, find_sources, local_path
from mapviewer.library._images import (
    RASTER,
    RESULT,
    WHOLE,
    Scale,
    cell_metres,
    check_amounts,
    fill_nearest,
    filled_bytes,
    move_image,
    opencv,
    to_bytes,
    write_whole,
)
from mapviewer.library._raster import (
    BAND,
    Grid,
    Layout,
    Reader,
    crs_name,
    open_raster,
    read_crs,
)
from mapviewer.library._raster_math import Cells
from mapviewer.postgis import Workspace
from mapviewer.tools import REQUIRED, Param, Port, tools

REFERENCE = Port("reference", "raster", help="Image that is in the right place")
REFERENCE_BAND = Param(
    "reference_band",
    "integer",
    1,
    minimum=1,
    help="Number of the band of the reference that looks most like that of the image",
)
METHOD = Param(
    "resampling",
    "choice",
    "bilinear",
    choices=("bilinear", "nearest"),
    help="Interpolate between cells, or keep the values of the nearest cell",
)
PICTURES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".jp2")
_MOST_CELLS = 500_000_000
_FLOAT = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def _numbers(text: str, what: str) -> list[float]:
    """Read numbers with commas, spaces or semicolons between them."""
    parts = [part for part in re.split(r"[\s,;]+", text.strip()) if part]
    for part in parts:
        if not re.fullmatch(_FLOAT, part) or not math.isfinite(float(part)):
            raise ToolError(f'{what}: "{part}" is not a number')
    return [float(part) for part in parts]


def _apply(matrix: Cells, columns: Cells, rows: Cells) -> tuple[Cells, Cells]:
    """Apply a projective matrix to columns and rows."""
    x = matrix[0, 0] * columns + matrix[0, 1] * rows + matrix[0, 2]
    y = matrix[1, 0] * columns + matrix[1, 1] * rows + matrix[1, 2]
    below = matrix[2, 0] * columns + matrix[2, 1] * rows + matrix[2, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        below = np.where(below > 1e-12, below, np.nan)
        return x / below, y / below


# --- control points

TRANSFORMATIONS = {"linear": 1, "second order": 2, "third order": 3, "flexible": 0}


@tools.tool(
    "georeference_image",
    "Georeference image",
    inputs=[FILE],
    outputs=[Port("result", "raster")],
    params=[
        Param(
            "points",
            "text",
            REQUIRED,
            help="Control points, one per line: column, row, x, y. Column and row are"
            " counted in cells from the upper left corner of the image, x and y are the"
            " map coordinates (for degrees: longitude, latitude). Example: 120, 85,"
            " 458200, 5074100; 910, 90, 460150, 5074080; ...",
        ),
        Param("crs", "crs", REQUIRED, help="Coordinate system of the map coordinates"),
        Param(
            "transformation",
            "choice",
            "linear",
            choices=tuple(TRANSFORMATIONS),
            help="Linear moves, turns, scales and slants the image and needs 3 points;"
            " second order also bends it (6 points), third order more (10); flexible"
            " stretches it so that every point fits exactly (thin plate spline, 4)",
        ),
        Param(
            "resampling",
            "choice",
            "bilinear",
            choices=("bilinear", "nearest", "cubic"),
            help="Nearest keeps the original colours, the others look smoother",
        ),
        Param(
            "cell_size",
            "number",
            None,
            minimum=1e-9,
            help="Size of the cells in units of the coordinate system; about that of"
            " the image if empty",
        ),
    ],
)
def georeference_image(
    context: RunContext,
    file: File,
    points: str,
    crs: int | str,
    transformation: str,
    resampling: str,
    cell_size: float | None,
) -> Raster:
    """Put a scanned map or a photo in its place with the help of control points.

    For at least three places, look up the position in the image and the coordinates on
    a map. Points at the corners and more points than needed give a better result. The
    image is turned and stretched to fit; cells around it are empty.

    The log shows how far each point is from its place, and the mean error. A point with
    a much larger error than the others is probably wrong. "Flexible" has no error at
    the points, so it does not show such mistakes.

    Reads PNG, JPEG, TIFF and JPEG 2000 files. A position in the file is ignored.
    """
    ws = Workspace.of(context)
    [source] = find_sources(ws, file, PICTURES, zipped=False)
    system = read_crs(crs)
    order = TRANSFORMATIONS[transformation]
    controls = _control_points(points, order or 1, 4 if not order else 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with source.errors(), _open(source) as src:
            width, height, count = src.width, src.height, src.count
            kinds, dtype = src.colorinterp, src.dtypes[0]
            colours = (
                src.colormap(1).values() if kinds[0] == ColorInterp.palette else ()
            )
            nodata = src.nodata
    outside = (controls[:, 0] < 0) | (controls[:, 0] > width)
    outside |= (controls[:, 1] < 0) | (controls[:, 1] > height)
    if outside.all():
        raise ToolError(
            f"All points are outside of the image, which has {width} columns and"
            f" {height} rows"
        )
    if outside.any():
        context.log(f"{np.count_nonzero(outside)} points are outside of the image")
    fit = _fit(controls, order or 1)
    if order:
        _report_errors(context, controls, fit(controls[:, 0], controls[:, 1]), system)
    _check_size(fit, width, height, cell_size)
    name = crs_name(system) if system.to_epsg() else system.to_wkt()
    first = [*("gdal_translate", "-q", *input_options(source.path), "-a_srs", name)]
    if colours and count == 1:
        clear = any(colour[3] < 255 for colour in colours)
        first += ["-expand", "rgba" if clear else "rgb"]
    for column, row, x, y in controls.tolist():
        first += ["-gcp", repr(column), repr(row), repr(x), repr(y)]
    placed, path = ws.new_file(".tif"), ws.new_file(".tif")
    with source.errors():
        ws.run_program([*first, "-of", "GTiff", source.path, str(placed)], context)
    context.progress(0.3)
    second = ["gdalwarp", "-q", "-if", "GTiff", "-of", "GTiff", "-t_srs", name]
    second += ["-order", str(order)] if order else ["-tps"]
    second += ["-r", {"nearest": "near"}.get(resampling, resampling)]
    if cell_size is not None:
        second += ["-tr", repr(cell_size), repr(cell_size)]
    if nodata is None:
        if dtype in ("uint8", "uint16"):
            second.append("-dstalpha")
        else:
            kind = np.dtype(dtype)
            empty = "nan" if kind.kind == "f" else str(np.iinfo(kind).min)
            second += ["-dstnodata", empty]
    second += ["-co", "COMPRESS=DEFLATE", "-co", "TILED=YES", "-co", "BIGTIFF=IF_SAFER"]
    ws.run_program([*second, str(placed), str(path)], context)
    placed.unlink(missing_ok=True)
    return Raster(path, Path(source.label).stem)


@contextlib.contextmanager
def _open(source: Source) -> Generator[Any]:
    """Open a picture as what its name says it is."""
    try:
        with rasterio.open(source.path, driver=input_driver(source.path)) as src:
            yield src
    except RasterioError as exc:
        raise ToolError(str(exc)) from exc


def _control_points(text: str, order: int, least: int = 0) -> Cells:
    """Read control points: column, row, x and y of each."""
    values = _numbers(text, "points")
    if not values or len(values) % 4:
        raise ToolError(
            "points: write four numbers for each point: column, row, x, y"
            f" ({len(values)} numbers were found)"
        )
    controls = np.array(values).reshape(-1, 4)
    least = max(least, (order + 1) * (order + 2) // 2)
    if len(controls) < least:
        raise ToolError(
            f"This transformation needs at least {least} points; there are"
            f" {len(controls)}"
        )
    for part, what in (
        (controls[:, :2], "in the image"),
        (controls[:, 2:], "on the map"),
    ):
        if len(np.unique(part, axis=0)) < len(part):
            raise ToolError(f"points: two points have the same position {what}")
    return controls


def _fit(controls: Cells, order: int) -> Callable[[Cells, Cells], tuple[Cells, Cells]]:
    """Fit polynomials for x and y to control points.

    Raises:
        ToolError: If the points do not fix them, because they are on a line.
    """
    middle, scale = controls.mean(axis=0), np.ptp(controls, axis=0)
    if not (scale > 0).all():
        raise ToolError("The points are on one line; choose some beside it")

    def terms(columns: Cells, rows: Cells) -> Cells:
        u, v = (columns - middle[0]) / scale[0], (rows - middle[1]) / scale[1]
        return np.stack(
            [u**i * v**j for i in range(order + 1) for j in range(order + 1 - i)], -1
        )

    system = terms(controls[:, 0], controls[:, 1])
    strengths = np.linalg.svd(system, compute_uv=False)
    if strengths[-1] < 1e-6 * strengths[0]:
        raise ToolError("The points are on one line or curve; choose some beside it")
    wanted = (controls[:, 2:] - middle[2:]) / scale[2:]
    factors = np.linalg.lstsq(system, wanted, rcond=None)[0]

    def apply(columns: Cells, rows: Cells) -> tuple[Cells, Cells]:
        found = terms(columns, rows) @ factors * scale[2:] + middle[2:]
        return found[..., 0], found[..., 1]

    return apply


def _report_errors(
    context: RunContext, controls: Cells, found: tuple[Cells, Cells], system: Any
) -> None:
    """Write to the log how far each point is from its place."""
    errors = np.hypot(found[0] - controls[:, 2], found[1] - controls[:, 3])
    unit = "metres" if system.is_projected else "degrees"
    if system.is_projected and system.linear_units not in ("metre", "meter"):
        unit = "units"
    for number, error in enumerate(errors.tolist(), 1):
        context.log(f"Point {number}: {error:.4g} {unit} from its place")
    mean = math.sqrt(float((errors**2).mean()))
    context.log(f"Mean error (root mean square): {mean:.4g} {unit}")


def _check_size(
    fit: Callable[[Cells, Cells], tuple[Cells, Cells]],
    width: int,
    height: int,
    cell_size: float | None,
) -> None:
    """Refuse points that would stretch the image beyond all bounds."""
    columns, rows = np.meshgrid(np.linspace(0, width, 21), np.linspace(0, height, 21))
    xs, ys = fit(columns, rows)
    across, down = float(np.ptp(xs)), float(np.ptp(ys))
    if cell_size is None:
        # GDAL keeps the number of cells on the diagonal.
        cell_size = math.hypot(across, down) / math.hypot(width, height)
    cells = across / cell_size * down / cell_size
    if cells > min(_MOST_CELLS, max(1e6, 1000.0 * width * height)):
        raise ToolError(
            f"The result would have {cells:,.0f} cells; check the points or choose a"
            " larger cell size"
        )
    if cells < 1:
        raise ToolError("The result would be smaller than a cell; check the cell size")


# --- two images


def _pair(
    context: RunContext, first: Reader, second: Reader, bands: tuple[int, int]
) -> tuple[Cells, Cells, Cells, Cells]:
    """Read a band of two images on the same cells.

    Returns:
        Both bands with mean 0 and spread 1 and without gaps, and which cells of
        each have data.
    """
    results: list[Cells] = []
    masks: list[Cells] = []
    for reader, band in zip((first, second), bands, strict=True):
        check_amounts(reader)
        reader.check_band(band)
        reader.grid.limit(WHOLE)
        cells = reader.read_all(band).astype(np.float64)
        results.append(cells)
        masks.append(~np.isnan(cells))
    both = masks[0] & masks[1]
    if np.count_nonzero(both) < 16:
        raise ToolError("The images do not overlap, or have no data where they do")
    for number, cells in enumerate(results):
        known = cells[both]
        if not np.ptp(known) > 0:
            raise ToolError(
                "One of the images has the same value everywhere where they overlap"
            )
        cells = (cells - known.mean()) / known.std()
        results[number] = fill_nearest(cells, masks[number]).astype(np.float32)
    context.progress(0.2)
    return results[0], results[1], masks[0], masks[1]


def _shift(
    first: Cells, second: Cells, first_mask: Cells, second_mask: Cells
) -> tuple[float, float]:
    """Measure how far the second image lies to the right and down, in cells.

    Phase correlation is best for images with fine detail, and plain correlation for
    smooth ones. The better of both is improved step by step, and to a part of a cell.
    """
    both = first_mask & second_mask
    # The images fade out towards the sides, as each is treated as if it repeated.
    soft = np.outer(
        *(np.sin(np.pi * (np.arange(n) + 0.5) / n) ** 2 for n in both.shape)
    )
    parts = [np.where(both, cells, 0) * soft for cells in (first, second)]
    with opencv():
        (right, down), _ = cv2.phaseCorrelate(*parts)
    waves = [scipy.fft.rfft2(part) for part in parts]
    common = scipy.fft.irfft2(np.conj(waves[0]) * waves[1], both.shape)
    row, column = np.unravel_index(int(np.argmax(common)), both.shape)
    height, width = both.shape
    seen: dict[tuple[int, int], float] = {}

    def agreement(place: tuple[int, int]) -> float:
        if place not in seen:
            seen[place] = _agreement(first, second, first_mask, second_mask, *place)
        return seen[place]

    best = max(
        (0, 0),
        (round(right), round(down)),
        (
            int(column) - width * (column > width // 2),
            int(row) - height * (row > height // 2),
        ),
        key=agreement,
    )
    steps = [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)]
    for _ in range(50):
        better = max(((best[0] + x, best[1] + y) for x, y in steps), key=agreement)
        if agreement(better) <= agreement(best):
            break
        best = better
    parts_of_cells = []
    for x, y in ((1, 0), (0, 1)):
        # The top of a parabola through the three values.
        before = agreement((best[0] - x, best[1] - y))
        after = agreement((best[0] + x, best[1] + y))
        bend = before - 2 * agreement(best) + after
        parts_of_cells.append((before - after) / (2 * bend) if bend < 0 else 0.0)
    return best[0] + parts_of_cells[0], best[1] + parts_of_cells[1]


def _finer(
    images: tuple[Cells, Cells, Cells, Cells], right: float, down: float
) -> tuple[float, float]:
    """Improve a shift to a hundredth of a cell or so, if the images allow it."""
    first, second, first_mask, second_mask = images
    try:
        _, found = cv2.findTransformECCWithMask(
            first,
            second,
            first_mask.astype(np.uint8) * 255,
            second_mask.astype(np.uint8) * 255,
            np.array([[1, 0, right], [0, 1, down]], np.float32),
            cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-7),
            3,
        )
    except cv2.error:
        return right, down
    better = float(found[0, 2]), float(found[1, 2])
    return better if math.dist(better, (right, down)) < 1.5 else (right, down)


def _agreement(
    first: Cells,
    second: Cells,
    first_mask: Cells,
    second_mask: Cells,
    right: float,
    down: float,
) -> float:
    """Return the correlation of two images after a shift by whole cells.

    It is 0 if less than a fifth of the area that both show is left.
    """
    height, width = first.shape
    a = (_from(round(down), height), _from(round(right), width))
    b = (_from(-round(down), height), _from(-round(right), width))
    both = first_mask[b] & second_mask[a]
    if np.count_nonzero(both) < 0.2 * np.count_nonzero(first_mask & second_mask):
        return 0.0
    one, other = first[b][both], second[a][both]
    if not (np.ptp(one) > 0 and np.ptp(other) > 0):
        return 0.0
    return float(np.corrcoef(one, other)[0, 1])


def _from(shift: int, size: int) -> slice:
    """Return the part of a side that starts further on by a shift."""
    return slice(max(0, shift), size + min(0, shift))


MOVEMENTS = {
    "shift": cv2.MOTION_TRANSLATION,
    "shift and turn": cv2.MOTION_EUCLIDEAN,
    "affine": cv2.MOTION_AFFINE,
}


@tools.tool(
    "align_image_to_reference",
    "Align image to reference",
    inputs=[RASTER, REFERENCE],
    outputs=[RESULT],
    params=[
        BAND,
        REFERENCE_BAND,
        Param(
            "movement",
            "choice",
            "shift",
            choices=tuple(MOVEMENTS),
            help="What may be changed; affine can also scale and slant. Choose no more"
            " than is needed",
        ),
        METHOD,
    ],
)
def align_image_to_reference(
    context: RunContext,
    raster: Raster,
    reference: Raster,
    band: int,
    reference_band: int,
    movement: str,
    resampling: str,
) -> Raster:
    """Move an image by some cells, so that it fits exactly on another one.

    Both images must overlap and be at nearly the right place already: the error should
    be below about a tenth of the image. Small parts of a cell are corrected too. The
    movement that gives the best agreement of the brightness is found step by step
    (ECC method).

    The images may have different cell sizes and coordinate systems. The result has the
    cells and bands of the image; cells that came from outside of it are empty. The log
    has the movement and how well the images agree before and after.

    If the image is far off, or shows something else, use "Register by keypoints".
    """
    with (
        open_raster(raster) as reader,
        open_raster(reference, reader.grid, "bilinear") as other,
    ):
        moving, fixed, moving_mask, fixed_mask = _pair(
            context, reader, other, (band, reference_band)
        )
        both = moving_mask & fixed_mask
        before = float(np.corrcoef(moving[both], fixed[both])[0, 1])
        matrix, after = _align(
            context, fixed, moving, fixed_mask, moving_mask, MOVEMENTS[movement]
        )
        context.log(f"Agreement: {before:.3f} before, {after:.3f} after")
        if after < 0.3 or after < before - 0.01:
            raise ToolError(
                "The images do not agree well enough to be aligned; check that they"
                " show the same, or choose other bands"
            )
        height, width = both.shape
        x, y = _apply(matrix, np.array([width / 2]), np.array([height / 2]))
        dx, dy = cell_metres(reader.grid)
        east, north = (width / 2 - x[0]) * dx, (y[0] - height / 2) * dy
        context.log(
            f"The middle moves {east:.4g} m to the east and {north:.4g} m north"
        )
        if movement != "shift":
            turn = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
            context.log(f"Turned by {turn:.4g} degrees")

        def source(rows: Cells, columns: Cells) -> tuple[Cells, Cells]:
            x, y = _apply(matrix, columns, rows)
            return y, x

        return move_image(
            context,
            raster,
            reader,
            reader.grid,
            "aligned",
            source,
            smooth=resampling == "bilinear",
        )


def _align(
    context: RunContext,
    fixed: Cells,
    moving: Cells,
    fixed_mask: Cells,
    moving_mask: Cells,
    motion: int,
) -> tuple[Cells, float]:
    """Return the matrix from places in the fixed image to those in the moving one.

    Places are counted from the corner of the first cell.
    """
    smallest = min(fixed.shape)
    levels = [1]
    while smallest / (levels[-1] * 2) >= 32 and len(levels) < 6:
        levels.append(levels[-1] * 2)
    matrix = _start(fixed, moving, fixed_mask, moving_mask)
    agreement = 0.0
    for number, level in enumerate(reversed(levels)):
        context.progress(0.2 + 0.3 * number / len(levels))
        size = (fixed.shape[1] // level, fixed.shape[0] // level)
        images = [
            cv2.resize(a, size, interpolation=cv2.INTER_AREA) if level > 1 else a
            for a in (fixed, moving)
        ]
        masks = [
            cv2.resize(m.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) * 255
            for m in (fixed_mask, moving_mask)
        ]
        # OpenCV counts from the middle of the first cell of the small image.
        scale = np.diag([fixed.shape[1] / size[0], fixed.shape[0] / size[1], 1.0])
        scale[:2, 2] = scale[0, 0] / 2, scale[1, 1] / 2
        start = (np.linalg.inv(scale) @ matrix @ scale)[:2].astype(np.float32)
        try:
            agreement, found = cv2.findTransformECCWithMask(
                images[0],
                images[1],
                masks[0],
                masks[1],
                start,
                motion,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-7),
                5,
            )
        except cv2.error as exc:
            raise ToolError(
                "The images are too different, or too far apart, to be aligned"
            ) from exc
        full = np.vstack([found, [0, 0, 1]]).astype(np.float64)
        matrix = scale @ full @ np.linalg.inv(scale)
    return matrix, float(agreement)


def _start(fixed: Cells, moving: Cells, fixed_mask: Cells, moving_mask: Cells) -> Cells:
    """Return the shift by whole cells to start from."""
    matrix = np.eye(3)
    if min(fixed.shape) < 16:
        return matrix
    right, down = _shift(fixed, moving, fixed_mask, moving_mask)
    matrix[:2, 2] = round(right), round(down)
    return matrix


MODELS = ("shift, turn and scale", "affine", "perspective")


@tools.tool(
    "register_by_keypoints",
    "Register by keypoints",
    inputs=[RASTER, REFERENCE],
    outputs=[RESULT],
    params=[
        BAND,
        REFERENCE_BAND,
        Param(
            "movement",
            "choice",
            "affine",
            choices=MODELS,
            help="What may be changed; affine can also slant the image, perspective"
            " suits oblique photos of flat ground",
        ),
        Param(
            "tolerance",
            "number",
            3,
            minimum=0.5,
            maximum=50,
            help="How far a pair of points may be from its place to be used, in cells"
            " of the reference",
        ),
        METHOD,
    ],
)
def register_by_keypoints(
    context: RunContext,
    raster: Raster,
    reference: Raster,
    band: int,
    reference_band: int,
    movement: str,
    tolerance: float,
    resampling: str,
) -> Raster:
    """Put an image in its place by finding the same points in a reference image.

    Distinctive points are searched in both images and compared by their surroundings
    (SIFT). Wrong pairs are sorted out. The present place, direction and size of the
    image do not matter, so this also works for images that are far off.

    Both have to show the same area under similar conditions. At least 8 pairs are
    needed; the log has their number and the mean error. The result is in the coordinate
    system of the reference, with cells of about the same size as those of the image.
    """
    with open_raster(raster) as reader, open_raster(reference) as other:
        reader.check_band(band)
        other.check_band(reference_band)
        moving, moving_mask = filled_bytes(reader, [band], context)
        fixed, fixed_mask = filled_bytes(other, [reference_band], context)
        context.progress(0.1)
        matrix, start, end = _match(
            moving[0], moving_mask, fixed[0], fixed_mask, movement, tolerance
        )
        x, y = _apply(matrix, start[:, 0], start[:, 1])
        dx, dy = cell_metres(other.grid)
        errors = ((x - end[:, 0]) * dx) ** 2 + ((y - end[:, 1]) * dy) ** 2
        context.log(
            f"{len(start)} pairs of points fit; mean error (root mean square)"
            f" {math.sqrt(errors.mean()):.4g} m"
        )
        context.progress(0.4)
        grid = _new_grid(matrix, reader.grid, other.grid)
        back = np.linalg.inv(matrix)
        back /= back[2, 2]

        def source(rows: Cells, columns: Cells) -> tuple[Cells, Cells]:
            xs, ys = grid.centres(rows - 0.5, columns - 0.5)
            down, across = other.grid.positions(xs, ys)
            x, y = _apply(back, across, down)
            return y, x

        return move_image(
            context,
            raster,
            reader,
            grid,
            "registered",
            source,
            smooth=resampling == "bilinear",
            start=0.4,
        )


def _match(
    moving: Cells,
    moving_mask: Cells,
    fixed: Cells,
    fixed_mask: Cells,
    model: str,
    tolerance: float,
) -> tuple[Cells, Cells, Cells]:
    """Find the matrix from places in one image to those in another.

    Places are counted from the corner of the first cell.

    Returns:
        The matrix, and the places of the pairs that fit in both images.
    """
    failed = ToolError(
        "Not enough points were found that look the same in both images; choose bands"
        " that look alike, or a reference with about the same cell size"
    )
    with opencv():
        finder = cv2.SIFT_create(nfeatures=5000)
        points, about = finder.detectAndCompute(
            moving, moving_mask.astype(np.uint8) * 255
        )
        others, about_others = finder.detectAndCompute(
            fixed, fixed_mask.astype(np.uint8) * 255
        )
        if about is None or about_others is None or len(points) < 8 or len(others) < 8:
            raise failed
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(about, about_others, k=2)
        good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
        if len(good) < 8:
            raise failed
        start = np.array([points[m.queryIdx].pt for m in good]) + 0.5
        end = np.array([others[m.trainIdx].pt for m in good]) + 0.5
        if model == "perspective":
            found, used = cv2.findHomography(start, end, cv2.RANSAC, tolerance)
        else:
            function = (
                cv2.estimateAffine2D
                if model == "affine"
                else cv2.estimateAffinePartial2D
            )
            found, used = function(
                start, end, method=cv2.RANSAC, ransacReprojThreshold=tolerance
            )
            if found is not None:
                found = np.vstack([found, [0, 0, 1]])
    if found is None or np.count_nonzero(used) < 8:
        raise failed
    used = used.ravel() > 0
    # The same point can be found several times.
    if len(np.unique(np.rint(start[used]), axis=0)) < 8:
        raise failed
    return found, start[used], end[used]


def _new_grid(matrix: Cells, image: Grid, reference: Grid) -> Grid:
    """Return the cells that an image covers after it was moved."""
    unclear = ToolError(
        "The points that were found do not give a sensible position; choose a simpler"
        " movement or other bands"
    )
    columns = np.linspace(0, image.width, 11)
    rows = np.linspace(0, image.height, 11)
    x, y = _apply(matrix, *np.meshgrid(columns, rows))
    if np.isnan(x).any() or np.linalg.det(matrix) <= 0:
        raise unclear
    # Cells of the reference for one of the image, from the area that it covers.
    border_x = np.concatenate([x[0], x[1:, -1], x[-1, -2::-1], x[-2:0:-1, 0]])
    border_y = np.concatenate([y[0], y[1:, -1], y[-1, -2::-1], y[-2:0:-1, 0]])
    area = 0.5 * abs(
        float(
            np.dot(border_x, np.roll(border_y, 1))
            - np.dot(border_y, np.roll(border_x, 1))
        )
    )
    share = math.sqrt(area / image.cells)
    width = math.ceil(float(np.ptp(x)) / share - 1e-3)
    height = math.ceil(float(np.ptp(y)) / share - 1e-3)
    if not 0.01 < share < 100 or width * height > 20 * image.cells + 1000:
        raise unclear
    west, _, _, north = reference.bounds
    dx, dy = reference.size
    transform = Affine(
        dx * share, 0, west + x.min() * dx, 0, -dy * share, north - y.min() * dy
    )
    return Grid(reference.crs, transform, max(1, width), max(1, height))


SECOND = Port("second", "raster", help="The same area at another time")


@tools.tool(
    "phase_correlation_shift",
    "Phase correlation shift",
    inputs=[Port("first", "raster", help="Image to compare with"), SECOND],
    outputs=[Port("result", "report")],
    params=[
        BAND,
        Param(
            "second_band",
            "integer",
            1,
            minimum=1,
            help="Number of the band of the second image",
        ),
    ],
)
def phase_correlation_shift(
    context: RunContext, first: Raster, second: Raster, band: int, second_band: int
) -> Report:
    """Measure how far the content of an image lies from its place in another one.

    The result says how far, and in which direction, everything in the second image is
    shifted against the first one, to a fraction of a cell. Nothing is changed: use
    "Align image to reference" for that.

    Both have to overlap for the most part. Turned or scaled images give no clear
    result: then they still do not agree after the shift. The agreement is the
    correlation of the brightness, 1 for equal images. The second image is read on the
    cells of the first.
    """
    with (
        open_raster(first) as reader,
        open_raster(second, reader.grid, "bilinear") as other,
    ):
        a, b, valid_a, valid_b = _pair(context, reader, other, (band, second_band))
        both = valid_a & valid_b
        height, width = both.shape
        if min(height, width) < 8:
            raise ToolError("The images are too small; they need at least 8 by 8 cells")
        right, down = _finer((a, b, valid_a, valid_b), *_shift(a, b, valid_a, valid_b))
        agreement = _agreement(a, b, valid_a, valid_b, right, down)
        dx, dy = cell_metres(reader.grid)
        east, north = right * dx, -down * dy
        if agreement < 0.3:
            context.log(
                "The result is not clear; the images may be turned, scaled or too"
                " different",
                "warning",
            )
        return Report(
            values={
                "Shift to the east (m)": round(east, 6),
                "Shift to the north (m)": round(north, 6),
                "Distance (m)": round(math.hypot(east, north), 6),
                "Direction (degrees)": round(
                    math.degrees(math.atan2(east, north)) % 360, 3
                ),
                "Shift to the right (cells)": round(right, 4),
                "Shift down (cells)": round(down, 4),
                "Agreement after the shift (0 to 1)": round(max(0.0, agreement), 4),
            }
        )


@tools.tool(
    "displacement_field",
    "Displacement field",
    inputs=[Port("first", "raster", help="The earlier image"), SECOND],
    outputs=[RESULT],
    params=[
        BAND,
        Param(
            "second_band",
            "integer",
            1,
            minimum=1,
            help="Number of the band of the second image",
        ),
        Param(
            "window",
            "integer",
            15,
            minimum=5,
            maximum=201,
            help="Size of the area that moves together, in cells; larger ones are less"
            " sensitive to noise but blur the borders of the movement",
        ),
        Param(
            "levels",
            "integer",
            4,
            minimum=1,
            maximum=8,
            help="How often the images are halved to find large movements; one more"
            " level doubles the longest movement",
        ),
    ],
)
def displacement_field(
    context: RunContext,
    first: Raster,
    second: Raster,
    band: int,
    second_band: int,
    window: int,
    levels: int,
) -> Raster:
    """Measure how each place has moved between two images, such as a glacier or slope.

    The result has three bands in metres: the movement to the east, to the north, and
    its length (Farnebäck's optical flow). It has the cells of the first image and tells
    where the content of each of them is in the second.

    The images should be taken in similar light. Areas without texture, such as water or
    fresh snow, give wrong movements. Cells that are empty in one of the images are
    empty in the result. The brightness of both is stretched to 0 to 255 for the
    comparison.
    """
    with (
        open_raster(first) as reader,
        open_raster(second, reader.grid, "bilinear") as other,
    ):
        a, b, valid_a, valid_b = _pair(context, reader, other, (band, second_band))
        both = valid_a & valid_b
        known = np.concatenate([a[both], b[both]])
        scale = Scale(float(known.min()), float(known.max()))
        with opencv():
            flow = cv2.calcOpticalFlowFarneback(
                to_bytes(scale.apply(a)),
                to_bytes(scale.apply(b)),
                None,
                0.5,
                levels,
                window,
                5,
                7,
                1.5,
                0,
            )
        context.progress(0.8)
        dx, dy = cell_metres(reader.grid)
        east, north = flow[..., 0] * dx, -flow[..., 1] * dy
        moved = np.stack([east, north, np.hypot(east, north)])
        context.log(f"Median movement: {np.median(moved[2][both]):.4g} m")
        layout = Layout(descriptions=("east", "north", "distance"))
        return write_whole(
            context, first, reader, layout, "movement", moved, np.stack([both] * 3)
        )


# --- one image


def _coefficient(name: str, what: str) -> Param:
    return Param(name, "number", 0, minimum=-100, maximum=100, help=what)


@tools.tool(
    "correct_lens_distortion",
    "Correct lens distortion",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        _coefficient("k1", "First radial coefficient of the camera calibration"),
        _coefficient("k2", "Second radial coefficient"),
        _coefficient("k3", "Third radial coefficient"),
        _coefficient("p1", "First tangential coefficient"),
        _coefficient("p2", "Second tangential coefficient"),
        Param(
            "focal_length",
            "number",
            None,
            minimum=1,
            help="Focal length in cells: that in mm, divided by the width of the sensor"
            " in mm, times the columns of the image; the longer side of the image if"
            " empty",
        ),
        Param(
            "centre_column",
            "number",
            None,
            minimum=-1e9,
            maximum=1e9,
            help="Where the axis of the lens meets the image, in cells from its left"
            " side; the middle if empty",
        ),
        Param(
            "centre_row",
            "number",
            None,
            minimum=-1e9,
            maximum=1e9,
            help="The same, in cells from the upper side; the middle if empty",
        ),
        METHOD,
    ],
)
def correct_lens_distortion(
    context: RunContext,
    raster: Raster,
    k1: float,
    k2: float,
    k3: float,
    p1: float,
    p2: float,
    focal_length: float | None,
    centre_column: float | None,
    centre_row: float | None,
    resampling: str,
) -> Raster:
    """Straighten lines that a camera lens has bent.

    The coefficients are those of Brown's model, as OpenCV and Metashape give
    them after a camera calibration. A negative k1 corrects images that bulge outwards
    (barrel), a positive one those that bend inwards (pincushion).

    Use it on the original photo, before it is turned or cut. Size and position stay;
    cells whose content was outside of the photo are empty.
    """
    if not any((k1, k2, k3, p1, p2)):
        raise ToolError("Enter at least one coefficient that is not 0")
    with open_raster(raster) as reader:
        height, width = reader.grid.height, reader.grid.width
        focus = focal_length or float(max(height, width))
        middle_x = width / 2 if centre_column is None else centre_column
        middle_y = height / 2 if centre_row is None else centre_row

        def source(rows: Cells, columns: Cells) -> tuple[Cells, Cells]:
            x, y = (columns - middle_x) / focus, (rows - middle_y) / focus
            square = x * x + y * y
            radial = 1 + square * (k1 + square * (k2 + square * k3))
            bent_x = x * radial + 2 * p1 * x * y + p2 * (square + 2 * x * x)
            bent_y = y * radial + p1 * (square + 2 * y * y) + 2 * p2 * x * y
            return bent_y * focus + middle_y, bent_x * focus + middle_x

        return move_image(
            context,
            raster,
            reader,
            reader.grid,
            "straightened",
            source,
            smooth=resampling == "bilinear",
            start=0.0,
        )


@tools.tool(
    "perspective_correction",
    "Perspective correction",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "corners",
            "text",
            REQUIRED,
            help="Four corners of something that is a rectangle in reality, in map"
            " coordinates: x, y of the upper left, upper right, lower right and lower"
            " left corner, such as 0, 90; 80, 100; 85, 10; 5, 0",
        ),
        Param(
            "width",
            "number",
            None,
            minimum=1e-9,
            help="Width of the rectangle in units of the map; the mean length of its"
            " upper and lower side if empty",
        ),
        Param(
            "height",
            "number",
            None,
            minimum=1e-9,
            help="Height of the rectangle in units of the map; the mean length of the"
            " other two sides if empty",
        ),
        METHOD,
    ],
)
def perspective_correction(
    context: RunContext,
    raster: Raster,
    corners: str,
    width: float | None,
    height: float | None,
    resampling: str,
) -> Raster:
    """Straighten an oblique image of something flat, such as a facade, sign or field.

    The part between the four corners is stretched to a rectangle. Its size should have
    the right proportions, so enter width and height if they are known. The cell size
    stays, and the upper left corner of the result is that of the area around the four
    corners.
    """
    values = _numbers(corners, "corners")
    if len(values) != 8:
        raise ToolError(
            "corners: write x and y for four corners, which is 8 numbers"
            f" ({len(values)} were found)"
        )
    with open_raster(raster) as reader:
        grid = reader.grid
        dx, dy = grid.size
        xs, ys = np.array(values).reshape(4, 2).T
        rows, columns = grid.positions(xs, ys)
        places = np.stack([columns, rows], 1)
        after = np.roll(places, -1, axis=0) - places
        turn = after[:, 0] * np.roll(after[:, 1], -1) - after[:, 1] * np.roll(
            after[:, 0], -1
        )
        if not (turn > 1e-6).all():
            raise ToolError(
                "corners: they do not form a proper quadrangle; list them clockwise,"
                " from the upper left corner"
            )
        if (
            columns.max() <= 0
            or rows.max() <= 0
            or columns.min() >= grid.width
            or rows.min() >= grid.height
        ):
            raise ToolError("corners: they are outside of the image")
        sides = np.hypot(np.roll(xs, -1) - xs, np.roll(ys, -1) - ys)
        across = max(1, round((width or (sides[0] + sides[2]) / 2) / dx))
        down = max(1, round((height or (sides[1] + sides[3]) / 2) / dy))
        result = Grid(
            grid.crs,
            Affine(dx, 0, float(xs.min()), 0, -dy, float(ys.max())),
            across,
            down,
        )
        result.limit(_MOST_CELLS, "Enter a smaller width and height")
        target = np.array([[0, 0], [across, 0], [across, down], [0, down]], float)
        matrix = _quadrangle(target, places)

        def source(rows: Cells, columns: Cells) -> tuple[Cells, Cells]:
            x, y = _apply(matrix, columns, rows)
            return y, x

        return move_image(
            context,
            raster,
            reader,
            result,
            "straightened",
            source,
            smooth=resampling == "bilinear",
            start=0.0,
        )


def _quadrangle(start: Cells, end: Cells) -> Cells:
    """Return the projective matrix that moves four places to four others."""
    system, wanted = [], []
    for (x, y), (u, v) in zip(start.tolist(), end.tolist(), strict=True):
        system.append([x, y, 1, 0, 0, 0, -x * u, -y * u])
        system.append([0, 0, 0, x, y, 1, -x * v, -y * v])
        wanted += [u, v]
    factors = np.linalg.solve(np.array(system), np.array(wanted))
    return np.append(factors, 1.0).reshape(3, 3)


# --- photos

SCENES = {
    "from above": cv2.Stitcher_SCANS,
    "from one place": cv2.Stitcher_PANORAMA,
}
_REASONS = {
    cv2.Stitcher_ERR_NEED_MORE_IMGS: "The photos do not overlap enough, or show too"
    " little detail",
    cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "The photos do not fit together",
    cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: "The positions of the camera could not"
    " be found",
}


@tools.tool(
    "stitch_photos",
    "Stitch photos",
    inputs=[Port("photos", "file", many=True, help="Photos that overlap")],
    outputs=[Port("result", "file")],
    params=[
        Param(
            "scene",
            "choice",
            "from above",
            choices=tuple(SCENES),
            help="Photos of flat ground or scanned sheets, taken from above while"
            " moving along; or a panorama, with the camera turned at one place",
        ),
        Param(
            "file_type",
            "choice",
            "PNG",
            choices=("PNG", "JPEG"),
            help="PNG keeps every detail, JPEG files are smaller",
        ),
    ],
)
def stitch_photos(
    context: RunContext, photos: Sequence[File], scene: str, file_type: str
) -> File:
    """Join overlapping photos to one large picture.

    Neighbouring photos should share at least a third of their area. Differences in
    brightness are evened out. The log says which photos could not be used.

    The result is a picture without a position; "Georeference image" gives it one. It is
    made to look good, not to be measured: for exact maps from drone images, use
    photogrammetry software. Up to 50 photos with 100 million cells together.
    """
    if not 2 <= len(photos) <= 50:
        raise ToolError("Choose 2 to 50 photos")
    images, names, total = [], [], 0
    for number, photo in enumerate(photos):
        context.progress(0.3 * number / len(photos))
        path = local_path(photo, PICTURES)
        source = Source(str(path), photo.name or path.name)
        with source.errors():
            image = _photo(source, 100_000_000 - total)
        total += image.shape[0] * image.shape[1]
        images.append(image)
        names.append(source.label)
    context.progress(0.3)
    with opencv():
        cv2.setRNGSeed(0)
        stitcher = cv2.Stitcher_create(SCENES[scene])
        status, result = stitcher.stitch(images)
    if status != cv2.Stitcher_OK:
        reason = _REASONS.get(status, "The photos cannot be joined")
        raise ToolError(f"{reason}; try the other scene, or photos with more overlap")
    used = set(np.asarray(stitcher.component()).ravel().tolist())
    for number, name in enumerate(names):
        if number not in used:
            context.log(
                f"{name} does not fit to the others and was left out", "warning"
            )
    context.progress(0.9)
    suffix = ".png" if file_type == "PNG" else ".jpg"
    with opencv():
        fine, data = cv2.imencode(suffix, result)
    if not fine:
        raise ToolError("The result is too large for this type of file")
    context.log(f"The picture has {result.shape[1]} by {result.shape[0]} cells")
    ws = Workspace.of(context)
    folder = ws.new_file("")
    folder.mkdir()
    dest = folder / f"stitched{suffix}"
    dest.write_bytes(data.tobytes())
    return File(dest, dest.name)


def _photo(source: Source, limit: int) -> Cells:
    """Read a picture as OpenCV wants it: 8 bits, blue, green and red."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with _open(source) as src:
            if src.width * src.height > limit:
                raise ToolError("The photos are too large; make them smaller first")
            if src.colorinterp[0] == ColorInterp.palette:
                raise ToolError(
                    f"{source.label} has a colour table; save it as a photo"
                )
            data = src.read([1, 2, 3] if src.count >= 3 else [1])
    if data.dtype != np.uint8:
        cells = data.astype(np.float64)
        cells[~np.isfinite(cells)] = 0
        data = to_bytes(Scale(float(cells.min()), float(cells.max())).apply(cells))
    planes = data[::-1] if len(data) == 3 else np.repeat(data, 3, axis=0)
    return np.ascontiguousarray(np.moveaxis(planes, 0, -1))
