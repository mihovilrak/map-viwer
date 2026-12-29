"""Raster management: names, colours and transparency of bands."""

from __future__ import annotations

import dataclasses
import itertools
import re
from collections.abc import Callable
from typing import Any

import numpy as np
from rasterio.enums import ColorInterp
from scipy.spatial import cKDTree

from mapviewer.context import RunContext
from mapviewer.data import Raster
from mapviewer.errors import ToolError
from mapviewer.library._images import chosen_bands, is_bytes, read_bands
from mapviewer.library._raster import (
    BAND,
    CLASSES,
    Layout,
    Reader,
    keep_layout,
    named,
    open_raster,
    write,
)
from mapviewer.library._raster_math import Cells, Window, label, parse_number
from mapviewer.library._stacks import RASTER, RESULT, block_size
from mapviewer.library.raster_management import choose_bands
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

Colour = tuple[int, int, int, int]


def _store(
    context: RunContext,
    raster: Raster,
    reader: Reader,
    layout: Layout,
    what: str,
    part: Callable[[Window], Any],
) -> Raster:
    return write(
        Workspace.of(context),
        context,
        reader.grid,
        layout,
        part,
        name=named(raster, what) if what else raster.name or "Raster",
        size=block_size(2 * len(reader.bands)),
    )


# --- transparency


@tools.tool(
    "add_alpha_band",
    "Add alpha band",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "transparent_value",
            "number",
            None,
            help="Pixels that have this value in all bands become transparent too, for"
            " example 0 for black",
        )
    ],
)
def add_alpha_band(
    context: RunContext, raster: Raster, transparent_value: float | None
) -> Raster:
    """Mark empty pixels of an image in a band for transparency.

    Many programs understand an alpha band better than a value for "no data", and black
    or white in the image stays possible. A pixel becomes transparent if it is empty in
    all bands. An alpha band that is there already is kept. For images with 8 or 16 bit;
    use "Rescale raster" for others.
    """
    with open_raster(raster) as reader:
        if reader.dtype not in ("uint8", "uint16") or reader.scaled:
            raise ToolError(
                "An alpha band needs an image with 8 or 16 bit per band; use"
                ' "Rescale raster" first'
            )
        if reader.colormap:
            raise ToolError('The raster has a colour table; use "Palette to RGB" first')
        layout = Layout(reader.dtype, None, True, reader.descriptions)

        def part(window: Window) -> tuple[Cells, Cells]:
            data, valid = reader.raw(window)
            seen = valid.any(axis=0)
            if transparent_value is not None:
                seen &= ~(data == transparent_value).all(axis=0)
            return data, np.broadcast_to(seen, data.shape)

        return _store(context, raster, reader, layout, "with alpha", part)


@tools.tool(
    "remove_nodata_value",
    "Remove nodata value",
    inputs=[RASTER],
    outputs=[RESULT],
)
def remove_nodata_value(context: RunContext, raster: Raster) -> Raster:
    """Treat all cells as valid, for example if 0 was wrongly marked as "no data".

    The cells keep their numbers; only the mark that some of them are empty is removed.
    This also removes an alpha band, so that hidden parts of an image appear. Cells that
    hold no number at all (NaN) stay empty.
    """
    with open_raster(raster) as reader:
        decimal = np.dtype(reader.dtype).kind == "f"
        layout = Layout(
            reader.dtype,
            float("nan") if decimal else None,
            False,
            reader.descriptions,
            reader.colormap if len(reader.bands) == 1 else None,
            reader.scales if reader.scaled else None,
        )
        found = 0

        def part(window: Window) -> tuple[Cells, Cells]:
            nonlocal found
            data, valid = reader.raw(window)
            known = np.isfinite(data) if decimal else np.ones(data.shape, bool)
            found += int(np.count_nonzero(known & ~valid))
            return data, known

        result = _store(context, raster, reader, layout, "", part)
    context.log(f"{found:,} values that were empty before are valid now")
    return result


# --- bands


@tools.tool(
    "split_bands",
    "Split bands",
    inputs=[RASTER],
    outputs=[Port("result", "raster", many=True)],
    params=[
        Param(
            "bands",
            "text",
            "",
            help="Numbers of the bands, such as 1, 4; all if empty",
        )
    ],
)
def split_bands(context: RunContext, raster: Raster, bands: str) -> list[Raster]:
    """Make a raster of its own for each band.

    The results have the name of the band, if it has one, otherwise its number. Pixels
    that are transparent in an image stay empty. "Stack bands" does the opposite.
    """
    with open_raster(raster) as reader:
        chosen = chosen_bands(reader, bands)
        if len(chosen) > 200:
            raise ToolError("At most 200 bands can be split; choose some of them")
        results = []
        for number, band in enumerate(chosen):
            context.progress(number / len(chosen))
            text = reader.descriptions[reader.bands.index(band)]
            what = text or f"band {band}"
            results.append(
                choose_bands(context.child(what), raster, reader, [band], what)
            )
    return results


@tools.tool(
    "set_band_names",
    "Set band names",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "names",
            "text",
            help="One name for each band, with commas or new lines between, such as"
            " red, green, blue, nir",
        )
    ],
)
def set_band_names(context: RunContext, raster: Raster, names: str) -> Raster:
    """Give the bands of a raster names.

    Names help to choose bands, and the raster calculator accepts them in formulas. To
    leave a band without a name, write nothing between two commas. Nothing else changes.
    """
    wanted = [part.strip() for part in re.split(r"[,;\n]", names)]
    with open_raster(raster) as reader:
        if not any(wanted):
            raise ToolError("names: enter at least one name")
        if len(wanted) != len(reader.bands):
            raise ToolError(
                f"names: {len(wanted)} were entered for {len(reader.bands)} bands"
            )
        if any(not text.isprintable() or len(text) > 200 for text in wanted):
            raise ToolError("names: a name is too long or has signs that do not print")
        layout = keep_layout([reader], context, gaps=False, descriptions=wanted)
        return _store(context, raster, reader, layout, "", reader.raw)


KINDS = {
    "red": ColorInterp.red,
    "green": ColorInterp.green,
    "blue": ColorInterp.blue,
    "grey": ColorInterp.gray,
    "gray": ColorInterp.gray,
    "alpha": ColorInterp.alpha,
    "none": ColorInterp.undefined,
}


@tools.tool(
    "set_colour_interpretation",
    "Set colour interpretation",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "colours",
            "text",
            help="What each band holds, with commas between: red, green, blue, grey,"
            " alpha or none. Example: red, green, blue, alpha",
        )
    ],
)
def set_colour_interpretation(
    context: RunContext, raster: Raster, colours: str
) -> Raster:
    """Say which band holds which colour, or the transparency.

    For example, if the fourth band of an image is shown as infrared although it holds
    the transparency, or the other way round. The numbers in the bands do not change.
    Pixels are empty where the alpha band is 0, so a raster with an alpha band loses its
    value for "no data".
    """
    wanted = [part.strip().lower() for part in colours.split(",")]
    if unknown := [text for text in wanted if text not in KINDS]:
        raise ToolError(f'colours: "{unknown[0]}" is not one of {", ".join(KINDS)}')
    if wanted.count("alpha") > 1:
        raise ToolError("colours: only one band can be the alpha band")
    kinds = [KINDS[text].name for text in wanted]
    with open_raster(raster) as reader:
        count = len(reader.bands) + (reader.alpha is not None and reader.is_image)
        if len(wanted) != count:
            raise ToolError(f"colours: {len(wanted)} were entered for {count} bands")
        if wanted == ["alpha"]:
            raise ToolError("colours: another band than the alpha band is needed")
        if "alpha" in wanted and np.dtype(reader.dtype).kind == "f":
            raise ToolError("colours: an alpha band needs whole numbers")
    return _mark_colours(context, raster, kinds)


def _mark_colours(context: RunContext, raster: Raster, kinds: list[str]) -> Raster:
    """Copy a raster and say what its bands hold, with the names that GDAL uses."""
    ws = Workspace.of(context)
    path = ws.new_file(".tif")
    command = ["gdal_translate", "-q", "-of", "GTiff", "-co", "COMPRESS=DEFLATE"]
    command += ["-co", "TILED=YES", "-co", "BIGTIFF=IF_SAFER"]
    if "alpha" in kinds:
        command += ["-a_nodata", "none"]
    command += ["-colorinterp", ",".join(kinds)]
    ws.run_program([*command, str(raster.path), str(path)], context)
    return Raster(path, raster.name)


# --- colour tables


_NAMES: dict[str, str] = {
    "black": "000000",
    "white": "ffffff",
    "grey": "808080",
    "gray": "808080",
    "red": "ff0000",
    "green": "008000",
    "lime": "00ff00",
    "blue": "0000ff",
    "yellow": "ffff00",
    "orange": "ffa500",
    "brown": "a52a2a",
    "purple": "800080",
    "pink": "ffc0cb",
    "cyan": "00ffff",
    "magenta": "ff00ff",
    "navy": "000080",
    "olive": "808000",
    "teal": "008080",
}


def read_colour(text: str) -> Colour:
    """Read a colour such as ``#ff8800`` or a name.

    A GeoTIFF has no place for transparent colours in its table.

    Raises:
        ToolError: If it is not one.
    """
    plain = text.strip().lower().lstrip("#")
    plain = _NAMES.get(plain, plain)
    if re.fullmatch(r"[0-9a-f]{3}", plain):
        plain = "".join(2 * letter for letter in plain)
    if not re.fullmatch(r"[0-9a-f]{6}", plain):
        raise ToolError(
            f'"{text.strip()}" is not a colour; write for example #ff8800 or orange'
        )
    red, green, blue = (int(plain[i : i + 2], 16) for i in (0, 2, 4))
    return red, green, blue, 255


def read_colour_table(text: str, highest: int) -> dict[int, Colour]:
    """Read colours such as ``1=red; 2=#00ff00``.

    Args:
        text: Entries separated by commas, semicolons or new lines.
        highest: Highest value that can have a colour.

    Raises:
        ToolError: If one cannot be read, or a value is listed twice.
    """
    table: dict[int, Colour] = {}
    for part in re.split(r"[,;\n]", text):
        if not part.strip():
            continue
        value, equals, colour = part.partition("=")
        if not equals:
            raise ToolError(f'"{part.strip()}" is not an entry such as 1=#ff8800')
        number = parse_number(value, "value")
        if number != int(number) or not 0 <= number <= highest:
            raise ToolError(
                f"The value {label(number)} is not a whole number from 0 to {highest}"
            )
        if int(number) in table:
            raise ToolError(f"The value {label(number)} is listed twice")
        table[int(number)] = read_colour(colour)
    if not table:
        raise ToolError("Enter at least one colour, for example 1=#ff8800")
    return table


@tools.tool(
    "attach_colour_table",
    "Attach colour table",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "colours",
            "text",
            help="Value and colour, separated by semicolons or new lines, such as"
            " 1=#228b22; 2=blue",
        ),
        Param(
            "blend",
            "boolean",
            False,
            help="Give values between two entries a colour between theirs",
        ),
        Param(
            "other_colour",
            "text",
            "#808080",
            help="Colour of all values without one",
        ),
        BAND,
    ],
)
def attach_colour_table(
    context: RunContext,
    raster: Raster,
    colours: str,
    blend: bool,
    other_colour: str,
    band: int,
) -> Raster:
    """Store a colour for each class in the raster, so that all programs show the same.

    For classes with whole numbers from 0 to 65535 in one band. The numbers do not
    change. The table replaces the one that the raster has.
    """
    with open_raster(raster) as reader:
        reader.check_band(band)
        if reader.dtype not in ("uint8", "uint16") or reader.scaled:
            raise ToolError(
                "Colour tables are for whole numbers of 8 or 16 bit without a sign;"
                ' use "Change data type" or "Reclassify by table" first'
            )
        highest = int(np.iinfo(reader.dtype).max)
        table = read_colour_table(colours, highest)
        other = read_colour(other_colour)
        used = [(value, table[value]) for value in sorted(table)]
        full = dict.fromkeys(range(highest + 1), other)
        if blend:
            for (low, first), (high, second) in itertools.pairwise(used):
                for value in range(low, high + 1):
                    share = (value - low) / (high - low)
                    full[value] = _between(first, second, share)
        full |= table
        layout = keep_layout([reader], context, gaps=False, descriptions=[""])
        if layout.alpha or layout.dtype != reader.dtype:
            raise ToolError(
                "All values are used, so none is left to mark empty cells, and a raster"
                " with a colour table cannot have an alpha band"
            )
        layout = dataclasses.replace(layout, colormap=full)
        return _store(
            context,
            raster,
            reader,
            layout,
            "",
            lambda window: reader.raw(window, [band]),
        )


def _between(first: Colour, second: Colour, share: float) -> Colour:
    red, green, blue, _ = (
        round(a + (b - a) * share) for a, b in zip(first, second, strict=True)
    )
    return red, green, blue, 255


@tools.tool(
    "palette_to_rgb",
    "Palette to RGB",
    inputs=[RASTER],
    outputs=[RESULT],
)
def palette_to_rgb(context: RunContext, raster: Raster) -> Raster:
    """Turn a raster with a colour table into an image with red, green and blue.

    Tools for images need real colours instead of the numbers of a table. If there are
    empty cells or transparent colours, the result has an alpha band; partly transparent
    colours become opaque.
    """
    with open_raster(raster) as reader:
        if not reader.colormap:
            raise ToolError(f"{reader.name} has no colour table")
        band = reader.bands[0]
        size = max(int(np.iinfo(reader.dtype).max), *reader.colormap) + 1
        colours = np.zeros((4, size), np.uint8)
        for value, colour in reader.colormap.items():
            colours[:, value] = [*colour, 255][:4]
        clear = colours[3] == 0
        alpha = reader.has_gaps
        if not alpha and clear.any():
            alpha = any(
                clear[reader.raw(window, [band])[0]].any() for window in reader.blocks()
            )
        layout = Layout("uint8", None, alpha, ("red", "green", "blue"))

        def part(window: Window) -> tuple[Cells, Cells]:
            data, valid = reader.raw(window, [band])
            seen = valid[0] & ~clear[data[0]]
            return colours[:3][:, data[0]], np.broadcast_to(seen, (3, *seen.shape))

        result = _store(context, raster, reader, layout, "RGB", part)
    kinds = ["red", "green", "blue", *(["alpha"] if alpha else [])]
    return _mark_colours(context, result, kinds)


def median_cut(colours: Cells, counts: Cells, most: int) -> Cells:
    """Choose colours for an image: divide the most varied group at its median.

    Args:
        colours: Different colours, by colour and band.
        counts: How many pixels have each.
        most: Number of colours to return, at most.

    Returns:
        The mean colour of each group.
    """

    def spread(group: Cells) -> tuple[float, int]:
        """Return how much a group varies, and in which band most."""
        values, weights = colours[group], counts[group]
        mean = np.average(values, axis=0, weights=weights)
        errors = ((values - mean) ** 2 * weights[:, None]).sum(axis=0)
        return float(errors.max()), int(errors.argmax())

    groups = [np.arange(len(colours))]
    spreads = [spread(groups[0])]
    while len(groups) < most:
        place = max(range(len(groups)), key=lambda n: spreads[n][0])
        error, band = spreads[place]
        if error <= 0:
            break
        group = groups[place]
        order = group[np.argsort(colours[group, band], kind="stable")]
        total = np.cumsum(counts[order])
        cut = int(np.searchsorted(total, total[-1] / 2)) + 1
        values = colours[order, band]
        # Equal values stay together, and both sides get at least one.
        cut = min(cut, len(order) - 1)
        first = int(np.searchsorted(values, values[cut]))
        cut = first if first > 0 else int(np.searchsorted(values, values[0], "right"))
        groups[place], other = order[:cut], order[cut:]
        spreads[place] = spread(groups[place])
        groups.append(other)
        spreads.append(spread(other))
    return np.array([np.average(colours[g], axis=0, weights=counts[g]) for g in groups])


@tools.tool(
    "rgb_to_palette",
    "RGB to palette",
    inputs=[RASTER],
    outputs=[RESULT],
    params=[
        Param(
            "colours",
            "integer",
            255,
            minimum=2,
            maximum=255,
            help="Most colours of the result",
        ),
        Param(
            "bands",
            "text",
            "",
            help="Numbers of the bands with red, green and blue; empty for the first"
            " three",
        ),
    ],
)
def rgb_to_palette(
    context: RunContext, raster: Raster, colours: int, bands: str
) -> Raster:
    """Turn an image into one band with a colour table, which makes the file smaller.

    An image that has no more colours than allowed, such as a scanned map or a drawing,
    does not change at all. Otherwise similar colours are combined (median cut), and
    each pixel gets the nearest of the colours that are left.

    For images with 8 bit. The numbers from 1 have no meaning; use "K-means colours" to
    find groups that you want to name.
    """
    with open_raster(raster) as reader:
        if not is_bytes(reader):
            raise ToolError(
                'An image with 8 bit per band is needed; use "Rescale raster" first'
            )
        chosen = chosen_bands(reader, bands, 3)
        size = block_size(8)
        codes: list[tuple[Cells, Cells]] = []

        def packed(window: Window) -> tuple[Cells, Cells]:
            """Return each colour as one number, and which pixels have one."""
            cells = read_bands(reader, chosen, window)
            valid = ~np.isnan(cells).any(axis=0)
            red, green, blue = np.where(valid, cells, 0).astype(np.int64)
            return red << 16 | green << 8 | blue, valid

        for window in reader.blocks(size):
            context.progress(0.3 * window[0] / reader.grid.height)
            numbers, valid = packed(window)
            codes.append(np.unique(numbers[valid], return_counts=True))
        numbers, place = np.unique(
            np.concatenate([part[0] for part in codes]), return_inverse=True
        )
        if not len(numbers):
            raise ToolError("The image has no pixels with data in all bands")
        counts = np.bincount(place, np.concatenate([part[1] for part in codes]))
        found = np.stack([numbers >> 16, numbers >> 8 & 255, numbers & 255], axis=1)
        context.log(f"The image has {len(found):,} colours")
        if len(found) > colours:
            coarse, coarse_counts = _fewer(found, counts)
            table = np.rint(median_cut(coarse, coarse_counts, colours))
            table = np.unique(table, axis=0)
            _, nearest = cKDTree(table).query(found)
        else:
            table, nearest = found, np.arange(len(found))
        context.progress(0.5)
        layout = dataclasses.replace(
            CLASSES,
            colormap={
                number: (*map(int, colour), 255)
                for number, colour in enumerate(table.tolist(), 1)
            },
        )

        def part(window: Window) -> tuple[Cells, Cells]:
            values, valid = packed(window)
            where = np.searchsorted(numbers, values).clip(0, len(numbers) - 1)
            return (nearest[where] + 1).astype(np.uint8), valid

        return write(
            Workspace.of(context),
            context,
            reader.grid,
            layout,
            part,
            name=named(raster, "palette"),
            size=size,
            start=0.5,
        )


def _fewer(colours: Cells, counts: Cells) -> tuple[Cells, Cells]:
    """Combine colours that nobody can tell apart, if there are very many."""
    if len(colours) <= 50_000:
        return colours.astype(np.float64), counts
    codes = (colours >> 3) @ np.array([1024, 32, 1])
    _, place = np.unique(codes, return_inverse=True)
    total = np.bincount(place, counts)
    mean = [np.bincount(place, counts * colours[:, band]) / total for band in range(3)]
    return np.stack(mean, axis=1), total
