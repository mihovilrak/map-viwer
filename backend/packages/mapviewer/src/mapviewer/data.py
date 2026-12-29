"""The data that tools exchange."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Literal

ID = "fid"
"""Column of every table with a whole number that identifies the row."""

GEOMETRY = "geom"
"""Column of layers with the geometry."""


@dataclasses.dataclass(slots=True, frozen=True)
class Table:
    """A table in the database.

    Attributes:
        table: Table name, in the schema of the workspace.
        name: Name for the user.
        layer_id: The stored layer it belongs to; ``None`` for results.
        fids: Only these rows are used; ``None`` for all.
    """

    table: str
    name: str = ""
    layer_id: str | None = None
    fids: tuple[int, ...] | None = None


@dataclasses.dataclass(slots=True, frozen=True)
class Vector(Table):
    """A table with geometries in the column ``geom``.

    Attributes:
        srid: Coordinate system of the geometries.
        geom_type: Type of the column, such as ``MultiPolygon``, or
            ``Geometry`` if types are mixed.
    """

    srid: int = 0
    geom_type: str = "Geometry"


@dataclasses.dataclass(slots=True, frozen=True)
class Selection:
    """Features to select on the map; nothing is stored.

    Attributes:
        layer_id: The layer; ``None`` if the input was not a stored layer.
        fids: The features.
    """

    layer_id: str | None
    fids: list[int]


@dataclasses.dataclass(slots=True, frozen=True)
class Raster:
    """A raster file.

    Attributes:
        path: Where it is.
        name: Name for the user.
        layer_id: The stored layer it belongs to; ``None`` for results.
    """

    path: Path
    name: str = ""
    layer_id: str | None = None


@dataclasses.dataclass(slots=True, frozen=True)
class File:
    """Any other file, uploaded or made by a tool."""

    path: Path
    name: str = ""


@dataclasses.dataclass(slots=True, frozen=True)
class ReportTable:
    """A small table in a report."""

    title: str
    columns: list[str]
    rows: list[list[Any]]


@dataclasses.dataclass(slots=True, frozen=True)
class ReportChart:
    """A chart in a report.

    Attributes:
        title: Heading.
        kind: ``bar`` and ``line`` use ``x`` as labels; ``scatter`` as numbers.
        x: Labels or numbers.
        series: Values by name, each as long as ``x``.
    """

    title: str
    kind: Literal["bar", "line", "scatter"]
    x: list[Any]
    series: dict[str, list[float | None]]


@dataclasses.dataclass(slots=True, frozen=True)
class Report:
    """A result to read: values, small tables and charts."""

    values: dict[str, Any] = dataclasses.field(default_factory=dict)
    tables: list[ReportTable] = dataclasses.field(default_factory=list)
    charts: list[ReportChart] = dataclasses.field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return the report as JSON data."""
        return dataclasses.asdict(self)


def unique_name(name: str, taken: set[str]) -> str:
    """Return a column name that is not taken and not too long."""
    base = name
    number = 1
    name = _shorten(base, 63)
    while name in taken:
        number += 1
        suffix = f"_{number}"
        name = _shorten(base, 63 - len(suffix)) + suffix
    return name


def _shorten(name: str, size: int) -> str:
    return name.encode()[:size].decode(errors="ignore")
