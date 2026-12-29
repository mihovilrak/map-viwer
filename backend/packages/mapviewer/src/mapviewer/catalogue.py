"""The list of planned tools; which of them can run is in ``mapviewer.tools``."""

from __future__ import annotations

import csv
import dataclasses
import functools
import importlib.resources
import io


@dataclasses.dataclass(slots=True, frozen=True)
class CatalogueEntry:
    """A tool in the list.

    Attributes:
        id: Stable identifier.
        name: Name for the user.
        category: First level of the tree.
        group: Second level of the tree.
        engine: Library or program that does the work.
        functions: Main functions, statements or programs.
        inputs: Kinds of data; ``+`` at the end means one or more.
        output: Kind of data; ``+`` at the end means several.
        delivery: What can be done with the result.
        stage: 1 (essential), 2 (regular) or 3 (specialist).
        description: One line for the user.
    """

    id: str
    name: str
    category: str
    group: str
    engine: str
    functions: tuple[str, ...]
    inputs: tuple[str, ...]
    output: str
    delivery: tuple[str, ...]
    stage: int
    description: str


@functools.cache
def catalogue() -> tuple[CatalogueEntry, ...]:
    """Return all tools, in the order of the tree."""
    file = importlib.resources.files("mapviewer") / "catalogue.csv"
    text = file.read_text(encoding="utf-8")
    return tuple(
        CatalogueEntry(
            id=row["id"],
            name=row["name"],
            category=row["category"],
            group=row["group"],
            engine=row["engine"],
            functions=tuple(row["functions"].split("|")),
            inputs=() if row["inputs"] == "none" else tuple(row["inputs"].split("|")),
            output=row["output"],
            delivery=tuple(row["delivery"].split("|")),
            stage=int(row["stage"]),
            description=row["description"],
        )
        for row in csv.DictReader(io.StringIO(text), strict=True)
    )
