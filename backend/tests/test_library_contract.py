"""Integration: rules that every tool has to follow, checked for all of them.

The tests run every registered tool, so a new tool is covered without a change here. If
it needs special data or settings, ``tool_inputs.py`` says where to add them.

A tool may give a valid result or raise a ``ToolError`` that a user understands. These
tests do not know whether numbers are right; the other modules test that.

The tests marked ``slow`` take the longest: ``-m "not slow"`` leaves them out.
"""

from __future__ import annotations

import dataclasses
import decimal
import functools
import hashlib
import json
import math
import re
import traceback
import warnings
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import laspy
import numpy as np
import psycopg
import pytest
import rasterio
import rasterio.warp
import tool_inputs as inputs
from mapviewer import (
    File,
    Raster,
    Report,
    RunContext,
    Selection,
    Table,
    Tool,
    ToolError,
    Vector,
    library,
    tools,
)
from mapviewer.files import POINT_CLOUD_SUFFIXES
from mapviewer.library import _models
from mapviewer.postgis import Workspace
from mapviewer.tools import REQUIRED
from psycopg import sql
from psycopg_pool import ConnectionPool
from rasterio.crs import CRS  # ty: ignore[import-not-found]
from tool_inputs import Data, Source
from web_server import serve

pytestmark = pytest.mark.integration
library.load()

TOOLS = [pytest.param(tool, id=tool.id) for tool in tools.values()]
WITH_SETTINGS = [
    pytest.param(tool, id=tool.id) for tool in tools.values() if tool.params
]
WITH_LAYERS = [
    pytest.param(tool, id=tool.id)
    for tool in tools.values()
    if any(p.type in ("vector", "table") for p in tool.inputs)
]
WITH_RASTERS = [
    pytest.param(tool, id=tool.id)
    for tool in tools.values()
    if any(p.type == "raster" for p in tool.inputs)
]
WITH_CLOUDS = [
    pytest.param(tool, id=tool.id)
    for tool in tools.values()
    if any(p.type == "point_cloud" for p in tool.inputs)
]
MOVING = {
    "assign_vector_projection": "the coordinates get another meaning",
    "assign_raster_projection": "the coordinates get another meaning",
    "swap_x_and_y": "that is what it does",
    "geometry_from_wkt_column": "the shapes come from a field",
    "geometry_from_wkb_column": "the shapes come from a field",
    "project_points": "that is what it does",
}
"""Tools whose result may be far from their input, and why."""
RAW = re.compile(
    r"Traceback|psycopg|rasterio|numpy|\bST_\w+|lwgeom|"
    r"^GDAL|\bEPSG:0\b|object at 0x|TopologyException",
    re.IGNORECASE,
)
"""Text that tells a user nothing."""


@dataclasses.dataclass
class Outcome:
    """What a run of a tool gave."""

    outputs: dict[str, Any] = dataclasses.field(default_factory=dict)
    error: str = ""
    problems: list[str] = dataclasses.field(default_factory=list)
    missing: bool = False
    """PostGIS is too old for this tool."""

    @property
    def worked(self) -> bool:
        return not self.error and not self.problems


@dataclasses.dataclass
class Rows:
    """Content of a table."""

    names: list[str]
    rows: list[tuple[Any, ...]]

    def column(self, name: str) -> list[Any]:
        place = self.names.index(name)
        return [row[place] for row in self.rows]


# --- setting up


@pytest.fixture(scope="module")
def pool(postgis_url: str) -> Iterator[ConnectionPool]:
    """Connections that do not wait for the disk, which halves the time."""
    options = {"options": "-c synchronous_commit=off -c jit=off"}
    with ConnectionPool(postgis_url, min_size=1, max_size=4, kwargs=options) as pool:
        yield pool


@pytest.fixture(scope="module")
def data(pool: ConnectionPool, tmp_path_factory: Any) -> Iterator[Data]:
    """The test data; see ``tool_inputs.py``."""
    folder = tmp_path_factory.mktemp("sources")
    made = tmp_path_factory.mktemp("derived")
    ws = Workspace(pool, made)
    with serve() as site:
        yield Data(ws, folder, site)
    ws.cleanup()


class Lab:
    """Runs a tool and checks what every tool has to respect."""

    def __init__(self, data: Data, workspace: Workspace, folder: Path) -> None:
        self.data = data
        self.ws = workspace
        self.folder = folder
        self.problems: list[str] = []
        self.used: dict[str, Any] = {}
        self.keeps_nan = False
        """The input has NaN and infinity, which may be copied to the result."""

    # --- running

    def run(
        self, tool: Tool, given: Mapping[str, Any], settings: Mapping[str, Any]
    ) -> Outcome:
        """Run a tool; anything but a result or a readable error is a problem."""
        for value in given.values():
            for part in value if isinstance(value, list) else [value]:
                self._remember(part)
        context = RunContext(resources={"workspace": self.ws})
        outcome = Outcome()
        settings = dict(settings)
        if str(settings.get("url", "")).startswith("/"):
            settings["url"] = self.data.site.url(settings["url"])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                warnings.simplefilter("error", UserWarning)
                outcome.outputs = tool.run(given, settings, context)
        except ToolError as exc:
            outcome.error = str(exc)
            outcome.missing = any(
                text in outcome.error
                for text in ("in the database; it has", "This server cannot write")
            )
            self._check_error(exc, outcome)
        except Exception as exc:
            outcome.error = f"{type(exc).__name__}: {exc}"
            place = [
                f"{Path(f.filename).name}:{f.lineno}"
                for f in traceback.extract_tb(exc.__traceback__)
                if "/mapviewer/" in f.filename
            ]
            outcome.problems.append(f"{outcome.error[:300]} in {' '.join(place[-3:])}")
        for port in tool.outputs:
            if port.name in outcome.outputs:
                value = outcome.outputs[port.name]
                if port.many != isinstance(value, list | tuple):
                    outcome.problems.append(f"{port.name} is not what was promised")
                for part in value if isinstance(value, list | tuple) else [value]:
                    kind = port.type
                    if port.follows and isinstance(given[port.follows], Vector):
                        kind = "vector"
                    outcome.problems += self.check(kind, part)
        return outcome

    def _remember(self, value: Any) -> None:
        if isinstance(value, Table) and value.table not in self.used:
            self.used[value.table] = self._fingerprint(value)
        elif isinstance(value, Raster | File) and str(value.path) not in self.used:
            self.used[str(value.path)] = self._fingerprint(value)

    def _fingerprint(self, value: Any) -> str:
        if not isinstance(value, Table):
            return hashlib.sha256(value.path.read_bytes()).hexdigest()
        query = sql.SQL(
            "SELECT md5(string_agg(t::text, '|' ORDER BY fid)) FROM {} AS t"
        ).format(sql.Identifier(self.ws.schema, value.table))
        with self.ws.connection() as conn:
            return str(conn.execute(query).fetchone())

    def _check_error(self, exc: ToolError, outcome: Outcome) -> None:
        text, cause = str(exc), exc.__cause__
        if isinstance(cause, psycopg.errors.UndefinedFunction):
            name = re.search(r"function (?:\w+\.)?(\w+)\(", text)
            if name and not self._exists(name[1]):
                outcome.missing = True
                return
        raw = cause.diag.message_primary if isinstance(cause, psycopg.Error) else ""
        if isinstance(cause, psycopg.Error) and (raw or str(cause)) in text:
            outcome.problems.append(f"message of the database: {text[:300]}")
        elif not text.strip() or RAW.search(text) or "\n" in text:
            outcome.problems.append(f"message that a user cannot read: {text[:300]}")

    @functools.cache  # noqa: B019 - lives as long as a test
    def _exists(self, function: str) -> bool:
        with self.ws.connection() as conn:
            query = "SELECT 1 FROM pg_proc WHERE proname = %s LIMIT 1"
            return conn.execute(query, (function,)).fetchone() is not None

    # --- results

    def rows(self, data: Table) -> Rows:
        """Read a table; geometries as binary text."""
        with self.ws.connection() as conn:
            cursor = conn.execute(
                sql.SQL("SELECT * FROM {} ORDER BY fid LIMIT 3000").format(
                    self.ws.relation(data)
                )
            )
            return Rows([c.name for c in cursor.description or []], cursor.fetchall())

    def check(self, kind: str, value: Any) -> list[str]:
        """Return what is wrong with a result."""
        wanted = {
            "vector": Vector,
            "table": Table,
            "model": File,
            "raster": Raster,
            "file": File,
            "point_cloud": File,
            "report": Report,
            "selection": Selection,
        }[kind]
        if not isinstance(value, wanted):
            return [f"{type(value).__name__} instead of a {kind}"]
        match value:
            case Table():
                return self._check_table(value)
            case Raster():
                return self._check_raster(value)
            case File():
                inside = value.path.is_relative_to(self.ws.directory)
                good = inside and value.path.is_file() and value.path.stat().st_size
                if not good:
                    return ["no file, or in the wrong place"]
                return self._check_cloud(value) if kind == "point_cloud" else []
            case Report():
                return _check_report(value)
            case _:
                fids = value.fids
                return [] if len(set(fids)) == len(fids) else ["ids are repeated"]

    def _check_table(self, data: Table) -> list[str]:
        problems = []
        try:
            content = self.rows(data)
        except ToolError as exc:
            return [f"the result cannot be read: {exc}"]
        if "fid" not in content.names:
            return ["the result has no fid"]
        fids = content.column("fid")
        if len(set(fids)) != len(fids) or None in fids:
            problems.append("fid is not unique")
        if len(set(content.names)) != len(content.names):
            problems.append("two fields have the same name")
        for name in content.names:
            values = content.column(name)
            if name == "geom" or not any(map(_not_a_number, values)):
                continue
            if not (self.keeps_nan and _is_copy(name, values)):
                problems.append(f'NaN or infinity in "{name}"')
        if ("geom" in content.names) != isinstance(data, Vector):
            problems.append("geometries in a plain table, or none in a layer")
        elif isinstance(data, Vector):
            problems += self._check_shapes(data)
        return problems

    def _check_shapes(self, layer: Vector) -> list[str]:
        table = sql.Identifier(self.ws.schema, layer.table)
        with self.ws.connection() as conn:
            row = conn.execute(
                sql.SQL(
                    "SELECT array_agg(DISTINCT ST_SRID(geom)), count(*) FILTER"
                    " (WHERE ST_AsText(geom) ~* 'nan|inf') FROM {}"
                ).format(table)
            ).fetchone()
            column = conn.execute(
                "SELECT type, srid FROM geometry_columns"
                " WHERE f_table_schema = %s AND f_table_name = %s",
                (self.ws.schema, layer.table),
            ).fetchone()
        assert row is not None
        problems = []
        if set(row[0] or []) - {layer.srid, None}:
            problems.append(f"coordinate systems {row[0]} instead of {layer.srid}")
        if row[1]:
            problems.append("a geometry has NaN or infinity as coordinate")
        if column is None:
            return [*problems, "the geometry column has no type"]
        type_, srid = column
        if srid != layer.srid or type_.rstrip("ZM") != layer.geom_type.upper():
            problems.append(f"{layer.geom_type} {layer.srid}, but stored as {column}")
        return problems

    def _check_raster(self, raster: Raster) -> list[str]:
        with rasterio.open(raster.path) as file:
            if file.crs is None:
                return ["the raster has no coordinate system"]
            cells = file.read(masked=True)
        if self.keeps_nan:
            return []
        if cells.dtype.kind == "f" and np.isinf(cells.compressed()).any():
            return ["infinite values in the raster"]
        return []

    def _check_cloud(self, file: File) -> list[str]:
        if file.path.suffix == ".csv":
            return []
        points = laspy.read(file.path)
        problems = []
        if file.path.suffix != Path(file.name).suffix:
            problems.append("the name has another ending than the file")
        if points.header.point_count != len(points):
            problems.append("the header has another number of points")
        for axis, low, high in zip(
            "xyz", points.header.mins, points.header.maxs, strict=True
        ):
            values = np.asarray(points[axis])
            if len(values) and (values.min(), values.max()) != (low, high):
                problems.append(f"the header has another extent of {axis}")
        return problems

    def box(self, value: Any) -> tuple[float, float, float, float] | None:
        """Return the extent of a layer or raster in degrees."""
        if isinstance(value, Raster):
            with rasterio.open(value.path) as file:
                return rasterio.warp.transform_bounds(
                    file.crs, CRS.from_epsg(4326), *file.bounds
                )
        query = sql.SQL(
            "SELECT ST_XMin(e), ST_YMin(e), ST_XMax(e), ST_YMax(e) FROM (SELECT"
            " ST_Extent(ST_Transform(geom, 4326)) AS e FROM {}) AS s"
        ).format(self.ws.relation(value))
        with self.ws.connection() as conn:
            row = conn.execute(query).fetchone()
        return None if row is None or row[0] is None else row

    # --- collecting

    def note(self, label: str, outcome: Outcome) -> None:
        """Keep the problems of a run for the end of the test."""
        self.problems += [f"{label}: {text}" for text in outcome.problems]

    def finish(self, tool: Tool) -> None:
        """Fail if there was a problem, or if something was changed or left behind."""
        for key, value in self.used.items():
            data = Table(key) if key.startswith("vec_") else File(Path(key))
            if self._fingerprint(data) != value:
                self.problems.append(f"an input was changed: {key}")
        if self.problems:
            pytest.fail(f"{tool.id}:\n  " + "\n  ".join(self.problems), pytrace=False)


def _is_copy(name: str, values: list[Any]) -> bool:
    """Whether a field with NaN comes from a layer with extreme values."""
    number = decimal.Decimal("9999999999.99")
    return re.sub(r"_\d+$", "", name) in HAVE_NAN or bool(
        {1e308, -1e308, 5e-324, number} & set(values)
    )


def _not_a_number(value: Any) -> bool:
    if isinstance(value, list):
        return any(map(_not_a_number, value))
    if isinstance(value, decimal.Decimal):
        return not value.is_finite()
    return isinstance(value, float) and not math.isfinite(value)


def _check_report(report: Report) -> list[str]:
    problems = []

    def look(value: Any, place: str) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                look(item, f"{place} {key}")
        elif isinstance(value, list | tuple):
            for item in value:
                look(item, place)
        elif _not_a_number(value) or (
            isinstance(value, np.floating) and not np.isfinite(value)
        ):
            problems.append(f"NaN or infinity in the report:{place}")

    look(report.to_dict(), "")
    json.dumps(report.to_dict(), default=str)
    for table in report.tables:
        if any(len(row) != len(table.columns) for row in table.rows):
            problems.append(f"rows of another length in {table.title}")
    for chart in report.charts:
        if any(len(s) != len(chart.x) for s in chart.series.values()):
            problems.append(f"series of another length in {chart.title}")
    return problems


@pytest.fixture
def lab(
    data: Data, pool: ConnectionPool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Lab]:
    """A lab with a folder of its own; afterwards nothing may be left."""
    folder, temporary = tmp_path / "run", tmp_path / "temporary"
    folder.mkdir()
    temporary.mkdir()
    monkeypatch.setenv("TMPDIR", str(temporary))
    monkeypatch.chdir(temporary)
    # Two models must not differ only because the second was trained a second later.
    monkeypatch.setattr(_models, "now", lambda: "2026-05-01T10:20:30+00:00")
    ws = Workspace(pool, folder, timeout=30, web=data.site.rules())
    before = {path.name for path in data.folder.iterdir()}
    yield Lab(data, ws, folder)
    ws.cleanup()
    assert not list(temporary.iterdir()), "temporary files were left behind"
    names = {
        Path(value.path).name for key, value in data.made.items() if _is_file(value)
    }
    left = {path.name for path in data.folder.iterdir()} - before - names
    assert not left, "files were left next to the input"
    with pool.connection() as conn:
        found = conn.execute(
            "SELECT c.relname FROM pg_class AS c WHERE c.relkind IN ('r', 'v')"
            " AND (c.relnamespace = %s::regnamespace OR c.relpersistence = 't')",
            (ws.schema,),
        ).fetchall()
    ours = _BEFORE | set(data.ws._tables)
    assert not {name for (name,) in found} - ours, "tables were left behind"


def _is_file(value: Any) -> bool:
    return isinstance(value, Raster | File)


_BEFORE: set[str] = set()
"""Tables that were in the database before the tests."""


@pytest.fixture(scope="module", autouse=True)
def tables_before(pool: ConnectionPool) -> None:
    """Remember tables of others in the same database."""
    with pool.connection() as conn:
        found = conn.execute(
            "SELECT c.relname FROM pg_class AS c WHERE c.relkind IN ('r', 'v')"
            " AND (c.relnamespace = 'layer_data'::regnamespace"
            " OR c.relpersistence = 't')"
        ).fetchall()
    _BEFORE.update(name for (name,) in found)


# --- ordinary use


_KINDS: dict[str, str] = {}


def kind_for(lab: Lab, tool: Tool) -> str:
    """Return the kind of layer that suits the first input of a tool."""
    if tool.id not in _KINDS:
        settings = settings_of(tool)
        errors = []
        first = tool.inputs[0] if tool.inputs else None
        kinds = inputs.KINDS if first and first.type == "vector" else ("polygons",)
        for kind in kinds:
            outcome = lab.run(tool, given_to(lab.data, tool, kind), settings)
            if outcome.worked and (_amount(lab, outcome) or tool.id in NO_ROWS):
                _KINDS[tool.id] = kind
                break
            if outcome.missing:
                pytest.skip(f"PostGIS is too old: {outcome.error}")
            errors.append(f"{kind}: {outcome.error or outcome.problems or 'no rows'}")
        else:
            text = "\n  ".join(errors)
            pytest.fail(
                f"{tool.id} does not run with the ordinary test data. Repair it, or"
                " give it other settings or data in SETTINGS or INPUTS of"
                f" tests/tool_inputs.py:\n  {text}",
                pytrace=False,
            )
    return _KINDS[tool.id]


NO_ROWS = ("truncate_layer",)
"""Tools that never have rows in their result."""


def _amount(lab: Lab, outcome: Outcome) -> int:
    """Return how many rows there are in the results; 1 for others."""
    count = 0
    for value in outcome.outputs.values():
        for part in value if isinstance(value, list) else [value]:
            match part:
                case Table():
                    count += len(lab.rows(part).rows)
                case Selection():
                    count += len(part.fids)
                case _:
                    count += 1
    return count


def settings_of(tool: Tool, *, odd: bool = False) -> dict[str, Any]:
    """Return settings with the names of the fields filled in."""
    try:
        raw = inputs.settings_for(tool)
    except KeyError as exc:
        pytest.fail(f"{tool.id} cannot run in this test: {exc.args[0]}", pytrace=False)
    names = inputs.field_names(odd)
    return {key: inputs.filled(value, names) for key, value in raw.items()}


def given_to(
    data: Data,
    tool: Tool,
    kind: str,
    changed: Mapping[str, str] | None = None,
    extra: Sequence[str] = (),
    *,
    odd: bool = False,
) -> dict[str, Any]:
    """Return the inputs of a tool.

    Args:
        data: The test data.
        tool: The tool.
        kind: Kind of layer for the first input.
        changed: Variant of the data by input.
        extra: More text fields for all layers and tables.
        odd: Give the fields odd names.
    """
    try:
        sources = inputs.sources_for(tool, kind)
    except KeyError as exc:
        pytest.fail(f"{tool.id} cannot run in this test: {exc.args[0]}", pytrace=False)
    given = {}
    for number, port in enumerate(tool.inputs):
        source = sources[port.name]
        if changed and port.name in changed:
            source = Source(source.kind, changed[port.name])
        given[port.name] = data.get(port, source, extra, number, odd=odd)
    return given


@pytest.mark.parametrize("tool", TOOLS)
def test_ordinary_use(tool: Tool, lab: Lab) -> None:
    """The tool runs, gives the same result twice, and the result is at its place."""
    kind = kind_for(lab, tool)
    settings = settings_of(tool)
    given = given_to(lab.data, tool, kind)
    first, second = (lab.run(tool, given, settings) for _ in range(2))
    lab.note("first run", first)
    lab.note("second run", second)
    if tool.id not in RANDOM and not _same(lab, first, second):
        lab.problems.append("the second run gives another result")
    layers = [v for v in given.values() if isinstance(v, Vector | Raster)]
    many = [
        v[0]
        for v in given.values()
        if isinstance(v, list) and isinstance(v[0], Vector | Raster)
    ]
    if (layers or many) and tool.id not in MOVING:
        source = lab.box((layers or many)[0])
        for value in first.outputs.values():
            for part in value if isinstance(value, list) else [value]:
                if isinstance(part, Vector | Raster):
                    box = lab.box(part)
                    if source and box and not _near(source, box):
                        lab.problems.append(f"the result is at {box}, not {source}")
                    if tool.id in KEEPS_SYSTEM and part.srid != layers[0].srid:
                        lab.problems.append("the result has another system")
    lab.finish(tool)


RANDOM = ("add_unique_id_field",)
"""Tools without a seed that give another result every time."""
KEEPS_CELLS = ("assign_raster_projection", "compress_raster", "build_overviews")
"""Tools that copy a raster as it is, so that infinite values stay in it."""
KEEPS_SYSTEM = {
    tool.id
    for tool in tools.values()
    if tool.inputs
    and tool.inputs[0].type == "vector"
    and not tool.inputs[0].many
    and tool.outputs[0].type == "vector"
    and not any("crs" in p.name for p in tool.params)
    and tool.id not in ("geodesic_line",)
}


def _near(one: Sequence[float], other: Sequence[float], margin: float = 0.05) -> bool:
    return (
        one[0] - margin <= other[2]
        and other[0] <= one[2] + margin
        and one[1] - margin <= other[3]
        and other[1] <= one[3] + margin
        and other[2] - other[0] < one[2] - one[0] + 1
    )


def _content(lab: Lab, value: Any, files: bool) -> Any:
    """Return a result as something that can be compared.

    Files can have the time in them, so their content is only read if this is wanted.
    """
    match value:
        case list() | tuple():
            return [_content(lab, part, files) for part in value]
        case Table():
            rows = lab.rows(value)
            types = [column.type for column in lab.ws.columns(value)]
            return value.name, rows.names, types, repr(rows.rows)
        case Raster():
            with rasterio.open(value.path) as file:
                return str(file.profile), file.read().tobytes()
        case File():
            files = files or value.path.suffix in POINT_CLOUD_SUFFIXES
            return value.name, value.path.read_bytes() if files else None
        case _:
            return repr(value)


def _same(lab: Lab, one: Outcome, other: Outcome, *, files: bool = False) -> bool:
    return one.error == other.error and (
        one.outputs.keys() == other.outputs.keys()
        and all(
            _content(lab, value, files) == _content(lab, other.outputs[name], files)
            for name, value in one.outputs.items()
        )
    )


@pytest.mark.parametrize("tool", TOOLS)
def test_texts_and_defaults(tool: Tool) -> None:
    """The dialog can explain the tool, and its defaults are allowed values."""
    assert len(tool.help) > 20, "the function needs a docstring"
    for port in tool.inputs:
        assert port.help, f"the input {port.name} needs a help text"
    for param in tool.params:
        assert param.help, f"the setting {param.name} needs a help text"
        if param.default is not REQUIRED:
            assert param.check(param.default) == param.default, param.name
        assert (param.kind == "choice") == bool(param.choices), param.name
        assert len(set(param.choices)) == len(param.choices), param.name
    json.dumps(tool.describe())


# --- difficult data

HARMLESS = ("z", "m", "zm", "degrees")
"""Layers that a tool has to work with, if it works with ordinary ones."""
REFUSED = {
    ("geometry_by_expression", "degrees"): "the new coordinates are not degrees",
<<<<<<< HEAD
    ("wrap_around_x", "degrees"): "the settings are in the units of the layer",
    ("fit_coordinates_to_control_points", "degrees"): "degrees cannot be rotated",
    ("3d_convex_hull", "m"): "the layer has no heights",
=======
    **{
        (tool, "m"): "the layer has no heights"
        for tool in (
            *("3d_convex_hull", "3d_union", "3d_intersection", "3d_difference"),
        )
    },
>>>>>>> wt-terrain
}
"""Harmless layers that a tool refuses all the same, and why."""
HAVE_NAN = {
    key
    for key, (type_, _) in inputs.COLUMNS.items()
    if any(map(_not_a_number, inputs.EXTREMES[type_])) or type_.startswith("num")
}
"""Fields of the layers with extreme values that have NaN or infinity."""


@pytest.mark.slow
@pytest.mark.parametrize("tool", WITH_LAYERS)
def test_difficult_layers(tool: Tool, lab: Lab) -> None:
    """Empty and broken layers, odd values and odd names do not confuse the tool."""
    kind = kind_for(lab, tool)
    for port in tool.inputs:
        if port.type not in ("vector", "table"):
            continue
        variants = inputs.TABLE_VARIANTS
        if port.type == "vector":
            first = port is tool.inputs[0]
            variants = inputs.VARIANTS if first else inputs.SECOND_VARIANTS
        for variant in variants:
            changed = {port.name: variant}
            lab.keeps_nan = variant == "extreme values"
            outcome = lab.run(
                tool,
                given_to(lab.data, tool, kind, changed),
                settings_of(tool),
            )
            if outcome.error and not outcome.problems and variant in HARMLESS:
                prepared = inputs.sources_for(tool)[port.name].variant
                if not prepared and (tool.id, variant) not in REFUSED:
                    outcome.problems.append(f"fails: {outcome.error}")
            lab.note(f"{port.name}, {variant}", outcome)
    lab.finish(tool)


@pytest.mark.parametrize("tool", WITH_LAYERS)
def test_odd_names(tool: Tool, lab: Lab) -> None:
    """Quotes, commas, percent signs and accents in field names work everywhere."""
    given = given_to(lab.data, tool, kind_for(lab, tool), odd=True)
    outcome = lab.run(tool, given, settings_of(tool, odd=True))
    if outcome.error and not outcome.problems:
        outcome.problems.append(f"fails: {outcome.error}")
    lab.note("odd names", outcome)
    lab.finish(tool)


OWN_NAMES = {
    "copy_field": "overwrites the field, as its help says",
    "field_calculator": "overwrites the field, as its help says",
    "extract_date_parts": "has a setting for the start of the names",
    "split_text_to_fields": "has a setting for the start of the names",
    "rename_fields": "the user chooses the names",
    "transpose": "the fields of the input become rows",
    "compare_tables": "lists the changed values of each field",
}
"""Tools for which fields that exist already mean something else, and why."""


@pytest.mark.parametrize("tool", WITH_LAYERS)
def test_names_that_are_taken(tool: Tool, lab: Lab) -> None:
    """A field with the name of a new one is kept, and the new one gets another."""
    kind = kind_for(lab, tool)
    settings = settings_of(tool)
    given = given_to(lab.data, tool, kind)
    plain = lab.run(tool, given, settings)
    value = next(iter(plain.outputs.values()), None)
    if not isinstance(value, Table) or tool.id in OWN_NAMES:
        return
    before = lab.rows(value)
    port = tool.inputs[0]
    if port.type not in ("vector", "table"):
        return
    source = given[port.name][0] if port.many else given[port.name]
    old = {"fid", "geom", *lab.rows(source).names}
    added = [name for name in before.names if name not in old]
    typed = {v for p in tool.params if (v := settings.get(p.name, p.default)) in added}
    if not added:
        return
    outcome = lab.run(tool, given_to(lab.data, tool, kind, extra=added), settings)
    if outcome.error:
        # The user can choose another name if there is a setting for it.
        if not typed or not any(name in outcome.error for name in typed):
            outcome.problems.append(outcome.error)
    else:
        after = lab.rows(next(iter(outcome.outputs.values())))
        contents = [repr(after.column(name)) for name in after.names]
        for name in added:
            if repr(before.column(name)) not in contents:
                outcome.problems.append(f'the new field "{name}" is lost')
        if "name" in before.names and "csv" in before.names:
            for name in added:
                if name not in after.names or not set(after.column(name)) <= {
                    *("keep", None),
                }:
                    outcome.problems.append(f'the old field "{name}" is lost')
    lab.note(f"with the fields {', '.join(added)}", outcome)
    lab.finish(tool)


@pytest.mark.parametrize("tool", WITH_LAYERS)
def test_selected_features_only(tool: Tool, lab: Lab) -> None:
    """Features that are not selected do not have any influence."""
    kind = kind_for(lab, tool)
    settings = settings_of(tool)
    chosen = (2, 3, 4, 7)
    whole = given_to(lab.data, tool, kind)
    part, copy = dict(whole), dict(whole)
    for name, value in whole.items():
        if isinstance(value, Vector) or (
            isinstance(value, list) and isinstance(value[0], Vector)
        ):
            values = value if isinstance(value, list) else [value]
            selected = [dataclasses.replace(v, fids=chosen) for v in values]
            stored = [_only(lab, v, chosen) for v in values]
            many = isinstance(value, list)
            part[name] = selected if many else selected[0]
            copy[name] = stored if many else stored[0]
    if part == whole:
        return
    one, other = lab.run(tool, part, settings), lab.run(tool, copy, settings)
    lab.note("selected features", one)
    unselected = other.error == "Select features first"
    if tool.id not in SEES_ALL and not unselected and not _same(lab, one, other):
        lab.problems.append(
            "features that are not selected change the result:"
            f" {one.error or 'a result'}, {other.error or 'a result'}"
        )
    lab.finish(tool)


SEES_ALL = {
    "delete_selected_features": "removes them from the whole layer",
    "invert_selection": "finds the others in the whole layer",
}
"""Tools for which features that are not selected matter, and why."""


def _only(lab: Lab, layer: Vector, fids: tuple[int, ...]) -> Vector:
    """Return a stored copy of a layer with some of its features."""
    names = sql.SQL("SELECT * FROM {}").format(
        lab.ws.relation(dataclasses.replace(layer, fids=fids))
    )
    copy = lab.ws.create_vector(
        names, srid=layer.srid, name=layer.name, keep_empty=True
    )
    if copy.geom_type != layer.geom_type:
        copy = dataclasses.replace(copy, geom_type=layer.geom_type)
    return copy


@pytest.mark.parametrize("tool", WITH_RASTERS)
def test_difficult_rasters(tool: Tool, lab: Lab) -> None:
    """Rasters of all types and sizes, with and without empty cells."""
    kind = kind_for(lab, tool)
    settings = settings_of(tool)
    for port in tool.inputs:
        if port.type != "raster":
            continue
        for variant in inputs.RASTER_VARIANTS:
            try:
                given = given_to(lab.data, tool, kind, {port.name: variant})
            except ToolError:
                continue  # one of the tools that prepare the data refuses it
            lab.keeps_nan = variant == "infinite" and tool.id in KEEPS_CELLS
            lab.note(f"{port.name}, {variant}", lab.run(tool, given, settings))
        if INPUT_FROM_TOOL.get(port.name):
            given = given_to(lab.data, tool, kind)
            given[port.name] = lab.data.raster("heights")
            lab.note(f"{port.name}, heights", lab.run(tool, given, settings))
    lab.finish(tool)


CLOUDS_REFUSED = {
    (tool, "degrees"): "moves the points by metres"
    for tool in (
        *("transform_point_cloud", "align_point_clouds_icp", "align_point_clouds_cpd"),
    )
}
"""Harmless point clouds that a tool refuses all the same, and why."""


@pytest.mark.parametrize("tool", WITH_CLOUDS)
def test_difficult_point_clouds(tool: Tool, lab: Lab) -> None:
    """Clouds with few points, other units, old formats and damage."""
    kind = kind_for(lab, tool)
    settings = settings_of(tool)
    for port in tool.inputs:
        if port.type != "point_cloud":
            continue
        for variant in inputs.CLOUD_VARIANTS:
            given = given_to(lab.data, tool, kind, {port.name: variant})
            outcome = lab.run(tool, given, settings)
            # The cloud in feet is far from the other data.
            harmless = variant in ("degrees", "old format") or (
                variant == "feet" and len(tool.inputs) == 1
            )
            if (
                harmless
                and outcome.error
                and not outcome.problems
                and (tool.id, variant) not in CLOUDS_REFUSED
            ):
                outcome.problems.append(f"fails: {outcome.error}")
            if variant == "cut off" and not outcome.error:
                outcome.problems.append("a file without its end is used")
            lab.note(f"{port.name}, {variant}", outcome)
    lab.finish(tool)


INPUT_FROM_TOOL = {
    name: kind for name, kind in inputs.PORTS.items() if kind.startswith("@")
}


WITH_BANDS = [
    pytest.param(tool, param.name, id=f"{tool.id}-{param.name}")
    for tool in tools.values()
    for param in tool.params
    if param.name.endswith("band") and param.kind == "integer"
    if any(p.type == "raster" for p in tool.inputs)
]


@pytest.mark.parametrize(("tool", "setting"), WITH_BANDS)
def test_the_chosen_band_is_used(tool: Tool, setting: str, lab: Lab) -> None:
    """A band gives the same result, whether it is the first or the second one."""
    settings = settings_of(tool)
    if setting in settings or {tool.id, (tool.id, setting)} & set(
        inputs.BANDS_OF_AN_IMAGE
    ):
        return
    ports = [p for p in tool.inputs if p.type == "raster"]
    # "zone_band" is the band of "zones"; "band" is that of "raster", or of the first.
    word = "raster" if setting == "band" else setting.removesuffix("_band")
    named = [
        p
        for p in ports
        if p.name == word or (setting != "band" and p.name.startswith(word))
    ]
    port = (named or (ports if setting == "band" else [*ports[1:], *ports]))[0]
    given = given_to(lab.data, tool, kind_for(lab, tool))
    alone, second = (
        [lab.data.with_other_band(r, number=number) for r in given[port.name]]
        if port.many
        else lab.data.with_other_band(given[port.name], number=number)
        for number in (1, 2)
    )
    one = lab.run(tool, {**given, port.name: alone}, settings)
    other = lab.run(tool, {**given, port.name: second}, {**settings, setting: 2})
    lab.note("first band", one)
    lab.note("second band", other)
    if not _same(lab, one, other):
        lab.problems.append(f"another result: {one.error}, {other.error}")
    first = lab.run(tool, {**given, port.name: second}, settings)
    if one.worked and _same(lab, one, first):
        lab.problems.append("the band has no effect with the test data")
    lab.finish(tool)


# --- settings

HOSTILE = (
    *("", " ", "nothing like %s", "'\"", "a;b", "(((", "\0", "fid", "geom", "name"),
    *("ž" * 80, "1e999", "nan", "-1", "99999999999"),
)
"""Texts for settings of the kinds text and expression."""
SYSTEMS = (0, -1, 999_999, 4326, 3857, "nonsense", "EPSG:32633", "", "+proj=longlat")
EXTENTS = (
    (0.0, 0.0, 0.0, 0.0),
    (inputs.X, inputs.Y, inputs.X, inputs.Y),
    (-1e30, -1e30, 1e30, 1e30),
    (inputs.X, inputs.Y, inputs.X + 100.0, inputs.Y + 100.0),
    (16.0, 45.0, 16.001, 45.001),
    (170.0, 80.0, 200.0, 95.0),
)


SOMETIMES_USED = {
    ("fill_empty_values", "other_field"),
    ("fill_empty_values", "group_field"),
}
"""Fields that only matter with another choice than the usual one."""


def _numbers(tool: Tool, param: Any) -> Iterator[Any]:
    """Return the smallest and largest numbers, and some others that are allowed."""
    wanted = [param.minimum, param.maximum, 0, -1, 1, 1e15, 1e308]
    if param.kind == "integer":
        wanted = [param.minimum, param.maximum, 0, -1, 2**31, -(10**30)]
    limit = inputs.SLOW.get((tool.id, param.name))
    for value in dict.fromkeys(v for v in wanted if v is not None):
        if param.minimum is not None and value < param.minimum:
            continue
        if param.maximum is not None and value > param.maximum:
            continue
        if limit and value != param.minimum and not limit[0] <= value <= limit[1]:
            continue
        yield value


def _with(
    tool: Tool, name: str, value: Any, settings: Mapping[str, Any]
) -> dict[str, Any]:
    names = inputs.field_names()
    together = inputs.TOGETHER
    more = together.get((tool.id, name, value)) or together.get((None, name, value), {})
    return {
        **settings,
        name: value,
        **{k: inputs.filled(v, names) for k, v in more.items()},
    }


@pytest.mark.parametrize("tool", WITH_SETTINGS)
def test_choices(tool: Tool, lab: Lab) -> None:
    """Every choice and every optional field works, and each setting has an effect."""
    kind = kind_for(lab, tool)
    settings = settings_of(tool)
    given = given_to(lab.data, tool, kind)
    usual = lab.run(tool, given, settings)
    for param in tool.params:
        values: Sequence[Any] = ()
        if param.kind == "choice":
            values = param.choices
        elif param.kind == "boolean":
            values = (True, False)
        elif param.kind == "field":
            if param.default is REQUIRED:
                continue
            values = (inputs.filled(inputs.field_for(param), inputs.field_names()),)
        # There may be nothing else to choose.
        changes = all(settings.get(param.name, param.default) == v for v in values)
        for value in values:
            if settings.get(param.name, param.default) == value:
                continue
            outcome = lab.run(tool, given, _with(tool, param.name, value, settings))
            refused = (tool.id, param.name) in inputs.NEEDS_OTHER_DATA
            if outcome.error and not (outcome.missing or outcome.problems or refused):
                outcome.problems.append(f"fails: {outcome.error}")
            lab.note(f"{param.name} = {value}", outcome)
            changes = changes or not _same(lab, usual, outcome, files=True)
        if not changes and (tool.id, param.name) not in inputs.NO_EFFECT:
            lab.problems.append(f"{param.name} has no effect with the test data")
    lab.finish(tool)


@pytest.mark.parametrize("tool", WITH_LAYERS)
def test_degrees_give_the_same_measures(tool: Tool, lab: Lab) -> None:
    """Lengths, areas and counts do not depend on the coordinate system of a layer."""
    kind = kind_for(lab, tool)
    variants = {
        p.name: s.variant
        for p, s in zip(
            tool.inputs, inputs.sources_for(tool, kind).values(), strict=True
        )
    }
    layers = [p.name for p in tool.inputs if p.type == "vector"]
    if not layers or any(variants.values()) or tool.id in inputs.UNITS_OF_THE_LAYER:
        return
    settings = settings_of(tool)
    one, other = (
        lab.run(tool, given_to(lab.data, tool, kind, changed), settings)
        for changed in ({}, dict.fromkeys(layers, "degrees"))
    )
    lab.note("degrees", other)
    if not one.worked or not other.worked:
        lab.finish(tool)
        return
    for name, value in one.outputs.items():
        measured = [_measures(lab, v) for v in (value, other.outputs[name])]
        if measured[0].keys() != measured[1].keys():
            lab.problems.append(f"other rows: {sorted(measured[0])[:9]}")
            continue
        for key, numbers in measured[0].items():
            pairs = zip(sorted(numbers), sorted(measured[1][key]), strict=False)
            if len(numbers) != len(measured[1][key]):
                lab.problems.append(f"{key}: another number of values in degrees")
            elif wrong := [p for p in pairs if not _about(*p)]:
                x, y = wrong[0]
                lab.problems.append(f"{key}: {x} in metres, {y} in degrees")
    lab.finish(tool)


def _about(x: float, y: float) -> bool:
    """Whether two measures are the same, but for the scale of the projections."""
    return abs(x - y) <= 0.003 * max(abs(x), abs(y)) + 0.5


def _measures(lab: Lab, value: Any) -> dict[str, list[float]]:
    """Return the numbers in a result, and the size of its shapes in metres."""
    if isinstance(value, list):
        parts = [_measures(lab, part) for part in value]
        return {f"{i} {k}": v for i, p in enumerate(parts) for k, v in p.items()}
    if isinstance(value, Selection):
        return {"fids": list(value.fids)}
    found: dict[str, list[Any]] = {}
    if isinstance(value, Report):
        found["values"] = list(value.values.values())
        for table in value.tables:
            found[table.title] = [cell for row in table.rows for cell in row]
    if isinstance(value, Table):
        content = lab.rows(value)
        found = {
            name: content.column(name)
            for name in content.names
            if name != "geom" and re.sub(r"_\d+$", "", name) not in inputs.COLUMNS
        }
    if isinstance(value, Vector):
        query = sql.SQL(
            "SELECT ST_Area(g), ST_Length(g) FROM (SELECT"
            " ST_Transform(geom, {}) AS g FROM {} AS t) AS s LIMIT 3000"
        ).format(sql.Literal(inputs.SRID), lab.ws.relation(value))
        with lab.ws.connection() as conn:
            sizes = conn.execute(query).fetchall()
        for name, place in (("areas", 0), ("lengths", 1)):
            found[f"{name} of the shapes"] = [row[place] for row in sizes]
    return {
        name: [float(v) for v in values if isinstance(v, int | float | decimal.Decimal)]
        for name, values in found.items()
    }


@pytest.mark.slow
@pytest.mark.parametrize("tool", WITH_SETTINGS)
def test_extreme_settings(tool: Tool, lab: Lab) -> None:
    """Numbers at their limits and nonsense texts give a result or a clear message."""
    kind = kind_for(lab, tool)
    settings = settings_of(tool)
    given = given_to(lab.data, tool, kind)
    usual = lab.run(tool, given, settings)
    for param in tool.params:
        values: Sequence[Any] = ()
        match param.kind:
            case "number" | "integer":
                values = tuple(_numbers(tool, param))
            case "text" | "expression":
                values = HOSTILE if param.name != "url" else ("", "x", "/nothing")
            case "crs":
                values = SYSTEMS
            case "extent":
                values = EXTENTS
            case "field":
                values = ("no such field", "", "fid", "geom", "name", "list", "day")
        changes = not values
        for value in values:
            outcome = lab.run(tool, given, _with(tool, param.name, value, settings))
            lab.note(f"{param.name} = {str(value)[:30]!r}", outcome)
            changes = changes or not _same(lab, usual, outcome, files=True)
            if (
                value == "no such field"
                and param.kind == "field"
                and outcome.worked
                and (tool.id, param.name) not in SOMETIMES_USED
            ):
                lab.problems.append(f"{param.name}: a field that is not there is used")
        if not changes and (tool.id, param.name) not in inputs.NO_EFFECT:
            lab.problems.append(f"{param.name} has no effect with the test data")
    lab.finish(tool)
