"""Helpers for tools that work in PostGIS. Needs ``psycopg``.

Tools never write to the tables they read. They create a new table with
:meth:`Workspace.create_vector` or :meth:`Workspace.create_table`; whoever runs
the tool then stores it as a layer, replaces the input with it, or exports it.

Queries are always run with parameters, so ``%`` has a meaning in their text:

* values that come from the user are parameters, ``%(name)s``;
* column names go through :func:`mapviewer.expressions.identifier`, which doubles
  ``%``, and not through ``sql.Identifier``;
* ``sql.Literal`` is only for numbers and fixed text without ``%``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import re
import subprocess
import uuid
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, LiteralString

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from mapviewer.data import GEOMETRY, ID, Table, Vector, unique_name
from mapviewer.errors import ProgramError, ToolError
from mapviewer.ewkb import fill_unknown
from mapviewer.expressions import (
    Compiled,
    ExpressionError,
    ValueType,
    compile_condition,
    compile_value,
    identifier,
)
from mapviewer.files import GDAL_ENV, FileLimits, input_options, layer_argument
from mapviewer.text_tables import Check, TextTable, column_names, read_rows
from mapviewer.web import WebRules

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

    from mapviewer.context import RunContext

WEB_SRID = 3857
"""Coordinate system of the map, its tiles and all stored layer extents."""

_TYPES = {
    "POINT": "MultiPoint",
    "LINESTRING": "MultiLineString",
    "POLYGON": "MultiPolygon",
}
_TEXT_TABLE_TYPES = {
    "text": sql.SQL("text"),
    "bigint": sql.SQL("bigint"),
    "double precision": sql.SQL("double precision"),
    "boolean": sql.SQL("boolean"),
    "date": sql.SQL("date"),
    "timestamp": sql.SQL("timestamp"),
    "timestamptz": sql.SQL("timestamptz"),
}
_OGR_ID = "ogr__fid"
_OGR_GEOMETRY = "ogr__geom"
_UTM_WIDTH = 12.0
"""Widest layer, in degrees, that is measured in one UTM zone."""


def fill_unknown_heights(conn: psycopg.Connection, table: sql.Identifier) -> bool:
    """Give all points of a table a height and a measure, if it has such.

    Newer versions of GEOS write NaN where they know none, such as for the points of
    a layer without heights that is joined with one that has them.

    Returns:
        ``False`` if a feature has no known height or measure at all.
    """
    with conn.cursor("unknown_heights") as cursor:
        cursor.execute(
            sql.SQL(
                "SELECT ctid::text, ST_AsEWKB(geom) FROM {}"
                " WHERE ST_CoordDim(geom) > 2 AND ST_AsText(geom) ~* 'nan|inf'"
            ).format(table),
            binary=True,
        )
        while rows := cursor.fetchmany(1000):
            changes = []
            for place, geometry in rows:
                filled = fill_unknown(geometry)
                if filled is None:
                    return False
                changes.append((filled, place))
            with conn.cursor() as other:
                other.executemany(
                    sql.SQL(
                        "UPDATE {} SET geom = ST_GeomFromEWKB(%s) WHERE ctid = %s::tid"
                    ).format(table),
                    changes,
                )
    return True


def web_geometry(srid: int | None) -> sql.SQL:
    """Return the expression for a layer's geometry in EPSG:3857.

    It is the exact expression of the index made by :func:`create_web_index`;
    PostgreSQL only uses that index for the same expression.

    Args:
        srid: Coordinate system of the layer; ``None`` if it is not known.
    """
    if srid == WEB_SRID:
        return sql.SQL("geom")
    return sql.SQL("ST_Transform(geom, 3857)")


def create_web_index(
    conn: psycopg.Connection, schema: str, table: str, srid: int
) -> None:
    """Index the geometry in EPSG:3857, unless it is stored that way."""
    if srid != WEB_SRID:
        conn.execute(
            sql.SQL("CREATE INDEX ON {} USING gist (({}))").format(
                sql.Identifier(schema, table), web_geometry(srid)
            )
        )


def ogr_pg_target(conninfo: str) -> tuple[str, dict[str, str]]:
    """Build an OGR ``PG:`` datasource string without the password.

    The password is returned separately as ``PGPASSWORD`` so it is passed via
    the environment rather than being visible in the process list.

    Args:
        conninfo: libpq URL or key/value connection string.

    Returns:
        ``(pg_datasource, extra_env)``.
    """
    params = conninfo_to_dict(conninfo)
    password = params.pop("password", None)
    env = {"PGPASSWORD": str(password)} if password else {}
    return f"PG:{make_conninfo('', **params)}", env


def copy_text_table(
    conn: psycopg.Connection,
    schema: str,
    table: str,
    layout: TextTable,
    check: Check | None = None,
) -> None:
    """Create a table with the rows of a CSV file.

    Args:
        conn: Connection with an open transaction.
        schema: Schema of the new table.
        table: Its name.
        layout: The file, as :func:`mapviewer.text_tables.inspect_csv` found it.
        check: Called now and then; it raises to stop the work.
    """
    target = sql.Identifier(schema, table)
    columns = [sql.Identifier(name) for name in layout.names]
    conn.execute(
        sql.SQL("CREATE TABLE {} (fid serial PRIMARY KEY, {})").format(
            target,
            sql.SQL(", ").join(
                sql.SQL("{} {}").format(name, _TEXT_TABLE_TYPES[type_])
                for name, type_ in zip(columns, layout.types, strict=True)
            ),
        )
    )
    statement = sql.SQL("COPY {} ({}) FROM STDIN").format(
        target, sql.SQL(", ").join(columns)
    )
    with conn.cursor() as cur, cur.copy(statement) as copy:
        for row in read_rows(layout, check):
            copy.write_row(row)


@dataclasses.dataclass(slots=True, frozen=True)
class Column:
    """An attribute column.

    Attributes:
        name: Column name.
        type: PostgreSQL type, such as ``text`` or ``numeric(10,2)``.
    """

    name: str
    type: str

    @property
    def kind(self) -> ValueType:
        """Kind of value, as in the expression language."""
        base = self.type.split("(")[0].strip()
        if self.is_number:
            return "number"
        if self.is_text:
            return "text"
        if base.startswith("timestamp"):
            return "datetime"
        return base if base in ("boolean", "date") else "other"

    @property
    def is_number(self) -> bool:
        """Whether the column holds numbers."""
        return self.type.split("(")[0] in (
            "smallint",
            "integer",
            "bigint",
            "numeric",
            "real",
            "double precision",
        )

    @property
    def is_text(self) -> bool:
        """Whether the column holds text."""
        return self.type.split("(")[0] in ("text", "character varying", "character")


class Workspace:
    """Where the tools of one run read and write.

    Everything created here is temporary until the caller takes it over;
    :meth:`cleanup` removes the rest.
    """

    def __init__(
        self,
        pool: ConnectionPool,
        directory: Path,
        *,
        schema: str = "layer_data",
        timeout: float = 1800,
        limits: FileLimits | None = None,
        web: WebRules | None = None,
    ) -> None:
        """Create the workspace of a run.

        Args:
            pool: Connections to the database.
            directory: Existing folder for the files of this run only.
            schema: Schema of the layer tables.
            timeout: Seconds that a statement or program may take.
            limits: How large files from users may be.
            web: What tools may load from the web.
        """
        self.pool = pool
        self.directory = directory
        self.schema = schema
        self.timeout = timeout
        self.limits = limits or FileLimits()
        self.web = web or WebRules()
        self._tables: list[str] = []

    @classmethod
    def of(cls, context: RunContext) -> Workspace:
        """Return the workspace of a run.

        Raises:
            ToolError: If the caller did not provide one.
        """
        workspace = context.resources.get("workspace")
        if not isinstance(workspace, cls):
            raise ToolError("This tool needs a workspace with a database")
        return workspace

    # --- database

    @contextlib.contextmanager
    def connection(self) -> Generator[psycopg.Connection]:
        """Open a transaction; it is committed at the end of the block.

        Values are sent with the statement text (``ClientCursor``), because
        ``CREATE TABLE ... AS`` does not accept separate parameters.
        Errors in the data become :class:`ToolError`.
        """
        try:
            with self.pool.connection() as conn:
                factory = conn.cursor_factory
                conn.cursor_factory = psycopg.ClientCursor
                try:
                    conn.execute(
                        "SELECT set_config('statement_timeout', %s, true)",
                        (str(int(self.timeout * 1000)),),
                    )
                    yield conn
                finally:
                    conn.cursor_factory = factory
        except psycopg.errors.QueryCanceled:
            raise ToolError("The operation took too long") from None
        except (
            psycopg.DataError,
            psycopg.errors.IntegrityError,
            psycopg.errors.InternalError_,
            psycopg.errors.UndefinedColumn,
            psycopg.errors.UndefinedFunction,
            psycopg.errors.DatatypeMismatch,
        ) as exc:
            raise ToolError(_message(exc)) from exc

    def relation(self, data: Table) -> sql.Composable:
        """Return the rows of a table for a ``FROM`` clause, without alias.

        Only selected rows are included, if the user limited the input.
        """
        name = sql.Identifier(self.schema, data.table)
        if data.fids is None:
            return name
        return sql.SQL("(SELECT * FROM {} WHERE fid = ANY({}::bigint[]))").format(
            name, sql.Literal(list(data.fids))
        )

    def columns(self, data: Table) -> list[Column]:
        """Return the attribute columns, without id and geometry."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT a.attname, format_type(a.atttypid, a.atttypmod)"
                " FROM pg_attribute AS a"
                " WHERE a.attrelid = %s::regclass AND a.attnum > 0"
                " AND NOT a.attisdropped ORDER BY a.attnum",
                (sql.Identifier(self.schema, data.table).as_string(conn),),
            ).fetchall()
        return [Column(*row) for row in rows if row[0] not in (ID, GEOMETRY)]

    def column(self, data: Table, name: str) -> Column:
        """Return one attribute column.

        Raises:
            ToolError: If there is no such column.
        """
        for column in self.columns(data):
            if column.name == name:
                return column
        raise ToolError(f'There is no field "{name}" in {data.name or "the input"}')

    def attributes(
        self,
        data: Table,
        alias: LiteralString,
        *,
        exclude: Sequence[str] = (),
        prefix: str = "",
        taken: Sequence[str] = (),
    ) -> tuple[sql.Composable, list[str]]:
        """Return all attribute columns for a ``SELECT`` list.

        The list starts with a comma, so it also fits if there are none:
        ``SELECT a.fid, geom {attributes} FROM ...``.

        Args:
            data: Table to read the columns of.
            alias: Alias of the table in the query.
            exclude: Columns to leave out.
            prefix: Put before every name.
            taken: Names already used in the result; a number is added to
                columns with the same name.

        Returns:
            The list, and the names of the columns in the result.
        """
        used = {ID, GEOMETRY, *taken}
        parts: list[sql.Composable] = []
        names: list[str] = []
        for column in self.columns(data):
            if column.name in exclude:
                continue
            name = unique_name(prefix + column.name, used)
            used.add(name)
            names.append(name)
            parts.append(
                sql.SQL(", {} AS {}").format(
                    identifier(alias, column.name), identifier(name)
                )
            )
        return sql.Composed(parts), names

    def condition(self, data: Table, text: str, *, prefix: str = "c") -> Compiled:
        """Compile a filter that the user typed.

        The table must have the alias ``t`` in the query, and the parameters of
        the result must be passed along with it.

        Args:
            data: Table whose fields can be used.
            text: The expression.
            prefix: Start of the parameter names; use different ones if a
                query has several expressions.

        Raises:
            ToolError: If the expression is not valid.
        """
        try:
            return compile_condition(text, self._kinds(data), prefix=prefix)
        except ExpressionError as exc:
            raise ToolError(str(exc)) from None

    def value(
        self, data: Table, text: str, target: ValueType, *, prefix: str = "p"
    ) -> Compiled:
        """Compile an expression whose result is written to a field.

        Works like :meth:`condition`.
        """
        try:
            return compile_value(text, self._kinds(data), target, prefix=prefix)
        except ExpressionError as exc:
            raise ToolError(str(exc)) from None

    def _kinds(self, data: Table) -> dict[str, ValueType]:
        return {ID: "number", **{c.name: c.kind for c in self.columns(data)}}

    def geometry(self, data: Table, alias: LiteralString) -> sql.Composable:
        """Return ``, alias.geom`` for a layer and nothing for a plain table.

        For tools that change attributes and leave geometries as they are.
        """
        if isinstance(data, Vector):
            return sql.SQL(", {}").format(sql.Identifier(alias, GEOMETRY))
        return sql.SQL("")

    def metric_srid(self, data: Vector) -> int:
        """Return a coordinate system to measure a layer in, in metres.

        This is the layer's own system if it is projected in metres. Degrees and
        Web Mercator, which stretches lengths, are replaced by the UTM zone in
        the middle of the layer.

        Raises:
            ToolError: If the layer is too wide for one zone.
        """
        with self.connection() as conn:
            row = conn.execute(
                "SELECT proj4text FROM spatial_ref_sys WHERE srid = %s", (data.srid,)
            ).fetchone()
            text = (row[0] or "") if row else ""
            metric = "+units=m" in text and "+proj=merc" not in text
            if metric and data.srid != WEB_SRID:
                return data.srid
            box = conn.execute(
                sql.SQL(
                    "SELECT ST_XMin(e), ST_YMin(e), ST_XMax(e), ST_YMax(e) FROM"
                    " (SELECT ST_Extent(ST_Transform(geom, 4326)) AS e FROM {} AS t)"
                    " AS s"
                ).format(self.relation(data))
            ).fetchone()
        if box is None or box[0] is None:
            raise ToolError(f"{data.name or 'The input'} has no features")
        west, south, east, north = box
        if east - west > _UTM_WIDTH:
            raise ToolError(
                "The layer is too wide to measure in metres; reproject it to a"
                " suitable coordinate system, or select fewer features"
            )
        zone = min(60, int(((west + east) / 2 + 180) // 6) + 1)
        return (32600 if (south + north) / 2 >= 0 else 32700) + zone

    # --- results

    def new_table(self) -> str:
        """Reserve the name of a new table; it is removed after the run."""
        name = f"vec_{uuid.uuid4().hex}"
        self._tables.append(name)
        return name

    def create_table(
        self,
        query: sql.Composable,
        params: Mapping[str, Any] | None = None,
        *,
        name: str = "",
    ) -> Table:
        """Store the result of a query as a table without geometry.

        Args:
            query: ``SELECT`` statement. A column ``fid`` is kept if its values
                are unique; otherwise ids are made.
            params: Values for the query.
            name: Name for the user.
        """
        table = self.new_table()
        with self.connection() as conn:
            self._create(conn, table, query, params)
        return Table(table, name)

    def create_text_table(
        self, layout: TextTable, context: RunContext, *, name: str = ""
    ) -> Table:
        """Store the rows of a CSV file as a table without geometry.

        Args:
            layout: The file, see :func:`mapviewer.text_tables.inspect_csv`.
            context: Stops the work if the run is cancelled.
            name: Name for the user.
        """
        table = self.new_table()
        with self.connection() as conn:
            copy_text_table(conn, self.schema, table, layout, context.check_cancelled)
        return Table(table, name)

    def create_vector(
        self,
        query: sql.Composable,
        params: Mapping[str, Any] | None = None,
        *,
        srid: int,
        name: str = "",
        context: RunContext | None = None,
        keep_empty: bool = False,
    ) -> Vector:
        """Store the result of a query as a layer table.

        Geometries are stored as multi types, and the indexes that the map needs
        are created.

        Args:
            query: ``SELECT`` statement with a column ``geom``. A column ``fid``
                is kept if its values are unique; otherwise ids are made.
            params: Values for the query.
            srid: Coordinate system of the result.
            name: Name for the user.
            context: Gets a message if features are left out.
            keep_empty: Keep features without a geometry. They are left out
                otherwise, because an operation on shapes gave no result.
        """
        table = self.new_table()
        target = sql.Identifier(self.schema, table)
        with self.connection() as conn:
            self._create(conn, table, query, params)
            dropped = 0
            if not keep_empty:
                dropped = conn.execute(
                    sql.SQL(
                        "DELETE FROM {} WHERE geom IS NULL OR ST_IsEmpty(geom)"
                    ).format(target)
                ).rowcount
            kinds = conn.execute(
                sql.SQL(
                    "SELECT GeometryType(geom), ST_NDims(geom), ST_HasM(geom), bool_or("
                    "'Infinity' IN (ST_XMax(geom), ST_YMax(geom),"
                    " -ST_XMin(geom), -ST_YMin(geom)))"
                    " FROM {} WHERE geom IS NOT NULL GROUP BY 1, 2, 3"
                ).format(target)
            ).fetchall()
            if any(row[3] for row in kinds):
                raise ToolError("The result has coordinates that are too large")
            geom_type = _common_type([row[0] for row in kinds])
            dimensions = {(row[1], row[2]) for row in kinds}
            if dimensions - {(2, False)} and not fill_unknown_heights(conn, target):
                dimensions.add((2, False))
            suffix = ""
            if dimensions == {(3, False)}:
                suffix = "Z"
            elif dimensions == {(3, True)}:
                suffix = "M"
            elif dimensions == {(4, True)}:
                suffix = "ZM"
            elif len(dimensions) > 1:
                if context is not None:
                    context.log(
                        "Heights and measures were left out, because not all features"
                        " have them",
                        "warning",
                    )
                conn.execute(
                    sql.SQL("UPDATE {} SET geom = ST_Force2D(geom)").format(target)
                )
            conn.execute(
                sql.SQL(
                    "ALTER TABLE {} ALTER COLUMN geom TYPE geometry({}, {})"
                    " USING ST_SetSRID({}(geom), {})"
                ).format(
                    target,
                    sql.SQL(geom_type + suffix),  # type: ignore[arg-type]
                    sql.Literal(srid),
                    sql.SQL("ST_Multi" if geom_type.startswith("Multi") else ""),
                    sql.Literal(srid),
                )
            )
            conn.execute(sql.SQL("CREATE INDEX ON {} USING gist (geom)").format(target))
            create_web_index(conn, self.schema, table, srid)
        if dropped and context is not None:
            context.log(f"{dropped} features without a geometry were left out")
        return Vector(table, name, srid=srid, geom_type=geom_type)

    def create_like(
        self,
        data: Table,
        query: sql.Composable,
        params: Mapping[str, Any] | None = None,
        *,
        name: str = "",
        context: RunContext | None = None,
    ) -> Table:
        """Store a result of the same kind as the input: layer or plain table.

        The query must select ``geom`` if the input is a layer; see
        :meth:`geometry`. Features without a geometry are kept: tools that change
        attributes must not lose rows.
        """
        if isinstance(data, Vector):
            return self.create_vector(
                query,
                params,
                srid=data.srid,
                name=name,
                context=context,
                keep_empty=True,
            )
        return self.create_table(query, params, name=name)

    def _create(
        self,
        conn: psycopg.Connection,
        table: str,
        query: sql.Composable,
        params: Mapping[str, Any] | None,
    ) -> None:
        """Create a table with a primary key ``fid`` that counts on."""
        target = sql.Identifier(self.schema, table)
        conn.execute(
            sql.SQL("CREATE TABLE {} AS {}").format(target, query), params or {}
        )
        has_id = conn.execute(
            "SELECT 1 FROM pg_attribute WHERE attrelid = %s::regclass"
            " AND attname = 'fid' AND NOT attisdropped",
            (target.as_string(conn),),
        ).fetchone()
        if has_id:
            row = conn.execute(
                sql.SQL(
                    "SELECT count(*) = count(DISTINCT fid) AND"
                    " coalesce(max(fid) < 2147483647 AND min(fid) > 0, true),"
                    " coalesce(max(fid), 0) + 1 FROM {}"
                ).format(target)
            ).fetchone()
            unique, start = row or (False, 1)
            if unique:
                conn.execute(
                    sql.SQL(
                        "ALTER TABLE {} ALTER COLUMN fid TYPE integer,"
                        " ALTER COLUMN fid SET NOT NULL, ADD PRIMARY KEY (fid)"
                    ).format(target)
                )
                conn.execute(
                    sql.SQL(
                        "ALTER TABLE {} ALTER COLUMN fid"
                        " ADD GENERATED BY DEFAULT AS IDENTITY (START WITH {})"
                    ).format(target, sql.Literal(start))
                )
                return
            conn.execute(sql.SQL("ALTER TABLE {} DROP COLUMN fid").format(target))
        conn.execute(
            sql.SQL("ALTER TABLE {} ADD COLUMN fid serial PRIMARY KEY").format(target)
        )

    def new_file(self, suffix: str) -> Path:
        """Return the path of a new file; it is removed after the run."""
        return self.directory / f"{uuid.uuid4().hex}{suffix}"

    def run_program(
        self,
        command: Sequence[str],
        context: RunContext,
        *,
        env: Mapping[str, str] | None = None,
    ) -> str:
        """Run a program such as ``gdalwarp`` and return what it printed.

        Args:
            command: The program and its arguments; no shell is used.
            context: Gets the warnings of the program.
            env: More environment variables, such as a password.

        Raises:
            ToolError: If it fails, is missing or takes too long.
        """
        program = command[0]
        try:
            done = subprocess.run(
                list(command),
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
                env={**os.environ, **GDAL_ENV, **(env or {})},
            )
        except FileNotFoundError:
            raise ToolError(f"{program} is not installed") from None
        except subprocess.TimeoutExpired:
            raise ToolError(f"{program} took too long") from None
        lines = [line.strip() for line in done.stderr.splitlines() if line.strip()]
        if done.returncode != 0:
            # A list of all formats can follow.
            unknown = r"Output driver .(\w+). not (found|recognised)"
            if missing := re.search(unknown, done.stderr):
                raise ToolError(
                    f"This server cannot write files of the type {missing[1]}; choose"
                    " another format"
                )
            errors = [line for line in lines if line.startswith(("ERROR", "FAILURE"))]
            reason = (errors or lines or [f"exit code {done.returncode}"])[-1]
            reason = re.sub(r"^(ERROR \d+|FAILURE|\w+): ", "", reason)
            raise ProgramError(f"GDAL stopped with an error ({program}): {reason}")
        for line in lines[:20]:
            context.log(line, "warning")
        return done.stdout

    # --- files with OGR

    def _ogr_target(self) -> tuple[str, dict[str, str]]:
        """Return the database for OGR, and its password for the environment."""
        with self.pool.connection() as conn:
            params = conn.info.get_parameters()
            password = conn.info.password
        # Such as the time limit of ordinary requests.
        params.pop("options", None)
        target, _ = ogr_pg_target(make_conninfo("", **params))
        return target, {"PGPASSWORD": password} if password else {}

    def read_ogr(
        self,
        source: str,
        layer: str,
        context: RunContext,
        *,
        name: str = "",
        srid: int | None = None,
        options: Sequence[str] = (),
    ) -> Table:
        """Copy a layer of a vector file to a table, as it is.

        The table is not a result yet: it has no spatial index, and single and multi
        geometries can be mixed. Pass it on to :meth:`create_vector` or
        :meth:`create_table`.

        Only the drivers of the file's extension are used, see
        :func:`mapviewer.files.input_options`. Names of fields stay as they are,
        but ``fid`` and ``geom`` get a number.

        Args:
            source: Absolute path, or the result of
                :func:`mapviewer.files.zip_source`.
            layer: Name of the layer in the file.
            context: Gets the warnings of the program.
            name: Name for the user.
            srid: Coordinate system, whatever the file says.
            options: More options for ``ogr2ogr``.

        Returns:
            The table; a :class:`Vector` if the layer has geometries.

        Raises:
            ToolError: If the file cannot be read, or its geometries have no
                coordinate system or do not fit it.
        """
        drivers = input_options(source)
        if not drivers:
            raise ToolError("This type of file is not supported")
        if source.lower().endswith(".gpkg"):
            # In other formats, ids can start at 0 or be used more than once.
            options = [*options, "-preserve_fid", "-lco", "FID64=YES"]
        raw = self.new_table()
        target, env = self._ogr_target()
        self.run_program(
            [
                *("ogr2ogr", "-f", "PostgreSQL", *drivers, *options),
                *("-nlt", "CONVERT_TO_LINEAR", "-nlt", "PROMOTE_TO_MULTI"),
                *("-lco", f"FID={_OGR_ID}", "-lco", f"GEOMETRY_NAME={_OGR_GEOMETRY}"),
                *("-lco", "SPATIAL_INDEX=NONE", "-lco", "LAUNDER=NO"),
                *("-nln", f"{self.schema}.{raw}"),
                *(target, source, layer_argument(layer)),
            ],
            context,
            env=env,
        )
        with self.connection() as conn:
            self._rename_ogr_columns(conn, raw)
            row = conn.execute(
                "SELECT srid FROM geometry_columns"
                " WHERE f_table_schema = %s AND f_table_name = %s",
                (self.schema, raw),
            ).fetchone()
            if row is None:
                return Table(raw, name)
            srid = srid or row[0]
            if not srid:
                raise ToolError(
                    "The file does not say which coordinate system it has; choose it"
                )
            self._check_degrees(conn, raw, srid)
        return Vector(raw, name, srid=srid)

    def _rename_ogr_columns(self, conn: psycopg.Connection, table: str) -> None:
        """Give the columns made by ``ogr2ogr`` the names that tools expect."""
        target = sql.Identifier(self.schema, table)
        found = [
            row[0]
            for row in conn.execute(
                "SELECT attname FROM pg_attribute WHERE attrelid = %s::regclass"
                " AND attnum > 0 AND NOT attisdropped ORDER BY attnum",
                (target.as_string(conn),),
            )
        ]
        names = [n for n in found if n not in (_OGR_ID, _OGR_GEOMETRY)]
        changes = [
            (old, new)
            for old, new in zip(names, column_names(names), strict=True)
            if old != new
        ]
        changes += [
            (old, new)
            for old, new in ((_OGR_ID, ID), (_OGR_GEOMETRY, GEOMETRY))
            if old in found
        ]
        for old, new in changes:
            conn.execute(
                sql.SQL("ALTER TABLE {} RENAME COLUMN {} TO {}").format(
                    target, sql.Identifier(old), sql.Identifier(new)
                )
            )

    def _check_degrees(self, conn: psycopg.Connection, table: str, srid: int) -> None:
        """Raise if the coordinates of a table cannot be degrees but should be."""
        row = conn.execute(
            sql.SQL(
                "SELECT ST_XMin(e), ST_YMin(e), ST_XMax(e), ST_YMax(e)"
                " FROM (SELECT ST_Extent(geom) AS e FROM {}) AS s WHERE EXISTS"
                " (SELECT FROM spatial_ref_sys WHERE srid = {}"
                " AND proj4text LIKE '%+proj=longlat%')"
            ).format(sql.Identifier(self.schema, table), sql.Literal(srid))
        ).fetchone()
        if row is None or row[0] is None:
            return
        if max(abs(row[0]), abs(row[2])) > 360 or max(abs(row[1]), abs(row[3])) > 90:
            raise ToolError(
                f"The coordinates are not degrees, as EPSG:{srid} needs them; choose"
                " the coordinate system of the file"
            )

    def write_ogr(
        self,
        data: Table,
        dest: Path,
        options: Sequence[str],
        context: RunContext,
        *,
        query: sql.Composable | None = None,
    ) -> None:
        """Copy a table, or the result of a query, to a file.

        Args:
            data: The table; its selected rows are not looked at.
            dest: The file.
            options: Options for ``ogr2ogr``, such as the format.
            context: Gets the warnings of the program.
            query: Take the result of this query instead of the table.
        """
        target, env = self._ogr_target()
        source = (
            [f"{self.schema}.{data.table}"]
            if query is None
            else ["-sql", query.as_string(None)]
        )
        self.run_program(
            ["ogr2ogr", *options, str(dest), target, *source], context, env=env
        )

    # --- end of the run

    def keep(self, data: Table) -> None:
        """Take over a result, so that :meth:`cleanup` leaves it alone."""
        self._tables.remove(data.table)

    def cleanup(self) -> None:
        """Remove all tables that were not taken over."""
        if self._tables:
            with self.pool.connection() as conn:
                for table in self._tables:
                    conn.execute(
                        sql.SQL("DROP TABLE IF EXISTS {}").format(
                            sql.Identifier(self.schema, table)
                        )
                    )
            self._tables.clear()


def _message(exc: psycopg.Error) -> str:
    """Say in plain words what is wrong with the data or the settings.

    The message of the database itself is only used if there is no better one; it stays
    available as the cause of the error.
    """
    text = exc.diag.message_primary or str(exc)
    if isinstance(exc, psycopg.errors.InvalidRegularExpression):
        reason = text.partition(": ")[2] or text
        return f"The pattern is not a valid regular expression: {reason}"
    if isinstance(exc, psycopg.errors.DivisionByZero):
        return "The calculation divides by zero"
    if (
        isinstance(
            exc,
            psycopg.errors.DatetimeFieldOverflow | psycopg.errors.IntervalFieldOverflow,
        )
        or "year 1" in text
        or text.startswith(("timestamp out of", "date out of", "interval out of"))
    ):
        return "A date is out of range; only the years 1 to 9999 can be used"
    if isinstance(exc, psycopg.errors.NumericValueOutOfRange):
        return "A number in the data or the settings is too large to calculate with"
    if isinstance(exc, psycopg.errors.InternalError_):
        # Errors of PostGIS and its libraries do not have codes of their own.
        if text.startswith(("transform", "Geohash", "Coordinate values")):
            return "Some coordinates are outside of the area of the coordinate system"
        if text.startswith("parse error"):
            return "A text is not a valid geometry"
        return (
            "Some geometries are not valid, so the calculation failed; repair them with"
            ' "Fix geometries" first'
        )
    return text


def _common_type(types: Sequence[str]) -> str:
    """Return the column type that holds all of these geometry types."""
    # GeometryType() adds an M to the names of geometries with measures only.
    names = {t.removesuffix("M").removeprefix("MULTI") for t in types}
    multi = {_TYPES.get(name, "Geometry") for name in names}
    return multi.pop() if len(multi) == 1 else "Geometry"
