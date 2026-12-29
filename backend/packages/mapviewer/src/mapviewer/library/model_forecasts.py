"""Machine learning: models that continue time series."""

from __future__ import annotations

import dataclasses
import datetime
from typing import Any

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import File, Table
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library import _models as m
from mapviewer.library import _samples as s
from mapviewer.library._fields import SEED, TABLE, Rows, random_seed, type_sql
from mapviewer.library._models import KINDS, Input, Model, Numbers
from mapviewer.library._raster import stage
from mapviewer.library.model_training import save
from mapviewer.tools import Param, Port, tools

TIME = Param("time_field", "field", help="Field with the time: dates or numbers")
SERIES_FIELD = Param(
    "group_field",
    "field",
    None,
    help="Field that tells series apart, such as the station; one series if empty",
)
MAX_VALUES = 200_000
MAX_SERIES = 1000
_LAST_DAY = 2_932_896
"""The end of the year 9999, in days since 1970."""


@dataclasses.dataclass(slots=True)
class Series:
    """The values of one series in the order of time.

    Attributes:
        name: Value of the group field as text.
        times: Days since 1970, or numbers.
        values: The values.
    """

    name: str | None
    times: Numbers
    values: Numbers


def read_series(
    rows: Rows, time_field: str, value_field: str, group_field: str | None
) -> list[Series]:
    """Read all series of a table; rows without a time or value are left out.

    Raises:
        ToolError: If there is nothing, or a time occurs twice in a series.
    """
    if len({time_field, value_field, group_field}) < 3:
        raise ToolError("Choose different fields for the time, the values and series")
    group = s.text_value(rows, group_field) if group_field else sql.SQL("NULL::text")
    query = sql.SQL(
        "SELECT g, x, y FROM (SELECT {} AS g, {} AS x, {} AS y FROM {} AS t) AS s"
        ' WHERE x IS NOT NULL AND y IS NOT NULL ORDER BY g COLLATE "C", x LIMIT {}'
    ).format(
        group,
        s.number_value(rows, time_field),
        s.number_value(rows, value_field),
        rows.source,
        sql.Literal(MAX_VALUES + 1),
    )
    found = rows.query(query)
    if len(found) > MAX_VALUES:
        raise ToolError(f"There are more than {MAX_VALUES:,} values; use fewer rows")
    if not found:
        raise ToolError(f'No row has a time and a value in "{value_field}"')
    result: list[Series] = []
    names = [row[0] for row in found]
    data = np.array([row[1:] for row in found], float)
    starts = [i for i in range(len(names)) if not i or names[i] != names[i - 1]]
    for start, end in zip(starts, [*starts[1:], len(names)], strict=True):
        times = data[start:end, 0]
        if (np.diff(times) == 0).any():
            where = f" of {names[start]}" if group_field else ""
            raise ToolError(
                f"A time occurs twice in the series{where}; summarize the values for"
                " each time first, or choose the field that tells the series apart"
            )
        result.append(Series(names[start], times, data[start:end, 1]))
    if len(result) > MAX_SERIES:
        raise ToolError(f"There are more than {MAX_SERIES} series")
    return result


def lagged(values: Numbers, back: int) -> tuple[Numbers, Numbers]:
    """Turn a series into samples: the last changes, and the change that follows.

    Args:
        values: The series, longer than ``back`` + 1.
        back: Number of changes to look back.
    """
    changes = np.diff(values)
    windows = np.lib.stride_tricks.sliding_window_view(changes, back + 1)
    return windows[:, :-1], windows[:, -1]


@tools.tool(
    "train_forecast_model",
    "Train forecast model",
    inputs=[Port("rows", "table", help="Table with a row for each time")],
    outputs=[s.MODEL_RESULT],
    params=[
        TIME,
        Param("value_field", "field", help="Field with the values to continue"),
        SERIES_FIELD,
        *KINDS["forecast"].params[:2],
        s.TEST_SHARE,
        SEED,
    ],
)
def train_forecast_model(
    context: RunContext,
    rows: Table,
    time_field: str,
    value_field: str,
    group_field: str | None,
    steps_back: int,
    method: str,
    test_share: float,
    seed: int | None,
) -> File:
    """Learn how a time series goes on from its latest values.

    The model learns the next change from the changes before it, so it can follow trends
    and cycles that are shorter than the number of steps back. All series in the table,
    such as many stations, are learned together. Use the model with "Forecast time
    series".

    The rows are put in the order of time and should have the same distance from each
    other; gaps are not filled, but the log warns. Each series needs more values than
    steps back plus one. The latest part of each series is kept back to test the model
    one step ahead; the log compares it with a forecast that nothing changes.

    At most 50,000 samples are used, chosen at random. The model file contains them, so
    do not share it if they are confidential.
    """
    t = Rows(context, rows)
    seed = random_seed(context, seed)
    series = read_series(t, time_field, value_field, group_field)
    long = [part for part in series if len(part.values) >= steps_back + 2]
    if not long:
        raise ToolError(
            f"No series has the {steps_back + 2} values that are needed to look"
            f" {steps_back} steps back; choose fewer steps"
        )
    if len(long) < len(series):
        context.log(
            f"{len(series) - len(long)} series are too short and are left out",
            "warning",
        )
    if any(irregular(part.times) for part in long):
        context.log(
            "The times do not have the same distance from each other; gaps are treated"
            " as if they were not there",
            "warning",
        )
    learn_x, learn_y, test_x, test_y = [], [], [], []
    for part in long:
        x, y = lagged(part.values, steps_back)
        kept = min(len(y) - 1, round(test_share * len(y)))
        learn_x.append(x[: len(y) - kept])
        learn_y.append(y[: len(y) - kept])
        test_x.append(x[len(y) - kept :])
        test_y.append(y[len(y) - kept :])
    settings = {
        "steps_back": steps_back,
        "method": method,
        "time_field": time_field,
        "group_field": group_field or "",
    }
    recipe = m.recipe("forecast", settings, seed)
    model = Model(
        recipe,
        tuple(Input(f"change {steps_back - i} before") for i in range(steps_back)),
        value_field,
        np.concatenate(learn_x),
        np.concatenate(learn_y),
        created=datetime.datetime.now(tz=datetime.UTC).isoformat(timespec="seconds"),
    )
    tested, answers = np.concatenate(test_x), np.concatenate(test_y)
    context.progress(0.2)
    if len(answers):
        estimator = m.train(m.untrained(model), model.x, model.y)
        errors = m.predict(estimator, tested, context) - answers
        quality = {
            "Mean absolute error": float(np.abs(errors).mean()),
            "Error if nothing changes": float(np.abs(answers).mean()),
            "Test samples": len(answers),
        }
        context.log(
            f"Test with the latest {len(answers):,} values, one step ahead: mean"
            f" absolute error {quality['Mean absolute error']:.4g}; a forecast without"
            f" any change has {quality['Error if nothing changes']:.4g}"
        )
        model = dataclasses.replace(model, quality=quality)
    x = np.concatenate([model.x, tested])
    y = np.concatenate([model.y, answers])
    total = len(y)
    if total > m.MAX_ROWS:
        chosen = np.random.default_rng(recipe.seed).permutation(total)[: m.MAX_ROWS]
        x, y = x[np.sort(chosen)], y[np.sort(chosen)]
        context.log(f"{m.MAX_ROWS:,} of {total:,} samples are used, chosen at random")
    if len(y) * steps_back > 5_000_000:
        raise ToolError("So many values and steps back are too much; choose fewer")
    model = dataclasses.replace(model, x=x, y=y, rows=total)
    context.progress(0.6)
    estimator = m.train(m.untrained(model), model.x, model.y)
    return save(context, model, estimator, f"{rows.name} {value_field} forecast")


def irregular(times: Numbers) -> bool:
    """Whether the steps between times differ by more than months and years do."""
    steps = np.diff(times)
    return bool(len(steps) and steps.max() > 1.2 * steps.min())


def next_times(times: Numbers, count: int, dates: bool) -> Numbers:
    """Continue the times of a series.

    Dates on the same day of each month, or at the end of each, go on by months.

    Args:
        times: Times in order, at least two.
        count: How many to add.
        dates: Whether these are days since 1970.
    """
    steps = np.diff(times)
    usual = float(np.median(steps))
    whole = np.floor(times)
    if dates and usual > 27 and np.array_equal(whole, times):
        days = whole.astype(np.int64).astype("datetime64[D]")
        months = days.astype("datetime64[M]")
        apart = np.unique(np.diff(months).astype(np.int64))
        place = (days - months.astype("datetime64[D]")).astype(np.int64)
        month, day = np.timedelta64(1, "M"), np.timedelta64(1, "D")
        after = (months + month).astype("datetime64[D]")
        last = (days + day == after).all()
        if len(apart) == 1 and (last or len(np.unique(place)) == 1):
            future = months[-1] + int(apart[0]) * np.arange(1, count + 1) * month
            if last:
                result = (future + month).astype("datetime64[D]") - day
            else:
                ends = (future + month).astype("datetime64[D]") - day
                result = np.minimum(
                    future.astype("datetime64[D]") + int(place[-1]) * day, ends
                )
            return result.astype(np.int64).astype(float)
    return times[-1] + usual * np.arange(1, count + 1)


@tools.tool(
    "forecast_time_series",
    "Forecast time series",
    inputs=[
        Port("rows", "table", help="Table with the latest values of each series"),
        s.MODEL,
    ],
    outputs=[TABLE],
    params=[
        Param(
            "steps",
            "integer",
            12,
            minimum=1,
            maximum=1000,
            help="How many values to add to each series",
        ),
        Param(
            "keep_known",
            "boolean",
            False,
            help="Also put the known values in the result, before the new ones",
        ),
    ],
)
def forecast_time_series(
    context: RunContext, rows: Table, model: File, steps: int, keep_known: bool
) -> Table:
    """Continue each time series with a forecast model.

    The table needs the same fields for time, value and series as the training. Each
    value is predicted from the ones before it, so errors add up: the further ahead, the
    less certain. The time goes on in the usual step of the series; monthly dates go on
    by months.

    The result has the fields of the series, the time and the value, and ``forecast``,
    which says whether a value was predicted. Series with fewer values than the model
    looks back are left out, and the log says so.
    """
    known, estimator = m.load_for(context, model, "forecast")
    settings = known.recipe.settings
    time_field, group_field = settings["time_field"], settings["group_field"] or None
    t = Rows(context, rows)
    wanted = [time_field, known.target, *([group_field] if group_field else [])]
    if missing := [name for name in wanted if name not in t.names]:
        raise ToolError(
            f"{rows.name or 'The table'} does not have the field"
            f" {', '.join(missing)}, which the model was trained with"
        )
    back = settings["steps_back"]
    series = read_series(t, time_field, known.target, group_field)
    long = [part for part in series if len(part.values) > back]
    if not long:
        raise ToolError(
            f"The model looks {back} steps back, but no series has {back + 1} values"
        )
    if short := [part.name or "" for part in series if len(part.values) <= back]:
        context.log(
            f"{len(short)} series are too short and are left out:"
            f" {', '.join(short[:10])}",
            "warning",
        )
    if len(long) * steps > 1_000_000:
        raise ToolError("That would be too many values; choose fewer steps")
    # All series take a step at the same time, which is much faster.
    recent = np.array([part.values[-back - 1 :] for part in long])
    changes = np.diff(recent, axis=1)
    value = recent[:, -1]
    result = np.empty((len(long), steps))
    for step in range(steps):
        context.progress(0.9 * step / steps)
        change = m.predict(estimator, changes, context)
        value = value + change
        result[:, step] = value
        changes = np.column_stack([changes[:, 1:], change])
    if not (np.abs(result) <= m.LARGEST).all():
        raise ToolError(
            "The forecast grows without limit; use fewer steps, or train the model with"
            " other steps back or the method trees"
        )
    column = t.column(time_field)
    dates = column.kind in ("date", "datetime")
    lines: list[tuple[Any, ...]] = []
    for part, values in zip(long, result, strict=True):
        if keep_known:
            lines += [
                (part.name, x, y, False)
                for x, y in zip(part.times.tolist(), part.values.tolist(), strict=True)
            ]
        future = next_times(part.times, steps, dates)
        lines += [
            (part.name, x, y, True)
            for x, y in zip(future.tolist(), values.tolist(), strict=True)
        ]
    if dates and max(line[1] for line in lines) > _LAST_DAY:
        raise ToolError("The forecast goes beyond the year 9999; use fewer steps")
    table, _ = stage(
        t.ws,
        ["integer", "text", "double precision", "double precision", "boolean"],
        ((i, *line) for i, line in enumerate(lines, 1)),
    )
    names = [time_field, known.target, *([group_field] if group_field else [])]
    flag = "forecast"
    while flag in names:
        flag += "_2"
    time: sql.Composable = sql.SQL("s.c2")
    if dates:
        time = sql.SQL(
            "('epoch'::{} + round((s.c2 * 86400)::numeric, 3)::double precision"
            " * interval '1 second')"
        ).format(type_sql(column.type.split("(")[0]))
        if column.kind == "date":
            time = sql.SQL("round(s.c2)::integer + '1970-01-01'::date")
    elif "int" in column.type and all(float(line[1]).is_integer() for line in lines):
        time = sql.SQL("s.c2::bigint")
    parts = [
        sql.SQL("{} AS {}").format(time, identifier(time_field)),
        sql.SQL("s.c3 AS {}").format(identifier(known.target)),
        sql.SQL("s.c4 AS {}").format(identifier(flag)),
    ]
    if group_field:
        parts.insert(0, sql.SQL("s.c1 AS {}").format(identifier(group_field)))
    return t.table(
        sql.SQL("SELECT s.c0 AS fid, {} FROM {} AS s ORDER BY s.c0").format(
            sql.SQL(", ").join(parts), table
        ),
        "forecast",
    )
