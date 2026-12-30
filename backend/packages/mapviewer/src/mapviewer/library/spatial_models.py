"""Spatial statistics: shares, diversity, flows between places, and scores."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
from psycopg import sql

from mapviewer.context import RunContext
from mapviewer.data import Table, Vector
from mapviewer.errors import ToolError
from mapviewer.library import _relations as r
from mapviewer.library._fields import (
    RESULT,
    ROWS,
    TABLE,
    Rows,
    check_size,
    split_items,
    unquote,
)
from mapviewer.library._raster import add_fields, store_table
from mapviewer.library._shapes import numeric_field
from mapviewer.library.feature_preparation import NUMBER_FIELDS, number_fields
from mapviewer.library.spatial_regression import _with_fields
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

Numbers = np.ndarray[Any, np.dtype[np.float64]]
_MOST_ROWS = 1_000_000


def _values(t: Rows, names: Sequence[str]) -> tuple[list[int], Numbers]:
    """Return ids and numbers of all rows; NaN for empty ones."""
    found = t.query(
        sql.SQL("SELECT t.fid, {} FROM {} AS t ORDER BY t.fid LIMIT {}").format(
            sql.SQL(", ").join(t.double(name) for name in names),
            t.source,
            sql.Literal(_MOST_ROWS + 1),
        )
    )
    if len(found) > _MOST_ROWS:
        raise ToolError(f"This tool can use at most {_MOST_ROWS:,} rows")
    if not found:
        raise ToolError(f"{t.data.name or 'The input'} has no rows")
    data = np.array(
        [[math.nan if v is None else v for v in row[1:]] for row in found], float
    )
    known = np.abs(data[~np.isnan(data)])
    if known.size:
        check_size([float(known.max())])
    return [row[0] for row in found], data


def _check_amounts(names: Sequence[str], data: Numbers) -> None:
    for name, column in zip(names, data.T, strict=True):
        if (column < 0).any():
            raise ToolError(f'"{name}" has values below 0')


# --- shares


@tools.tool(
    "location_quotient",
    "Location quotient",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param(
            "field",
            "field",
            help="Field with the part, such as the number of jobs in tourism",
        ),
        Param(
            "total_field",
            "field",
            help="Field with the whole, such as the number of all jobs",
        ),
    ],
)
def location_quotient(
    context: RunContext, rows: Table, field: str, total_field: str
) -> Table:
    """Compare the share of something in each area with its share in all areas.

    If 10% of the jobs in a town are in tourism, and 5% in the whole country, the
    quotient is 2: tourism is twice as important there. 1 is the average, and values
    below 1 are less than that.

    New fields: ``share`` in percent and ``location_quotient``. The average comes from
    the rows that have both values, not from other places. In areas with a small total,
    the quotient easily becomes very high or 0 by chance. Rows with an empty field or a
    total of 0 get no values.
    """
    t = Rows(context, rows)
    fids, data = _values(t, [field, total_field])
    _check_amounts([field, total_field], data)
    part, whole = data.T
    used = ~np.isnan(part) & (whole > 0)
    if not used.any() or not part[used].any():
        raise ToolError(f'"{field}" has no amounts above 0 with a total')
    if (part[used] > whole[used]).any():
        context.log(
            f'In some rows, "{field}" is larger than "{total_field}", so it is not a'
            " part of it",
            "warning",
        )
    share = np.where(used, part / np.where(used, whole, 1), np.nan)
    average = float(part[used].sum() / whole[used].sum())
    context.log(f"Average share: {100 * average:.4g}%")
    return _with_fields(
        t,
        fids,
        {"share": 100 * share, "location_quotient": share / average},
        "location quotients",
    )


@tools.tool(
    "diversity_index",
    "Diversity index",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[NUMBER_FIELDS],
)
def diversity_index(context: RunContext, rows: Table, fields: str) -> Table:
    """Measure how evenly an amount is spread over several fields, for each row.

    Each field is a category, for example the number of trees of one species, or the
    area of one kind of land use. New fields:

    - ``shannon``: 0 if there is only one category, and higher the more categories there
      are and the more even their shares are (natural logarithm)
    - ``evenness``: Shannon's index divided by the highest value for as many categories
      as there are in this row, from 0 to 1; empty for one category
    - ``simpson``: probability that two random units belong to different categories,
      from 0 to 1
    - ``categories``: how many fields have an amount above 0

    Empty fields count as 0. Rows without any amount get no values. "Local entropy"
    looks at a field with categories in the surroundings instead.
    """
    t = Rows(context, rows)
    names = number_fields(t, fields)
    if len(names) < 2:
        raise ToolError("At least two fields with amounts are needed")
    fids, data = _values(t, names)
    data = np.nan_to_num(data)
    _check_amounts(names, data)
    total = data.sum(axis=1)
    empty = total <= 0
    if empty.all():
        raise ToolError("All amounts are 0")
    share = data / np.where(empty, 1, total)[:, None]
    logs = np.log(np.where(share > 0, share, 1))
    shannon = -(share * logs).sum(axis=1) + 0.0
    count = (share > 0).sum(axis=1)
    several = count > 1
    evenness = np.where(several, shannon / np.log(np.where(several, count, 2)), np.nan)
    simpson = np.maximum(1 - (share**2).sum(axis=1), 0)
    missing = np.where(empty, np.nan, 1.0)
    return _with_fields(
        t,
        fids,
        {
            "shannon": shannon * missing,
            "evenness": np.minimum(evenness, 1) * missing,
            "simpson": np.where(count == 1, 0, simpson) * missing,
            "categories": count * missing,
        },
        "diversity",
        whole=["categories"],
    )


# --- flows

POWER, EXPONENTIAL = "power", "exponential"
_FALL = (
    Param(
        "decline",
        "choice",
        POWER,
        choices=(POWER, EXPONENTIAL),
        help="How the attraction falls with the distance. Power: divided by the"
        " distance to the power of the exponent. Exponential: multiplied by"
        " e^(-exponent * kilometres), which falls slowly at first and then fast",
    ),
    Param(
        "exponent",
        "number",
        2,
        minimum=0,
        maximum=20,
        help="How fast it falls: about 1 to 3 for power, 0.05 to 0.5 for exponential;"
        " 0 if the distance does not matter",
    ),
    Param(
        "least_distance",
        "number",
        100,
        minimum=0.001,
        maximum=1e7,
        help="Shorter distances count as this many metres; without it, places that are"
        " very close would attract everything",
    ),
)


def _pairs(
    context: RunContext,
    one: Vector,
    two: Vector,
    one_field: str | None,
    two_field: str | None,
) -> tuple[list[int], list[int], Numbers, Numbers, Numbers]:
    """Measure the distances between the centres of all features of two layers.

    Returns:
        The ids of both, their amounts, and the metres by feature of the first and of
        the second layer. Features without a geometry or an amount are left out.
    """
    ws = Workspace.of(context)
    space = r.Space.of(ws, one.srid)
    near = r.aligned(ws, context, two, space.srid)

    def read(layer: Vector, field: str | None) -> tuple[list[int], Numbers]:
        amount: sql.Composable = sql.SQL("1::double precision")
        if field is not None:
            amount = numeric_field(ws, layer, "t", field)
        rows = r.fetch(
            ws,
            sql.SQL(
                "SELECT t.fid, {} FROM {} AS t WHERE NOT ST_IsEmpty(t.geom)"
                " ORDER BY t.fid"
            ).format(amount, ws.relation(layer)),
        )
        used = [row for row in rows if row[1] is not None]
        if left := r.count(ws, layer) - len(used):
            context.log(
                f"{r.label(layer, 'A layer')}: {left} features without a geometry or an"
                " amount are left out",
                "warning",
            )
        if not used:
            raise ToolError(f"{r.label(layer, 'A layer')} has no features to use")
        values = np.array([row[1] for row in used], float)
        if values.min() < 0:
            raise ToolError(f'"{field}" has values below 0')
        if not values.any():
            raise ToolError(f'All values of "{field}" are 0')
        return [row[0] for row in used], values

    first, first_amounts = read(one, one_field)
    second, second_amounts = read(two, two_field)
    if len(first) * len(second) > _MOST_ROWS:
        raise ToolError(
            f"{len(first) * len(second):,} pairs are too many; at most {_MOST_ROWS:,}"
            " are possible"
        )
    a, b = sql.SQL("ST_Centroid(a.geom)"), sql.SQL("ST_Centroid(o.geom)")
    context.progress(0.2)
    rows = r.fetch(
        ws,
        sql.SQL(
            "SELECT {} FROM {} AS a CROSS JOIN {} AS o"
            " WHERE a.fid = ANY(%(a)s::bigint[])"
            " AND o.fid = ANY(%(b)s::bigint[]) ORDER BY a.fid, o.fid"
        ).format(space.distance(a, b), ws.relation(one), ws.relation(near)),
        {"a": first, "b": second},
    )
    away = np.array(rows, float).reshape(len(first), len(second))
    return first, second, first_amounts, second_amounts, away


def attraction(
    size: Numbers, away: Numbers, decline: str, exponent: float, least: float
) -> Numbers:
    """Return the logarithm of the attraction of each place, by distance.

    Logarithms, because e^(-kilometres) soon gets too small for a number.
    """
    km = np.maximum(away, least) / 1000
    with np.errstate(divide="ignore"):
        weight = np.log(size)
    if decline == POWER:
        return weight - exponent * np.log(km)
    return weight - exponent * km


def shares(logs: Numbers) -> Numbers:
    """Return the share of each place in the attraction for each row."""
    top = logs.max(axis=1, keepdims=True)
    values = np.exp(logs - top)
    return values / values.sum(axis=1, keepdims=True)


NONE, ORIGINS = "no", "origins"


@tools.tool(
    "gravity_model",
    "Gravity model",
    inputs=[
        Port("origins", "vector", help="Places where trips or goods start"),
        Port("destinations", "vector", help="Places where they go; can be the same"),
    ],
    outputs=[TABLE],
    params=[
        Param(
            "origin_field",
            "field",
            None,
            help="Field with the size of the origins, such as the population; all count"
            " the same if empty",
        ),
        Param(
            "destination_field",
            "field",
            None,
            help="Field with the size of the destinations, such as the number of jobs",
        ),
        *_FALL,
        Param(
            "keep_totals",
            "choice",
            NONE,
            choices=(NONE, ORIGINS),
            help="No: flow = factor * size * size / distance. Origins: the size of each"
            " origin is divided among the destinations, such as commuters of a town",
        ),
        Param(
            "factor",
            "number",
            1,
            minimum=0,
            maximum=1e12,
            help="Multiplies all flows, to bring them to real numbers",
        ),
    ],
)
def gravity_model(
    context: RunContext,
    origins: Vector,
    destinations: Vector,
    origin_field: str | None,
    destination_field: str | None,
    decline: str,
    exponent: float,
    least_distance: float,
    keep_totals: str,
    factor: float,
) -> Table:
    """Estimate the flow of people or goods between places.

    As with gravity, large places attract each other more, and distance makes it less:
    flow = factor * origin * destination / distance^exponent, with the distance in
    kilometres. The numbers only have a meaning in comparison, unless the factor and the
    exponent were found from real flows, or the totals of the origins are kept.

    The table has ``origin_id``, ``destination_id``, ``distance`` in metres, ``flow``,
    and ``percent``, the share of the flows from this origin. Distances are straight
    lines between the centres (centroids). If both layers are the same, there is no flow
    from a place to itself. At most 1 million pairs.
    """
    first, second, supply, demand, away = _pairs(
        context, origins, destinations, origin_field, destination_field
    )
    logs = attraction(demand, away, decline, exponent, least_distance)
    ids, others = np.array(first), np.array(second)
    same = np.zeros(logs.shape, bool)
    if origins.table == destinations.table:
        same = ids[:, None] == others[None]
        logs = np.where(same, -np.inf, logs)
    some = np.isfinite(logs).any(axis=1)
    if not some.any():
        raise ToolError("There are no two different places with a size above 0")
    share = np.zeros(logs.shape)
    share[some] = shares(logs[some])
    if keep_totals == ORIGINS:
        flow = supply[:, None] * share * factor
    else:
        with np.errstate(over="ignore"):
            flow = supply[:, None] * np.exp(logs) * factor
    if not np.isfinite(flow).all() or float(flow.max()) > 1e290:
        raise ToolError("The flows are too large; choose a smaller factor or exponent")
    rows, columns = np.nonzero(~same)
    return store_table(
        Workspace.of(context),
        [
            ("origin_id", "integer"),
            ("destination_id", "integer"),
            ("distance", "double precision"),
            ("flow", "double precision"),
            ("percent", "double precision"),
        ],
        zip(
            ids[rows].tolist(),
            others[columns].tolist(),
            away[rows, columns].tolist(),
            flow[rows, columns].tolist(),
            (100 * share[rows, columns]).tolist(),
            strict=True,
        ),
        name=f"{r.label(origins, 'Places')} flows",
    )


STORES, CUSTOMERS = "stores", "customers"


@tools.tool(
    "huff_model",
    "Huff model",
    inputs=[
        Port("customers", "vector", help="Where customers live: points or areas"),
        Port("stores", "vector", help="Stores that compete for them"),
    ],
    outputs=[Port("result", "vector")],
    params=[
        Param(
            "customers_field",
            "field",
            None,
            help="Field with the number of customers or their money; 1 each if empty",
        ),
        Param(
            "store_field",
            "field",
            None,
            help="Field with the attraction of the stores, such as the sales area; all"
            " the same if empty",
        ),
        *_FALL,
        Param(
            "output",
            "choice",
            STORES,
            choices=(STORES, CUSTOMERS),
            help="Stores with the customers they can expect, or places of customers"
            " with the store that they most likely go to",
        ),
    ],
)
def huff_model(
    context: RunContext,
    customers: Vector,
    stores: Vector,
    customers_field: str | None,
    store_field: str | None,
    decline: str,
    exponent: float,
    least_distance: float,
    output: str,
) -> Vector:
    """Estimate how many customers each store gets, in competition with the others.

    Customers do not all go to the nearest store. The probability of a store is its
    attraction divided by that of all stores, and the attraction is its size divided by
    distance^exponent (Huff, 1963).

    - For the stores, the new fields are ``expected_customers`` and ``market_share`` in
      percent.
    - For the customers, they are ``best_store`` (id), its ``probability`` in percent,
      and ``store_distance`` in metres.

    Distances are straight lines between the centres (centroids). Stores outside of the
    layer are not known, so include those beyond the border. At most 1 million pairs.
    """
    first, second, amount, size, away = _pairs(
        context, customers, stores, customers_field, store_field
    )
    share = shares(attraction(size, away, decline, exponent, least_distance))
    if output == STORES:
        expected = amount @ share
        return _with_fields(
            Rows(context, stores),
            second,
            {
                "expected_customers": expected,
                "market_share": 100 * expected / amount.sum(),
            },
            "market shares",
        )
    best = share.argmax(axis=1)
    every = np.arange(len(first))
    return add_fields(
        Workspace.of(context),
        context,
        customers,
        [
            ("best_store", "integer"),
            ("probability", "double precision"),
            ("store_distance", "double precision"),
        ],
        zip(
            first,
            [second[place] for place in best.tolist()],
            (100 * share[every, best]).tolist(),
            away[every, best].tolist(),
            strict=True,
        ),
        name=f"{r.label(customers, 'Customers')} stores",
    )


# --- scores


def parse_weights(text: str) -> list[tuple[str, float]]:
    """Read weights such as ``price=-2; area=1``.

    Raises:
        ToolError: If there are none, or one cannot be read.
    """
    found: list[tuple[str, float]] = []
    for item in split_items(text):
        match = re.fullmatch(r'("(?:[^"]|"")*"|[^=]*[^=\s])\s*(?:=\s*(\S+))?', item)
        weight = math.nan
        if match:
            try:
                weight = float(match[2] or 1)
            except ValueError:
                weight = math.nan
        if not match or not math.isfinite(weight) or abs(weight) > 1e9:
            raise ToolError(
                f'"{item}" is not a field with a weight; write for example area=2'
            )
        name = unquote(match[1].strip())
        if name in (other for other, _ in found):
            raise ToolError(f'The field "{name}" is listed twice')
        if weight:
            found.append((name, weight))
    if not found:
        raise ToolError("Enter at least one field with a weight, for example area=2")
    return found


@tools.tool(
    "weighted_overlay_of_fields",
    "Weighted overlay of fields",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param(
            "weights",
            "text",
            help="Fields and how much they count, separated by semicolons, such as"
            " area=2; price=-1. With a weight below 0, low values are good",
        ),
        Param(
            "same_range",
            "boolean",
            True,
            help="Bring each field to the range from 0 for its worst to 100 for its"
            " best value first. Turn it off if the fields are scores already",
        ),
    ],
)
def weighted_overlay_of_fields(
    context: RunContext, rows: Table, weights: str, same_range: bool
) -> Table:
    """Combine several fields into one score, for example to find the best site.

    ``score`` is the weighted average of the fields, and ``score_rank`` its place, 1 for
    the highest score; equal scores have the same place.

    Usually each field goes from 0 for its worst to 100 for its best value in the layer,
    so the score also is between 0 and 100. It then only compares the rows with each
    other, and changes if others are added. With the range turned off, the values are
    used as they are, and a weight below 0 subtracts them; the sum is divided by the sum
    of the weights without their signs.

    A field whose values are all the same makes no difference and counts as 100. Rows
    with an empty field get no score.
    """
    t = Rows(context, rows)
    chosen = parse_weights(weights)
    names = [name for name, _ in chosen]
    fids, data = _values(t, names)
    used = ~np.isnan(data).any(axis=1)
    if not used.any():
        raise ToolError("No row has a value in all fields")
    if left := int((~used).sum()):
        context.log(f"{left} rows with empty fields get no score", "warning")
    amount = np.array([weight for _, weight in chosen])
    x = data[used]
    if same_range:
        low, high = x.min(axis=0), x.max(axis=0)
        wide = high > low
        for name, varies in zip(names, wide.tolist(), strict=True):
            if not varies:
                context.log(f'All values of "{name}" are the same', "warning")
        part = np.where(wide, (x - low) / np.where(wide, high - low, 1), 1)
        good = np.where((amount < 0) & wide, 1 - part, part)
        result = 100 * good @ np.abs(amount) / np.abs(amount).sum()
    else:
        result = x @ (amount / np.abs(amount).sum())
    score = np.full(len(fids), np.nan)
    score[used] = result
    # Rounding must not separate equal scores.
    shown = np.round(result, 9)
    different = np.unique(shown)
    above = len(shown) - np.searchsorted(np.sort(shown), shown, side="right")
    rank = np.full(len(fids), np.nan)
    rank[used] = above + 1
    context.log(f"{len(different):,} different scores")
    return _with_fields(
        t,
        fids,
        {"score": score, "score_rank": rank},
        "scores",
        whole=["score_rank"],
    )
