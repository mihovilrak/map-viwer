"""Machine learning: preparing the fields and bands that models learn from."""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
from psycopg import sql
from scipy.spatial import cKDTree
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import nan_euclidean_distances

from mapviewer.context import RunContext
from mapviewer.data import (
    Raster,
    Report,
    ReportChart,
    ReportTable,
    Table,
    Vector,
    unique_name,
)
from mapviewer.errors import ToolError
from mapviewer.library import _models as m
from mapviewer.library import _samples as s
from mapviewer.library._fields import (
    FIELDS_HELP,
    MAX_NEW_FIELDS,
    RESULT,
    ROWS,
    SEED,
    Rows,
    label,
    random_seed,
)
from mapviewer.library._models import Numbers
from mapviewer.library._raster import (
    Field,
    Layout,
    add_fields,
    named,
    open_raster,
    stage,
    write,
)
from mapviewer.library._raster_math import Cells, Window, focal_extreme, footprint
from mapviewer.library._shapes import LAYER, metric_of, transformed
from mapviewer.postgis import Workspace
from mapviewer.tools import Param, Port, tools

NUMBER_FIELDS = Param(
    "fields",
    "text",
    "",
    help=f"{FIELDS_HELP}; if empty, all fields with numbers, except those that look"
    " like an id",
)
SUFFIX = Param(
    "suffix",
    "text",
    "",
    help="Put the result in new fields, with this at the end of the name, such as"
    " _scaled; the fields themselves are changed if it is empty",
)


def number_fields(rows: Rows, text: str) -> list[str]:
    """Return the chosen fields with numbers, or all that make sense."""
    names = rows.groups(text)
    if not names:
        names = [
            c.name for c in rows.columns if c.is_number and not s.looks_like_id(c.name)
        ]
        if not names:
            raise ToolError("There is no field with numbers")
        rows.context.log(f"Fields: {', '.join(names)}")
    for name in names:
        if not rows.column(name).is_number:
            raise ToolError(f'"{name}" does not hold numbers')
    return names


# --- scaling and codes


_SCALES = {
    "average 0, spread 1": ("avg({v})", "stddev_pop({v})"),
    "from 0 to 1": ("min({v})", "max({v}) - min({v})"),
    "median 0, middle half 1": (
        "percentile_cont(0.5) WITHIN GROUP (ORDER BY {v})",
        "percentile_cont(0.75) WITHIN GROUP (ORDER BY {v})"
        " - percentile_cont(0.25) WITHIN GROUP (ORDER BY {v})",
    ),
}


@tools.tool(
    "scale_features",
    "Scale features",
    inputs=[
        ROWS,
        Port(
            "reference",
            "table",
            optional=True,
            help="Table to take the averages and spreads from, such as the training"
            " data when the test data is scaled; the same table if empty",
        ),
    ],
    outputs=[RESULT],
    params=[
        NUMBER_FIELDS,
        Param(
            "method",
            "choice",
            "average 0, spread 1",
            choices=tuple(_SCALES),
            help="The last one uses the median and the quartiles, so that outliers have"
            " little influence",
        ),
        SUFFIX,
    ],
)
def scale_features(
    context: RunContext,
    rows: Table,
    reference: Table | None,
    fields: str,
    method: str,
    suffix: str,
) -> Table:
    """Bring several fields with numbers to the same range or spread.

    Distances between rows, as nearest neighbours and clusters use them, are only
    fair if no field has much larger numbers than the others. The training tools do
    this by themselves where it matters.

    From each value, the average, the lowest value or the median is subtracted; the rest
    is divided by the standard deviation, the range or the distance between the
    quartiles. The log shows both numbers for each field. A field whose values are all
    the same becomes 0. Empty values stay empty, and so do numbers beyond 10^30.

    To test a model fairly, scale the test data with the training data as reference.
    """
    t = Rows(context, rows)
    source = Rows(context, reference) if reference is not None else t
    names = number_fields(t, fields)
    parts = []
    for name in names:
        value = s.number_value(source, name)
        for text in _SCALES[method]:
            parts.append(sql.SQL(text).format(v=value))  # type: ignore[arg-type]
    [found] = source.query(
        sql.SQL("SELECT {} FROM {} AS t").format(
            sql.SQL(", ").join(parts), source.source
        )
    )
    changes = {}
    for name, (shift, size) in zip(
        names, itertools.batched(found, 2, strict=True), strict=True
    ):
        if shift is None:
            raise ToolError(f'"{name}" is empty in all rows')
        # Rounding can leave a tiny spread between equal numbers.
        flat = size <= 1e-14 * max(1e-300, abs(shift))
        context.log(f"{name}: minus {shift:.6g}, divided by {0 if flat else size:.6g}")
        value = s.number_value(t, name)
        target = t.new(name + suffix) if suffix else name
        if flat:
            context.log(f'All values of "{name}" are the same', "warning")
            changes[target] = sql.SQL("({} * 0)").format(value)
            continue
        changes[target] = sql.SQL("(({} - {}) / {})").format(
            value,
            t.values(shift, "double precision"),
            t.values(size, "double precision"),
        )
    return t.store(changes)


@tools.tool(
    "encode_categories",
    "Encode categories",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("fields", "text", help=f"Fields with categories. {FIELDS_HELP}"),
        Param(
            "method",
            "choice",
            "numbers",
            choices=("numbers", "a field for each category"),
            help="One field with the numbers 1, 2, 3, or a field with 1 or 0 for each"
            " category. Numbers suggest an order, which only trees can ignore",
        ),
        Param(
            "order",
            "choice",
            "alphabet",
            choices=("alphabet", "frequency"),
            help="Which category comes first: by its name or value, or the most"
            " frequent one",
        ),
        Param(
            "drop_original",
            "boolean",
            False,
            help="Leave out the fields with the categories",
        ),
    ],
)
def encode_categories(
    context: RunContext,
    rows: Table,
    fields: str,
    method: str,
    order: str,
    drop_original: bool,
) -> Table:
    """Turn categories into numbers, for programs that can only learn from numbers.

    The training tools of this app take categories as they are, so this is only needed
    for other programs, clusters and the like.

    With numbers, the new field is called ``<field>_code``, and the log lists which
    number stands for which category. With a field for each category, the names are
    ``<field>_<category>``. Empty values get no number, and 0 in all fields of the
    categories. A field can have up to 1,000 categories, and there can be up to 200 new
    fields.
    """
    t = Rows(context, rows)
    names = t.groups(fields)
    if not names:
        raise ToolError("Choose at least one field")
    changes: dict[str, sql.Composable] = {}
    taken = {*t.names, "fid", "geom"}
    for name in names:
        value = s.text_value(t, name)
        column = t.column(name)
        natural = sql.SQL("min({})").format(t.ref(name) if column.is_number else value)
        if not column.is_number:
            natural = sql.SQL('{} COLLATE "C"').format(natural)
        first = sql.SQL("count(*) DESC, {}" if order == "frequency" else "{}")
        found = t.query(
            sql.SQL(
                "SELECT {} AS v FROM {} AS t WHERE {} IS NOT NULL GROUP BY 1"
                " ORDER BY {} LIMIT 1001"
            ).format(value, t.source, value, first.format(natural))
        )
        values = [v for (v,) in found]
        if not values:
            raise ToolError(f'"{name}" is empty in all rows')
        if len(values) > 1000:
            raise ToolError(f'"{name}" has more than 1,000 different values')
        if method == "numbers":
            changes[label(f"{name}_code", taken)] = sql.SQL(
                "array_position({}, {})"
            ).format(t.values(values, "text[]"), value)
            listed = ", ".join(f"{i} = {v}" for i, v in enumerate(values[:50], 1))
            context.log(f"{name}: {listed}{', ...' if len(values) > 50 else ''}")
            continue
        if len(changes) + len(values) > MAX_NEW_FIELDS:
            raise ToolError(
                f"There would be more than {MAX_NEW_FIELDS} new fields; choose fewer"
                " fields or the method with numbers"
            )
        for text in values:
            changes[label(f"{name}_{text}", taken)] = sql.SQL(
                "coalesce({} = {}, false)::integer"
            ).format(value, t.values(text))
    return t.store(changes, drop=names if drop_original else ())


# --- gaps


@tools.tool(
    "impute_missing_values",
    "Impute missing values",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param(
            "fields",
            "text",
            "",
            help=f"Fields to fill. {FIELDS_HELP}; if empty, all fields with numbers,"
            " except those that look like an id",
        ),
        Param(
            "method",
            "choice",
            "similar rows",
            choices=("similar rows", "median", "average", "most common"),
            help="Average of the most similar rows, or one value for the whole field",
        ),
        Param(
            "compare_fields",
            "text",
            "",
            help="Fields with numbers that tell which rows are similar;"
            f" {FIELDS_HELP.lower()}. The fields to fill if empty",
        ),
        Param(
            "neighbours",
            "integer",
            5,
            minimum=1,
            maximum=1000,
            help="How many similar rows to use",
        ),
        Param(
            "mark",
            "boolean",
            False,
            help="Add a field that says which values were filled in",
        ),
    ],
)
def impute_missing_values(
    context: RunContext,
    rows: Table,
    fields: str,
    method: str,
    compare_fields: str,
    neighbours: int,
    mark: bool,
) -> Table:
    """Fill empty fields with values that are likely.

    With "similar rows", a gap gets the average of the rows that are closest to it, and
    a text or yes/no field the value that most of them have. All fields to compare are
    brought to the same spread first; empty ones do not count, and the others count more
    instead. Rows that have nothing to compare get the average or the most common value
    of the field. At most 50,000 rows are possible.

    "Median" and "average" are for numbers; other fields then get their most common
    value. Whole numbers stay whole: the value is rounded. NaN, infinity and numbers
    beyond 10^30 count as empty.

    Filled values look more certain than they are, so mark them. The training tools can
    fill gaps by themselves without looking at the test data.
    """
    t = Rows(context, rows)
    names = t.groups(fields) or number_fields(t, "")
    for name in names:
        if t.column(name).kind not in ("number", "text", "boolean"):
            raise ToolError(
                f'"{name}" holds {t.column(name).type}, which is not filled'
            )
    compared = t.groups(compare_fields) or [n for n in names if t.column(n).is_number]
    for name in compared:
        if not t.column(name).is_number:
            raise ToolError(f'"{name}" does not hold numbers')
    if method == "similar rows" and not compared:
        raise ToolError("Choose fields with numbers to compare the rows by")
    listed = list(dict.fromkeys([*names, *compared]))
    query = sql.SQL("SELECT t.fid, {} FROM {} AS t ORDER BY t.fid LIMIT {}").format(
        sql.SQL(", ").join(
            s.number_value(t, n) if t.column(n).is_number else s.text_value(t, n)
            for n in listed
        ),
        t.source,
        sql.Literal(m.MAX_ROWS + 1 if method == "similar rows" else 5_000_000),
    )
    found = t.query(query)
    if len(found) > m.MAX_ROWS and method == "similar rows":
        raise ToolError(
            f"Similar rows can be found among at most {m.MAX_ROWS:,}; choose the median"
            " or the average"
        )
    columns: dict[str, Sequence[Any]] = {
        name: [row[i] for row in found] for i, name in enumerate(listed, 1)
    }
    fids = [row[0] for row in found]
    context.progress(0.2)
    choose = None
    if method == "similar rows" and found:
        data = np.column_stack([np.array(columns[n], float) for n in compared])
        choose = _similar(context, data, neighbours)
    filled: dict[str, dict[int, Any]] = {}
    for name in names:
        values = columns[name]
        gaps = [i for i, v in enumerate(values) if v is None]
        known = [v for v in values if v is not None]
        if gaps and not known:
            raise ToolError(
                f'"{name}" is empty in all rows, so nothing can be filled in'
            )
        numeric = t.column(name).is_number
        filled[name] = _fill(values, gaps, known, method, choose, numeric)
        context.log(f"{name}: {len(gaps):,} gaps filled")
    return _store_filled(t, fids, filled, mark=mark)


def _similar(context: RunContext, data: Numbers, count: int) -> Any:
    """Return a function that finds the rows most like one, among some others."""
    with np.errstate(all="ignore"):
        spread = np.array(
            [np.ptp(c[~np.isnan(c)]) if (~np.isnan(c)).any() else 0 for c in data.T]
        )
        deviation = np.array(
            [np.std(c[~np.isnan(c)]) if (~np.isnan(c)).any() else 0 for c in data.T]
        )
    scaled = data / np.where((spread > 0) & (deviation > 0), deviation, 1)

    def choose(gaps: Sequence[int], donors: Sequence[int]) -> Iterator[list[int]]:
        for start in range(0, len(gaps), 500):
            context.check_cancelled()
            part = scaled[gaps[start : start + 500]]
            distances = nan_euclidean_distances(part, scaled[donors])
            for line in distances:
                usable = np.flatnonzero(~np.isnan(line))
                order = usable[np.argsort(line[usable], kind="stable")][:count]
                yield [donors[i] for i in order]

    return choose


def _fill(
    values: Sequence[Any],
    gaps: Sequence[int],
    known: Sequence[Any],
    method: str,
    choose: Any,
    numeric: bool,
) -> dict[int, Any]:
    """Return a value for each gap, by its place."""
    if not gaps:
        return {}

    def common(items: Sequence[Any]) -> Any:
        counts: dict[Any, int] = {}
        for item in items:
            counts[item] = counts.get(item, 0) + 1
        return max(counts, key=lambda k: counts[k])

    if method == "most common" or (method != "similar rows" and not numeric):
        # Of values that are equally common, the lowest one.
        return dict.fromkeys(gaps, common(sorted(known)))
    if method == "median":
        return dict.fromkeys(gaps, float(np.median(known)))
    average = float(np.mean(known)) if numeric else common(sorted(known))
    if method == "average":
        return dict.fromkeys(gaps, average)
    donors = [i for i, v in enumerate(values) if v is not None]
    result = {}
    for gap, near in zip(gaps, choose(gaps, donors), strict=True):
        found = [values[i] for i in near]
        if not found:
            result[gap] = average
        else:
            result[gap] = float(np.mean(found)) if numeric else common(found)
    return result


def _store_filled(
    t: Rows, fids: Sequence[int], filled: dict[str, dict[int, Any]], *, mark: bool
) -> Table:
    names = list(filled)
    places = sorted({place for values in filled.values() for place in values})
    table, _ = stage(
        t.ws,
        [
            "integer",
            *("double precision" if t.column(n).is_number else "text" for n in names),
        ],
        (
            (fids[place], *(filled[name].get(place) for name in names))
            for place in places
        ),
    )
    changes: dict[str, sql.Composable] = {}
    taken = {*t.names, "fid", "geom"}
    for number, name in enumerate(names, 1):
        column = t.column(name)
        new = sql.Identifier("s", f"c{number}")
        if column.is_number:
            old = s.number_value(t, name)
            value = sql.SQL("round({}::numeric)").format(new)
            value = value if "int" in column.type else new
        else:
            old, value = s.text_value(t, name), new
        kind = "text" if column.is_text else column.type
        if column.type.startswith("numeric"):
            kind = "numeric"
        changes[name] = sql.SQL(
            "(CASE WHEN {} IS NULL THEN {}::" + kind + " ELSE {} END)"  # type: ignore[operator]
        ).format(old, value, t.ref(name))
        if mark:
            changes[label(f"{name}_filled", taken)] = sql.SQL(
                "({} IS NULL AND {} IS NOT NULL)"
            ).format(old, new)
    return t.store(
        changes, joins=sql.SQL(" LEFT JOIN {} AS s ON s.c0 = t.fid").format(table)
    )


# --- choosing and combining


@tools.tool(
    "select_important_features",
    "Select important features",
    inputs=[ROWS],
    outputs=[RESULT, Port("scores", "report")],
    params=[
        Param("target_field", "field", help="Field that a model should predict"),
        s.FIELDS,
        s.CATEGORY_FIELDS,
        Param(
            "keep",
            "integer",
            10,
            minimum=1,
            maximum=m.MAX_INPUTS,
            help="How many of the fields to keep",
        ),
        Param(
            "answers",
            "choice",
            "automatic",
            choices=("automatic", "classes", "amounts"),
            help="What the predicted field holds. Automatic: amounts if it has numbers"
            " with more than 20 different values",
        ),
        SEED,
    ],
)
def select_important_features(
    context: RunContext,
    rows: Table,
    target_field: str,
    fields: str,
    category_fields: str,
    keep: int,
    answers: str,
    seed: int | None,
) -> dict[str, Any]:
    """Keep the fields that say most about another one, and leave out the rest.

    For each field, the *mutual information* with the predicted field is estimated from
    similar rows: how much is known about the answer if the value is known. It is 0 if
    they have nothing to do with each other, and also finds relations that are not
    straight lines. Each field is looked at alone, so two fields that are only useful
    together, or two that say the same, are not noticed.

    Only the fields to choose from are left out; the predicted field and all others that
    you did not name stay. A report lists the scores. Gaps are filled with the median or
    the most common value for the estimate. At most 10,000 rows, chosen at random, are
    looked at.
    """
    t = Rows(context, rows)
    seed = random_seed(context, seed) % m.SEEDS
    column = t.column(target_field)
    classes = answers == "classes"
    if answers == "automatic":
        many = len(s._values(t, target_field, 20)) > 20
        classes = not (column.is_number and many)
    inputs = s.choose_inputs(t, fields, category_fields, exclude=[target_field])
    labels = s.labels_of(t, target_field) if classes else None
    samples = s.read_training(
        t,
        inputs,
        target_field,
        labels,
        missing="fill in",
        limit=10_000,
        seed=seed,
    )
    if len(samples.y) < 5:
        raise ToolError(f"{len(samples.y)} rows are too few to compare fields")
    discrete = np.array([i.kind in ("category", "boolean") for i in inputs])
    x = samples.x.copy()
    context.progress(0.3)
    with m.learning("The fields cannot be compared"):
        for kind, strategy in ((discrete, "most_frequent"), (~discrete, "median")):
            if kind.any():
                imputer = SimpleImputer(strategy=strategy, keep_empty_features=True)
                x[:, kind] = imputer.fit_transform(x[:, kind])
        function = mutual_info_classif if classes else mutual_info_regression
        # Categories that all occur only once say nothing, and cannot be compared.
        usable = np.array(
            [
                not only or np.unique(column, return_counts=True)[1].max() > 1
                for only, column in zip(discrete, x.T, strict=True)
            ]
        )
        found = np.zeros(len(inputs))
        if usable.any():
            found[usable] = function(
                x[:, usable],
                samples.y,
                discrete_features=discrete[usable],
                n_neighbors=min(3, len(samples.y) - 1),
                random_state=seed,
            )
    order = sorted(range(len(inputs)), key=lambda i: (-found[i], i))
    kept = [inputs[i].name for i in order[:keep]]
    dropped = [inputs[i].name for i in order[keep:]]
    context.log(f"Kept: {', '.join(kept)}")
    names = [inputs[i].name for i in order]
    scores = [round(float(found[i]), 6) for i in order]
    report = Report(
        {"Predicted field": target_field, "Rows": len(samples.y)},
        [
            ReportTable(
                "Mutual information",
                ["field", "score", "kept"],
                [
                    [name, score, "yes" if name in kept else "no"]
                    for name, score in zip(names, scores, strict=True)
                ],
            )
        ],
        [
            ReportChart(
                "Mutual information",
                "bar",
                list(names),
                {"score": list(scores)},
            )
        ],
    )
    return {"result": t.store(drop=dropped), "scores": report}


@tools.tool(
    "interaction_features",
    "Interaction features",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        NUMBER_FIELDS,
        Param(
            "include",
            "choice",
            "products and powers",
            choices=("products and powers", "products", "powers"),
            help="Multiply different fields, raise each field to a power, or both",
        ),
        Param(
            "degree",
            "integer",
            2,
            minimum=2,
            maximum=4,
            help="Most fields in a product, and the highest power",
        ),
    ],
)
def interaction_features(
    context: RunContext, rows: Table, fields: str, include: str, degree: int
) -> Table:
    """Add products and powers of fields, so that simple models can learn curves.

    A linear model of width and length cannot find an area; with their product it can.
    With a degree of 2, the fields *a* and *b* give ``a * b``, ``a^2`` and ``b^2``; with
    3 also ``a^2 * b`` and so on. Decision trees and networks do not need this.

    Large numbers get much larger, so scale the fields first. A product with an empty
    value is empty. Numbers beyond 10^30 count as empty. At most 200 fields are added.
    """
    t = Rows(context, rows)
    names = number_fields(t, fields)
    combinations = []
    for size in range(2, degree + 1):
        for parts in itertools.combinations_with_replacement(names, size):
            kinds = len(set(parts))
            single, plain = kinds == 1, kinds == size
            if (
                include == "products and powers"
                or (include == "products" and plain)
                or (include == "powers" and single)
            ):
                combinations.append(parts)
            if len(combinations) > MAX_NEW_FIELDS:
                raise ToolError(
                    f"There would be more than {MAX_NEW_FIELDS} new fields; choose"
                    " fewer fields or a lower degree"
                )
    if not combinations:
        raise ToolError("Choose at least two fields to multiply")
    taken = {*t.names, "fid", "geom"}
    values = {name: s.number_value(t, name) for name in names}
    changes = {}
    for parts in combinations:
        powers = {name: parts.count(name) for name in dict.fromkeys(parts)}
        text = " * ".join(f"{n}^{p}" if p > 1 else n for n, p in powers.items())
        changes[label(text, taken)] = sql.SQL(" * ").join(values[n] for n in parts)
    return t.store(changes)


# --- neighbours


_NEAR = ("average", "standard deviation", "lowest", "highest", "difference")


@tools.tool(
    "neighbourhood_features",
    "Neighbourhood features",
    inputs=[LAYER],
    outputs=[Port("result", "vector")],
    params=[
        NUMBER_FIELDS,
        Param(
            "neighbours",
            "integer",
            8,
            minimum=1,
            maximum=200,
            help="How many of the nearest features to use",
        ),
        Param(
            "distance",
            "number",
            None,
            minimum=0,
            help="Metres; leave out features that are further away. No limit if empty",
        ),
        Param(
            "statistics",
            "text",
            "average, standard deviation",
            help=f"Separated by commas; available: {', '.join(_NEAR)} (own value minus"
            " average)",
        ),
    ],
)
def neighbourhood_features(
    context: RunContext,
    layer: Vector,
    fields: str,
    neighbours: int,
    distance: float | None,
    statistics: str,
) -> Table:
    """Describe the surroundings of each feature in new fields.

    A house among expensive houses is probably expensive too: with the average price of
    the nearest features as a field, a model can learn that. Distances are measured
    between the centres (centroids) of the features. The feature itself does not count.

    The new fields are called ``<field>_near_<statistic>``, and ``near_count`` and
    ``near_distance`` say how many neighbours there are and how many metres away they
    are on average. Empty values of neighbours are left out. Without any value, or with
    fewer than two for the standard deviation, a field is empty. Features without a
    geometry are nobody's neighbour and get empty fields.

    Do not use the neighbours' values of a field that you want to predict, unless they
    are known at the new places too.
    """
    t = Rows(context, layer)
    names = number_fields(t, fields)
    wanted = [item.strip().lower() for item in statistics.split(",") if item.strip()]
    for name in wanted:
        if name not in _NEAR:
            raise ToolError(
                f'Unknown statistic "{name}"; available: {", ".join(_NEAR)}'
            )
    wanted = list(dict.fromkeys(wanted))
    if len(wanted) * len(names) > MAX_NEW_FIELDS:
        raise ToolError(f"There would be more than {MAX_NEW_FIELDS} new fields")
    centre = sql.SQL("ST_Centroid({})").format(
        transformed(sql.SQL("t.geom"), layer.srid, metric_of(context, layer))
    )
    found = t.query(
        sql.SQL(
            "SELECT s.* FROM (SELECT t.fid, ST_X({c}) AS px, ST_Y({c}) AS py, {values}"
            " FROM {source} AS t WHERE NOT ST_IsEmpty(t.geom)) AS s"
            " WHERE s.px IS NOT NULL ORDER BY s.fid LIMIT 1000001"
        ).format(
            c=centre,
            values=sql.SQL(", ").join(
                sql.SQL("{} AS {}").format(
                    s.number_value(t, n), sql.Identifier(f"v{i}")
                )
                for i, n in enumerate(names)
            ),
            source=t.source,
        )
    )
    if len(found) > 1_000_000:
        raise ToolError("There are more than 1,000,000 features; use fewer")
    if not found:
        raise ToolError(f"{layer.name or 'The layer'} has no features with a geometry")
    data = np.array(found, float)
    fids, values = data[:, 0].astype(np.int64), data[:, 3:]
    new: list[Field] = [
        ("near_count", "integer"),
        ("near_distance", "double precision"),
    ]
    for name in names:
        new += [
            (f"{name}_near_{statistic.replace(' ', '_')}", "double precision")
            for statistic in wanted
        ]

    def described() -> Iterator[tuple[Any, ...]]:
        tree = cKDTree(data[:, 1:3])
        limit = np.inf if distance is None else distance + 1e-9
        size = max(1, 200_000 // neighbours)
        for start in range(0, len(fids), size):
            context.progress(0.1 + 0.7 * start / len(fids))
            own = np.arange(start, min(start + size, len(fids)))
            columns = _surroundings(tree, data[:, 1:3], values, own, neighbours, limit)
            result = np.column_stack(
                [columns["count"], columns["distance"]]
                + [
                    columns[statistic][:, i]
                    for i in range(len(names))
                    for statistic in wanted
                ]
            )
            for fid, line in zip(fids[own].tolist(), result.tolist(), strict=True):
                yield (
                    fid,
                    int(line[0]),
                    *(None if v != v else v for v in line[1:]),
                )

    return add_fields(t.ws, context, layer, new, described(), name=layer.name)


def _surroundings(
    tree: cKDTree,
    places: Numbers,
    values: Numbers,
    own: Numbers,
    neighbours: int,
    limit: float,
) -> dict[str, Numbers]:
    """Return the statistics of the neighbours of some features."""
    count = min(neighbours + 1, len(places))
    distances, near = tree.query(
        places[own], k=np.arange(1, count + 1), distance_upper_bound=limit
    )
    near = np.where(np.isinf(distances) | (distances > limit), -1, near)
    # The feature itself is usually the first one, but not if others are at its place.
    itself = near == own[:, None]
    surplus = ~itself.any(axis=1)
    itself[surplus, -1] = True
    order = np.argsort(itself, axis=1, kind="stable")[:, : count - 1]
    near = np.take_along_axis(near, order, axis=1)
    distances = np.take_along_axis(distances, order, axis=1)
    there = near >= 0
    result: dict[str, Numbers] = {"count": there.sum(axis=1).astype(float)}
    with np.errstate(all="ignore"):
        result["distance"] = np.where(there, distances, 0).sum(axis=1) / result["count"]
        chosen = np.where(there[:, :, None], values[near], np.nan)
        good = ~np.isnan(chosen)
        number = good.sum(axis=1).astype(float)
        number[number == 0] = np.nan
        average = np.where(good, chosen, 0).sum(axis=1) / number
        squares = np.where(good, (chosen - average[:, None]) ** 2, 0).sum(axis=1)
        result["average"] = average
        result["standard deviation"] = np.where(
            number > 1, np.sqrt(squares / (number - 1)), np.nan
        )
        result["difference"] = values[own] - average
    none = np.isnan(number)
    for name, start, pick in (
        ("lowest", np.inf, np.min),
        ("highest", -np.inf, np.max),
    ):
        extreme = pick(np.where(good, chosen, start), axis=1, initial=start)
        result[name] = np.where(none, np.nan, extreme)
    return result


# --- windows


_WINDOW = ("average", "standard deviation", "range", "lowest", "highest", "contrast")


@tools.tool(
    "raster_window_features",
    "Raster window features",
    inputs=[Port("raster", "raster", help="Image or other raster; all bands are used")],
    outputs=[Port("result", "raster")],
    params=[
        Param(
            "radius",
            "integer",
            2,
            minimum=1,
            maximum=100,
            help="Cells on each side of the centre: 2 gives a window of 5 by 5 cells",
        ),
        Param(
            "statistics",
            "text",
            "average, standard deviation, contrast",
            help=f"Separated by commas; available: {', '.join(_WINDOW)}",
        ),
        Param(
            "keep_original",
            "boolean",
            True,
            help="Put the bands of the raster in the result as well",
        ),
    ],
)
def raster_window_features(
    context: RunContext,
    raster: Raster,
    radius: int,
    statistics: str,
    keep_original: bool,
) -> Raster:
    """Describe the surroundings of each cell in new bands, for a better model.

    A model for cells sees every cell alone. With the average, spread and texture of its
    square window as bands, it can tell a forest from a meadow of the same colour. Use
    the result for "Extract training pixels" and for the prediction.

    *Contrast* is a measure of texture: the average squared difference between cells
    that are next to each other in the window, to the side or below. The names of the
    new bands are those of the bands with the statistic, such as ``band_1 contrast``.

    Cells without data stay empty and do not count for their neighbours. At the edge of
    the raster, windows are smaller. There can be up to 200 bands in the result.
    """
    wanted = [item.lower() for item in _items(statistics)]
    for name in wanted:
        if name not in _WINDOW:
            raise ToolError(
                f'Unknown statistic "{name}"; available: {", ".join(_WINDOW)}'
            )
    if not wanted:
        raise ToolError("Choose at least one statistic")
    with open_raster(raster) as reader:
        count = len(reader.bands) * (len(wanted) + keep_original)
        if count > m.MAX_INPUTS:
            raise ToolError(f"The result would have {count} bands; choose fewer")
        base = s.band_names([reader])
        taken: set[str] = set(base) if keep_original else set()
        names = list(base) if keep_original else []
        for name in base:
            for statistic in wanted:
                new = unique_name(f"{name} {statistic}", taken)
                taken.add(new)
                names.append(new)

        def part(window: Window) -> Cells:
            originals, others = [], []
            for band in reader.bands:
                context.check_cancelled()
                cells = reader.read(band, window, radius).astype(np.float64)
                cells[~(np.abs(cells) <= m.LARGEST)] = np.nan
                found = window_statistics(cells, radius)
                inner = cells[radius:-radius, radius:-radius]
                originals.append(inner)
                others += [
                    np.where(np.isnan(inner), np.nan, found[name]) for name in wanted
                ]
            return np.stack([*(originals if keep_original else []), *others])

        dtype = "float64" if reader.float_type == np.float64 else "float32"
        return write(
            Workspace.of(context),
            context,
            reader.grid,
            Layout(dtype, descriptions=names),
            part,
            name=named(raster, "window features"),
            size=1024 if count <= 20 else 512,
        )


def _items(text: str) -> list[str]:
    return list(
        dict.fromkeys(i.strip() for i in text.replace(",", ";").split(";") if i.strip())
    )


def _box(cells: Cells, height: int, width: int) -> Cells:
    """Return the sums of all windows of a size that fit into an array."""
    total = np.zeros((cells.shape[0] + 1, cells.shape[1] + 1))
    np.cumsum(np.cumsum(cells, axis=0), axis=1, out=total[1:, 1:])
    return (
        total[height:, width:]
        - total[:-height, width:]
        - total[height:, :-width]
        + total[:-height, :-width]
    )


def window_statistics(cells: Cells, radius: int) -> dict[str, Cells]:
    """Return statistics of the square window around each cell.

    Args:
        cells: The cells with a margin of ``radius`` cells on all sides.
        radius: Cells on each side of the centre.
    """
    side = 2 * radius + 1
    valid = ~np.isnan(cells)
    # Sums of small numbers are more exact.
    centre = float(cells[valid].mean()) if valid.any() else 0.0
    data = np.where(valid, cells - centre, 0)
    count = np.rint(_box(valid.astype(float), side, side))
    halves = footprint(radius, "square")
    inner = (slice(radius, -radius), slice(radius, -radius))
    # The value of the middle does not matter for an extreme.
    filled = np.where(valid, cells, np.nan)
    low, high = (_extreme(filled, halves, h)[inner] for h in (False, True))
    with np.errstate(all="ignore"):
        mean = _box(data, side, side) / count
        variance = _box(data**2, side, side) / count - mean**2
        across, down = np.diff(cells, axis=1), np.diff(cells, axis=0)
        pairs = _box((~np.isnan(across)).astype(float), side, side - 1) + _box(
            (~np.isnan(down)).astype(float), side - 1, side
        )
        squares = _box(np.nan_to_num(across) ** 2, side, side - 1) + _box(
            np.nan_to_num(down) ** 2, side - 1, side
        )
        contrast = np.where(np.rint(pairs) > 0, squares / np.rint(pairs), np.nan)
    flat = high == low
    return {
        "average": np.where(flat, low, mean + centre),
        "standard deviation": np.where(flat, 0, np.sqrt(np.maximum(variance, 0))),
        "range": high - low,
        "lowest": low,
        "highest": high,
        "contrast": np.where(flat, np.where(np.isnan(contrast), np.nan, 0), contrast),
    }


def _extreme(cells: Cells, halves: Sequence[int], highest: bool) -> Cells:
    """Return the extreme of each window, also around cells without data."""
    worst = -np.inf if highest else np.inf
    return focal_extreme(np.where(np.isnan(cells), worst, cells), halves, highest)
