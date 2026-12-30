"""Integration: tools for values in a series, and head/tail breaks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from mapviewer import RunContext, Table, ToolError, library, tools
from mapviewer.library import attribute_series
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import read_rows

pytestmark = pytest.mark.integration
library.load()


def series(
    ws: Workspace,
    values: Sequence[float | None],
    order: Sequence[float | None] | None = None,
    groups: Sequence[str | None] | None = None,
) -> Table:
    """Return a table with the fields ``v``, ``n`` and ``g``."""
    count = len(values)
    query = sql.SQL(
        "SELECT i::integer AS fid, v, n, g FROM unnest({}::double precision[],"
        " {}::double precision[], {}::text[]) WITH ORDINALITY AS s(v, n, g, i)"
    ).format(
        *(
            sql.Literal([None if v is None else float(v) for v in numbers])
            for numbers in (values, order or range(count))
        ),
        sql.Literal(list(groups or ["a"] * count)),
    )
    return ws.create_table(query, name="t")


def column(ws: Workspace, data: Table, name: str) -> list[Any]:
    return [v for (v,) in read_rows(ws, data, name)]


def log(context: RunContext) -> str:
    return "\n".join(entry.message for entry in context.entries)


# --- smoothing


def fitted(values: Sequence[float], window: int, degree: int) -> list[float]:
    """Fit a polynomial around every value, by the definition of the method."""
    half, result = window // 2, []
    for i in range(len(values)):
        start = min(max(i - half, 0), len(values) - window)
        places = np.arange(start, start + window)
        found = np.polyfit(places - i, np.array(values)[places], degree)
        result.append(float(found[-1]))
    return result


NOISE = [3.0, 5.0, 4.0, 9.0, 7.0, 8.0, 2.0, 1.0, 6.0, 5.0, 5.5]


@pytest.mark.parametrize(("window", "degree"), [(5, 2), (3, 1), (7, 3), (3, 0)])
def test_smooth_with_a_polynomial(
    workspace: Workspace, context: RunContext, window: int, degree: int
) -> None:
    result = tools.smooth_values(
        series(workspace, NOISE),
        field="v",
        window=window,
        degree=degree,
        context=context,
    )
    assert column(workspace, result, "smoothed") == pytest.approx(
        fitted(NOISE, window, degree)
    )


def test_the_classic_weights(workspace: Workspace, context: RunContext) -> None:
    """The table of Savitzky and Golay: (-3, 12, 17, 12, -3) / 35 for five points."""
    result = tools.smooth_values(
        series(workspace, [0, 0, 35, 0, 0, 0, 0]), field="v", context=context
    )
    assert column(workspace, result, "smoothed")[2:5] == pytest.approx([17, 12, -3])


def test_a_parabola_stays_as_it_is(workspace: Workspace, context: RunContext) -> None:
    values = [0.5 * i * i - 3 * i + 2 for i in range(12)]
    result = tools.smooth_values(
        series(workspace, values), field="v", window=7, context=context
    )
    assert column(workspace, result, "smoothed") == pytest.approx(values)


def test_smooth_with_the_median(workspace: Workspace, context: RunContext) -> None:
    """A wrong value goes away, and a step stays."""
    result = tools.smooth_values(
        series(workspace, [1, 1, 99, 1, 1, 5, 5, 5, 7]),
        **{"field": "v", "method": "median", "window": 3},
        context=context,
    )
    assert column(workspace, result, "smoothed") == [1, 1, 1, 1, 1, 5, 5, 5, 7]


def test_order_groups_and_gaps(workspace: Workspace, context: RunContext) -> None:
    """Rows without a value are skipped, and those without an order come last."""
    table = series(
        workspace,
        [9, 1, 5, None, 100, 200, 300, 7],
        [3, 1, 2, 2.5, 3, 2, 1, None],
        ["a", "a", "a", "a", "b", "b", "b", "a"],
    )
    result = tools.smooth_values(
        table,
        **{"field": "v", "window": 3, "degree": 0},
        **{"order_field": "n", "group_field": "g"},
        context=context,
    )
    # Group a is 1, 5, 9, 7, and b is 300, 200, 100.
    assert column(workspace, result, "smoothed") == pytest.approx(
        [7, 5, 5, None, 200, 200, 200, 7]
    )


@pytest.mark.parametrize("method", ["polynomial (Savitzky-Golay)", "median"])
@pytest.mark.parametrize("values", [[4.0], [4.0, 6.0], []])
def test_short_series(
    workspace: Workspace, context: RunContext, method: str, values: list[float]
) -> None:
    result = tools.smooth_values(
        series(workspace, values), field="v", method=method, context=context
    )
    assert column(workspace, result, "smoothed") == values
    assert ("1 group has fewer values" in log(context)) == bool(values)


def test_four_values_use_a_window_of_three(
    workspace: Workspace, context: RunContext
) -> None:
    values = [4.0, 0.0, 2.0, 9.0]
    result = tools.smooth_values(
        series(workspace, values), field="v", window=9, degree=1, context=context
    )
    assert column(workspace, result, "smoothed") == pytest.approx(fitted(values, 3, 1))


# --- peaks


@pytest.mark.parametrize(
    ("settings", "marks", "sizes"),
    [
        ({}, [0, 1, 0, 1, 0, 0, 1, 0], {1: 2, 3: 7, 6: 1}),
        ({"minimum_prominence": 1.5}, [0, 1, 0, 1, 0, 0, 0, 0], {1: 2, 3: 7}),
        ({"minimum_distance": 3}, [0, 0, 0, 1, 0, 0, 1, 0], {3: 7, 6: 1}),
        ({"find": "valleys"}, [0, 0, -1, 0, -1, 0, 0, 0], {2: 2, 4: 1}),
        (
            {"find": "peaks and valleys"},
            [0, 1, -1, 1, -1, 0, 1, 0],
            {1: 2, 2: 2, 3: 7, 4: 1, 6: 1},
        ),
    ],
)
def test_detect_peaks(
    workspace: Workspace,
    context: RunContext,
    settings: dict[str, Any],
    marks: list[int],
    sizes: dict[int, float],
) -> None:
    """The peak of 4 falls to 2 on the way to 9; that of 9 to 2, the higher side.

    The lowest points beside 9 are 1 (left) and 2 (right), so it stands out by 7. The
    way out of the valley at place 4 leads over 3, and that at place 2 over 4.
    """
    table = series(workspace, [1, 4, 2, 9, 2, 2.5, 3, 2])
    result = tools.detect_peaks(table, field="v", **settings, context=context)
    assert column(workspace, result, "peak") == marks
    assert column(workspace, result, "prominence") == [
        sizes.get(i) for i in range(len(marks))
    ]


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([1, 5, 5, 5, 1], [0, 0, 1, 0, 0]),  # a flat top
        ([5, 4, 3], [0, 0, 0]),  # the ends are never peaks
        ([2, 2, 2], [0, 0, 0]),
        ([7], [0]),
        ([1, 3, None, 1], [0, 1, None, 0]),
        ([None, None], [None, None]),
        ([], []),
    ],
)
def test_special_series(
    workspace: Workspace, context: RunContext, values: list[Any], expected: list[Any]
) -> None:
    result = tools.detect_peaks(series(workspace, values), field="v", context=context)
    assert column(workspace, result, "peak") == expected


def test_peaks_in_groups(workspace: Workspace, context: RunContext) -> None:
    table = series(
        workspace,
        [1, 5, 9, 2, 3, 1],
        [1, 2, 3, 3, 2, 1],
        ["a", "a", "a", "b", "b", "b"],
    )
    settings: dict[str, Any] = {"field": "v", "order_field": "n", "context": context}
    whole = tools.detect_peaks(table, **settings)
    # In the order of n: 1, 1, 5, 3, 9, 2.
    assert column(workspace, whole, "peak") == [0, 1, 1, 0, 0, 0]
    parts = tools.detect_peaks(table, group_field="g", **settings)
    assert column(workspace, parts, "peak") == [0, 0, 0, 0, 1, 0]


# --- head/tail breaks


def test_head_tail_breaks(workspace: Workspace, context: RunContext) -> None:
    """The example of Jiang and Yin: 1, 1/2, 1/3 ... 1/10 have three classes.

    The means are 0.293 of all and 0.611 of the first three.
    """
    values = [1 / i for i in range(1, 11)]
    result = tools.head_tail_breaks(
        series(workspace, values), field="v", context=context
    )
    assert column(workspace, result, "class") == [3, 2, 2, *[1] * 7]
    assert "Limits: 0.292897, 0.611111" in log(context)


@pytest.mark.parametrize(
    ("values", "settings", "expected"),
    [
        # The mean of all is 11.5, that of the head 39, that of its head 64.
        ([1, 1, 2, 2, 3, 3, 4, 14, 64, 21], {}, [1] * 7 + [2, 3, 2]),
        ([1, 1, 2, 2, 3, 3, 4, 14, 64, 21], {"maximum_classes": 2}, [1] * 7 + [2] * 3),
        ([1, 1, 2, 2, 3, 3, 4, 14, 64, 21], {"largest_head": 20}, [1] * 7 + [2] * 3),
        ([1, 2, 3, 4], {}, [1, 1, 2, 2]),
        ([1, 2, 3, 4], {"largest_head": 50}, [1, 1, 2, 3]),
        # A value that equals the mean is in the lower class.
        ([1, 2, 3], {}, [1, 1, 2]),
        ([0.1, 0.1, 0.1], {}, [1, 1, 1]),
        ([5], {}, [1]),
        ([-9, None, 9], {}, [1, None, 2]),
        ([1, math.nan, math.inf, 3], {}, [1, None, None, 2]),
    ],
)
def test_classes(
    workspace: Workspace,
    context: RunContext,
    values: list[Any],
    settings: dict[str, Any],
    expected: list[Any],
) -> None:
    result = tools.head_tail_breaks(
        series(workspace, values), field="v", **settings, context=context
    )
    assert column(workspace, result, "class") == expected


# --- wrong use


@pytest.mark.parametrize(
    ("tool", "settings", "message"),
    [
        ("smooth_values", {"window": 4}, "must be an odd number"),
        ("smooth_values", {"window": 3, "degree": 3}, "less than the window"),
        ("smooth_values", {"field": "g"}, "does not hold plain numbers"),
        ("smooth_values", {"new_field": "v"}, "already exists"),
        ("detect_peaks", {"field": "x"}, 'no field "x"'),
        ("detect_peaks", {"minimum_prominence": -1}, "at least 0"),
        ("head_tail_breaks", {"largest_head": 0}, "at least 1"),
        ("head_tail_breaks", {"field": "g"}, "does not hold plain numbers"),
    ],
)
def test_errors(
    workspace: Workspace,
    context: RunContext,
    tool: str,
    settings: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ToolError, match=message):
        tools[tool](
            series(workspace, [1, 2]), **{"field": "v", **settings}, context=context
        )


@pytest.mark.parametrize("tool", ["smooth_values", "detect_peaks", "head_tail_breaks"])
def test_huge_numbers(workspace: Workspace, context: RunContext, tool: str) -> None:
    with pytest.raises(ToolError, match="too large to calculate"):
        tools[tool](series(workspace, [1, 2, 1e200, 3]), field="v", context=context)


def test_no_values(workspace: Workspace, context: RunContext) -> None:
    with pytest.raises(ToolError, match="has no values"):
        tools.head_tail_breaks(series(workspace, [None]), field="v", context=context)


def test_too_many_rows(
    workspace: Workspace, context: RunContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(attribute_series, "_MOST_ROWS", 2)
    with pytest.raises(ToolError, match="more than 2 values"):
        tools.detect_peaks(series(workspace, [1, 2, 3]), field="v", context=context)
