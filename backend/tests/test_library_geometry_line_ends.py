"""Integration: line ends that go too far or not far enough."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from mapviewer import RunContext, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

MakeVector = Callable[..., Vector]

STREET = "LINESTRING(0 0,100 0)"
TEXT = "name, ST_AsText(geom, 6)"


def shapes(workspace: Workspace, layer: Vector) -> dict[str, str]:
    """Return the text of each line, without the words for the type."""
    return {
        name: text.partition("(")[2][:-1]
        for name, text in read_rows(workspace, layer, TEXT)
    }


# --- too long


def test_branches_are_no_overshoots(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """A short line that starts at another one does not cross it."""
    layer = make_vector(STREET, "LINESTRING(20 0,20 4)", "LINESTRING(40 -4,40 0)")
    result = tools.check_overshoots(layer, distance=5, context=context)
    assert read_rows(workspace, result, "fid") == []
    same = tools.trim_overshoots(layer, distance=5, context=context)
    assert shapes(workspace, same)["f2"] == "(20 0,20 4)"
    # A line that ends on it is a crossing for the line itself.
    tee = make_vector("LINESTRING(0 0,52 0)", "LINESTRING(50 0,50 30)")
    cut = tools.trim_overshoots(tee, distance=5, context=context)
    assert shapes(workspace, cut)["f1"] == "(0 0,50 0)"


def test_check_overshoots(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        STREET,
        "LINESTRING(20 -3,20 50)",  # starts 3 m past the street
        "LINESTRING(40 50,40 -8)",  # ends 8 m past it: too much
        "LINESTRING(60 50,60 0)",  # ends on it
        "LINESTRING(80 50,80 -2)",  # its end touches the next one
        "LINESTRING(80 -2,90 -2)",
    )
    result = tools.check_overshoots(layer, distance=5, context=context)
    columns = "feature_id, problem, other_id, overshoot, ST_AsText(geom)"
    assert read_rows(workspace, result, columns) == approx(
        [
            (
                *(2, "Start of the line goes past feature 1"),
                *(1, 3, "MULTIPOINT((20 -3))"),
            )
        ]
    )
    more = tools.check_overshoots(layer, distance=8, context=context)
    assert read_rows(workspace, more, "feature_id, overshoot") == approx(
        [(2, 3), (3, 8)]
    )


def test_the_last_crossing_counts(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(STREET, "LINESTRING(0 10,100 10)", "LINESTRING(50 -4,50 14)")
    result = tools.check_overshoots(layer, distance=5, context=context)
    columns = "problem, other_id, overshoot"
    assert read_rows(workspace, result, columns) == approx(
        [
            ("Start of the line goes past feature 1", 1, 4),
            ("End of the line goes past feature 2", 2, 4),
        ]
    )
    trimmed = tools.trim_overshoots(layer, distance=5, context=context)
    assert shapes(workspace, trimmed)["f3"] == "(50 0,50 10)"


def test_trim_overshoots(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        STREET,
        "LINESTRING Z (20 -3 1,20 50 2)",
        "LINESTRING(40 50,40 -8)",
        "MULTILINESTRING((70 9,70 -1),(300 0,300 9))",
        "LINESTRING(90 -2,90 2)",  # both sides are short, so nothing would be left
        "LINESTRING(500 0,500 9)",
        name="roads",
    )
    result = tools.trim_overshoots(layer, distance=5, context=context)
    assert shapes(workspace, result) == {
        "f1": "(0 0,100 0)",
        "f2": "(20 0,20 50)",
        "f3": "(40 50,40 -8)",
        "f4": "(70 9,70 0),(300 0,300 9)",
        "f5": "(90 -2,90 2)",
        "f6": "(500 0,500 9)",
    }
    assert "2 lines changed" in [entry.message for entry in context.entries]
    again = tools.check_overshoots(result, distance=1.5, context=context)
    assert read_rows(workspace, again, "fid") == []


def test_heights_stay_when_trimmed(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector("LINESTRING Z (0 0 5,100 0 5)", "LINESTRING Z (20 -5 1,20 5 3)")
    result = tools.trim_overshoots(layer, distance=5, context=context)
    # Both sides of the crossing are short, so nothing would be left of the line.
    assert shapes(workspace, result)["f2"] == "(20 -5 1,20 5 3)"
    longer = make_vector(
        "LINESTRING Z (0 0 5,100 0 5)", "LINESTRING Z (20 -5 1,20 15 5)"
    )
    result = tools.trim_overshoots(longer, distance=5, context=context)
    assert shapes(workspace, result)["f2"] == "(20 0 2,20 15 5)"


# --- too short


@pytest.mark.parametrize(
    ("direction", "expected"),
    [
        (
            "straight on",
            {
                "f2": "(20 0,20 3,20 50)",
                "f3": "(40 50,40 9)",
                "f4": "(60 23,62 3,62.3 0)",
                "f5": "(80 50,80 0)",
            },
        ),
        (
            "to the nearest place",
            {
                "f2": "(20 0,20 3,20 50)",
                "f3": "(40 50,40 9)",
                "f4": "(60 23,62 3,62 0)",
                "f5": "(80 50,80 0)",
            },
        ),
    ],
)
def test_extend_to_nearest_line(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    direction: str,
    expected: dict[str, str],
) -> None:
    layer = make_vector(
        STREET,
        "LINESTRING(20 3,20 50)",
        "LINESTRING(40 50,40 9)",
        "LINESTRING(60 23,62 3)",
        "LINESTRING(80 50,80 0)",
    )
    result = tools.extend_to_nearest_line(
        layer, distance=5, direction=direction, context=context
    )
    assert shapes(workspace, result) == {"f1": "(0 0,100 0)", **expected}


def test_extend_past_the_end(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """Straight on there is nothing, but the street is near."""
    layer = make_vector(STREET, "LINESTRING(150 3,103 3)")
    result = tools.extend_to_nearest_line(layer, distance=5, context=context)
    assert shapes(workspace, result)["f2"] == "(150 3,103 3)"
    result = tools.extend_to_nearest_line(
        layer, distance=5, direction="to the nearest place", context=context
    )
    assert shapes(workspace, result)["f2"] == "(150 3,103 3,100 0)"


def test_extend_both_ends_and_parts(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """The nearest of two lines on the way is taken; Z and M are those of the end."""
    layer = make_vector(
        "LINESTRING ZM (0 0 9 9,100 0 9 9)",
        "LINESTRING ZM (0 20 9 9,100 20 9 9)",
        "LINESTRING ZM (0 22 9 9,100 22 9 9)",
        "MULTILINESTRING ZM ((50 2 1 3,50 17 2 4),(0 90 5 5,9 90 5 5))",
    )
    result = tools.extend_to_nearest_line(layer, distance=6, context=context)
    assert (
        shapes(workspace, result)["f4"]
        == "(50 0 1 3,50 2 1 3,50 17 2 4,50 20 2 4),(0 90 5 5,9 90 5 5)"
    )


# --- short branches


def test_delete_short_line_ends(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    layer = make_vector(
        STREET,
        "LINESTRING(20 0,20 4)",  # a short branch
        "LINESTRING(40 0,40 9)",  # a long one
        "LINESTRING(60 0,60 3)",  # leads to the next one
        "LINESTRING(60 3,64 3)",  # a short branch of it
        "LINESTRING(300 0,300 4)",  # alone
        "MULTILINESTRING((80 0,82 4),(80 0,80 50))",
        "LINESTRING(90 0,91 1,92 0,90 0)",  # closed, so it has no ends
    )
    result = tools.delete_short_line_ends(layer, length=5, context=context)
    assert shapes(workspace, result) == {
        "f1": "(0 0,100 0)",
        "f3": "(40 0,40 9)",
        "f4": "(60 0,60 3)",
        "f6": "(300 0,300 4)",
        "f7": "(80 0,80 50)",
        "f8": "(90 0,91 1,92 0,90 0)",
    }
    again = tools.delete_short_line_ends(result, length=5, context=context)
    assert "f4" not in shapes(workspace, again)
    alone = tools.delete_short_line_ends(
        layer, length=5, isolated=True, context=context
    )
    assert "f6" not in shapes(workspace, alone)


def test_tolerance(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    """An end that is nearly on a line counts as connected with a larger tolerance."""
    layer = make_vector(STREET, "LINESTRING(20 0.05,20 4)")
    kept = tools.delete_short_line_ends(layer, length=5, context=context)
    assert "f2" in shapes(workspace, kept)
    gone = tools.delete_short_line_ends(layer, length=5, tolerance=0.1, context=context)
    assert "f2" not in shapes(workspace, gone)
    moved = tools.extend_to_nearest_line(
        layer, distance=1, tolerance=0.1, context=context
    )
    assert shapes(workspace, moved)["f2"] == "(20 0.05,20 4)"
    past = make_vector(STREET, "LINESTRING(20 -0.05,20 4)")
    for tolerance, count in ((0.001, 1), (0.1, 0)):
        found = tools.check_overshoots(
            past, distance=1, tolerance=tolerance, context=context
        )
        assert len(read_rows(workspace, found, "fid")) == count
        cut = tools.trim_overshoots(
            past, distance=1, tolerance=tolerance, context=context
        )
        wanted = "(20 0,20 4)" if count else "(20 -0.05,20 4)"
        assert shapes(workspace, cut)["f2"] == wanted


# --- all of them


@pytest.mark.parametrize("srid", [4326, 3857])
def test_distances_are_metres(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, srid: int
) -> None:
    flat = make_vector(
        "LINESTRING(500000 5000000,500100 5000000)",
        "LINESTRING(500050 5000040,500050 4999990)",
        "LINESTRING(500080 5000040,500080 5000010)",
        "LINESTRING(500020 5000000,500020 5000010)",
    )
    layer = workspace.create_vector(
        sql.SQL("SELECT fid, name, ST_Transform(geom, {}) AS geom FROM {}").format(
            sql.Literal(srid), workspace.relation(flat)
        ),
        srid=srid,
    )
    size = "ST_Length(ST_Transform(geom, 4326)::geography)"
    for distance, wanted in ((9.9, []), (10.1, [(2,)])):
        found = tools.check_overshoots(layer, distance=distance, context=context)
        assert read_rows(workspace, found, "feature_id") == wanted
    trimmed = tools.trim_overshoots(layer, distance=10.1, context=context)
    assert read_rows(workspace, trimmed, size)[1][0] == pytest.approx(40, rel=1e-3)
    longer = tools.extend_to_nearest_line(layer, distance=10.1, context=context)
    assert read_rows(workspace, longer, size)[2][0] == pytest.approx(40, rel=1e-3)
    fewer = tools.delete_short_line_ends(layer, length=10.1, context=context)
    assert read_rows(workspace, fewer, "name") == [("f1",), ("f2",), ("f3",)]


@pytest.mark.parametrize(
    ("tool", "settings"),
    [
        ("check_overshoots", {"distance": 5}),
        ("trim_overshoots", {"distance": 5}),
        ("extend_to_nearest_line", {"distance": 5}),
        ("delete_short_line_ends", {"length": 5}),
    ],
)
def test_no_other_lines(
    workspace: Workspace,
    make_vector: MakeVector,
    context: RunContext,
    tool: str,
    settings: dict[str, Any],
) -> None:
    """A single line stays as it is, and has no problems; points are refused."""
    result = tools[tool](make_vector(STREET), context=context, **settings)
    rows = read_rows(workspace, result, "fid")
    assert rows == ([] if tool.startswith("check") else [(1,)])
    with pytest.raises(ToolError, match="expected lines"):
        tools[tool](make_vector("POINT(0 0)"), context=context, **settings)
