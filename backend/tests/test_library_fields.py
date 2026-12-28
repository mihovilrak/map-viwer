"""Parts of the attribute and table tools that need no database."""

from __future__ import annotations

import math

import pytest
from mapviewer import ToolError, catalogue, library, tools
from mapviewer.library import _fields
from mapviewer.library.attribute_fields import definitions, simple_name
from mapviewer.library.table_statistics import (
    chi_square_probability,
    f_probability,
    t_probability,
)
from mapviewer.library.table_summaries import bin_edges

library.load()


def test_tools_fit_the_catalogue() -> None:
    found = 0
    for entry in catalogue():
        if (
            entry.category not in ("Attribute table", "Table tools")
            and entry.group != "Reports and charts"
        ) or entry.id not in tools:
            continue
        found += 1
        tool = tools[entry.id]
        output = tool.outputs[0]
        assert tool.name == entry.name
        assert tool.help
        assert len(tool.inputs) == len(entry.inputs), entry.id
        assert output.type + ("+" if output.many else "") == entry.output, entry.id
        assert all(p.help for p in tool.params if p.kind != "boolean"), entry.id
        if "in_place" in entry.delivery:
            assert output.follows, entry.id
    assert found > 120


def test_lists_of_fields() -> None:
    assert _fields.field_names(' a, "b, c" ,a,, d\ne') == ["a", "b, c", "d", "e"]
    assert _fields.field_names("") == []
    assert _fields.field_names("5\" pipe, it's") == ['5" pipe', "it's"]


def test_items_and_numbers() -> None:
    assert _fields.split_items("a = 'x;y'; \"b;c\"\n d ;") == [
        "a = 'x;y'",
        '"b;c"',
        "d",
    ]
    assert _fields.numbers("1, 2;3.5  4", "limits") == [1, 2, 3.5, 4]
    for text in ("", "a", "nan"):
        with pytest.raises(ToolError, match="limits"):
            _fields.numbers(text, "limits")


@pytest.mark.parametrize("name", ["", " a", "a\n", "FID", "geom", "č" * 32, "used"])
def test_bad_names(name: str) -> None:
    with pytest.raises(ToolError):
        _fields.check_name(name, ["used"])


def test_labels_from_values() -> None:
    used = {"fid", "geom"}
    names = [_fields.label(v, used) for v in ("a", "a", None, "", "x\ny", "Geom")]
    assert names == ["a", "a_2", "(empty)", "(empty)_2", "x y", "Geom_"]


def test_definitions() -> None:
    assert definitions('a; "b ""c""": Integer; d = a = 1; e: text = \'x: = ;\'') == [
        ("a", None, None),
        ('b "c"', "integer", None),
        ("d", None, "a = 1"),
        ("e", "text", "'x: = ;'"),
    ]
    for text in ("", "a; a", "a: blob", "fid"):
        with pytest.raises(ToolError):
            definitions(text)


def test_simple_names() -> None:
    assert simple_name("Površina (km²)") == "povrsina_km2"
    assert simple_name("2020") == "f_2020"
    assert simple_name("---") == "field"


def test_bin_edges() -> None:
    assert bin_edges(0, 10, 4, None) == [0, 2.5, 5, 7.5, 10]
    assert bin_edges(3, 3, 4, None) == [3, 3]
    assert bin_edges(3, 11, 4, 5) == [0, 5, 10, 15]
    assert bin_edges(5, 10, 4, 5) == [5, 10, 15]
    with pytest.raises(ToolError):
        bin_edges(0, 1e9, 4, 1)


@pytest.mark.parametrize("x", [0.01, 0.5, 1.0, 2.5, 7.0, 40.0])
def test_probabilities(x: float) -> None:
    """Compare with cases that have a simple formula."""
    assert t_probability(x, 1) == pytest.approx(1 - 2 / math.pi * math.atan(x))
    assert t_probability(-x, 2) == pytest.approx(1 - x / math.sqrt(2 + x * x))
    assert f_probability(x, 2, 7) == pytest.approx((1 + 2 * x / 7) ** -3.5)
    assert f_probability(x * x, 1, 9) == pytest.approx(t_probability(x, 9))
    assert chi_square_probability(x, 1) == pytest.approx(math.erfc(math.sqrt(x / 2)))
    assert chi_square_probability(x, 4) == pytest.approx(math.exp(-x / 2) * (1 + x / 2))
    if x < 10:
        normal = math.erfc(x / math.sqrt(2))
        assert t_probability(x, 1e6) == pytest.approx(normal, rel=2e-3)


def test_probabilities_at_the_ends() -> None:
    assert t_probability(0, 5) == pytest.approx(1)
    assert t_probability(math.inf, 5) == 0
    assert f_probability(0, 2, 5) == pytest.approx(1)
    assert chi_square_probability(0, 5) == 1
    assert t_probability(2.2281388519649385, 10) == pytest.approx(0.05)
