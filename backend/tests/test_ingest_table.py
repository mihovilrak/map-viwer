"""Reading CSV files, without a database."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.services.ingest_table import inspect_csv, read_rows


def _write(tmp_path: Path, text: str, encoding: str = "utf-8") -> Path:
    path = tmp_path / "table.csv"
    path.write_bytes(text.encode(encoding))
    return path


@pytest.mark.parametrize(
    ("values", "type_"),
    [
        (["1", "-20", ""], "bigint"),
        (["1", "2.5"], "double precision"),
        (["2.5", "1"], "double precision"),
        (["1e5", ".5"], "double precision"),
        (["00123", "456"], "text"),
        (["456", "00123"], "text"),
        (["+385911234567"], "text"),
        (["12345678901234567", "1.5"], "text"),
        (["1.12345678901234567", "2"], "double precision"),
        (["12345678901234567890"], "text"),
        (["true", "FALSE"], "boolean"),
        (["2026-01-31", "2024/02/29"], "date"),
        (["2026-02-30"], "text"),
        (["2026-01-31 10:20", "2026-01-31T10:20:30.5"], "timestamp"),
        (["2026-01-31T10:20:30Z"], "timestamptz"),
        (["2026-01-31", "2026-01-31 10:20"], "text"),
        (["1", "x"], "text"),
        (["", ""], "text"),
        (["1,5"], "text"),
        (["nan"], "text"),
    ],
)
def test_types(tmp_path: Path, values: list[str], type_: str) -> None:
    path = _write(tmp_path, "id;v\n" + "".join(f"a;{v}\n" for v in values))
    assert inspect_csv(path).types == ("text", type_)


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_delimiters_and_quotes(tmp_path: Path, delimiter: str) -> None:
    text = f'"a, b"{delimiter}c\n"x\ny"{delimiter}"say ""hi"""\n\n'
    table = inspect_csv(_write(tmp_path, text))
    assert table.names == ("a, b", "c")
    assert list(read_rows(table)) == [["x\ny", 'say "hi"']]


@pytest.mark.parametrize(
    ("encoding", "found"),
    [
        ("utf-8", "utf-8-sig"),
        ("utf-8-sig", "utf-8-sig"),
        ("cp1250", "cp1250"),
        ("utf-16", "utf-16"),
    ],
)
def test_encodings(tmp_path: Path, encoding: str, found: str) -> None:
    table = inspect_csv(_write(tmp_path, "naziv,šifra\nŽupanja,1\n", encoding))
    assert table.encoding == found
    assert table.names == ("naziv", "šifra")
    assert list(read_rows(table)) == [["Županja", "1"]]


def test_unknown_encoding(tmp_path: Path) -> None:
    path = tmp_path / "table.csv"
    path.write_bytes(b"a,b\n\x81\xff,1\n")
    assert inspect_csv(path).encoding == "latin-1"


def test_names(tmp_path: Path) -> None:
    long = "ž" * 60
    table = inspect_csv(_write(tmp_path, f"fid,GEOM,a,a,,{long},2020\n1,2,3,4,5,6,7\n"))
    assert table.names[:5] == ("fid_1", "GEOM_1", "a", "a_2", "field_5")
    assert len(table.names[5].encode()) <= 63
    assert table.names[6] == "2020"


def test_rows_of_different_length(tmp_path: Path) -> None:
    table = inspect_csv(_write(tmp_path, "a,b\n1\n2,3,,\n"))
    assert list(read_rows(table)) == [["1", None], ["2", "3"]]
    with pytest.raises(ValueError, match="Line 3 has more values"):
        inspect_csv(_write(tmp_path, "a,b\n1,2\n1,2,3\n"))


def test_values_are_cleaned(tmp_path: Path) -> None:
    table = inspect_csv(_write(tmp_path, "n,d,t\n 5 ,2024/01/02, x \n"))
    assert table.types == ("bigint", "date", "text")
    assert list(read_rows(table)) == [["5", "2024-01-02", " x "]]


def test_text_columns(tmp_path: Path) -> None:
    table = inspect_csv(_write(tmp_path, "a,b\n1,2\n"), {1})
    assert table.types == ("bigint", "text")


@pytest.mark.parametrize("text", ["", "\n\n", ",,\n1,2,3\n"])
def test_no_header(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValueError, match="column names"):
        inspect_csv(_write(tmp_path, text))


def test_not_text(tmp_path: Path) -> None:
    path = tmp_path / "table.csv"
    path.write_bytes(b"a,b\n\x00\x01,2\n")
    with pytest.raises(ValueError, match="not a text file"):
        inspect_csv(path)


def test_header_only(tmp_path: Path) -> None:
    table = inspect_csv(_write(tmp_path, "a,b\n"))
    assert table.types == ("text", "text")
    assert list(read_rows(table)) == []
