"""Attribute table: find texts that are nearly the same."""

from __future__ import annotations

import dataclasses
import re
import unicodedata
from collections.abc import Callable, Iterator, Sequence
from typing import Any, LiteralString

import numpy as np
from psycopg import sql
from scipy import sparse

from mapviewer.context import RunContext
from mapviewer.data import Table
from mapviewer.errors import ToolError
from mapviewer.expressions import identifier
from mapviewer.library._fields import RESULT, ROWS, Rows, field_names, new_field
from mapviewer.library._raster import stage
from mapviewer.library.attribute_fields import LETTERS
from mapviewer.library.table_joins import FIELDS_TO_ADD, PREFIX
from mapviewer.postgis import unique_name
from mapviewer.tools import Param, Port, tools

MAX_TEXTS = 200_000
"""Most different texts that are compared by their groups of letters."""

MAX_LETTERS = 2_000
"""Longest text that is compared letter by letter."""

_MOST_STEPS = 3_000_000_000
_MOST_PAIRS = 1_000_000
_MOST_TOGETHER = 50_000_000
_BLOCK = 2_000_000
_GROUPS_OF_LETTERS, _LETTERS = "groups of letters", "single letters"

METHOD = Param(
    "method",
    "choice",
    _GROUPS_OF_LETTERS,
    choices=(_GROUPS_OF_LETTERS, _LETTERS),
    help="What is compared: groups of three letters, which is fast and does not mind"
    " the order of the words, or letter by letter, which suits short codes and names",
)
SIMILARITY = Param(
    "minimum_similarity",
    "number",
    0.5,
    minimum=0.05,
    maximum=1,
    help="From 0 (nothing in common) to 1 (the same); lower finds more, also wrong"
    " ones",
)
IGNORE_CASE = Param("ignore_case", "boolean", True, help="A and a are the same")
IGNORE_ACCENTS = Param("ignore_accents", "boolean", True, help="č and c are the same")


def simplified(text: str, ignore_case: bool, ignore_accents: bool) -> str:
    """Return a text without the differences that do not matter.

    Letters that are written with a combining accent equal those with one of their own.
    """
    text = unicodedata.normalize("NFC", text)
    if ignore_accents:
        text = "".join(LETTERS.get(c, c) for c in text)
        text = "".join(
            c
            for c in unicodedata.normalize("NFD", text)
            if not unicodedata.combining(c)
        )
    if ignore_case:
        text = text.casefold()
    return unicodedata.normalize("NFC", text)


# --- how similar texts are


def letter_groups(text: str) -> set[str]:
    """Return the groups of three letters in the words of a text.

    Two spaces are added before each word and one after it, as pg_trgm does. Texts
    without letters or digits, such as an emoji, count as they are.
    """
    words = re.findall(r"[^\W_]+", text) or text.split()
    return {
        padded[i : i + 3]
        for word in words
        for padded in (f"  {word} ",)
        for i in range(len(padded) - 2)
    }


class _LetterGroups:
    """Compares texts by the share of common groups of three letters."""

    def __init__(self, texts: Sequence[str]) -> None:
        """Prepare the texts that others are compared with."""
        self.places: dict[str, int] = {}
        self.table = self._table(texts, grow=True)
        self.sizes = np.asarray(self.table.sum(axis=1)).ravel()

    def _table(self, texts: Sequence[str], *, grow: bool) -> Any:
        """Return which groups are in which text; the last column is for new ones."""
        starts, columns, unknown = [0], [], []
        for text in texts:
            groups = letter_groups(text)
            if grow:
                for group in groups:
                    self.places.setdefault(group, len(self.places))
            known = [self.places[g] for g in groups if g in self.places]
            unknown.append(len(groups) - len(known))
            columns += known
            starts.append(len(columns))
        self.unknown = np.array(unknown, float)
        return sparse.csr_array(
            (np.ones(len(columns), "float32"), columns, starts),
            shape=(len(texts), max(1, len(self.places))),
        )

    def rows(
        self, texts: Sequence[str], least: float
    ) -> Iterator[tuple[int, Any, Any]]:
        """Return the similar texts for each text: its place, their places, values."""
        turned = self.table.T.tocsr()
        for start in range(0, len(texts), 100):
            part = self._table(texts[start : start + 100], grow=False)
            sizes = np.asarray(part.sum(axis=1)).ravel() + self.unknown
            common = (part @ turned).tocsr()
            for i in range(common.shape[0]):
                span = slice(common.indptr[i], common.indptr[i + 1])
                places, shared = common.indices[span], common.data[span]
                value = shared / (sizes[i] + self.sizes[places] - shared)
                kept = value >= least - 1e-6
                order = np.argsort(places[kept])
                yield start + i, places[kept][order], value[kept][order]


def distances(first: Sequence[str], second: Sequence[str]) -> np.ndarray:
    """Count the letters to insert, delete or replace between texts (Levenshtein).

    Args:
        first: Texts.
        second: As many other texts; the first is compared with the first, and so on.
    """
    result = np.empty(len(first), int)
    order = sorted(range(len(first)), key=lambda i: (len(first[i]), len(second[i])))
    start = 0
    while start < len(order):
        # Similar lengths together, so that little of the tables is empty.
        end, wide = start + 1, len(second[order[start]])
        while end < len(order):
            wide = max(wide, len(second[order[end]]))
            if (end + 1 - start) * (wide + 1) > _BLOCK:
                break
            end += 1
        places = order[start:end]
        a, long_a = _codes([first[i] for i in places])
        b, long_b = _codes([second[i] for i in places])
        result[places] = _count(a, long_a, b, long_b)
        start = end
    return result


def _codes(texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return the characters of texts as a table of numbers, and their lengths."""
    lengths = np.array([len(t) for t in texts])
    codes = np.zeros((len(texts), lengths.max(initial=0)), "int32")
    for row, text in zip(codes, texts, strict=True):
        row[: len(text)] = np.frombuffer(text.encode("utf-32-le", "replace"), "int32")
    return codes, lengths


def _count(
    a: np.ndarray, long_a: np.ndarray, b: np.ndarray, long_b: np.ndarray
) -> np.ndarray:
    steps = np.arange(b.shape[1] + 1, dtype="int32")
    line = np.broadcast_to(steps, (len(b), len(steps))).copy()
    everything = np.arange(len(b))
    result = line[everything, long_b].copy()
    for i in range(a.shape[1]):
        changed = np.empty_like(line)
        changed[:, 0] = i + 1
        changed[:, 1:] = np.minimum(
            line[:, :-1] + (b != a[:, i, None]), line[:, 1:] + 1
        )
        # A letter that is inserted costs one more than its neighbour on the left.
        line = np.minimum.accumulate(changed - steps, axis=1) + steps
        ends = long_a == i + 1
        result[ends] = line[everything[ends], long_b[ends]]
    return result


class _SingleLetters:
    """Compares texts letter by letter."""

    def __init__(self, texts: Sequence[str]) -> None:
        """Prepare the texts that others are compared with."""
        lengths = np.array([len(t) for t in texts], int)
        order = np.argsort(lengths, kind="stable")
        self.total = int(lengths.sum())
        self.blocks = []
        start = 0
        while start < len(order):
            # Similar lengths together, so that little of the tables is empty.
            size = (lengths[order[start:]] + 1) * np.arange(1, len(order) - start + 1)
            end = start + max(1, int(np.searchsorted(size, _BLOCK // 4)))
            places = order[start:end]
            self.blocks.append((places, *_codes([texts[p] for p in places])))
            start = end

    def rows(
        self, texts: Sequence[str], least: float
    ) -> Iterator[tuple[int, Any, Any]]:
        """Return the similar texts for each text: its place, their places, values."""
        if sum(map(len, texts)) * self.total > _MOST_STEPS:
            raise ToolError(
                "There are too many different texts to compare them letter by letter;"
                f' choose the method "{_GROUPS_OF_LETTERS}"'
            )
        for i, text in enumerate(texts):
            code, _ = _codes([text])
            found = [np.empty(0, int)]
            values = [np.empty(0)]
            for places, codes, lengths in self.blocks:
                longest = np.maximum(lengths, len(text))
                # The distance is at least the difference of the lengths.
                longest = np.maximum(longest, 1)
                near = 1 - np.abs(lengths - len(text)) / longest >= least - 1e-9
                if not near.any():
                    continue
                size, longest = lengths[near], longest[near]
                count = _count(
                    code, np.full(len(size), len(text)), codes[near, : size.max()], size
                )
                value = 1 - count / longest
                kept = value >= least - 1e-9
                found.append(places[near][kept])
                values.append(value[kept])
            places, value = np.concatenate(found), np.concatenate(values)
            order = np.argsort(places)
            yield i, places[order], value[order]


_METHODS: dict[str, Callable[[Sequence[str]], _LetterGroups | _SingleLetters]] = {
    _GROUPS_OF_LETTERS: _LetterGroups,
    _LETTERS: _SingleLetters,
}


@dataclasses.dataclass(slots=True, frozen=True)
class Text:
    """A text of a field.

    Attributes:
        text: As it is in the table.
        simple: What is compared.
        count: How many rows have it.
        fid: The first of these rows.
    """

    text: str
    simple: str
    count: int
    fid: int


def _texts(
    t: Rows, field: str, method: str, ignore_case: bool, ignore_accents: bool
) -> list[Text]:
    """Return the different texts of a field, the most frequent first."""
    value = t.text(field)
    [(longest, together)] = t.query(
        sql.SQL(
            "SELECT coalesce(max(char_length({v})), 0),"
            " coalesce(sum(char_length({v})), 0) FROM {rows} AS t"
        ).format(v=value, rows=t.source)
    )
    most = MAX_LETTERS if method == _LETTERS else 100_000
    if longest > most:
        raise ToolError(f'"{field}" has texts with more than {most:,} characters')
    if together > _MOST_TOGETHER:
        raise ToolError(f'The texts in "{field}" are too long to compare them')
    found = t.query(
        sql.SQL(
            'SELECT ({}) COLLATE "C", count(*), min(t.fid) FROM {} AS t'
            " WHERE {} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT {}"
        ).format(value, t.source, value, sql.Literal(MAX_TEXTS + 1))
    )
    if len(found) > MAX_TEXTS:
        raise ToolError(f'"{field}" has more than {MAX_TEXTS:,} different texts')
    texts = [
        Text(
            text,
            simplified(" ".join(text.split()), ignore_case, ignore_accents),
            count,
            fid,
        )
        for text, count, fid in found
    ]
    return [text for text in texts if text.simple]


@tools.tool(
    "fuzzy_match",
    "Fuzzy match",
    inputs=[ROWS, Port("other", "table", help="Table or layer to look in")],
    outputs=[RESULT],
    params=[
        Param("field", "field", help="Field of rows with the names to look for"),
        Param("other_field", "field", help="Field of other with the names to find"),
        METHOD,
        SIMILARITY,
        IGNORE_CASE,
        IGNORE_ACCENTS,
        FIELDS_TO_ADD,
        PREFIX,
    ],
)
def fuzzy_match(
    context: RunContext,
    rows: Table,
    other: Table,
    field: str,
    other_field: str,
    method: str,
    minimum_similarity: float,
    ignore_case: bool,
    ignore_accents: bool,
    fields_to_add: str,
    prefix: str,
) -> Table:
    """Find the most similar name in another table, and add its fields.

    For names that were typed differently, such as "Sveti Ivan Zelina" and "Sv. Ivan
    Zelina". All rows are kept; those without a name that is similar enough get empty
    fields. The field "similarity" tells how similar the names are: sort by it and look
    at the lowest ones, because similar names can mean different things.

    - Groups of three letters: the share of groups that both names have.
    - Single letters: 1 minus the letters to change, divided by the longer length.

    If several names are equally similar, the first one by its characters is used, and
    of several rows with this name, the one with the lowest id. For equal names, "Join
    by field" is faster and can give all matches.
    """
    t, o = Rows(context, rows), Rows(context, other)
    chosen = field_names(fields_to_add)
    for name in chosen:
        o.column(name)
    wanted = _texts(t, field, method, ignore_case, ignore_accents)
    offered = _texts(o, other_field, method, ignore_case, ignore_accents)
    offered.sort(key=lambda text: text.text)

    def matches() -> Iterator[tuple[str, int, float]]:
        if not offered:
            return
        compare = _METHODS[method]([text.simple for text in offered])
        texts = [text.simple for text in wanted]
        for i, places, values in compare.rows(texts, minimum_similarity):
            if i % 100 == 0:
                context.check_cancelled()
                context.progress(0.9 * i / len(texts))
            if len(places):
                best = int(np.argmax(values.round(6)))
                yield wanted[i].text, offered[places[best]].fid, _share(values[best])

    found, _ = stage(t.ws, ["text", "bigint", "double precision"], matches())
    attributes, names = t.ws.attributes(t.data, "t")
    added, more = t.ws.attributes(
        o.data,
        "o",
        exclude=[n for n in o.names if chosen and n not in chosen],
        prefix=prefix,
        taken=names,
    )
    similarity = unique_name("similarity", {"fid", "geom", *names, *more})
    result = t.ws.create_like(
        t.data,
        sql.SQL(
            "SELECT t.fid {} {} {}, s.c2 AS {} FROM {} AS t"
            " LEFT JOIN {} AS s ON s.c0 = {} LEFT JOIN {} AS o ON o.fid = s.c1"
        ).format(
            t.ws.geometry(t.data, "t"),
            attributes,
            added,
            identifier(similarity),
            t.source,
            found,
            t.text(field),
            o.source,
        ),
        name=f"{t.data.name} with {o.data.name or 'other'}",
        context=context,
    )
    check = Rows(context, result)
    (matched, total) = check.counts(
        sql.SQL("{} IS NOT NULL").format(check.ref(similarity)), sql.SQL("true")
    )
    context.log(f"{matched} of {total} rows have a similar name")
    return result


def _share(value: float) -> float:
    return min(1.0, round(float(value), 6))


@tools.tool(
    "group_similar_values",
    "Group similar values",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("field", "field", help="Field with names or other texts"),
        METHOD,
        SIMILARITY,
        IGNORE_CASE,
        IGNORE_ACCENTS,
        new_field("main_spelling"),
    ],
)
def group_similar_values(
    context: RunContext,
    rows: Table,
    field: str,
    method: str,
    minimum_similarity: float,
    ignore_case: bool,
    ignore_accents: bool,
    new_field: str,
) -> Table:
    """Find spelling variants of the same name, and write the most frequent one.

    The texts are looked at from the most to the least frequent. A text that is similar
    to a main spelling belongs to it, and to the most similar one if there are several;
    otherwise it becomes a main spelling itself. So a text is always similar to its main
    spelling, but two variants of it need not be similar to each other.

    The field "similarity" tells how similar a text is to its main spelling, from 0
    to 1. Check the new field before you use it in place of the old one. The log lists
    the largest groups.
    """
    t = Rows(context, rows)
    name = t.new(new_field)
    texts = _texts(t, field, method, ignore_case, ignore_accents)
    main = np.zeros(len(texts), bool)
    members: dict[int, list[str]] = {}
    found = []
    if texts:
        simple = [text.simple for text in texts]
        compare = _METHODS[method](simple)
        for i, places, values in compare.rows(simple, minimum_similarity):
            if i % 100 == 0:
                context.check_cancelled()
                context.progress(0.9 * i / len(texts))
            known = main[places]
            leader, share = i, 1.0
            if known.any():
                best = int(np.argmax(values[known].round(6)))
                leader, share = int(places[known][best]), _share(values[known][best])
                members.setdefault(leader, []).append(texts[i].text)
            else:
                main[i] = True
            found.append((texts[i].text, texts[leader].text, share))
    context.log(f"{len(texts)} different texts, {int(main.sum())} main spellings")
    largest = sorted(members.items(), key=lambda item: (-len(item[1]), item[0]))
    for leader, variants in largest[:20]:
        listed = ", ".join(v[:60] for v in variants[:10])
        more = ", ..." if len(variants) > 10 else ""
        context.log(f"{texts[leader].text[:60]}: {listed}{more}")
    table, _ = stage(t.ws, ["text", "text", "double precision"], found)
    return t.store(
        {
            name: sql.SQL("s.c1"),
            unique_name("similarity", {"fid", "geom", name, *t.names}): sql.SQL("s.c2"),
        },
        joins=sql.SQL(" LEFT JOIN {} AS s ON s.c0 = {}").format(table, t.text(field)),
    )


_NUMBER, _SIMILARITY = "number of letters", "similarity from 0 to 1"


@tools.tool(
    "edit_distance",
    "Edit distance",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("field", "field", help="Field with the first text"),
        Param("other_field", "field", help="Field with the text to compare it with"),
        Param(
            "result",
            "choice",
            _NUMBER,
            choices=(_NUMBER, _SIMILARITY),
            help="The letters to change, or 1 minus their share of the longer text",
        ),
        Param("ignore_case", "boolean", False, help="A and a are the same"),
        Param("ignore_accents", "boolean", False, help="č and c are the same"),
        new_field("distance"),
    ],
)
def edit_distance(
    context: RunContext,
    rows: Table,
    field: str,
    other_field: str,
    result: str,
    ignore_case: bool,
    ignore_accents: bool,
    new_field: str,
) -> Table:
    """Count how many letters are different between two fields of a row.

    This is the smallest number of letters to insert, delete or replace to turn one
    text into the other (Levenshtein distance): 0 for equal texts, and 3 for "kitten"
    and "sitting". Two letters that changed places count as 2. Rows without one of the
    texts, and texts with more than 2,000 characters, get no number.

    To look for similar names in another table, use "Fuzzy match".
    """
    t = Rows(context, rows)
    name = t.new(new_field)
    first, second = t.text(field), t.text(other_field)
    longer = sql.SQL("greatest(char_length({}), char_length({}))").format(first, second)
    limit = sql.Literal(MAX_LETTERS)
    (long,) = t.counts(
        sql.SQL("{} > {} AND {} || {} IS NOT NULL").format(longer, limit, first, second)
    )
    t.warn(long, f"are longer than {MAX_LETTERS:,} characters and were left out")
    found = t.query(
        sql.SQL(
            "SELECT DISTINCT {a}, {b} FROM {rows} AS t"
            " WHERE {a} || {b} IS NOT NULL AND {longer} <= {limit} LIMIT {most}"
        ).format(
            a=first,
            b=second,
            rows=t.source,
            longer=longer,
            limit=limit,
            most=sql.Literal(_MOST_PAIRS + 1),
        )
    )
    if len(found) > _MOST_PAIRS:
        raise ToolError(f"There are more than {_MOST_PAIRS:,} different pairs of texts")

    def pairs() -> Iterator[tuple[str, str, float]]:
        for start in range(0, len(found), 10_000):
            context.check_cancelled()
            context.progress(0.9 * start / len(found))
            part = found[start : start + 10_000]
            a, b = (
                [simplified(row[i], ignore_case, ignore_accents) for row in part]
                for i in (0, 1)
            )
            for row, x, y, count in zip(part, a, b, distances(a, b), strict=True):
                share = _share(1 - count / max(len(x), len(y), 1))
                yield *row, int(count) if result == _NUMBER else share

    kind: LiteralString = "integer" if result == _NUMBER else "double precision"
    table, _ = stage(t.ws, ["text", "text", kind], pairs())
    return t.store(
        {name: sql.SQL("s.c2")},
        joins=sql.SQL(" LEFT JOIN {} AS s ON s.c0 = {} AND s.c1 = {}").format(
            table, first, second
        ),
    )


# --- how names sound

_SOUNDEX = {
    letter: str(number)
    for number, letters in enumerate(("bfpv", "cgjkqsxz", "dt", "l", "mn", "r"), 1)
    for letter in letters
}


def soundex(text: str) -> str:
    """Return the American Soundex code of a name, such as R163 for Robert.

    Returns:
        A letter and three digits; empty if there are no Latin letters.
    """
    letters = [c for c in simplified(text, True, True) if "a" <= c <= "z"]
    if not letters:
        return ""
    code, last = letters[0].upper(), _SOUNDEX.get(letters[0], "")
    for letter in letters[1:]:
        number = _SOUNDEX.get(letter, "")
        if number and number != last:
            code += number
        if letter not in "hw":  # these do not separate equal sounds
            last = number
    return code[:4].ljust(4, "0")


def cologne(text: str) -> str:
    """Return the Cologne phonetic code of a name, such as 657 for Müller.

    Returns:
        Digits, as many as there are different sounds; empty without Latin letters.
    """
    letters = [c for c in simplified(text, True, True) if "a" <= c <= "z"]
    code = ""
    for i, letter in enumerate(letters):
        before = letters[i - 1] if i else ""
        after = letters[i + 1] if i + 1 < len(letters) else ""
        code += _cologne_digit(letter, before, after)
    code = re.sub(r"(.)\1+", r"\1", code)
    return code[:1] + code[1:].replace("0", "")


def _cologne_digit(letter: str, before: str, after: str) -> str:
    match letter:
        case "h":
            return ""
        case "b":
            return "1"
        case "p":
            return "3" if after == "h" else "1"
        case "d" | "t":
            return "8" if after and after in "csz" else "2"
        case "f" | "v" | "w":
            return "3"
        case "g" | "k" | "q":
            return "4"
        case "c":
            hard = "ahkloqrux" if not before else "ahkoqux"
            soft = before and before in "sz"
            return "4" if after and after in hard and not soft else "8"
        case "x":
            return "8" if before and before in "ckq" else "48"
        case "l":
            return "5"
        case "m" | "n":
            return "6"
        case "r":
            return "7"
        case "s" | "z":
            return "8"
        case _:
            return "0"


_CODES = {"Soundex (English)": soundex, "Cologne phonetics (German)": cologne}


@tools.tool(
    "phonetic_code",
    "Phonetic code",
    inputs=[ROWS],
    outputs=[RESULT],
    params=[
        Param("field", "field", help="Field with names"),
        Param(
            "method",
            "choice",
            "Soundex (English)",
            choices=tuple(_CODES),
            help="Made for names in this language",
        ),
        Param(
            "each_word",
            "boolean",
            False,
            help="A code for every word, separated by spaces; otherwise one for the"
            " whole text",
        ),
        new_field("sound"),
    ],
)
def phonetic_code(
    context: RunContext,
    rows: Table,
    field: str,
    method: str,
    each_word: bool,
    new_field: str,
) -> Table:
    """Write a code for how a name sounds, so that similar names get the same one.

    Join or group by the code to find names such as Meier, Mayer and Maier.

    - Soundex is a letter and three digits: Robert and Rupert are both R163.
    - Cologne phonetics are digits: Müller and Miller are both 657.

    Accents do not matter, so č counts as c. Texts without Latin letters get no code.
    Names of other languages are written with other rules, so the codes fit less well.
    """
    t = Rows(context, rows)
    name = t.new(new_field)
    code = _CODES[method]
    value = t.text(field)
    found = t.query(
        sql.SQL(
            "SELECT DISTINCT {v} FROM {} AS t WHERE {v} IS NOT NULL LIMIT {}"
        ).format(t.source, sql.Literal(_MOST_PAIRS + 1), v=value)
    )
    if len(found) > _MOST_PAIRS:
        raise ToolError(f'"{field}" has more than {_MOST_PAIRS:,} different texts')

    def codes() -> Iterator[tuple[str, str | None]]:
        for (text,) in found:
            parts = re.split(r"[\W_]+", text) if each_word else [text]
            yield text, " ".join(filter(None, map(code, parts))) or None

    table, _ = stage(t.ws, ["text", "text"], codes())
    return t.store(
        {name: sql.SQL("s.c1")},
        joins=sql.SQL(" LEFT JOIN {} AS s ON s.c0 = {}").format(table, value),
    )
