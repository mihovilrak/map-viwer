# Expressions

Select by expression, the table filter and the field calculator share one small
language, similar to QGIS expressions. It is parsed by
`app/services/expressions.py`; the text itself never becomes part of an SQL
statement.

```text
"population" > 100000 AND "name" LIKE 'Z%'
CASE WHEN "population" > 500000 THEN 'large' ELSE 'small' END
round("population" / ($area / 1000000), 1)
```

## Values

| Syntax | Meaning |
| ------ | ------- |
| `"name"` | A field. Quotes are optional for simple names; write `""` for a quote inside a name. |
| `'text'` | Text. Write `''` for a quote inside it. |
| `12`, `1.5` | Numbers |
| `TRUE`, `FALSE`, `NULL` | Constants |

## Operators

| Kind | Operators |
| ---- | --------- |
| Arithmetic | `+ - * / %`; division by zero gives `NULL` |
| Text | <code>&#124;&#124;</code> joins text |
| Comparison | `= <> != < <= > >=` |
| Logic | `AND`, `OR`, `NOT` |
| Tests | `IN (…)`, `LIKE`, `ILIKE` (ignores case), `BETWEEN … AND …`, `IS NULL`, `IS NOT NULL` |
| Choice | `CASE WHEN … THEN … ELSE … END` |

As in SQL, comparing with `NULL` is never true; use `IS NULL`.

## Functions

| Kind | Functions |
| ---- | --------- |
| Numbers | `round(x[, digits])`, `abs`, `floor`, `ceil`, `sqrt`, `min(a, b, …)`, `max(a, b, …)` |
| Text | `lower`, `upper`, `trim`, `length`, `substr(text, start[, length])`, `replace(text, from, to)`, `concat(a, b, …)` |
| Conditions | `coalesce(a, b, …)`, `if(condition, then, else)` |
| Conversion | `to_int`, `to_real`, `to_string`, `to_date` |
| Dates | `year`, `month`, `day`, `now()` |

`min` and `max` compare their arguments within one row; there are no functions
over all rows.

## Geometry

| Variable | Meaning |
| -------- | ------- |
| `$id` | Feature id (`fid`) |
| `$area`, `$length` | Area in m² and length in m, measured on the ellipsoid |
| `$x`, `$y` | Longitude and latitude of the centroid |

## Limits

An expression can have up to 4000 characters and 30 nested levels. Errors name
the problem and its position, for example `(at character 5)`.
