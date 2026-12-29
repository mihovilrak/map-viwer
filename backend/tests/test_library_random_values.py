"""Tools with one simple example elsewhere, here with random data and by brute force."""

from __future__ import annotations

import collections
import itertools
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pyproj
import pytest
from mapviewer import RunContext, Table, ToolError, Vector, library, tools
from mapviewer.postgis import Workspace
from psycopg import sql
from scipy import stats
from test_library_rasters import Maker, cells, log, same

from conftest import approx, read_rows

pytestmark = pytest.mark.integration
library.load()

NAN = math.nan
MakeVector = Callable[..., Vector]
Point = tuple[float, float]
XY = "ST_X(ST_GeometryN(geom, 1)), ST_Y(ST_GeometryN(geom, 1))"
PATH = (
    "(SELECT array_agg(ARRAY[ST_X(p.geom), ST_Y(p.geom)] ORDER BY p.path)"
    " FROM ST_DumpPoints(t.geom) AS p)"
)


@pytest.fixture
def make(tmp_path: Path) -> Maker:
    folder = tmp_path / "rasters"
    folder.mkdir()
    return Maker(folder)


def spots(count: int, seed: int, size: float = 100) -> list[Point]:
    """Return random places."""
    rng = np.random.default_rng(seed)
    return [(x, y) for x, y in rng.uniform(0, size, (count, 2)).round(3).tolist()]


def text_of(points: list[Point]) -> str:
    return ", ".join(f"{x!r} {y!r}" for x, y in points)


def paths(count: int, length: int, seed: int) -> list[list[Point]]:
    """Return random lines."""
    places = spots(count * length, seed)
    return [places[i : i + length] for i in range(0, len(places), length)]


def lines(make_vector: MakeVector, ways: list[list[Point]]) -> Vector:
    return make_vector(*(f"LINESTRING({text_of(way)})" for way in ways))


def star(corners: int, seed: int) -> list[Point]:
    """Return the closed outline of a polygon with bays, around (50, 50)."""
    rng = np.random.default_rng(seed)
    ring = [
        (
            50 + r * math.cos(i * math.tau / corners),
            50 + r * math.sin(i * math.tau / corners),
        )
        for i, r in enumerate(rng.uniform(15, 50, corners).tolist())
    ]
    return [*ring, ring[0]]


def area(ring: list[Point]) -> float:
    """Return the area of a closed outline; more than 0 if counter-clockwise."""
    return sum(a[0] * b[1] - b[0] * a[1] for a, b in itertools.pairwise(ring)) / 2


def hull(points: list[Point]) -> list[Point]:
    """Return the closed convex hull (Andrew's monotone chain)."""

    def half(places: list[Point]) -> list[Point]:
        found: list[Point] = []
        for p in places:
            while len(found) > 1 and area([*found[-2:], p, found[-2]]) <= 0:
                found.pop()
            found.append(p)
        return found[:-1]

    places = sorted(set(points))
    ring = half(places) + half(places[::-1])
    return [*ring, ring[0]]


def nearest(point: Point, way: list[Point]) -> tuple[float, Point]:
    """Return the distance to a line, and its closest place."""
    best = (math.inf, point)
    for a, b in itertools.pairwise(way):
        dx, dy = b[0] - a[0], b[1] - a[1]
        share = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / (dx * dx + dy * dy)
        share = min(max(share, 0), 1)
        place = (a[0] + share * dx, a[1] + share * dy)
        best = min(best, (math.dist(point, place), place))
    return best


# --- distances


def test_nearest_places_on_lines(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    ways = paths(6, 4, 1)
    places = spots(25, 2)
    layer = make_vector(*(f"POINT({text_of([p])})" for p in places))
    others = lines(make_vector, ways)
    expected = []
    for place in places:
        found = [(*nearest(place, way), number) for number, way in enumerate(ways, 1)]
        expected.append(min(found))
    result = tools.closest_points(layer, others, context=context)
    rows = read_rows(workspace, result, f"{XY}, distance")
    assert rows == approx([(*p, d) for d, p, _ in expected])

    result = tools.shortest_lines_between_features(layer, others, context=context)
    rows = read_rows(workspace, result, f"{PATH}, distance, ST_Length(geom)")
    for (path, distance, length), place, (d, p, _) in zip(
        rows, places, expected, strict=True
    ):
        assert (distance, length) == pytest.approx((d, d))
        assert path[0] == pytest.approx(place)
        assert path[1] == pytest.approx(p)

    limit = float(np.median([d for d, *_ in expected])) * 1.001
    result = tools.snap_points_to_lines(
        layer, others, maximum_distance=limit, context=context
    )
    moved = [
        p if d <= limit else place
        for place, (d, p, _) in zip(places, expected, strict=True)
    ]
    assert read_rows(workspace, result, XY) == approx(moved)

    result = tools.extract_within_distance(
        layer, others, distance=limit, context=context
    )
    kept = [i for i, (d, *_) in enumerate(expected, 1) if d <= limit]
    assert [fid for (fid,) in read_rows(workspace, result, "fid")] == kept


def test_crossings_of_lines(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    one, two = paths(7, 3, 3), paths(6, 3, 4)
    expected = []
    for (i, a), (j, b) in itertools.product(enumerate(one, 1), enumerate(two, 1)):
        for (p, q), (r, s) in itertools.product(
            itertools.pairwise(a), itertools.pairwise(b)
        ):
            (ux, uy), (vx, vy) = (
                (q[0] - p[0], q[1] - p[1]),
                (s[0] - r[0], s[1] - r[1]),
            )
            cross = ux * vy - uy * vx
            wx, wy = r[0] - p[0], r[1] - p[1]
            t, u = (wx * vy - wy * vx) / cross, (wx * uy - wy * ux) / cross
            if 0 <= t <= 1 and 0 <= u <= 1:
                expected.append((f"f{i}", f"f{j}", p[0] + t * ux, p[1] + t * uy))
    result = tools.line_intersections(
        lines(make_vector, one), lines(make_vector, two), context=context
    )
    parts = (
        "(SELECT array_agg(ARRAY[ST_X(d.geom), ST_Y(d.geom)]) FROM ST_Dump(t.geom) d)"
    )
    rows = [
        (a, b, *place)
        for a, b, places in read_rows(workspace, result, f"name, name_2, {parts}")
        for place in places
    ]
    assert len(expected) > 20
    assert sorted(rows) == approx(sorted(expected))


# --- parts of shapes


def test_segments_of_lines(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    ways = paths(5, 6, 5)
    layer = lines(make_vector, ways)
    pieces = [
        (fid, number, a, b)
        for fid, way in enumerate(ways, 1)
        for number, (a, b) in enumerate(itertools.pairwise(way), 1)
    ]
    result = tools.explode_lines(layer, context=context)
    rows = read_rows(workspace, result, f"name, part, segment, {PATH}")
    assert [(n, p, s) for n, p, s, _ in rows] == [
        (f"f{i}", 1, k) for i, k, *_ in pieces
    ]
    for (*_, path), (_, _, a, b) in zip(rows, pieces, strict=True):
        assert (path[0], path[1]) == (pytest.approx(a), pytest.approx(b))
    result = tools.segment_midpoints(layer, context=context)
    assert read_rows(workspace, result, f"{XY}, length") == approx(
        [
            ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, math.dist(a, b))
            for _, _, a, b in pieces
        ]
    )
    result = tools.end_points(layer, context=context)
    assert read_rows(workspace, result, XY) == approx([way[-1] for way in ways])
    result = tools.reverse_line_direction(layer, context=context)
    for (path,), way in zip(read_rows(workspace, result, PATH), ways, strict=True):
        assert path == [pytest.approx(p) for p in way[::-1]]
    result = tools.line_sinuosity(layer, context=context)
    lengths = [sum(math.dist(a, b) for a, b in itertools.pairwise(w)) for w in ways]
    assert read_rows(workspace, result, "sinuosity") == approx(
        [
            (length / math.dist(way[0], way[-1]),)
            for length, way in zip(lengths, ways, strict=True)
        ]
    )


def test_hulls_and_rectangles(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    clouds = [spots(count, seed) for seed, count in enumerate((3, 5, 12, 40))]
    layer = make_vector(*(f"MULTIPOINT({text_of(cloud)})" for cloud in clouds))
    outlines = [hull(cloud) for cloud in clouds]
    result = tools.convex_hull(layer, context=context)
    rows = read_rows(workspace, result, "ST_Area(geom), ST_NPoints(geom)")
    assert rows == approx([(area(ring), len(ring)) for ring in outlines])

    # One side of the smallest rectangle lies on a side of the hull.
    smallest = []
    for ring in outlines:
        sizes = []
        for a, b in itertools.pairwise(ring):
            turn = math.atan2(b[1] - a[1], b[0] - a[0])
            c, s = math.cos(turn), math.sin(turn)
            along = [x * c + y * s for x, y in ring]
            across = [y * c - x * s for x, y in ring]
            sizes.append((max(along) - min(along)) * (max(across) - min(across)))
        smallest.append((min(sizes), 5))
    result = tools.oriented_minimum_bounding_box(layer, context=context)
    rows = read_rows(workspace, result, "ST_Area(geom), ST_NPoints(geom)")
    assert rows == approx(smallest)


def test_inside_of_polygons(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    rings = [star(corners, seed) for seed, corners in enumerate((5, 9, 24))]
    layer = make_vector(*(f"POLYGON(({text_of(ring)}))" for ring in rings))
    # The circle around the point touches the outline, and there is no larger one.
    result = tools.pole_of_inaccessibility(layer, context=context)
    for (x, y, distance), ring in zip(
        read_rows(workspace, result, f"{XY}, edge_distance"), rings, strict=True
    ):
        assert nearest((x, y), ring)[0] == pytest.approx(distance, abs=0.01)
        grid = itertools.product(np.arange(0, 101, 2.5).tolist(), repeat=2)
        within = [
            nearest(p, ring)[0]
            for p in grid
            if sum(
                (a[1] > p[1]) != (b[1] > p[1])
                and p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]
                for a, b in itertools.pairwise(ring)
            )
            % 2
        ]
        assert distance >= max(within) - 0.11

    for tool, corners in ((tools.triangulate_polygons, 4), (tools.subdivide, 8)):
        more = {"vertices": 8} if tool.id == "subdivide" else {}
        result = tool(layer, context=context, **more)
        sums: dict[str, float] = collections.defaultdict(float)
        for name, size, count in read_rows(
            workspace, result, "name, ST_Area(geom), ST_NPoints(geom)"
        ):
            sums[name] += size
            assert count <= corners
        assert sums == {
            f"f{i}": pytest.approx(area(ring)) for i, ring in enumerate(rings, 1)
        }


def test_triangles_between_points(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    places = spots(30, 6)
    layer = make_vector(*(f"POINT({text_of([p])})" for p in places))
    result = tools.delaunay_triangulation(layer, context=context)
    total = 0.0
    for (path,) in read_rows(workspace, result, PATH):
        a, b, c = (np.array(p) for p in path[:3])
        size = abs(area([tuple(p) for p in path]))
        total += size
        sides = [math.dist(b, c), math.dist(a, c), math.dist(a, b)]
        radius = math.prod(sides) / (4 * size)
        weights = [side**2 * (sum(s**2 for s in sides) - 2 * side**2) for side in sides]
        middle = np.average([a, b, c], axis=0, weights=weights)
        # No other point is in the circle around the triangle.
        assert min(math.dist(middle, p) for p in places) >= radius * (1 - 1e-6)
    assert total == pytest.approx(area(hull(places)))


# --- on the globe


def test_areas_on_the_globe(
    workspace: Workspace, make_vector: MakeVector, context: RunContext
) -> None:
    globe = pyproj.Geod(ellps="WGS84")
    rings = [
        [(x / 25 + 14, y / 25 + 43) for x, y in star(corners, corners)]
        for corners in (4, 11)
    ]
    layer = make_vector(*(f"POLYGON(({text_of(r)}))" for r in rings), srid=4326)
    result = tools.ellipsoidal_area(layer, context=context)
    assert read_rows(workspace, result, "ellipsoidal_area") == approx(
        [
            (
                abs(
                    globe.polygon_area_perimeter(
                        [x for x, _ in ring], [y for _, y in ring]
                    )[0]
                ),
            )
            for ring in rings
        ]
    )
    way = make_vector("LINESTRING(16 45, -74 40.7)", srid=4326)
    result = tools.geodesic_line(way, interval=100_000, context=context)
    [(path,)] = read_rows(workspace, result, PATH)
    bearing, _, length = globe.inv(16, 45, -74, 40.7)
    assert len(path) > length / 100_000
    legs = [globe.inv(*a, *b)[2] for a, b in itertools.pairwise(path)]
    assert max(legs) <= 100_001
    assert sum(legs) == pytest.approx(length, rel=1e-6)
    # PostGIS finds the places on a sphere, up to 3 km beside the way here.
    for lon, lat in path[1:-1]:
        far = globe.inv(16, 45, lon, lat)[2]
        assert globe.fwd(16, 45, bearing, far)[:2] == pytest.approx(
            (lon, lat), abs=0.03
        )


def geohash(lon: float, lat: float, length: int) -> tuple[str, list[float]]:
    """Return the code of a place, and the west, south, east and north of its cell."""
    limits = [[-180.0, 180.0], [-90.0, 90.0]]
    code, bits = "", 0
    for number in range(5 * length):
        axis = number % 2
        middle = sum(limits[axis]) / 2
        above = (lon, lat)[axis] >= middle
        limits[axis][0 if above else 1] = middle
        bits = bits * 2 + above
        if number % 5 == 4:
            code += "0123456789bcdefghjkmnpqrstuvwxyz"[bits]
            bits = 0
    (west, east), (south, north) = limits
    return code, [west, south, east, north]


@pytest.mark.parametrize("length", [1, 5, 8])
def test_geohash_there_and_back(
    workspace: Workspace, make_vector: MakeVector, context: RunContext, length: int
) -> None:
    places = [(16.0, 45.8), (-74.1, 40.7), (151.2, -33.9), (-0.1, -0.1)]
    layer = make_vector(*(f"POINT({text_of([p])})" for p in places), srid=4326)
    coded = tools.geohash_field(layer, length=length, context=context)
    expected = [geohash(*place, length) for place in places]
    assert read_rows(workspace, coded, "geohash") == [(code,) for code, _ in expected]
    back = tools.geometry_from_geohash(coded, geohash_field="geohash", context=context)
    box = "ST_XMin(geom), ST_YMin(geom), ST_XMax(geom), ST_YMax(geom)"
    assert read_rows(workspace, back, box) == approx([tuple(b) for _, b in expected])


# --- tables


def table(ws: Workspace, rows: Sequence[tuple[str | None, str, float | None]]) -> Table:
    values = sql.SQL(", ").join(
        sql.SQL("({}::text, {}::text, {}::double precision)").format(
            *map(sql.Literal, row)
        )
        for row in rows
    )
    return ws.create_table(
        sql.SQL("SELECT * FROM (VALUES {}) AS s(g, h, v)").format(values)
    )


def test_groups_of_random_rows(workspace: Workspace, context: RunContext) -> None:
    rng = np.random.default_rng(7)
    rows = [
        (
            [None, "a", "b", "č"][int(rng.integers(0, 4))],
            "xyz"[int(rng.integers(0, 3))],
            None if rng.random() < 0.1 else round(float(rng.normal(5, 2)), 2),
        )
        for _ in range(200)
    ]
    data = table(workspace, rows)

    result = tools.frequency_table(data, field="g", context=context)
    counts = collections.Counter(g for g, *_ in rows)
    found = read_rows(workspace, result, "g, count, percent, cumulative_percent")
    assert {g: n for g, n, *_ in found} == counts
    assert [n for _, n, *_ in found] == sorted(counts.values(), reverse=True)
    share = 0.0
    for _, n, percent, total in found:
        share += n / 2
        assert (float(percent), float(total)) == pytest.approx((n / 2, share), abs=0.02)

    result = tools.unique_values(data, fields="g, h", context=context)
    pairs = collections.Counter((g, h) for g, h, _ in rows)
    found = read_rows(workspace, result, "g, h, count")
    assert {(g, h): n for g, h, n in found} == pairs
    assert found[-1][0] is None

    result = tools.subtotals(
        data, group_fields="g, h", fields="v", statistics="sum, mean", context=context
    )
    for g, h, level, count, total, mean in read_rows(
        workspace, result, "g, h, level, rows, v_sum, v_mean"
    ):
        part = [
            v for a, b, v in rows if (level < 1 or a == g) and (level < 2 or b == h)
        ]
        known = [v for v in part if v is not None]
        assert count == len(part)
        assert (total, mean) == pytest.approx((sum(known), sum(known) / len(known)))
    assert len(read_rows(workspace, result, "fid")) == len(pairs) + 4 + 1

    report = tools.analysis_of_variance(
        data, field="v", group_field="h", context=context
    )
    groups = [[v for _, h, v in rows if h == x and v is not None] for x in "xyz"]
    f, p = stats.f_oneway(*groups)
    assert report.values["F"] == pytest.approx(f)
    assert report.values["P-value"] == pytest.approx(p)


# --- rasters


def test_volumes_and_areas(
    workspace: Workspace, make: Maker, context: RunContext
) -> None:
    rng = np.random.default_rng(8)
    before = rng.normal(100, 5, (30, 40)).round(2)
    after = before + rng.normal(0.5, 2, (30, 40)).round(2)
    before[rng.random((30, 40)) < 0.1] = NAN
    one, two = make(before, "float64", size=5), make(after, "float64", size=5)
    change = after - before
    result = tools.cut_and_fill(one, two, context=context)
    same(result, change, atol=1e-4)
    volumes = [25 * float(np.nansum(np.clip(s * change, 0, None))) for s in (-1, 1)]
    for word, volume in zip(("removed", "added"), volumes, strict=True):
        [line] = [x for x in log(context).splitlines() if word in x]
        text = line.split(": ")[1].split(" m³")[0].replace(",", "")
        assert float(text) == pytest.approx(volume, rel=2e-3)

    values = tools.raster_surface_volume(one, level=98, context=context).values
    above, below = (
        25 * float(np.nansum(np.clip(s * (before - 98), 0, None))) for s in (1, -1)
    )
    assert values["Volume above the level (m³)"] == pytest.approx(above, rel=2e-3)
    assert values["Volume below the level (m³)"] == pytest.approx(below, rel=2e-3)

    first, second = rng.integers(0, 4, (2, 30, 40))
    rasters = [make(x, "uint8", size=5, nodata=0) for x in (first, second)]
    result = tools.cross_tabulate_rasters(*rasters, context=context)
    used = (first > 0) & (second > 0)
    pairs = collections.Counter(
        zip(first[used].tolist(), second[used].tolist(), strict=True)
    )
    found = read_rows(workspace, result, "first, second, cells, area")
    assert {(a, b): n for a, b, n, _ in found} == pairs
    assert all(size == pytest.approx(25 * n, rel=2e-3) for *_, n, size in found)
    result = tools.unique_values_report(rasters[0], context=context)
    counts = collections.Counter(first[first > 0].tolist())
    for value, n, size, percent in read_rows(
        workspace, result, "value, cells, area, percent"
    ):
        assert n == counts[value]
        assert size == pytest.approx(25 * n, rel=2e-3)
        assert percent == pytest.approx(100 * n / sum(counts.values()), abs=0.01)


def test_indices_of_random_bands(make: Maker, context: RunContext) -> None:
    rng = np.random.default_rng(9)
    bands = rng.uniform(0, 1, (6, 20, 25)).round(4)
    bands[2, 3, 4], bands[:, 0, 0] = NAN, 0
    image = make(bands, "float64")
    names = {
        name: bands[number]
        for number, name in enumerate(
            ("blue", "green", "red", "near_infrared", "shortwave_infrared")
        )
    }
    numbers = {name: number for number, name in enumerate(names, 1)}

    def index(tool: str, one: str, two: str, **settings: int) -> None:
        a, b = names[one], names[two]
        with np.errstate(invalid="ignore"):
            expected = np.where(a + b == 0, NAN, (a - b) / (a + b))
        result = tools[tool](image, context=context, **settings)
        same(result, expected, atol=1e-6)

    for tool, one, two in (
        ("ndvi", "near_infrared", "red"),
        ("ndwi", "green", "near_infrared"),
        ("mndwi", "green", "shortwave_infrared"),
        ("ndmi", "near_infrared", "shortwave_infrared"),
        ("ndbi", "shortwave_infrared", "near_infrared"),
        ("nbr", "near_infrared", "shortwave_infrared"),
    ):
        index(tool, one, two, **{one: numbers[one], two: numbers[two]})
    index("custom_normalized_difference", "red", "blue", first_band=3, second_band=1)

    b, r, n = names["blue"], names["red"], names["near_infrared"]
    with np.errstate(divide="ignore"):
        expected = 2.5 * (n - r) / (n + 6 * r - 7.5 * b + 1)
    settings = {k: numbers[k] for k in ("blue", "red", "near_infrared")}
    found = cells(tools.evi(image, context=context, **settings))
    usual = np.abs(expected) < 100
    np.testing.assert_allclose(found[usual], expected[usual], rtol=1e-4, atol=1e-5)
    same(
        tools.evi(
            make(bands * 10_000, "float64"), scale=10_000, context=context, **settings
        ),
        found,
        rtol=1e-3,
        atol=1e-4,
    )


def test_wetness_index(make: Maker, context: RunContext) -> None:
    rng = np.random.default_rng(10)
    drained, slope = rng.integers(1, 900, (12, 15)), rng.uniform(0, 40, (12, 15))
    slope[0, 0] = 0
    rasters = make(drained, "float64", size=20), make(slope, "float64", size=20)
    for least in (0.1, 5):
        result = tools.topographic_wetness_index(
            *rasters, least_slope=least, context=context
        )
        # Cells times their area, divided by their width.
        expected = np.log(drained * 20 / np.tan(np.radians(np.maximum(slope, least))))
        same(result, expected, atol=0.02)


def test_wrong_bands(make: Maker, context: RunContext) -> None:
    image = make(np.ones((2, 3, 3)))
    with pytest.raises(ToolError, match="band"):
        tools.ndwi(image, green=1, near_infrared=5, context=context)
