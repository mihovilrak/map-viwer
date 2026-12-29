"""The math of interpolation and kriging, without a database."""

from __future__ import annotations

import math

import numpy as np
import pytest
from mapviewer import RunContext, ToolError
from mapviewer.library import _kriging as kr
from mapviewer.library._raster import Points
from mapviewer.library._sites import KERNELS, Sites, natural_surface, radial_surface
from scipy.spatial import KDTree

CORNERS = np.array([[0, 0], [10, 0], [0, 10], [10, 10]], float)


def sites(places: np.ndarray, values: np.ndarray) -> Sites:
    return Sites(np.asarray(places, float), np.asarray(values, float), np.zeros(2))


def cloud(seed: int, count: int, size: float = 100) -> tuple[np.ndarray, np.ndarray]:
    random = np.random.default_rng(seed)
    return random.uniform(-size / 2, size / 2, (count, 2)), random.normal(5, 2, count)


class TestSites:
    def test_same_places_are_joined(self) -> None:
        context = RunContext()
        xs = np.array([30.0, 10, 30, 10, 20])
        ys = np.array([5.0, 5, 5, 5.0001, 9])
        found = Sites.of(context, Points([], xs, ys, np.array([1.0, 2, 4, 6, 0.1])))
        assert (found.places + found.middle).tolist() == [[30, 5], [10, 5], [20, 9]]
        assert found.values.tolist() == [2.5, 4, 0.1]
        assert "2 points share a place" in context.entries[0].message

    @pytest.mark.parametrize(
        ("places", "problem"),
        [
            ([[0, 0], [1, 1], [5, 5]], True),
            ([[0, 0]], True),
            ([[0, 0], [1, 0]], True),
            ([[0, 0], [100, 1e-9], [200, 0]], True),
            ([[0, 0], [100, 1], [200, 0]], False),
        ],
    )
    def test_area(self, places: list[list[float]], problem: bool) -> None:
        found = sites(np.array(places), np.ones(len(places)))
        if problem:
            with pytest.raises(ToolError, match="one line"):
                found.need_area()
        else:
            found.need_area()

    def test_wrong_points(self) -> None:
        with pytest.raises(ToolError, match="3 or more different"):
            Sites.of(RunContext(), Points([], *np.ones((3, 5))), 3)
        with pytest.raises(ToolError, match="outside of the coordinate"):
            Sites.of(RunContext(), Points([], *np.full((3, 5), np.inf)))
        with pytest.raises(ToolError, match="All values are the same"):
            sites(CORNERS, np.ones(4)).need_change()


class TestVariogram:
    @pytest.mark.parametrize(
        ("model", "distance", "expected"),
        [
            # 1 + 4 * (1.5 / 2 - 0.5 / 8) at half of the range.
            ("spherical", 50, 1 + 4 * 0.6875),
            ("spherical", 100, 5),
            ("spherical", 1000, 5),
            ("exponential", 100, 1 + 4 * (1 - math.exp(-3))),
            ("exponential", 50, 1 + 4 * (1 - math.exp(-1.5))),
            ("gaussian", 50, 1 + 4 * (1 - math.exp(-0.75))),
            ("gaussian", 0, 0),
            ("spherical", 1e-9, 0),
        ],
    )
    def test_models(self, model: str, distance: float, expected: float) -> None:
        shape = kr.Variogram(model, 1, 5, 100)
        assert shape(np.array([distance])) == pytest.approx([expected])

    def test_classes_by_hand(self) -> None:
        # Distances 1, 1, 2 with differences 1, 3, 4: halves of 1, 9 and 16.
        places = np.array([[0, 0], [1, 0], [2, 0]], float)
        lags = kr.measure(places, np.array([0.0, 1, 4]), classes=3)
        assert lags.distance.tolist() == [1, 2]
        assert lags.pairs.tolist() == [2, 1]
        assert lags.difference.tolist() == pytest.approx([2.5, 8])
        lags = kr.measure(places, np.array([0.0, 1, 4]), classes=3, farthest=1.5)
        assert lags.distance.tolist() == [1]
        with pytest.raises(ToolError, match=r"within 0\.5 m"):
            kr.measure(places, np.array([0.0, 1, 4]), farthest=0.5)

    def test_all_pairs(self) -> None:
        places, values = cloud(3, 30)
        lags = kr.measure(places, values, 5, 40)
        sums, counts = np.zeros(5), np.zeros(5)
        for i in range(30):
            for j in range(i):
                away = math.dist(places[i], places[j])
                if away <= 40:
                    sums[min(int(away / 8), 4)] += (values[i] - values[j]) ** 2 / 2
                    counts[min(int(away / 8), 4)] += 1
        assert lags.pairs == pytest.approx(counts)
        assert lags.difference == pytest.approx(sums / counts)

    @pytest.mark.parametrize("model", kr.MODELS)
    def test_fit_finds_the_model(self, model: str) -> None:
        true = kr.Variogram(model, 0.5, 3, 40)
        distance = np.linspace(2, 90, 20)
        lags = kr.Lags(distance, true(distance), np.full(20, 10.0))
        found = kr.fit(lags)
        assert found.model == model
        assert (found.nugget, found.sill, found.reach) == pytest.approx(
            (0.5, 3, 40), rel=1e-3
        )
        found = kr.fit(lags, model, nugget=0.2, sill=4, reach=33)
        assert found == kr.Variogram(model, 0.2, 4, 33)
        found = kr.fit(lags, model, nugget=0.5)
        assert (found.nugget, found.sill, found.reach) == pytest.approx(
            (0.5, 3, 40), rel=1e-3
        )

    def test_impossible_settings(self) -> None:
        lags = kr.Lags(np.array([1.0, 2]), np.array([1.0, 2]), np.array([1.0, 1]))
        with pytest.raises(ToolError, match="nugget must not be above"):
            kr.fit(lags, nugget=2, sill=1)
        # A nugget above all differences: the sill cannot be lower.
        found = kr.fit(lags, nugget=50)
        assert (found.nugget, found.sill) == (50, 50)

    def test_large_sample(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(kr, "MAX_SAMPLE", 20)
        places, values = cloud(1, 50)
        lags = kr.measure(places, values, farthest=1000)
        assert lags.pairs.sum() == 190


class TestKriging:
    SHAPE = kr.Variogram("spherical", 0, 1, 20)

    def test_two_points_by_hand(self) -> None:
        # Differences: between the points a = g(10), to the place g(4) and g(6). The
        # weights are 1/2 +- (g(6) - g(4)) / 2a, because they add up to 1.
        def g(h: float) -> float:
            return 1.5 * h / 20 - 0.5 * (h / 20) ** 3

        kriging = kr.Kriging(
            np.array([[0, 0], [10, 0.0]]), np.array([0.0, 100]), self.SHAPE, 9
        )
        place = np.array([[4.0, 0]])
        _, weights, variance = kriging.weights(place)
        second = 0.5 + (g(4) - g(6)) / (2 * g(10))
        assert weights[0] == pytest.approx([1 - second, second])
        assert kriging(place)[0] == pytest.approx([100 * second])
        multiplier = g(4) - second * g(10)
        expected = (1 - second) * g(4) + second * g(6) + multiplier
        assert variance == pytest.approx([expected])

    def test_the_middle_of_a_square(self) -> None:
        kriging = kr.Kriging(CORNERS, np.array([1.0, 2, 3, 6]), self.SHAPE, 4)
        _, weights, _ = kriging.weights(np.array([[5.0, 5]]))
        assert weights == pytest.approx(np.full((1, 4), 0.25))
        assert kriging(np.array([[5.0, 5]]))[0] == pytest.approx([3])

    @pytest.mark.parametrize("order", [0, 1, 2])
    @pytest.mark.parametrize("model", kr.MODELS)
    def test_against_the_textbook_system(self, model: str, order: int) -> None:
        # Written with differences instead of covariances, one place at a time.
        places, values = cloud(5, 15)
        shape = kr.Variogram(model, 0.1, 4, 60)
        drift = kr.trend(order, 50) if order else None
        kriging = kr.Kriging(places, values, shape, 100, drift)
        spots = cloud(6, 5)[0]
        found, errors = kriging(spots)

        def terms(p: np.ndarray) -> list[float]:
            x, y = p
            return [1, x, y, x * x, x * y, y * y][: [1, 3, 6][order]]

        size = len(terms(places[0]))
        for spot, value, error in zip(spots, found, errors, strict=True):
            matrix, right = np.zeros((15 + size, 15 + size)), np.zeros(15 + size)
            for i, p in enumerate(places):
                for j, q in enumerate(places):
                    matrix[i, j] = shape(np.array(math.dist(p, q)))
                matrix[i, 15:] = matrix[15:, i] = terms(p)
                right[i] = shape(np.array(math.dist(p, spot)))
            right[15:] = terms(spot)
            answer = np.linalg.solve(matrix, right)
            assert value == pytest.approx(answer[:15] @ values, abs=1e-5)
            assert error**2 == pytest.approx(answer @ right, abs=1e-5)

    @pytest.mark.parametrize("nugget", [0, 0.5])
    @pytest.mark.parametrize("neighbours", [6, 100])
    def test_exact_at_the_points(self, neighbours: int, nugget: float) -> None:
        places, values = cloud(2, 40)
        shape = kr.Variogram("exponential", nugget, 4, 50)
        kriging = kr.Kriging(places, values, shape, neighbours)
        found, errors = kriging(places)
        assert found == pytest.approx(values, abs=1e-6)
        assert errors == pytest.approx(np.zeros(40), abs=1e-3)
        chosen, weights, _ = kriging.weights(cloud(3, 20)[0])
        assert weights.sum(axis=1) == pytest.approx(np.ones(20))
        assert chosen.shape == (20, min(neighbours, 40))

    def test_neighbours_are_the_nearest(self) -> None:
        places, values = cloud(8, 60)
        spots = cloud(9, 10)[0]
        local = kr.Kriging(places, values, self.SHAPE, 7)(spots)[0]
        for spot, value in zip(spots, local, strict=True):
            near = np.argsort(np.hypot(*(places - spot).T))[:7]
            alone = kr.Kriging(places[near], values[near], self.SHAPE, 7)
            assert value == pytest.approx(alone(spot[None])[0][0])

    def test_far_away(self) -> None:
        # Beyond the range, all points count the same, and the error is the sill plus
        # that of the mean: 1 + 1/4 for points that have nothing to do with each other.
        kriging = kr.Kriging(CORNERS * 100, np.array([1.0, 2, 3, 6]), self.SHAPE, 4)
        value, error = kriging(np.array([[1e5, 1e5]]))
        assert (value[0], error[0]) == pytest.approx((3, math.sqrt(1.25)))

    def test_a_trend_goes_on(self) -> None:
        places, _ = cloud(4, 30)
        values = 3 + 0.5 * places[:, 0] - 0.2 * places[:, 1]
        kriging = kr.Kriging(places, values, self.SHAPE, 12, kr.trend(1, 50))
        spots = np.array([[90.0, 10], [0, 0], [-80, -80]])
        assert kriging(spots)[0] == pytest.approx(
            3 + 0.5 * spots[:, 0] - 0.2 * spots[:, 1]
        )
        values = values + 0.01 * places[:, 0] * places[:, 1]
        kriging = kr.Kriging(places, values, self.SHAPE, 12, kr.trend(2, 50))
        assert kriging(np.array([[20.0, -30]]))[0] == pytest.approx([3 + 10 + 6 - 6])

    def test_problems(self) -> None:
        with pytest.raises(ToolError, match="above 0"):
            kr.Kriging(CORNERS, np.ones(4), kr.Variogram("spherical", 0, 0, 9), 4)
        with pytest.raises(ToolError, match="At least 4 points"):
            kr.Kriging(CORNERS, np.ones(4), self.SHAPE, 3, kr.trend(1, 1))
        # A trend in two directions does not follow from points on one line.
        line = np.column_stack([np.arange(6.0), np.zeros(6)])
        kriging = kr.Kriging(line, np.arange(6.0), self.SHAPE, 6, kr.trend(1, 1))
        with pytest.raises(ToolError, match="do not fix the trend"):
            kriging(np.array([[2.0, 3]]))


class TestRadial:
    @pytest.mark.parametrize("kernel", KERNELS)
    @pytest.mark.parametrize("neighbours", [15, 100])
    def test_exact_at_the_points(self, kernel: str, neighbours: int) -> None:
        places, values = cloud(1, 30)
        surface = radial_surface(sites(places, values), kernel, neighbours)
        assert surface(places) == pytest.approx(values, abs=1e-5)

    def test_thin_plate_by_hand(self) -> None:
        places, values = cloud(2, 12)
        spot = np.array([13.0, -7])

        def bend(p: np.ndarray, q: np.ndarray) -> float:
            away = math.dist(p, q)
            return away**2 * math.log(away) if away else 0.0

        matrix = np.zeros((15, 15))
        for i in range(12):
            matrix[i, :12] = [bend(places[i], q) for q in places]
            matrix[i, 12:] = matrix[12:, i] = [1, *places[i]]
        answer = np.linalg.solve(matrix, [*values, 0, 0, 0])
        expected = answer @ [*(bend(spot, q) for q in places), 1, *spot]
        surface = radial_surface(sites(places, values), "thin plate", 100)
        assert surface(spot[None]) == pytest.approx([expected])

    def test_smoothing_and_width(self) -> None:
        places, values = cloud(3, 30)
        away = [
            np.abs(
                radial_surface(sites(places, values), "thin plate", 100, smooth)(places)
                - values
            ).mean()
            for smooth in (0, 0.1, 10)
        ]
        assert away[0] < 1e-6 < away[1] < away[2]
        # Narrow bells: between the points, the surface falls to the mean.
        spot = np.array([[2.0, 2]])
        square = sites(CORNERS - 5, np.array([1.0, 1, 1, 1.4]))
        narrow, wide = (
            radial_surface(square, "gaussian", 9, width=width)(spot)[0]
            for width in (0.1, 2)
        )
        assert narrow == pytest.approx(1.1)
        assert wide > 1.15

    def test_problems(self) -> None:
        line = np.column_stack([np.arange(20.0), np.zeros(20)])
        line[-1, 1] = 9
        surface = radial_surface(sites(line, np.arange(20.0)), "thin plate", 4)
        with pytest.raises(ToolError, match="more neighbours"):
            surface(np.array([[2.0, 0]]))


def shares(places: np.ndarray, spot: np.ndarray, size: float) -> np.ndarray:
    """Count on a fine raster which part each point would lose to a new one."""
    # Moved a little, so that no cell is exactly between two points.
    steps = np.linspace(-size, size, 1201) + size / 4321
    x, y = np.meshgrid(steps, steps)
    raster = np.column_stack([x.ravel(), y.ravel()])
    away, nearest = KDTree(places).query(raster)
    taken = np.hypot(*(raster - spot).T) < away
    counts = np.bincount(nearest[taken], minlength=len(places))
    return counts / counts.sum()


class TestNatural:
    def test_against_counted_areas(self) -> None:
        places, _ = cloud(11, 12, 60)
        spots = np.array([[0.0, 0], [5, -8], [-9, 3]])
        for spot in spots:
            expected = shares(places, spot, 90)
            # A surface of 0 and one 1 gives the weight of that point.
            found = [
                natural_surface(sites(places, unit))(spot[None])[0]
                for unit in np.eye(12)
            ]
            assert found == pytest.approx(expected, abs=2e-3)
            assert sum(found) == pytest.approx(1)

    def test_planes_stay_planes(self) -> None:
        places, _ = cloud(12, 50)
        spots = cloud(13, 500, 60)[0]
        surface = natural_surface(sites(places, places @ [2, -3] + 7))
        found = surface(spots)
        assert np.isfinite(found).sum() > 480
        inside = np.isfinite(found)
        assert found[inside] == pytest.approx((spots @ [2, -3] + 7)[inside])

    def test_points_on_a_regular_grid(self) -> None:
        # Many points lie on the same circle, and places on the edges of triangles.
        x, y = np.meshgrid(np.arange(6.0), np.arange(5.0))
        places = np.column_stack([x.ravel(), y.ravel()])
        values = np.random.default_rng(1).normal(size=30)
        surface = natural_surface(sites(places, values))
        assert surface(places) == pytest.approx(values)
        middles = places[places.max(axis=1) < 4] + 0.5
        for middle, found in zip(middles, surface(middles), strict=True):
            near = np.hypot(*(places - middle).T) < 0.8
            assert found == pytest.approx(values[near].mean())
        # Half of the way between two points, by counting.
        spot = np.array([2.5, 2])
        expected = shares(places - 2.5, spot - 2.5, 2) @ values
        assert surface(spot[None]) == pytest.approx([expected], abs=5e-3)
        # On the outline, only the two points beside it count.
        assert surface(np.array([[2.25, 0]])) == pytest.approx(
            [0.75 * values[2] + 0.25 * values[3]]
        )

    def test_never_beyond_the_values(self) -> None:
        places, values = cloud(14, 200)
        found = natural_surface(sites(places, values))(cloud(15, 5000)[0])
        inside = found[np.isfinite(found)]
        assert (
            values.min() - 1e-9 <= inside.min() <= inside.max() <= values.max() + 1e-9
        )

    def test_outside(self) -> None:
        surface = natural_surface(sites(CORNERS, np.arange(4.0)))
        assert np.isnan(surface(np.array([[-1.0, 5], [20, 20]]))).all()
