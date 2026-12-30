"""Hipped roofs with the same slope on all sides (straight skeleton). Needs only NumPy.

All edges of a polygon move inwards at the same speed. Their corners draw the lines in
which the sides of the roof meet, at a height that grows with the time. Two things can
happen on the way: an edge gets so short that it vanishes, or a corner that points
inwards runs into an edge and divides the area, or joins a hole with the outside.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

Vector = np.ndarray[Any, np.dtype[np.float64]]
Segment = tuple[Vector, Vector]

_NEAR = 1e-7
"""Metres; points of an outline that are closer than this are the same."""
_TOLERANCES = ((1e-7, 1e-9), (1e-6, 1e-7), (1e-5, 1e-5), (1e-4, 1e-4), (1e-3, 1e-3))
"""What is closer than this many metres is at the same place, and edges with a smaller
angle in between are parallel. Tried one after the other: in outlines whose right angles
are only nearly right, things happen at nearly the same time."""


@dataclasses.dataclass(slots=True)
class _Corner:
    """The place where two moving edges meet.

    Attributes:
        before: Number of the edge that ends here.
        after: Number of the edge that begins here.
        born: Time at which it began.
        start: Where that was.
        speed: Way for each unit of time.
    """

    before: int
    after: int
    born: float
    start: Vector
    speed: Vector

    def at(self, time: float) -> Vector:
        return self.start + (time - self.born) * self.speed


class _Front:
    """All edges of a polygon while they move inwards."""

    def __init__(self, rings: Sequence[Vector], near: float, parallel: float) -> None:
        """Begin with a polygon.

        Args:
            rings: The outline counter-clockwise, and holes clockwise; the last point is
                not the first one again.
            near: Metres; closer places are the same.
            parallel: Edges with a smaller angle in between are parallel.
        """
        self.near = near
        self.parallel = parallel
        self.ways: list[Vector] = []
        """Direction of each edge; the inside is on its left."""
        self.places: list[Vector] = []
        self.sides: list[list[Segment]] = []
        """Lines around the side of the roof of each edge: x, y and time."""
        self.loops: list[list[_Corner]] = []
        for ring in rings:
            first = len(self.ways)
            for a, b in zip(ring, np.roll(ring, -1, axis=0), strict=True):
                self.ways.append((b - a) / np.linalg.norm(b - a))
                self.places.append(a)
                self.sides.append([(_raised(a, 0), _raised(b, 0))])
            count = len(ring)
            self.loops.append(
                [
                    self.corner(first + (i - 1) % count, first + i, 0.0, ring[i])
                    for i in range(count)
                ]
            )

    def normal(self, edge: int) -> Vector:
        """Return the direction in which an edge moves."""
        way = self.ways[edge]
        return np.array([-way[1], way[0]])

    def corner(self, before: int, after: int, time: float, place: Vector) -> _Corner:
        """Return a new corner between two edges."""
        one, two = self.normal(before), self.normal(after)
        size = one[0] * two[1] - one[1] * two[0]
        if abs(size) > self.parallel:
            speed = np.array([two[1] - one[1], one[0] - two[0]]) / size
        elif float(one @ two) > 0:
            speed = one  # the edges are on one line
        else:
            speed = np.zeros(2)  # they are on top of each other; see _clean
        return _Corner(before, after, time, place, speed)

    # --- events

    def next_event(self, now: float) -> tuple[float, tuple[int, ...] | None]:
        """Return when something happens next.

        Returns:
            The time; and for a corner that hits an edge, the loop and place of the
            corner, and the loop and place of the corner at which the edge begins.
        """
        best, hit = math.inf, None
        for loop in self.loops:
            for one, two in zip(loop, [*loop[1:], loop[0]], strict=True):
                way = self.ways[one.after]
                length = float((two.at(now) - one.at(now)) @ way)
                growth = float((two.speed - one.speed) @ way)
                if growth < -1e-12:
                    best = min(best, now + max(0.0, length / -growth))
        for number, loop in enumerate(self.loops):
            for place, corner in enumerate(loop):
                before, after = self.ways[corner.before], self.ways[corner.after]
                if before[0] * after[1] - before[1] * after[0] > -self.parallel:
                    continue  # it does not point inwards
                time, target = self.hit(corner, number, place, now)
                if target is not None and time < best - self.near:
                    best, hit = time, (number, place, *target)
        return best, hit

    def hit(
        self, corner: _Corner, number: int, place: int, now: float
    ) -> tuple[float, tuple[int, int] | None]:
        """Return when a corner runs into an edge, and into which."""
        best: tuple[float, tuple[int, int] | None] = (math.inf, None)
        here = corner.at(now)
        for other, loop in enumerate(self.loops):
            for first, one in enumerate(loop):
                edge = one.after
                if other == number and first in (place, (place - 1) % len(loop)):
                    continue
                normal = self.normal(edge)
                two = loop[(first + 1) % len(loop)]
                away = float((here - one.at(now)) @ normal)
                closing = 1 - float(corner.speed @ normal)
                if closing <= 1e-12 or away < -self.near:
                    continue
                time = now + max(0.0, away) / closing
                if time >= best[0]:
                    continue
                at, way = corner.at(time), self.ways[edge]
                a, b = one.at(time), two.at(time)
                if (
                    float((at - a) @ way) >= -self.near
                    and float((b - at) @ way) >= -self.near
                    and float((b - a) @ way) >= -self.near
                ):
                    best = time, (other, first)
        return best

    def split(self, time: float, hit: tuple[int, ...]) -> None:
        """Divide a loop, or join two, where a corner runs into an edge."""
        number, place, other, first = hit
        loop = self.loops[number]
        corner = loop[place]
        at = corner.at(time)
        self.end(corner, time)
        edge = self.loops[other][first].after
        # From the edge before the corner to the edge that is hit, and from that on.
        one = self.corner(corner.before, edge, time, at)
        two = self.corner(edge, corner.after, time, at)
        if number == other:
            count = len(loop)
            ahead = [
                loop[(place + i) % count] for i in range(1, (first - place) % count + 1)
            ]
            behind = [
                loop[(first + i) % count] for i in range(1, (place - first) % count)
            ]
            self.loops[number] = [two, *ahead]
            self.loops.append([one, *behind])
            return
        target = self.loops[other]
        around = target[first + 1 :] + target[: first + 1]
        rest = loop[place + 1 :] + loop[:place]
        self.loops[number] = [two, *rest, one, *around]
        del self.loops[other]

    def end(self, corner: _Corner, time: float) -> None:
        """Store the way of a corner as a border of both sides of the roof."""
        self.line(
            (corner.before, corner.after),
            _raised(corner.start, corner.born),
            _raised(corner.at(time), time),
        )

    def line(self, edges: Sequence[int], start: Vector, end: Vector) -> None:
        if float(np.linalg.norm(end - start)) > self.near:
            for edge in edges:
                self.sides[edge].append((start, end))

    # --- after an event

    def clean(self, time: float) -> None:
        """Remove edges that have vanished, and areas without a size."""
        left = []
        for loop in self.loops:
            kept = self._clean(loop, time)
            if kept:
                left.append(kept)
        self.loops = left

    def _clean(self, loop: list[_Corner], time: float) -> list[_Corner]:
        while True:
            count = len(loop)
            places = [corner.at(time) for corner in loop]
            if count < 3 or abs(_area(places)) <= self.near * _around(places):
                # Nothing is left but a line, on which opposite sides meet.
                for i, corner in enumerate(loop):
                    self.end(corner, time)
                    self.line(
                        [corner.after],
                        _raised(places[i], time),
                        _raised(places[(i + 1) % count], time),
                    )
                return []
            short = self._vanished(loop, places)
            if short is not None:
                i, j = short, (short + 1) % count
                self.end(loop[i], time)
                self.end(loop[j], time)
                new = self.corner(loop[i].before, loop[j].after, time, places[i])
                loop = _replaced(loop, i, j, [new])
                continue
            i = self._ridge(loop)
            if i is None:
                return loop
            # Two sides have met in a ridge, from this corner to the nearer one beside.
            corner = loop[i]
            near = min(
                ((i - 1) % count, (i + 1) % count),
                key=lambda k: float(np.linalg.norm(places[k] - places[i])),
            )
            self.end(corner, time)
            edges = (corner.before, corner.after)
            self.line(edges, _raised(places[i], time), _raised(places[near], time))
            loop = _replaced(loop, i, i, [self.corner(*edges, time, places[near])])

    def _vanished(self, loop: list[_Corner], places: list[Vector]) -> int | None:
        """Return the corner at which an edge without a length begins."""
        for i, place in enumerate(places):
            following = places[(i + 1) % len(loop)]
            if float(np.linalg.norm(following - place)) <= self.near:
                return i
        return None

    def _ridge(self, loop: list[_Corner]) -> int | None:
        """Return a corner whose edges lie on top of each other."""
        for i, corner in enumerate(loop):
            before, after = self.ways[corner.before], self.ways[corner.after]
            turn = abs(float(before[0] * after[1] - before[1] * after[0]))
            if turn <= self.parallel and float(before @ after) < 0:
                return i
        return None


def _replaced(
    loop: list[_Corner], first: int, last: int, new: list[_Corner]
) -> list[_Corner]:
    if first <= last:
        return [*loop[:first], *new, *loop[last + 1 :]]
    return [*new, *loop[last + 1 : first]]


def _raised(place: Vector, time: float) -> Vector:
    return np.array([place[0], place[1], time])


def _area(places: Sequence[Vector]) -> float:
    moved = np.array(places) - places[0]
    ahead = np.roll(moved, -1, axis=0)
    return float((moved[:, 0] * ahead[:, 1] - moved[:, 1] * ahead[:, 0]).sum()) / 2


def _around(places: Sequence[Vector]) -> float:
    moved = np.array(places)
    ahead = np.roll(moved, -1, axis=0)
    return float(np.linalg.norm(ahead - moved, axis=1).sum()) or 1.0


def hipped_roof(rings: Sequence[Vector]) -> list[Vector] | None:
    """Return the sides of a roof whose height is the time, so its slope is 45 degrees.

    Args:
        rings: The outline counter-clockwise and holes clockwise, as x and y; the last
            point of a ring is the first one again.

    Returns:
        The sides as rings in space, counter-clockwise from above; ``None`` if they
        could not be found.
    """
    plain = [without_needless(ring[:-1]) for ring in rings]
    if any(len(ring) < 3 for ring in plain):
        return None
    whole = sum(_area(list(ring)) for ring in plain)
    for near, parallel in _TOLERANCES:
        faces = _sides(plain, near, parallel)
        if faces is not None:
            sides = sum(_area(list(face[:-1, :2])) for face in faces)
            if abs(whole - sides) <= max(1e-6, near) * whole:
                return faces
    return None


def _sides(
    rings: Sequence[Vector], near: float, parallel: float
) -> list[Vector] | None:
    """Return the sides of a roof, if they can be found with this tolerance."""
    front = _Front(rings, near, parallel)
    now = 0.0
    for _event in range(20 * len(front.ways) + 20):
        if not front.loops:
            break
        time, hit = front.next_event(now)
        if not math.isfinite(time):
            return None
        now = time
        if hit is not None:
            front.split(now, hit)
        front.clean(now)
    if front.loops:
        return None
    faces: list[Vector] = []
    for lines in front.sides:
        found = _rings(lines, 10 * near)
        if found is None:
            return None
        faces += found
    return faces


def without_needless(ring: Vector) -> Vector:
    """Remove points that repeat or lie on a straight line between their neighbours."""
    points = list(ring)
    while len(points) >= 3:
        for i, point in enumerate(points):
            one = point - points[i - 1]
            two = points[(i + 1) % len(points)] - point
            wide = float(np.linalg.norm(one)), float(np.linalg.norm(two))
            turn = abs(float(one[0] * two[1] - one[1] * two[0]))
            if min(wide) <= _NEAR or turn <= 1e-9 * wide[0] * wide[1]:
                del points[i]
                break
        else:
            break
    return np.array(points)


def _rings(lines: Sequence[Segment], near: float) -> list[Vector] | None:
    """Connect lines to closed rings."""
    corners: list[Vector] = []

    def number(point: Vector) -> int:
        for place, corner in enumerate(corners):
            if float(np.linalg.norm(corner - point)) <= near:
                return place
        corners.append(point)
        return len(corners) - 1

    links: dict[int, list[int]] = {}
    for start, end in lines:
        a, b = number(start), number(end)
        if a != b:
            links.setdefault(a, []).append(b)
            links.setdefault(b, []).append(a)
    # A line that was stored twice, once from each end, is no border.
    for a, others in links.items():
        for b in set(others):
            if others.count(b) > 1:
                both = min(others.count(b), links[b].count(a)) // 2 * 2
                for _ in range(both):
                    links[a].remove(b)
                    links[b].remove(a)
    if any(len(others) != 2 for others in links.values() if others):
        return None
    left = {place for place, others in links.items() if others}
    rings = []
    while left:
        start = min(left)
        path = [start]
        before, here = start, links[start][0]
        while here != start:
            path.append(here)
            following = links[here][0] if links[here][0] != before else links[here][1]
            before, here = here, following
        left -= set(path)
        ring = np.array([corners[place] for place in [*path, start]])
        if _area(list(ring[:-1, :2])) < 0:
            ring = ring[::-1]
        rings.append(ring)
    return rings
