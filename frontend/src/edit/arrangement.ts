/**
 * Lines cut wherever they meet, and the areas they enclose.
 *
 * Splitting, merging and the validity checks are all built on this. Places
 * closer together than {@link TOUCH} become one place, so that borders which
 * are only nearly the same do not leave slivers behind.
 */
import type { Position } from "../api";
import {
  type Meeting,
  type Part,
  TOUCH,
  at,
  distance,
  forEachSegment,
  inRing,
  meetSegments,
  pathLength,
  ringArea,
  samePlace,
  x,
  y,
} from "./geometryOps";

/** A straight piece between two places. */
export type Segment = [Position, Position];

/** All segments of the given paths. */
export function segmentsOf(paths: Position[][]): Segment[] {
  const segments: Segment[] = [];
  for (const path of paths) {
    forEachSegment(path, (a, b) => segments.push([a, b]));
  }
  return segments;
}

/** Visit every pair of segments that meet. Stops when `visit` returns false. */
export function forEachMeeting(
  segments: Segment[],
  visit: (i: number, j: number, meetings: Meeting[]) => boolean | void,
): void {
  // From left to right, comparing only segments that share a range of x.
  const boxes = segments
    .map(([a, b], i) => ({
      i,
      from: Math.min(x(a), x(b)) - TOUCH,
      to: Math.max(x(a), x(b)),
    }))
    .sort((a, b) => a.from - b.from);
  let active: typeof boxes = [];
  for (const box of boxes) {
    active = active.filter((other) => other.to >= box.from);
    const [c, d] = at(segments, box.i);
    for (const other of active) {
      const [a, b] = at(segments, other.i);
      const meetings = meetSegments(a, b, c, d);
      if (meetings.length > 0 && visit(other.i, box.i, meetings) === false)
        return;
    }
    active.push(box);
  }
}

/** Much larger than {@link TOUCH}, so that most searches need one cell only. */
const CELL = 1000 * TOUCH;

/** Gives every place one fixed position, however often it is asked for. */
class Places {
  private readonly cells = new Map<string, Position[]>();

  /** The known position at this place, or this one from now on. */
  at(p: Position): Position {
    const cell = (value: number) => Math.floor(value / CELL);
    const reach = 2 * TOUCH;
    for (let i = cell(x(p) - reach); i <= cell(x(p) + reach); i += 1) {
      for (let j = cell(y(p) - reach); j <= cell(y(p) + reach); j += 1) {
        const known = this.cells
          .get(`${i},${j}`)
          ?.find((other) => samePlace(other, p));
        if (known) return known;
      }
    }
    const place = p.slice(0, 2);
    const key = `${cell(x(p))},${cell(y(p))}`;
    const known = this.cells.get(key);
    if (known) known.push(place);
    else this.cells.set(key, [place]);
    return place;
  }
}

/**
 * Cut segments wherever they meet, and drop the ones that repeat.
 *
 * Equal places in the result are the same object. Where places are nearly the
 * same, the one that comes first in `segments` is used.
 */
export function nodeSegments(segments: Segment[]): Segment[] {
  const places = new Places();
  const unique = (all: Segment[]): Segment[] => {
    const seen = new Map<Position, Set<Position>>();
    return all.filter(([a, b]) => {
      if (a === b || seen.get(a)?.has(b) || seen.get(b)?.has(a)) return false;
      const ends = seen.get(a);
      if (ends) ends.add(b);
      else seen.set(a, new Set([b]));
      return true;
    });
  };
  let current = unique(segments.map(([a, b]) => [places.at(a), places.at(b)]));
  // Cutting moves a line by up to TOUCH, which can make it meet another one.
  for (let round = 0; round < 8; round += 1) {
    const cuts = new Map<number, Set<Position>>();
    const cut = (index: number, place: Position) => {
      if (at(current, index).includes(place)) return;
      const known = cuts.get(index);
      if (known) known.add(place);
      else cuts.set(index, new Set([place]));
    };
    forEachMeeting(current, (i, j, meetings) => {
      for (const { point } of meetings) {
        const place = places.at(point);
        cut(i, place);
        cut(j, place);
      }
    });
    if (cuts.size === 0) break;
    current = unique(
      current.flatMap((segment, i): Segment[] => {
        const [a, b] = segment;
        const inner = [...(cuts.get(i) ?? [])];
        inner.sort((p, q) => distance(a, p) - distance(a, q));
        const stops = [a, ...inner, b];
        return stops.slice(1).map((stop, k) => [at(stops, k), stop]);
      }),
    );
  }
  return current;
}

/** Take a walk along lines apart into loops that do not touch themselves. */
function loopsOf(walk: Position[]): Position[][] {
  const loops: Position[][] = [];
  const open: Position[] = [];
  const index = new Map<Position, number>();
  for (const place of walk) {
    const start = index.get(place);
    if (start !== undefined) {
      const loop = open.splice(start);
      for (const p of loop) index.delete(p);
      // Two places are a line that was walked there and back.
      if (loop.length > 2) loops.push([...loop, place]);
    }
    index.set(place, open.length);
    open.push(place);
  }
  return loops;
}

/**
 * The areas enclosed by segments from {@link nodeSegments}.
 *
 * Every segment is walked once in each direction, always taking the sharpest
 * turn that keeps the area on the left. Outlines come out counter-clockwise and
 * holes clockwise. Lines that enclose nothing are ignored.
 */
export function facesOf(segments: Segment[]): Part[] {
  const links = new Map<Position, Set<Position>>();
  const link = (from: Position, to: Position) => {
    const known = links.get(from);
    if (known) known.add(to);
    else links.set(from, new Set([to]));
  };
  for (const [a, b] of segments) {
    link(a, b);
    link(b, a);
  }

  // Loose ends enclose nothing.
  const ends = [...links.keys()];
  for (let end = ends.pop(); end; end = ends.pop()) {
    const others = links.get(end);
    if (others?.size !== 1) continue;
    links.delete(end);
    for (const other of others) {
      links.get(other)?.delete(end);
      ends.push(other);
    }
  }

  // Where to go next after arriving at a place from another one.
  const next = new Map<Position, Map<Position, Position>>();
  for (const [place, others] of links) {
    const angle = (p: Position) => Math.atan2(y(p) - y(place), x(p) - x(place));
    const around = [...others].sort((a, b) => angle(a) - angle(b));
    next.set(
      place,
      new Map(around.map((other, i) => [other, around.at(i - 1) as Position])),
    );
  }

  const faces: Part[] = [];
  const outlines: Position[][] = [];
  const seen = new Map<Position, Set<Position>>();
  for (const [start, others] of links) {
    for (const second of others) {
      if (seen.get(start)?.has(second)) continue;
      const walk = [start];
      let [from, to] = [start, second];
      while (!seen.get(from)?.has(to)) {
        const visited = seen.get(from);
        if (visited) visited.add(to);
        else seen.set(from, new Set([to]));
        walk.push(to);
        [from, to] = [to, next.get(to)?.get(from) as Position];
      }
      const loops = loopsOf(walk);
      const shell = loops.find((loop) => ringArea(loop) > 0);
      if (shell) faces.push([shell, ...loops.filter((l) => l !== shell)]);
      else outlines.push(...loops);
    }
  }

  // An outline inside another area is a hole in the smallest one around it.
  const sizes = new Map(faces.map((face) => [face, ringArea(at(face, 0))]));
  faces.sort((a, b) => (sizes.get(a) ?? 0) - (sizes.get(b) ?? 0));
  const found = outlines.map((outline) => {
    const place = at(outline, 0);
    return faces.find(
      ([shell]) => shell && !shell.includes(place) && inRing(place, shell),
    );
  });
  outlines.forEach((outline, i) => found[i]?.push(outline));
  return faces;
}

/** Whether an area is thinner than two places can be apart. */
export const isSliver = (part: Part): boolean => {
  const shell = at(part, 0);
  return Math.abs(ringArea(shell)) <= TOUCH * pathLength(shell);
};

/** A position inside a polygon part, well away from its rings. */
export function interiorPoint(part: Part): Position {
  const levels = [...new Set(part.flat().map(y))].sort((a, b) => a - b);
  let best: Position = at(at(part, 0), 0);
  let room = 0;
  const search = (step: number) => {
    for (let i = 0; i + 1 < levels.length; i += step) {
      // Between two neighbouring levels no vertex can get in the way.
      const height = at(levels, i + 1) - at(levels, i);
      if (height <= room) continue;
      const level = at(levels, i) + height / 2;
      const hits: number[] = [];
      for (const ring of part) {
        forEachSegment(ring, (a, b) => {
          if (y(a) > level !== y(b) > level) {
            const t = (level - y(a)) / (y(b) - y(a));
            hits.push(x(a) + (x(b) - x(a)) * t);
          }
        });
      }
      hits.sort((a, b) => a - b);
      for (let j = 0; j + 1 < hits.length; j += 2) {
        const width = at(hits, j + 1) - at(hits, j);
        if (Math.min(width, height) > room) {
          room = Math.min(width, height);
          best = [at(hits, j) + width / 2, level];
        }
      }
    }
  };
  // A few levels are enough, unless they all happen to be very narrow.
  const step = Math.ceil(levels.length / 32);
  search(Math.max(1, step));
  if (step > 1 && room < 1000 * TOUCH) search(1);
  return best;
}
