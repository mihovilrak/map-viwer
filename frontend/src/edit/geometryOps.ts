/**
 * Geometry changes used by the edit tools.
 *
 * Pure functions on GeoJSON in EPSG:3857. They never change their input, and
 * return `null` when the change is not possible.
 */
import type { EditGeometry, Position } from "../api";

/** Geometry kinds, ignoring single and multi. */
export type Family = "point" | "line" | "polygon";

/**
 * A part of a geometry as a list of paths: the rings of a polygon, the one
 * path of a line, or one path with a single position for a point.
 */
export type Part = Position[][];

/** Positions closer than this, in map units, are the same place. */
export const TOUCH = 1e-6;

/** An item that is known to exist. */
export const at = <T>(items: readonly T[], index: number): T =>
  items[index] as T;
/** The x of a position. */
export const x = (p: Position): number => p[0] as number;
/** The y of a position. */
export const y = (p: Position): number => p[1] as number;

/** Geometry kind of a feature or layer, from its type name. */
export function familyOf(type: string): Family {
  if (type.includes("Point")) return "point";
  return type.includes("Line") ? "line" : "polygon";
}

/** Split a geometry into its parts. */
export function partsOf(geometry: EditGeometry): Part[] {
  switch (geometry.type) {
    case "Point":
      return [[[geometry.coordinates]]];
    case "MultiPoint":
      return geometry.coordinates.map((position) => [[position]]);
    case "LineString":
      return [[geometry.coordinates]];
    case "MultiLineString":
      return geometry.coordinates.map((path) => [path]);
    case "Polygon":
      return [geometry.coordinates];
    case "MultiPolygon":
      return geometry.coordinates;
  }
}

/** Build a geometry from parts. More than one part always gives a multi. */
export function fromParts(
  family: Family,
  parts: Part[],
  multi: boolean,
): EditGeometry {
  const single = !multi && parts.length === 1;
  const first = at(parts, 0);
  if (family === "polygon") {
    return single
      ? { type: "Polygon", coordinates: first }
      : { type: "MultiPolygon", coordinates: parts };
  }
  const paths = parts.map((part) => at(part, 0));
  if (family === "line") {
    return single
      ? { type: "LineString", coordinates: at(paths, 0) }
      : { type: "MultiLineString", coordinates: paths };
  }
  const points = paths.map((path) => at(path, 0));
  return single
    ? { type: "Point", coordinates: at(points, 0) }
    : { type: "MultiPoint", coordinates: points };
}

/** Whether a geometry is of a multi type. */
export const isMulti = (geometry: EditGeometry): boolean =>
  geometry.type.startsWith("Multi");

/** Replace the parts of a geometry. No parts at all gives `null`. */
export const withParts = (
  geometry: EditGeometry,
  parts: Part[],
): EditGeometry | null =>
  parts.length === 0
    ? null
    : fromParts(familyOf(geometry.type), parts, isMulti(geometry));

/** All paths of a geometry. */
export const pathsOf = (geometry: EditGeometry): Position[][] =>
  partsOf(geometry).flat();

/** Rewrite every path. */
export const mapPaths = (
  geometry: EditGeometry,
  change: (path: Position[]) => Position[],
): EditGeometry =>
  fromParts(
    familyOf(geometry.type),
    partsOf(geometry).map((part) => part.map(change)),
    isMulti(geometry),
  );

/** Rewrite every position in x and y, and keep its Z value. */
export const mapPositions = (
  geometry: EditGeometry,
  change: (position: Position) => Position,
): EditGeometry =>
  mapPaths(geometry, (path) =>
    path.map((position) => [
      ...change(position).slice(0, 2),
      ...position.slice(2),
    ]),
  );

/** Give every position a Z value (0 if missing) when any of them has one. */
export function normalizeZ(geometry: EditGeometry): EditGeometry {
  const lengths = new Set(
    pathsOf(geometry).flatMap((path) => path.map((p) => p.length)),
  );
  if (lengths.size < 2) return geometry;
  return mapPaths(geometry, (path) =>
    path.map((p) => (p.length > 2 ? p : [...p, 0])),
  );
}

/** Distance between two positions in map units. */
export const distance = (a: Position, b: Position): number =>
  Math.hypot(x(a) - x(b), y(a) - y(b));

/** Whether two positions are the same place. */
export const samePlace = (a: Position, b: Position): boolean =>
  distance(a, b) <= TOUCH;

/** The point of segment `a`-`b` nearest to `p`, and where it lies (0 to 1). */
export function nearestOnSegment(
  p: Position,
  a: Position,
  b: Position,
): { point: Position; t: number } {
  const dx = x(b) - x(a);
  const dy = y(b) - y(a);
  const length2 = dx * dx + dy * dy;
  if (length2 === 0) return { point: [x(a), y(a)], t: 0 };
  const raw = ((x(p) - x(a)) * dx + (y(p) - y(a)) * dy) / length2;
  const t = Math.min(1, Math.max(0, raw));
  // Use the end itself, so that no rounding is added to it.
  if (t === 1) return { point: [x(b), y(b)], t };
  return { point: [x(a) + t * dx, y(a) + t * dy], t };
}

/** Call `visit` for every segment of a path. */
export function forEachSegment(
  path: Position[],
  visit: (a: Position, b: Position, index: number) => void,
): void {
  for (let i = 0; i + 1 < path.length; i += 1) {
    visit(at(path, i), at(path, i + 1), i);
  }
}

/** Whether a position is inside a ring. */
export function inRing(p: Position, ring: Position[]): boolean {
  let inside = false;
  forEachSegment(ring, (a, b) => {
    if (
      y(a) > y(p) !== y(b) > y(p) &&
      x(p) < ((x(b) - x(a)) * (y(p) - y(a))) / (y(b) - y(a)) + x(a)
    ) {
      inside = !inside;
    }
  });
  return inside;
}

/** Whether a position is inside a polygon part and not in one of its holes. */
export const inPart = (p: Position, part: Part): boolean =>
  part.length > 0 &&
  inRing(p, at(part, 0)) &&
  !part.slice(1).some((hole) => inRing(p, hole));

/** Distance from a position to a path. */
export function distanceToPath(p: Position, path: Position[]): number {
  if (path.length === 1) return distance(p, at(path, 0));
  let best = Infinity;
  forEachSegment(path, (a, b) => {
    best = Math.min(best, distance(p, nearestOnSegment(p, a, b).point));
  });
  return best;
}

/** Distance from a position to a part. Zero inside a polygon. */
export const distanceToPart = (
  p: Position,
  part: Part,
  family: Family,
): number =>
  family === "polygon" && inPart(p, part)
    ? 0
    : Math.min(...part.map((path) => distanceToPath(p, path)));

/** Distance from a position to a geometry. Zero inside a polygon. */
export const distanceTo = (p: Position, geometry: EditGeometry): number =>
  Math.min(
    ...partsOf(geometry).map((part) =>
      distanceToPart(p, part, familyOf(geometry.type)),
    ),
  );

/** Signed area of a ring in square map units. */
export function ringArea(ring: Position[]): number {
  const origin = at(ring, 0);
  let sum = 0;
  // Relative to the first position: full EPSG:3857 values lose precision.
  forEachSegment(ring, (a, b) => {
    sum +=
      (x(a) - x(origin)) * (y(b) - y(origin)) -
      (x(b) - x(origin)) * (y(a) - y(origin));
  });
  return sum / 2;
}

/** Area of a polygon part without its holes. */
export const partArea = (part: Part): number =>
  part.reduce(
    (sum, ring, i) => sum + (i === 0 ? 1 : -1) * Math.abs(ringArea(ring)),
    0,
  );

/** Length of a path in map units. */
export function pathLength(path: Position[]): number {
  let sum = 0;
  forEachSegment(path, (a, b) => {
    sum += distance(a, b);
  });
  return sum;
}

/** Drop positions that repeat the one before. */
export const withoutRepeats = (path: Position[]): Position[] =>
  path.filter((p, i) => i === 0 || !samePlace(p, at(path, i - 1)));

/** Close a ring drawn as an open path. `null` with fewer than 3 corners. */
export function closeRing(path: Position[]): Position[] | null {
  const ring = withoutRepeats(path);
  while (ring.length > 1 && samePlace(at(ring, 0), at(ring, ring.length - 1))) {
    ring.pop();
  }
  return ring.length < 3 ? null : [...ring, at(ring, 0)];
}

/** Whether one of the vertices is at this place. */
export const hasVertex = (geometry: EditGeometry, p: Position): boolean =>
  pathsOf(geometry).some((path) => path.some((v) => samePlace(v, p)));

/** Move all vertices at `from` to `to`. */
export const moveVertices = (
  geometry: EditGeometry,
  from: Position,
  to: Position,
): EditGeometry => mapPositions(geometry, (p) => (samePlace(p, from) ? to : p));

/** Add a vertex on the segments between `a` and `b`, in either direction. */
export const insertVertex = (
  geometry: EditGeometry,
  a: Position,
  b: Position,
  vertex: Position,
): EditGeometry =>
  mapPaths(geometry, (path) =>
    path.flatMap((p, i) => {
      const next = path[i + 1];
      const found =
        next &&
        ((samePlace(p, a) && samePlace(next, b)) ||
          (samePlace(p, b) && samePlace(next, a)));
      return found ? [p, vertex.slice(0, 2)] : [p];
    }),
  );

/**
 * Remove the vertices at a place.
 *
 * A hole or part that becomes too small goes with them. Returns `null` when
 * nothing would be left.
 */
export function removeVertex(
  geometry: EditGeometry,
  place: Position,
): EditGeometry | null {
  const family = familyOf(geometry.type);
  const parts: Part[] = [];
  for (const part of partsOf(geometry)) {
    const paths: Position[][] = [];
    for (const [i, path] of part.entries()) {
      const rest = path.filter((p) => !samePlace(p, place));
      const kept =
        rest.length === path.length
          ? path
          : family === "polygon"
            ? closeRing(rest)
            : rest.length < (family === "line" ? 2 : 1)
              ? null
              : rest;
      if (kept) paths.push(kept);
      else if (i === 0) break;
    }
    if (paths.length > 0) parts.push(paths);
  }
  return withParts(geometry, parts);
}

/** Add vertices where `points` touch a segment without being a vertex. */
export function addTouchingPoints(
  geometry: EditGeometry,
  points: Position[],
): EditGeometry {
  if (familyOf(geometry.type) === "point") return geometry;
  let changed = false;
  const result = mapPaths(geometry, (path) =>
    path.flatMap((a, i) => {
      const b = path[i + 1];
      if (!b) return [a];
      const touching: { point: Position; t: number }[] = [];
      for (const p of points) {
        if (!boxesTouch(a, b, p, p) || samePlace(a, p) || samePlace(b, p))
          continue;
        const { point, t } = nearestOnSegment(p, a, b);
        if (!samePlace(point, p)) continue;
        if (touching.some((other) => samePlace(other.point, p))) continue;
        touching.push({ point: p.slice(0, 2), t });
      }
      if (touching.length === 0) return [a];
      changed = true;
      touching.sort((p, q) => p.t - q.t);
      return [a, ...touching.map(({ point }) => point)];
    }),
  );
  return changed ? result : geometry;
}

/** A place where two paths meet, as positions along each of them. */
export type Crossing = {
  point: Position;
  /** Segment index plus fraction along the first path. */
  first: number;
  /** Segment index plus fraction along the second path. */
  second: number;
};

/** Where two segments meet, as fractions along each of them. */
export type Meeting = { point: Position; t: number; u: number };

/** Whether the boxes around two segments touch. */
const boxesTouch = (a: Position, b: Position, c: Position, d: Position) =>
  Math.min(x(a), x(b)) <= Math.max(x(c), x(d)) + TOUCH &&
  Math.min(x(c), x(d)) <= Math.max(x(a), x(b)) + TOUCH &&
  Math.min(y(a), y(b)) <= Math.max(y(c), y(d)) + TOUCH &&
  Math.min(y(c), y(d)) <= Math.max(y(a), y(b)) + TOUCH;

/**
 * Where segments `a`-`b` and `c`-`d` meet, with touching ends included.
 *
 * Segments that run along each other meet at both ends of the shared piece.
 */
export function meetSegments(
  a: Position,
  b: Position,
  c: Position,
  d: Position,
): Meeting[] {
  if (!boxesTouch(a, b, c, d)) return [];
  // Ends that touch are handled first and exactly.
  const ends: Meeting[] = [];
  const add = (point: Position, t: number, u: number) => {
    if (!ends.some((end) => samePlace(end.point, point)))
      ends.push({ point: point.slice(0, 2), t, u });
  };
  for (const [p, t] of [[a, 0] as const, [b, 1] as const]) {
    const { point, t: u } = nearestOnSegment(p, c, d);
    if (samePlace(point, p)) add(p, t, u);
  }
  for (const [p, u] of [[c, 0] as const, [d, 1] as const]) {
    const { point, t } = nearestOnSegment(p, a, b);
    if (samePlace(point, p)) add(p, t, u);
  }
  if (ends.length > 0) return ends;

  const rx = x(b) - x(a);
  const ry = y(b) - y(a);
  const sx = x(d) - x(c);
  const sy = y(d) - y(c);
  const cross = rx * sy - ry * sx;
  if (cross === 0) return [];
  const qx = x(c) - x(a);
  const qy = y(c) - y(a);
  const t = (qx * sy - qy * sx) / cross;
  const u = (qx * ry - qy * rx) / cross;
  if (t < 0 || t > 1 || u < 0 || u > 1) return [];
  return [{ point: [x(a) + t * rx, y(a) + t * ry], t, u }];
}

/** Every place where two paths meet, in order along the first one. */
export function crossings(first: Position[], second: Position[]): Crossing[] {
  const found: Crossing[] = [];
  forEachSegment(first, (a, b, i) => {
    forEachSegment(second, (c, d, j) => {
      for (const { point, t, u } of meetSegments(a, b, c, d))
        found.push({ point, first: i + t, second: j + u });
    });
  });
  found.sort((p, q) => p.first - q.first);
  return found.filter(
    (c, i) =>
      !found
        .slice(0, i)
        .some(
          (other) =>
            samePlace(other.point, c.point) &&
            Math.abs(other.first - c.first) < 1.5 &&
            Math.abs(other.second - c.second) < 1.5,
        ),
  );
}

/** The piece of a path between two crossings, `from` before `to`. */
export function between(
  path: Position[],
  from: { at: number; point: Position },
  to: { at: number; point: Position },
): Position[] {
  const inner = path.filter((_, i) => i > from.at && i < to.at);
  return withoutRepeats([from.point, ...inner, to.point]);
}

/** Cut a path at the given positions along it. */
function cutPath(
  path: Position[],
  cuts: { at: number; point: Position }[],
): Position[][] {
  const stops = [
    { at: 0, point: at(path, 0) },
    ...cuts.toSorted((a, b) => a.at - b.at),
    { at: path.length - 1, point: at(path, path.length - 1) },
  ];
  return stops
    .slice(1)
    .map((stop, i) => between(path, at(stops, i), stop))
    .filter((piece) => piece.length > 1);
}

/** Result of a split: what the feature keeps, and the pieces cut off. */
export type SplitResult = { kept: EditGeometry; pieces: EditGeometry[] };

/**
 * Build a split result from the pieces of each part.
 *
 * The largest piece of every part stays with the feature.
 */
export function splitResult(
  geometry: EditGeometry,
  cut: Part[][],
  size: (part: Part) => number,
): SplitResult | null {
  if (cut.every((pieces) => pieces.length < 2)) return null;
  const family = familyOf(geometry.type);
  const kept: Part[] = [];
  const pieces: EditGeometry[] = [];
  for (const parts of cut) {
    const [largest, ...others] = parts.toSorted((a, b) => size(b) - size(a));
    if (largest) kept.push(largest);
    for (const other of others) {
      pieces.push(fromParts(family, [other], isMulti(geometry)));
    }
  }
  return { kept: fromParts(family, kept, isMulti(geometry)), pieces };
}

/** Split a line feature where a drawn line crosses it. */
export const splitLines = (
  geometry: EditGeometry,
  blade: Position[],
): SplitResult | null =>
  splitResult(
    geometry,
    partsOf(geometry).map((part) => {
      const path = at(part, 0);
      const cuts = crossings(path, blade).map(({ point, first }) => {
        // A vertex that is cut keeps its own numbers, with its Z.
        const nearest = Math.round(first);
        const vertex = at(path, nearest);
        return samePlace(vertex, point)
          ? { at: nearest, point: vertex }
          : { at: first, point };
      });
      return cutPath(path, cuts).map((piece) => [piece]);
    }),
    (part) => pathLength(at(part, 0)),
  );

/** Number of vertices, with the closing one of a ring left out. */
export function countVertices(geometry: EditGeometry): number {
  const closing = familyOf(geometry.type) === "polygon" ? 1 : 0;
  return pathsOf(geometry).reduce((n, path) => n + path.length - closing, 0);
}
