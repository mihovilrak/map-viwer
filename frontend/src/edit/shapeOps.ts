/** Changes to the outline, holes and parts of one feature. */
import type { EditGeometry, Position } from "../api";
import {
  type Part,
  at,
  between,
  closeRing,
  crossings,
  distance,
  distanceToPart,
  familyOf,
  inRing,
  mapPaths,
  nearestOnSegment,
  partsOf,
  ringArea,
  samePlace,
  withoutRepeats,
  withParts,
} from "./geometryOps";
import {
  isSimpleRing,
  isValid,
  isValidPart,
  liesInside,
  liesOutside,
  partsApart,
} from "./validity";

/** Replace the piece of an open path between the outermost crossings. */
function reshapePath(path: Position[], line: Position[]): Position[] | null {
  const found = crossings(line, path);
  const first = found[0];
  const last = found.at(-1);
  if (!first || !last) return null;
  if (found.length === 1) {
    // A line that starts at an end of the path makes it longer.
    const tail = between(
      line,
      { at: first.first, point: first.point },
      { at: line.length - 1, point: at(line, line.length - 1) },
    );
    if (tail.length < 2) return null;
    if (samePlace(first.point, at(path, path.length - 1))) {
      return [...path.slice(0, -1), ...tail];
    }
    if (samePlace(first.point, at(path, 0))) {
      return [...tail.toReversed(), ...path.slice(1)];
    }
    return null;
  }
  const drawn = between(
    line,
    { at: first.first, point: first.point },
    { at: last.first, point: last.point },
  );
  const forward = first.second <= last.second;
  const [from, to] = forward ? [first, last] : [last, first];
  return withoutRepeats([
    ...path.filter((_, i) => i < from.second),
    ...(forward ? drawn : drawn.toReversed()),
    ...path.filter((_, i) => i > to.second),
  ]);
}

/**
 * Replace a side of a ring, keeping the larger of the two results.
 *
 * A result that crosses itself only counts if the ring did so before.
 */
function reshapeRing(ring: Position[], line: Position[]): Position[] | null {
  const found = crossings(line, ring);
  const first = found[0];
  const last = found.at(-1);
  if (!first || !last || samePlace(first.point, last.point)) return null;
  const drawn = between(
    line,
    { at: first.first, point: first.point },
    { at: last.first, point: last.point },
  );
  const [from, to] =
    first.second <= last.second ? [first, last] : [last, first];
  const path = first === from ? drawn : drawn.toReversed();
  const inside = ring.filter((_, i) => i > from.second && i < to.second);
  const outside = [
    ...ring.slice(0, -1).filter((_, i) => i > to.second),
    ...ring.filter((_, i) => i < from.second),
  ];
  const candidates = [
    closeRing([...path, ...outside]),
    closeRing([...path, ...inside.toReversed()]),
  ]
    .filter((candidate) => candidate !== null)
    .filter((candidate) => isSimpleRing(candidate) || !isSimpleRing(ring));
  candidates.sort((a, b) => Math.abs(ringArea(b)) - Math.abs(ringArea(a)));
  return candidates[0] ?? null;
}

/** Reshape one polygon part. `null` if the line changes nothing usable. */
function reshapePart(part: Part, line: Position[]): Part | null {
  const rings = part.map((ring) => reshapeRing(ring, line));
  if (rings.every((ring) => ring === null)) return null;
  const all = part.map((ring, i) => rings[i] ?? ring);
  if (isValidPart(all) || !isValidPart(part)) return all;
  // A line across the outline may touch a hole that should stay as it is.
  const shell = rings[0];
  const outer = shell ? [shell, ...part.slice(1)] : null;
  return outer && isValidPart(outer) ? outer : null;
}

/**
 * Reshape a line or polygon along a drawn line.
 *
 * The piece between the first and last crossing is replaced. A line can also
 * be extended by starting at one of its ends. Returns `null` when the drawn
 * line does not fit, for example because the polygon would cross itself.
 */
export function reshape(
  geometry: EditGeometry,
  line: Position[],
): EditGeometry | null {
  const family = familyOf(geometry.type);
  if (family === "point") return null;
  const parts = partsOf(geometry);
  const changed = parts.map((part) => {
    if (family === "polygon") return reshapePart(part, line);
    const path = reshapePath(at(part, 0), line);
    return path && [path];
  });
  if (changed.every((part) => part === null)) return null;
  const result = withParts(
    geometry,
    parts.map((part, i) => changed[i] ?? part),
  );
  const broken = family === "polygon" && result && !isValid(result);
  return broken && isValid(geometry) ? null : result;
}

/** Whether a ring can be a new hole in a polygon part. */
const fitsInto = (ring: Position[], part: Part): boolean =>
  isValidPart(part)
    ? isValidPart([...part, ring])
    : isSimpleRing(ring) &&
      liesInside(ring, at(part, 0)) &&
      part
        .slice(1)
        .every((hole) => liesOutside(ring, hole) && liesOutside(hole, ring));

/** Cut a hole into a polygon. `null` if it does not fit inside. */
export function addRing(
  geometry: EditGeometry,
  drawn: Position[],
): EditGeometry | null {
  if (familyOf(geometry.type) !== "polygon") return null;
  const ring = closeRing(drawn);
  if (!ring) return null;
  const parts = partsOf(geometry);
  const target = parts.findIndex((part) => fitsInto(ring, part));
  if (target < 0) return null;
  return withParts(
    geometry,
    parts.map((part, i) => (i === target ? [...part, ring] : part)),
  );
}

/** The hole at a place, as a ring. */
export function holeAt(
  geometry: EditGeometry,
  place: Position,
): Position[] | null {
  if (familyOf(geometry.type) !== "polygon") return null;
  for (const part of partsOf(geometry)) {
    const hole = part.slice(1).find((ring) => inRing(place, ring));
    if (hole) return hole;
  }
  return null;
}

/** Remove the hole at a place. */
export function deleteRing(
  geometry: EditGeometry,
  place: Position,
): EditGeometry | null {
  const hole = holeAt(geometry, place);
  if (!hole) return null;
  return withParts(
    geometry,
    partsOf(geometry).map((part) => part.filter((ring) => ring !== hole)),
  );
}

/**
 * Add the parts of another geometry of the same kind.
 *
 * Polygon parts may touch at a corner or lie in a hole. Returns `null` if they
 * overlap or share a side: that is one part, not two.
 */
export function addPart(
  geometry: EditGeometry,
  added: EditGeometry,
): EditGeometry | null {
  const family = familyOf(geometry.type);
  if (family !== familyOf(added.type)) return null;
  const parts = partsOf(geometry);
  const extra = partsOf(added);
  const fits =
    family !== "polygon" ||
    (isValid(added) &&
      extra.every((part) => parts.every((other) => partsApart(part, other))));
  return fits ? withParts(geometry, [...parts, ...extra]) : null;
}

/** Remove the part nearest to a place. The last part stays. */
export function deletePart(
  geometry: EditGeometry,
  place: Position,
): EditGeometry | null {
  const parts = partsOf(geometry);
  if (parts.length < 2) return null;
  const family = familyOf(geometry.type);
  const distances = parts.map((part) => distanceToPart(place, part, family));
  const nearest = distances.indexOf(Math.min(...distances));
  return withParts(geometry, parts.toSpliced(nearest, 1));
}

/** Douglas-Peucker on an open path. */
function simplifyPath(path: Position[], tolerance: number): Position[] {
  const keep = new Set([0, path.length - 1]);
  const stack: [number, number][] = [[0, path.length - 1]];
  for (let range = stack.pop(); range; range = stack.pop()) {
    const [from, to] = range;
    let worst = tolerance;
    let index = -1;
    for (let i = from + 1; i < to; i += 1) {
      const p = at(path, i);
      const { point } = nearestOnSegment(p, at(path, from), at(path, to));
      const off = distance(p, point);
      if (off > worst) {
        worst = off;
        index = i;
      }
    }
    if (index < 0) continue;
    keep.add(index);
    stack.push([from, index], [index, to]);
  }
  return path.filter((_, i) => keep.has(i));
}

/** Simplify a ring. It stays as it is if fewer than 3 corners would be left. */
function simplifyRing(ring: Position[], tolerance: number): Position[] {
  const start = at(ring, 0);
  // Both halves need fixed ends, so cut at the corner farthest from the start.
  const distances = ring.map((p) => distance(p, start));
  const far = distances.indexOf(Math.max(...distances));
  const simple = [
    ...simplifyPath(ring.slice(0, far + 1), tolerance),
    ...simplifyPath(ring.slice(far), tolerance).slice(1),
  ];
  return simple.length < 4 ? ring : simple;
}

/**
 * Remove vertices that are less than `tolerance` off the simpler shape.
 *
 * Polygons that would cross themselves or each other stay as they are.
 */
export function simplify(
  geometry: EditGeometry,
  tolerance: number,
): EditGeometry {
  const family = familyOf(geometry.type);
  if (family === "point") return geometry;
  if (family === "line")
    return mapPaths(geometry, (path) => simplifyPath(path, tolerance));
  const parts = partsOf(geometry).map((part) => {
    const simple = part.map((ring) => simplifyRing(ring, tolerance));
    return isValidPart(simple) || !isValidPart(part) ? simple : part;
  });
  const result = withParts(geometry, parts) ?? geometry;
  return isValid(result) || !isValid(geometry) ? result : geometry;
}
