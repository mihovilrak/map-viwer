/**
 * Whether polygons are valid, by the rules that PostGIS uses.
 *
 * Rings may touch each other at single places. They may not touch themselves,
 * cross, share a side, or cut the inside of a polygon into pieces.
 */
import type { EditGeometry, Position } from "../api";
import { forEachMeeting, segmentsOf } from "./arrangement";
import {
  type Part,
  TOUCH,
  addTouchingPoints,
  at,
  crossings,
  distanceToPath,
  familyOf,
  inRing,
  partsOf,
  pathLength,
  ringArea,
  samePlace,
  withoutRepeats,
  x,
  y,
} from "./geometryOps";

/** Whether a ring encloses an area without touching itself. */
export function isSimpleRing(closed: Position[]): boolean {
  const ring = withoutRepeats(closed);
  if (ring.length < 4 || !samePlace(at(ring, 0), at(ring, ring.length - 1)))
    return false;
  if (Math.abs(ringArea(ring)) <= TOUCH * pathLength(ring)) return false;
  const segments = segmentsOf([ring]);
  const last = segments.length - 1;
  let simple = true;
  forEachMeeting(segments, (i, j, meetings) => {
    const [low, high] = i < j ? [i, j] : [j, i];
    // Neighbours share the corner between them, and nothing else.
    const corner =
      high - low === 1
        ? at(ring, high)
        : low === 0 && high === last
          ? at(ring, 0)
          : null;
    simple = meetings.every(
      ({ point }) => corner !== null && samePlace(point, corner),
    );
    return simple;
  });
  return simple;
}

/** Where the pieces of a ring lie, seen from another ring. */
function sidesOf(ring: Position[], other: Position[]) {
  const sides = { inside: false, outside: false, along: false };
  if (!boxesTouch(ring, other)) return { ...sides, outside: true };
  const { coordinates } = addTouchingPoints(
    { type: "LineString", coordinates: ring },
    crossings(ring, other).map(({ point }) => point),
  );
  for (const [a, b] of segmentsOf([coordinates as Position[]])) {
    if (samePlace(a, b)) continue;
    const middle = [(x(a) + x(b)) / 2, (y(a) + y(b)) / 2];
    if (distanceToPath(middle, other) <= TOUCH) sides.along = true;
    else if (inRing(middle, other)) sides.inside = true;
    else sides.outside = true;
  }
  return sides;
}

/** Whether the boxes around two rings touch. */
function boxesTouch(one: Position[], two: Position[]): boolean {
  const range = (ring: Position[], of: (p: Position) => number) => {
    let [low, high] = [Infinity, -Infinity];
    for (const p of ring) {
      low = Math.min(low, of(p));
      high = Math.max(high, of(p));
    }
    return [low, high] as const;
  };
  return [x, y].every((of) => {
    const [a, b] = range(one, of);
    const [c, d] = range(two, of);
    return a <= d + TOUCH && c <= b + TOUCH;
  });
}

/** Whether a ring is inside another one. They may touch at single places. */
export function liesInside(ring: Position[], other: Position[]): boolean {
  const { outside, along } = sidesOf(ring, other);
  return !outside && !along;
}

/** Whether no piece of a ring is inside or along another one. */
export function liesOutside(ring: Position[], other: Position[]): boolean {
  const { inside, along } = sidesOf(ring, other);
  return !inside && !along;
}

/** Whether rings that touch each other cut the area between them apart. */
function isCutApart(rings: Position[][]): boolean {
  // Rings and the places where they touch, joined step by step. Joining two
  // that already hang together closes a loop around a piece of the area.
  const groups: Set<number | Position>[] = rings.map((_, i) => new Set([i]));
  const places: Position[] = [];
  const touches: [number, Position][] = [];
  rings.forEach((ring, i) => {
    rings.slice(i + 1).forEach((other, k) => {
      if (!boxesTouch(ring, other)) return;
      for (const { point } of crossings(ring, other)) {
        let place = places.find((p) => samePlace(p, point));
        if (!place) {
          place = point;
          places.push(place);
          groups.push(new Set([place]));
        }
        for (const index of [i, i + 1 + k]) {
          if (!touches.some(([n, p]) => n === index && p === place))
            touches.push([index, place]);
        }
      }
    });
  });
  return touches.some(([index, place]) => {
    const one = groups.find((group) => group.has(index));
    const two = groups.findIndex((group) => group.has(place));
    const joined = at(groups, two);
    if (!one || one === joined) return true;
    for (const item of joined) one.add(item);
    groups.splice(two, 1);
    return false;
  });
}

/** Whether a polygon part is valid. */
export function isValidPart(part: Part): boolean {
  const [shell, ...holes] = part;
  return (
    shell !== undefined &&
    part.every(isSimpleRing) &&
    holes.every((hole) => liesInside(hole, shell)) &&
    holes.every((hole, i) =>
      holes
        .slice(i + 1)
        .every((other) => liesOutside(hole, other) && liesOutside(other, hole)),
    ) &&
    (holes.length === 0 || !isCutApart(part))
  );
}

/** Whether no piece of a ring is within a part or along its rings. */
const keepsOutOf = (ring: Position[], [shell, ...holes]: Part): boolean =>
  shell !== undefined &&
  (liesOutside(ring, shell) || holes.some((hole) => liesInside(ring, hole)));

/** Whether two valid parts do not overlap or share a side. */
export const partsApart = (one: Part, two: Part): boolean =>
  keepsOutOf(at(one, 0), two) && keepsOutOf(at(two, 0), one);

/** Whether a geometry is valid. Points and lines always are. */
export function isValid(geometry: EditGeometry): boolean {
  if (familyOf(geometry.type) !== "polygon") return true;
  const parts = partsOf(geometry);
  return (
    parts.every(isValidPart) &&
    parts.every((part, i) =>
      parts.slice(i + 1).every((other) => partsApart(part, other)),
    )
  );
}
