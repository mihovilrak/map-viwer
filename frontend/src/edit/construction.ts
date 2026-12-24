/**
 * Construction: placing a point at an exact distance, angle or coordinate.
 *
 * Distances are metres on the ground, like in the measure tool. Angles are
 * degrees counter-clockwise from east. EPSG:3857 keeps angles, so the same
 * angle holds on the map and on the ground.
 */
import { fromLonLat, getPointResolution, toLonLat } from "ol/proj";
import { getDistance } from "ol/sphere";

import type { Position } from "../api";
import { nearestOnSegment, samePlace } from "./geometryOps";

/** Locked values. `null` leaves a value free. */
export type Locks = {
  distance: number | null;
  angle: number | null;
  /** Whether `angle` counts from the last segment instead of from east. */
  relative: boolean;
  /** Longitude. */
  x: number | null;
  /** Latitude. */
  y: number | null;
  /** Direction of a line through the last point. Either way along it is fine. */
  direction: number | null;
};

/** Nothing locked. */
export const NO_LOCKS: Locks = {
  distance: null,
  angle: null,
  relative: false,
  x: null,
  y: null,
  direction: null,
};

/** The point that distances and angles are measured from. */
export type Base = {
  point: Position;
  /** Direction of the last segment, for relative angles. */
  previousAngle: number | null;
};

/** Values shown for the current pointer position. */
export type Reading = {
  distance: number | null;
  angle: number | null;
  x: number;
  y: number;
};

const lonLat = (p: Position): number[] => toLonLat(p.slice(0, 2));

/** Distance on the ground in metres. */
export const groundDistance = (a: Position, b: Position): number =>
  getDistance(lonLat(a), lonLat(b));

/** Bring an angle into 0 (included) to 360 (excluded) degrees. */
export const normalizeAngle = (degrees: number): number =>
  ((degrees % 360) + 360) % 360;

/** Direction from `a` to `b` in degrees. */
export const angleOf = (a: Position, b: Position): number =>
  normalizeAngle(
    (Math.atan2(
      (b[1] as number) - (a[1] as number),
      (b[0] as number) - (a[0] as number),
    ) *
      180) /
      Math.PI,
  );

/** Metres on the ground to map units, near a place. */
export const toMapUnits = (metres: number, near: Position): number =>
  metres / getPointResolution("EPSG:3857", 1, near.slice(0, 2), "m");

/** Unit vector of an angle, exact for multiples of 90 degrees. */
function unitVector(degrees: number): [number, number] {
  const exact: Record<number, [number, number]> = {
    0: [1, 0],
    90: [0, 1],
    180: [-1, 0],
    270: [0, -1],
  };
  const angle = normalizeAngle(degrees);
  const radians = (angle * Math.PI) / 180;
  return exact[angle] ?? [Math.cos(radians), Math.sin(radians)];
}

/**
 * Find the point at a ground distance from `base`.
 *
 * @param pointAt - Point for a radius in map units.
 */
function atDistance(
  base: Position,
  metres: number,
  pointAt: (radius: number) => Position,
): Position {
  let radius = toMapUnits(metres, base);
  // The map scale changes along the way, so correct the radius a few times.
  for (let i = 0; i < 12; i += 1) {
    const actual = groundDistance(base, pointAt(radius));
    if (actual === 0) break;
    radius *= metres / actual;
  }
  return pointAt(radius);
}

/** Absolute angle that is locked, or `null`. */
const lockedAngle = (locks: Locks, base: Base): number | null =>
  locks.angle === null
    ? null
    : locks.angle + (locks.relative ? (base.previousAngle ?? 0) : 0);

/**
 * Move a point so that it follows the locks.
 *
 * Coordinates come first, then the angle, then the distance. A lock that
 * contradicts an earlier one is ignored.
 */
export function constrain(
  pointer: Position,
  base: Base | null,
  locks: Locks,
): Position {
  const [px, py] = pointer as [number, number];
  const fx = locks.x === null ? null : (fromLonLat([locks.x, 0])[0] as number);
  const fy = locks.y === null ? null : (fromLonLat([0, locks.y])[1] as number);
  const free = [fx ?? px, fy ?? py];
  if (!base || (fx !== null && fy !== null)) return free;

  const [bx, by] = base.point as [number, number];
  const angle = lockedAngle(locks, base);
  const direction = angle ?? locks.direction;

  if (direction !== null) {
    const [ux, uy] = unitVector(direction);
    if (fx !== null) {
      return Math.abs(ux) < 1e-9 ? free : [fx, by + ((fx - bx) / ux) * uy];
    }
    if (fy !== null) {
      return Math.abs(uy) < 1e-9 ? free : [bx + ((fy - by) / uy) * ux, fy];
    }
    const along = (px - bx) * ux + (py - by) * uy;
    // A typed angle has one direction, a parallel line has two.
    const side = angle === null && along < 0 ? -1 : 1;
    const pointAt = (r: number) => [bx + r * side * ux, by + r * side * uy];
    return locks.distance === null
      ? pointAt(Math.max(0, along * side))
      : atDistance(base.point, locks.distance, pointAt);
  }

  if (locks.distance === null) return free;
  if (fx !== null || fy !== null) {
    const off = fx !== null ? fx - bx : (fy as number) - by;
    const up = (fx !== null ? py - by : px - bx) < 0 ? -1 : 1;
    if (Math.abs(off) > toMapUnits(locks.distance, base.point)) return free;
    return atDistance(base.point, locks.distance, (radius) => {
      const rest = up * Math.sqrt(Math.max(0, radius * radius - off * off));
      return fx !== null ? [fx, by + rest] : [bx + rest, fy as number];
    });
  }
  const length = Math.hypot(px - bx, py - by);
  const [ux, uy] =
    length === 0 ? [1, 0] : [(px - bx) / length, (py - by) / length];
  return atDistance(base.point, locks.distance, (r) => [
    bx + r * ux,
    by + r * uy,
  ]);
}

/** Read a typed number; a decimal comma is fine. `null` if it is not one. */
export function parseNumber(text: string): number | null {
  const trimmed = text.trim().replace(",", ".");
  const value = Number(trimmed);
  return trimmed && Number.isFinite(value) ? value : null;
}

/** Whether the locks leave only one possible point. */
export function isDefined(base: Base | null, locks: Locks): boolean {
  const { x, y, distance, angle, direction } = locks;
  if (x !== null && y !== null) return true;
  if (!base) return false;
  const coordinate = x !== null || y !== null;
  if (angle !== null) return coordinate || distance !== null;
  return direction !== null && coordinate;
}

/** The values to show for a point. */
export function read(
  point: Position,
  base: Base | null,
  relative: boolean,
): Reading {
  const [lon, lat] = lonLat(point) as [number, number];
  if (!base || samePlace(point, base.point)) {
    return { distance: base ? 0 : null, angle: null, x: lon, y: lat };
  }
  const angle = angleOf(base.point, point);
  return {
    distance: groundDistance(base.point, point),
    angle: relative ? normalizeAngle(angle - (base.previousAngle ?? 0)) : angle,
    x: lon,
    y: lat,
  };
}

/** Direction of the segment of a path nearest to a place. */
export function directionAt(place: Position, paths: Position[][]): number {
  let best = Infinity;
  let direction = 0;
  for (const path of paths) {
    for (let i = 0; i + 1 < path.length; i += 1) {
      const a = path[i] as Position;
      const b = path[i + 1] as Position;
      const { point } = nearestOnSegment(place, a, b);
      const off = Math.hypot(
        (point[0] as number) - (place[0] as number),
        (point[1] as number) - (place[1] as number),
      );
      if (off < best && !samePlace(a, b)) {
        best = off;
        direction = angleOf(a, b);
      }
    }
  }
  return direction;
}
