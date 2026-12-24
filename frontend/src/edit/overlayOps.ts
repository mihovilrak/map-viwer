/** Splitting a feature along a line, and merging features into one. */
import type { EditGeometry, Position } from "../api";
import {
  type Segment,
  facesOf,
  interiorPoint,
  isSliver,
  nodeSegments,
  segmentsOf,
} from "./arrangement";
import {
  type Part,
  type SplitResult,
  crossings,
  familyOf,
  fromParts,
  inPart,
  isMulti,
  partArea,
  partsOf,
  pathsOf,
  samePlace,
  splitLines,
  splitResult,
} from "./geometryOps";

const key = (p: Position): string => `${p[0]},${p[1]}`;

/** Put the Z values of the source geometries back on their vertices. */
function restoreZ(parts: Part[], sources: EditGeometry[]): Part[] {
  const known = new Map<string, Position>();
  for (const path of sources.flatMap(pathsOf)) {
    for (const p of path) {
      if (p.length > 2 && !known.has(key(p))) known.set(key(p), p);
    }
  }
  if (known.size === 0) return parts;
  return parts.map((part) =>
    part.map((ring) => ring.map((p) => known.get(key(p)) ?? [...p, 0])),
  );
}

/** Cut one polygon part along a drawn line. */
function cutPart(part: Part, blade: Position[]): Part[] {
  const places: Position[] = [];
  for (const { point } of part.flatMap((ring) => crossings(ring, blade))) {
    if (!places.some((place) => samePlace(place, point))) places.push(point);
  }
  // The line has to go in and come out again.
  if (places.length < 2) return [part];
  const pieces = facesOf(nodeSegments(segmentsOf([...part, blade]))).filter(
    (face) => !isSliver(face) && inPart(interiorPoint(face), part),
  );
  return pieces.length < 2 ? [part] : pieces;
}

/** The area covered by at least one of the parts. */
function unionOf(parts: Part[]): Part[] {
  const segments = nodeSegments(segmentsOf(parts.flat()));
  const covered = facesOf(segments).filter((face) => {
    if (isSliver(face)) return true;
    const place = interiorPoint(face);
    return parts.some((part) => inPart(place, part));
  });
  // Rings run with the area on their left. A segment that is used in both
  // directions therefore has covered area on both sides.
  const used = new Map<Position, Set<Position>>();
  const directed: Segment[] = segmentsOf(covered.flat());
  for (const [a, b] of directed) {
    const ends = used.get(a);
    if (ends) ends.add(b);
    else used.set(a, new Set([b]));
  }
  const border = directed.filter(([a, b]) => !used.get(b)?.has(a));
  return facesOf(border).filter(([shell]) => {
    const [a, b] = shell as Position[];
    return a && b && used.get(a)?.has(b);
  });
}

/** Split a line or polygon feature along a drawn line. */
export function split(
  geometry: EditGeometry,
  blade: Position[],
): SplitResult | null {
  const family = familyOf(geometry.type);
  if (family === "point") return null;
  if (family === "line") return splitLines(geometry, blade);
  return splitResult(
    geometry,
    partsOf(geometry).map((part) => restoreZ(cutPart(part, blade), [geometry])),
    partArea,
  );
}

/** Join paths that end where exactly one other path begins or ends. */
function joinPaths(paths: Position[][]): Position[][] {
  const open = [...paths];
  const ends = (path: Position[]) =>
    [path[0], path.at(-1)] as [Position, Position];
  const meetingAt = (place: Position) =>
    open.flatMap(ends).filter((end) => samePlace(end, place)).length;
  for (let i = 0; i < open.length; i += 1) {
    for (let j = i + 1; j < open.length; j += 1) {
      const a = open[i] as Position[];
      const b = open[j] as Position[];
      const [a0, a1] = ends(a);
      const [b0, b1] = ends(b);
      let joined: Position[] | null = null;
      if (samePlace(a1, b0) && meetingAt(a1) === 2) {
        joined = [...a, ...b.slice(1)];
      } else if (samePlace(a1, b1) && meetingAt(a1) === 2) {
        joined = [...a, ...b.toReversed().slice(1)];
      } else if (samePlace(a0, b1) && meetingAt(a0) === 2) {
        joined = [...b, ...a.slice(1)];
      } else if (samePlace(a0, b0) && meetingAt(a0) === 2) {
        joined = [...b.toReversed(), ...a.slice(1)];
      }
      if (!joined) continue;
      open[i] = joined;
      open.splice(j, 1);
      j = i;
    }
  }
  return open;
}

/** Merge features of the same kind into one geometry. */
export function merge(geometries: EditGeometry[]): EditGeometry | null {
  const [first] = geometries;
  if (!first || geometries.length < 2) return null;
  const family = familyOf(first.type);
  const multi = geometries.some(isMulti);
  const parts = geometries.flatMap(partsOf);
  if (family === "point") return fromParts(family, parts, multi);
  if (family === "line") {
    const paths = joinPaths(parts.flat());
    return fromParts(
      family,
      paths.map((path) => [path]),
      multi,
    );
  }
  const merged = restoreZ(unionOf(parts), geometries);
  return merged.length > 0 ? fromParts(family, merged, multi) : null;
}
