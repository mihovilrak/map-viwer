/** Keeping neighbours joined, and finding the ids and places that a change touches. */
import type { EditGeometry, Position } from "../api";
import type { Edit, FeatureState } from "./session";
import {
  addTouchingPoints,
  hasVertex,
  moveVertices,
  pathsOf,
  removeVertex,
  x,
  y,
} from "./geometryOps";

/** Bounding box as `[minX, minY, maxX, maxY]`. */
export type Box = [number, number, number, number];

/** Features by id. */
export type Features = ReadonlyMap<number, FeatureState>;

/** Bounding box of some positions. */
export function boxOf(positions: Iterable<Position>): Box {
  const box: Box = [Infinity, Infinity, -Infinity, -Infinity];
  for (const p of positions) {
    box[0] = Math.min(box[0], x(p));
    box[1] = Math.min(box[1], y(p));
    box[2] = Math.max(box[2], x(p));
    box[3] = Math.max(box[3], y(p));
  }
  return box;
}

const key = (p: Position) => `${x(p)},${y(p)}`;

/** Vertices of `after` that `before` does not have. */
export function newVertices(
  before: EditGeometry[],
  after: EditGeometry[],
): Position[] {
  const known = new Set(before.flatMap(pathsOf).flat().map(key));
  return after
    .flatMap(pathsOf)
    .flat()
    .filter((p) => !known.has(key(p)));
}

/** Move a vertex in every feature that has it. */
export function moveShared(
  features: Features,
  from: Position,
  to: Position,
): Edit[] {
  const edits: Edit[] = [];
  for (const [id, state] of features) {
    // The place may be on an edge here, where the neighbour has a vertex.
    const geometry = addTouchingPoints(state.geometry, [from]);
    if (!hasVertex(geometry, from)) continue;
    edits.push({
      id,
      after: { ...state, geometry: moveVertices(geometry, from, to) },
    });
  }
  return edits;
}

/**
 * Remove a vertex from features.
 *
 * Returns `null` if one of them would be left without a valid shape.
 */
export function removeShared(
  features: Features,
  place: Position,
): Edit[] | null {
  const edits: Edit[] = [];
  for (const [id, state] of features) {
    if (!hasVertex(state.geometry, place)) continue;
    const geometry = removeVertex(state.geometry, place);
    if (!geometry) return null;
    edits.push({ id, after: { ...state, geometry } });
  }
  return edits;
}

/** Give the neighbours a vertex where a changed feature touches their edges. */
export function joinNeighbours(
  features: Features,
  edits: Edit[],
  points: Position[],
): Edit[] {
  if (points.length === 0) return edits;
  const changed = new Set(edits.map((edit) => edit.id));
  const result = edits.map((edit) => {
    if (!edit.after) return edit;
    const corners = [...features]
      .filter(([id]) => id !== edit.id)
      .flatMap(([, state]) => pathsOf(state.geometry).flat());
    const geometry = addTouchingPoints(edit.after.geometry, corners);
    return { id: edit.id, after: { ...edit.after, geometry } };
  });
  for (const [id, state] of features) {
    if (changed.has(id)) continue;
    const geometry = addTouchingPoints(state.geometry, points);
    if (geometry !== state.geometry) {
      result.push({ id, after: { ...state, geometry } });
    }
  }
  return result;
}
