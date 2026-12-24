import { describe, expect, it } from "vitest";

import type { EditGeometry, Position } from "../api";
import { pathsOf } from "./geometryOps";
import type { FeatureState } from "./session";
import {
  boxOf,
  joinNeighbours,
  moveShared,
  newVertices,
  removeShared,
} from "./topology";

const polygon = (...ring: Position[]): EditGeometry => ({
  type: "Polygon",
  coordinates: [[...ring, ring[0]!]],
});
const left = polygon([0, 0], [10, 0], [10, 10], [0, 10]);
const right = polygon([10, 0], [20, 0], [20, 10], [10, 10]);
const far = polygon([50, 50], [60, 50], [60, 60]);

const features = (...geometries: EditGeometry[]) =>
  new Map<number, FeatureState>(
    geometries.map((geometry, i) => [i + 1, { geometry, values: {} }]),
  );
const vertices = (geometry?: EditGeometry) =>
  geometry ? pathsOf(geometry).flat() : [];

describe("topology", () => {
  it("measures a box", () => {
    expect(
      boxOf([
        [3, 1],
        [-2, 8],
      ]),
    ).toEqual([-2, 1, 3, 8]);
  });

  it("moves a shared vertex in every feature that has it", () => {
    const edits = moveShared(features(left, right, far), [10, 10], [12, 14]);
    expect(edits.map((edit) => edit.id)).toEqual([1, 2]);
    for (const { after } of edits) {
      expect(vertices(after?.geometry)).toContainEqual([12, 14]);
      expect(vertices(after?.geometry)).not.toContainEqual([10, 10]);
    }
  });

  it("removes a shared vertex from every feature that has it", () => {
    const edits = removeShared(features(left, right, far), [10, 10]);
    expect(edits?.map((edit) => edit.id)).toEqual([1, 2]);
    for (const { after } of edits ?? []) {
      expect(vertices(after?.geometry)).not.toContainEqual([10, 10]);
    }
  });

  it("finds the vertices that an operation added", () => {
    const after = polygon([0, 0], [10, 0], [10, 5], [10, 10], [0, 10]);
    expect(newVertices([left], [after])).toEqual([[10, 5]]);
    expect(newVertices([left], [left])).toEqual([]);
  });

  it("gives neighbours the new vertices on their border", () => {
    const after = polygon([0, 0], [10, 0], [10, 5], [10, 10], [0, 10]);
    const edits = joinNeighbours(
      features(left, right, far),
      [{ id: 1, after: { geometry: after, values: {} } }],
      [[10, 5]],
    );
    expect(edits.map((edit) => edit.id).sort()).toEqual([1, 2]);
    const neighbour = edits.find((edit) => edit.id === 2);
    expect(vertices(neighbour?.after?.geometry)).toContainEqual([10, 5]);
  });

  it("leaves neighbours alone when nothing was added", () => {
    const edits = [{ id: 1, after: null }];
    expect(joinNeighbours(features(left, right), edits, [])).toBe(edits);
  });
});
