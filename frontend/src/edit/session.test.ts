import { beforeEach, describe, expect, it } from "vitest";

import type { EditGeometry, StoredFeature } from "../api";
import { EditSession } from "./session";

const point = (x: number): EditGeometry => ({
  type: "Point",
  coordinates: [x, 0],
});
const stored = (fid: number, hash = `h${fid}`): StoredFeature => ({
  fid,
  hash,
  geometry: point(fid),
});
const state = (x: number) => ({ geometry: point(x), values: {} });
const none = new Set<number>();

describe("EditSession", () => {
  let session: EditSession;
  const xOf = (id: number) => session.features.get(id)?.geometry.coordinates[0];

  beforeEach(() => {
    session = new EditSession();
    session.load([stored(1), stored(2)], none);
  });

  it("undoes and redoes steps in order", () => {
    session.apply("Move", [{ id: 1, after: state(10) }]);
    session.apply("Move", [
      { id: 1, after: state(20) },
      { id: 2, after: null },
    ]);
    expect(session.undo()).toEqual([1, 2]);
    expect([xOf(1), xOf(2)]).toEqual([10, 2]);
    session.undo();
    expect(xOf(1)).toBe(1);
    expect(session.undoLabel).toBeNull();
    expect(session.undo()).toEqual([]);
    session.redo();
    session.redo();
    expect([xOf(1), xOf(2)]).toEqual([20, undefined]);
    expect(session.redoLabel).toBeNull();
  });

  it("forgets reverted steps after a new change", () => {
    session.apply("Move", [{ id: 1, after: state(10) }]);
    session.undo();
    expect(session.redoLabel).toBe("Move");
    session.apply("Delete", [{ id: 2, after: null }]);
    expect(session.redoLabel).toBeNull();
    expect(session.undoLabel).toBe("Delete");
  });

  it("builds the save request from the final state", () => {
    const id = session.newId();
    session.apply("Add", [
      { id, after: { geometry: point(5), values: { a: "x" }, copyFrom: 1 } },
    ]);
    session.apply("Move", [{ id: 1, after: state(10) }]);
    session.apply("Delete", [{ id: 2, after: null }]);
    expect(session.payload()).toEqual({
      added: [{ id: -1, geometry: point(5), values: { a: "x" }, copy_from: 1 }],
      updated: [{ fid: 1, geometry: point(10), hash: "h1" }],
      deleted: [{ fid: 2, hash: "h2" }],
    });
  });

  it("is clean after adding and deleting the same feature", () => {
    const id = session.newId();
    session.apply("Add", [{ id, after: state(5) }]);
    expect(session.isDirty).toBe(true);
    session.apply("Delete", [{ id, after: null }]);
    expect(session.isDirty).toBe(false);
    session.apply("Move", [{ id: 1, after: state(10) }]);
    session.undo();
    expect(session.isDirty).toBe(false);
  });

  it("continues with stored ids after a save", () => {
    const id = session.newId();
    session.apply("Add", [{ id, after: state(5) }]);
    session.apply("Delete", [{ id: 2, after: null }]);
    session.saved({ saved: [{ id, fid: 7, hash: "h7" }] });
    expect(session.isDirty).toBe(false);
    expect(session.undoLabel).toBeNull();
    expect([...session.features.keys()]).toEqual([1, 7]);
    expect(session.storedIds()).toEqual(new Set([1, 7]));
    session.apply("Move", [{ id: 7, after: state(6) }]);
    expect(session.payload().updated[0]).toMatchObject({ fid: 7, hash: "h7" });
  });

  it("discards back to the loaded state", () => {
    session.apply("Add", [{ id: session.newId(), after: state(5) }]);
    session.apply("Move", [{ id: 1, after: state(10) }]);
    session.apply("Delete", [{ id: 2, after: null }]);
    session.discard();
    expect([xOf(1), xOf(2)]).toEqual([1, 2]);
    expect(session.features.size).toBe(2);
    expect(session.isDirty).toBe(false);
  });

  it("keeps changed and wanted features when the view moves", () => {
    session.load([stored(1), stored(2), stored(3), stored(4)], none);
    session.apply("Move", [{ id: 1, after: state(10) }]);
    session.apply("Delete", [{ id: 2, after: null }]);
    session.load([stored(2), stored(5)], new Set([3]));
    expect([...session.features.keys()].sort()).toEqual([1, 3, 5]);
    expect(xOf(1)).toBe(10);
  });

  it("takes over geometries changed on the server", () => {
    session.load(
      [{ fid: 1, hash: "new", geometry: point(99) }, stored(2)],
      none,
    );
    expect(xOf(1)).toBe(99);
  });

  it("gives all positions the same number of dimensions", () => {
    session.apply("Move", [
      {
        id: 1,
        after: {
          geometry: {
            type: "LineString",
            coordinates: [
              [0, 0, 5],
              [1, 1],
            ],
          },
          values: {},
        },
      },
    ]);
    expect(session.features.get(1)?.geometry.coordinates).toEqual([
      [0, 0, 5],
      [1, 1, 0],
    ]);
  });
});
