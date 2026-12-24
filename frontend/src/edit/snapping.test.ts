import { describe, expect, it } from "vitest";

import type { EditGeometry, Position } from "../api";
import {
  DEFAULT_SNAPPING,
  findSnap,
  parseSnapping,
  ruleFor,
  SNAP_TYPES,
  type SnapSource,
  type SnapType,
} from "./snapping";

const line = (...path: Position[]): EditGeometry => ({
  type: "LineString",
  coordinates: path,
});
const source = (
  geometries: EditGeometry[],
  types: readonly SnapType[] = SNAP_TYPES,
  tolerance = 5,
): SnapSource => ({
  targets: geometries.map((geometry) => ({ geometry })),
  types,
  tolerance,
});

const base = line([0, 0], [100, 0]);

describe("findSnap", () => {
  it("prefers a vertex to a nearer segment", () => {
    expect(findSnap([4, 1], [source([base])])).toEqual({
      type: "vertex",
      point: [0, 0],
    });
    expect(findSnap([20, 1], [source([base])])).toEqual({
      type: "segment",
      point: [20, 0],
    });
  });

  it("finds midpoints and intersections", () => {
    expect(findSnap([48, 1], [source([base])])?.type).toBe("midpoint");
    const crossing = line([20, -50], [20, 60]);
    expect(findSnap([21, 1], [source([base, crossing])])).toEqual({
      type: "intersection",
      point: [20, 0],
    });
  });

  it("finds intersections between layers", () => {
    const crossing = line([20, -50], [20, 60]);
    const sources = [source([base], ["intersection"]), source([crossing], [])];
    expect(findSnap([21, 1], sources)?.point).toEqual([20, 0]);
  });

  it("uses the tolerance and types of each layer", () => {
    const near = source([line([0, 3], [100, 3])], ["segment"], 1);
    const far = source([line([0, 9], [100, 9])], ["segment"], 10);
    expect(findSnap([30, 0], [near, far])?.point).toEqual([30, 9]);
    expect(findSnap([1, 0], [source([base], ["segment"])])?.type).toBe(
      "segment",
    );
    expect(findSnap([30, 0], [near])).toBeNull();
  });

  it("does not snap a moving vertex to itself", () => {
    const geometry = line([0, 0], [50, 0], [100, 0]);
    const sources = [
      {
        ...source([]),
        targets: [{ geometry, moving: [50, 0] }],
      },
    ];
    expect(findSnap([51, 1], sources)).toBeNull();
    expect(findSnap([99, 1], sources)?.point).toEqual([100, 0]);
  });
});

describe("settings", () => {
  it("follows the common rule unless layers have their own", () => {
    const off = { ...DEFAULT_SNAPPING.all, enabled: false };
    const settings = { ...DEFAULT_SNAPPING, layers: { a: off } };
    expect(ruleFor(settings, "a")).not.toBeNull();
    expect(ruleFor({ ...settings, mode: "layers" }, "a")).toBeNull();
    expect(ruleFor({ ...settings, mode: "layers" }, "b")).not.toBeNull();
    expect(ruleFor({ ...settings, enabled: false }, "b")).toBeNull();
  });

  it("repairs stored settings", () => {
    expect(parseSnapping("nonsense")).toEqual(DEFAULT_SNAPPING);
    const parsed = parseSnapping({
      mode: "layers",
      all: { types: ["vertex", "other"], tolerance: -1, unit: "m" },
      layers: { a: null },
      topological: true,
    });
    expect(parsed).toMatchObject({
      enabled: true,
      mode: "layers",
      all: { types: ["vertex"], tolerance: 12, unit: "m" },
      topological: true,
    });
    expect(parsed.layers["a"]).toEqual(DEFAULT_SNAPPING.all);
  });
});
