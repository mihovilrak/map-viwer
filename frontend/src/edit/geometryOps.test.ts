import { describe, expect, it } from "vitest";

import type { EditGeometry, Position } from "../api";
import {
  addTouchingPoints,
  closeRing,
  countVertices,
  crossings,
  distanceTo,
  familyOf,
  insertVertex,
  moveVertices,
  normalizeZ,
  partArea,
  partsOf,
  removeVertex,
  splitLines,
} from "./geometryOps";
import { merge, split } from "./overlayOps";
import {
  addPart,
  addRing,
  deletePart,
  deleteRing,
  holeAt,
  reshape,
  simplify,
} from "./shapeOps";

// Zagreb in EPSG:3857, so that precision is tested on realistic numbers.
const X = 1778894.137;
const Y = 5749012.529;
const p = (x: number, y: number): Position => [X + x, Y + y];
const box = (x0: number, y0: number, x1: number, y1: number): Position[] => [
  p(x0, y0),
  p(x1, y0),
  p(x1, y1),
  p(x0, y1),
  p(x0, y0),
];
const polygon = (...rings: Position[][]): EditGeometry => ({
  type: "Polygon",
  coordinates: rings,
});
const line = (...path: Position[]): EditGeometry => ({
  type: "LineString",
  coordinates: path,
});
const area = (geometry: EditGeometry | null): number =>
  geometry ? partsOf(geometry).reduce((sum, q) => sum + partArea(q), 0) : 0;

const square = polygon(box(0, 0, 100, 100));
const holed = polygon(box(0, 0, 100, 100), box(40, 40, 60, 60));

describe("vertices", () => {
  it("moves the first and last position of a ring together", () => {
    const moved = moveVertices(square, p(0, 0), p(-10, -10));
    expect(partsOf(moved)[0]?.[0]?.[0]).toEqual(p(-10, -10));
    expect(partsOf(moved)[0]?.[0]?.[4]).toEqual(p(-10, -10));
    expect(area(square)).toBeCloseTo(10_000, 3);
  });

  it("inserts a vertex in either direction of the segment", () => {
    const result = insertVertex(square, p(100, 0), p(0, 0), p(50, -5));
    expect(countVertices(result)).toBe(5);
    expect(area(result)).toBeCloseTo(10_250, 3);
  });

  it("removes a hole or part that gets too small, but not the last part", () => {
    const triangle = [p(10, 10), p(20, 10), p(20, 20), p(10, 10)];
    const withHole = polygon(box(0, 0, 100, 100), triangle);
    expect(partsOf(removeVertex(withHole, p(20, 20))!)[0]).toHaveLength(1);
    expect(removeVertex(polygon(triangle), p(20, 20))).toBeNull();
    expect(removeVertex(line(p(0, 0), p(1, 1)), p(0, 0))).toBeNull();
    const corner = removeVertex(square, p(0, 0));
    expect(area(corner)).toBeCloseTo(5000, 3);
  });

  it("adds vertices where points touch a segment", () => {
    const touched = addTouchingPoints(square, [p(50, 0), p(0, 0), p(50, 50)]);
    expect(countVertices(touched)).toBe(5);
    expect(addTouchingPoints(square, [p(50, 50)])).toBe(square);
  });

  it("fills in missing Z values", () => {
    const mixed = line([...p(0, 0), 7], p(1, 1));
    expect(normalizeZ(mixed)).toEqual(line([...p(0, 0), 7], [...p(1, 1), 0]));
    expect(normalizeZ(square)).toBe(square);
  });

  it("closes rings and refuses fewer than three corners", () => {
    expect(closeRing([p(0, 0), p(1, 0), p(1, 0), p(1, 1)])).toHaveLength(4);
    expect(closeRing([p(0, 0), p(1, 0), p(0, 0)])).toBeNull();
  });
});

describe("measuring", () => {
  it("treats the inside of a polygon as distance 0, but not its holes", () => {
    expect(distanceTo(p(20, 20), holed)).toBe(0);
    expect(distanceTo(p(50, 50), holed)).toBeCloseTo(10, 6);
    expect(distanceTo(p(103, 104), square)).toBeCloseTo(5, 6);
  });

  it("names the family of a type", () => {
    expect(["MultiPoint", "LineString", "MultiPolygon"].map(familyOf)).toEqual([
      "point",
      "line",
      "polygon",
    ]);
  });

  it("finds a crossing at a shared vertex once", () => {
    const path = [p(0, 0), p(10, 0), p(20, 0)];
    expect(crossings(path, [p(10, -5), p(10, 0), p(10, 5)])).toHaveLength(1);
  });
});

describe("split", () => {
  it("cuts a line and keeps the longest piece", () => {
    const result = splitLines(line(p(0, 0), p(100, 0)), [p(30, -5), p(30, 5)]);
    expect(result?.kept).toEqual(line(p(30, 0), p(100, 0)));
    expect(result?.pieces).toEqual([line(p(0, 0), p(30, 0))]);
    expect(splitLines(line(p(0, 0), p(9, 0)), [p(30, 1), p(30, 5)])).toBeNull();
  });

  it("cuts a polygon in two", () => {
    const result = split(square, [p(30, -10), p(30, 110)]);
    expect(area(result!.kept)).toBeCloseTo(7000, 3);
    expect(result!.pieces.map(area)[0]).toBeCloseTo(3000, 3);
    expect(result!.pieces).toHaveLength(1);
  });

  it("cuts through a hole and keeps a hole that is not crossed", () => {
    const through = split(holed, [p(50, -10), p(50, 110)]);
    expect(area(through!.kept)).toBeCloseTo(4800, 3);
    expect(area(through!.pieces[0]!)).toBeCloseTo(4800, 3);
    const beside = split(holed, [p(20, -10), p(20, 110)]);
    expect(partsOf(beside!.kept)[0]).toHaveLength(2);
    expect(area(beside!.kept)).toBeCloseTo(7600, 3);
  });

  it("cuts from vertex to vertex, and along bends and loops", () => {
    expect(area(split(square, [p(0, 0), p(100, 100)])!.kept)).toBeCloseTo(
      5000,
      3,
    );
    const bent = split(square, [p(-5, 50), p(50, 50), p(50, -5)]);
    expect(area(bent!.kept)).toBeCloseTo(7500, 3);
    const loop = [p(-5, 50), p(60, 50), p(60, 70), p(40, 70), p(40, -5)];
    expect(split(square, loop)!.pieces).toHaveLength(2);
  });

  it("leaves a hole behind when the cut starts and ends in a hole", () => {
    const around = [p(50, 50), p(80, 50), p(80, 80), p(50, 80), p(50, 50)];
    const result = split(holed, around);
    expect(area(result!.pieces[0]!)).toBeCloseTo(800, 3);
    expect(area(result!.kept)).toBeCloseTo(8800, 3);
    expect(partsOf(result!.kept)[0]).toHaveLength(2);
  });

  it("does nothing when the line ends inside or runs along a side", () => {
    expect(split(square, [p(50, -5), p(50, 50)])).toBeNull();
    expect(split(square, [p(-5, 0), p(105, 0)])).toBeNull();
  });

  it("keeps Z values, multi types and uncut parts", () => {
    const flat = box(0, 0, 100, 100).map((q) => [...q, 5]);
    const other = box(200, 0, 210, 10).map((q) => [...q, 5]);
    const multi: EditGeometry = {
      type: "MultiPolygon",
      coordinates: [[flat], [other]],
    };
    const result = split(multi, [p(30, -10), p(30, 110)]);
    expect(result!.kept.type).toBe("MultiPolygon");
    expect(partsOf(result!.kept)).toHaveLength(2);
    expect(result!.pieces[0]!.type).toBe("MultiPolygon");
    const heights = partsOf(result!.pieces[0]!).flat(2);
    expect(heights.map((q) => q[2]).sort()).toEqual([0, 0, 5, 5, 5]);
  });

  it("handles rings with many vertices", () => {
    const ring = Array.from({ length: 5000 }, (_, i) =>
      p(
        1000 * Math.cos((i / 2500) * Math.PI),
        1000 * Math.sin((i / 2500) * Math.PI),
      ),
    );
    const circle = polygon(closeRing(ring)!);
    const result = split(circle, [p(1, -2000), p(1, 2000)]);
    const total = area(result!.kept) + area(result!.pieces[0]!);
    expect(total / area(circle)).toBeCloseTo(1, 9);
  });
});

describe("merge", () => {
  it("dissolves the shared side of polygons", () => {
    const merged = merge([square, polygon(box(100, 0, 150, 100))]);
    expect(merged!.type).toBe("Polygon");
    expect(area(merged)).toBeCloseTo(15_000, 3);
  });

  it("keeps separate polygons as parts", () => {
    const merged = merge([holed, polygon(box(200, 0, 210, 10))]);
    expect(merged!.type).toBe("MultiPolygon");
    expect(area(merged)).toBeCloseTo(9700, 3);
  });

  it("joins lines end to end, whatever their direction", () => {
    const merged = merge([
      line(p(0, 0), p(10, 0)),
      line(p(20, 0), p(10, 0)),
      line(p(20, 0), p(30, 5)),
    ]);
    expect(merged!.type).toBe("LineString");
    expect(countVertices(merged!)).toBe(4);
  });

  it("does not join lines at a junction", () => {
    const end = p(10, 0);
    const merged = merge([
      line(p(0, 0), end),
      line(end, p(20, 5)),
      line(end, p(20, -5)),
    ]);
    expect(partsOf(merged!)).toHaveLength(3);
  });

  it("collects points", () => {
    const merged = merge([
      { type: "Point", coordinates: p(0, 0) },
      { type: "Point", coordinates: p(1, 0) },
    ]);
    expect(merged).toEqual({
      type: "MultiPoint",
      coordinates: [p(0, 0), p(1, 0)],
    });
  });
});

describe("reshape", () => {
  it("adds to and cuts from a polygon", () => {
    const out = [p(20, 50), p(20, 120), p(80, 120), p(80, 50)];
    expect(area(reshape(square, out))).toBeCloseTo(11_200, 3);
    const into = [p(20, 110), p(20, 80), p(80, 80), p(80, 110)];
    expect(area(reshape(square, into))).toBeCloseTo(8800, 3);
  });

  it("replaces the middle of a line and extends its end", () => {
    const path = line(p(0, 0), p(50, 0), p(100, 0));
    const detour = reshape(path, [p(80, 0), p(50, 20), p(20, 0)]);
    expect(detour).toEqual(
      line(p(0, 0), p(20, 0), p(50, 20), p(80, 0), p(100, 0)),
    );
    const longer = reshape(path, [p(100, 0), p(150, 10)]);
    expect(longer).toEqual(line(p(0, 0), p(50, 0), p(100, 0), p(150, 10)));
    expect(reshape(path, [p(0, 5), p(100, 5)])).toBeNull();
  });
});

describe("rings and parts", () => {
  it("adds, finds and removes a hole", () => {
    const hole = box(10, 10, 20, 20);
    const result = addRing(square, hole)!;
    expect(area(result)).toBeCloseTo(9900, 3);
    expect(holeAt(result, p(15, 15))).toEqual(hole);
    expect(holeAt(result, p(50, 50))).toBeNull();
    expect(area(deleteRing(result, p(15, 15)))).toBeCloseTo(10_000, 3);
    expect(deleteRing(result, p(50, 50))).toBeNull();
  });

  it("refuses holes that cross or surround another ring", () => {
    expect(addRing(square, box(90, 90, 110, 110))).toBeNull();
    expect(addRing(holed, box(50, 50, 70, 70))).toBeNull();
    expect(addRing(holed, box(30, 30, 70, 70))).toBeNull();
  });

  it("adds a part and removes the nearest one", () => {
    const two = addPart(square, polygon(box(200, 0, 210, 10)))!;
    expect(two.type).toBe("MultiPolygon");
    expect(area(deletePart(two, p(205, 5)))).toBeCloseTo(10_000, 3);
    expect(deletePart(square, p(5, 5))).toBeNull();
    expect(addPart(square, line(p(0, 0), p(1, 1)))).toBeNull();
  });
});

describe("simplify", () => {
  it("drops vertices within the tolerance", () => {
    const path = line(p(0, 0), p(50, 1), p(100, 0), p(100, 50));
    expect(countVertices(simplify(path, 2))).toBe(3);
    expect(countVertices(simplify(path, 0.5))).toBe(4);
  });

  it("does not collapse a ring", () => {
    expect(countVertices(simplify(square, 1000))).toBeGreaterThanOrEqual(3);
  });
});
