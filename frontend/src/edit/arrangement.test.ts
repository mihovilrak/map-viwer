import { describe, expect, it } from "vitest";

import type { EditGeometry, Position } from "../api";
import {
  facesOf,
  interiorPoint,
  nodeSegments,
  segmentsOf,
} from "./arrangement";
import { inPart, partArea, partsOf } from "./geometryOps";
import { merge, split } from "./overlayOps";
import { isSimpleRing, isValid, isValidPart, partsApart } from "./validity";

type Point = [number, number];
const X = 1778894.137;
const Y = 5749012.529;
const path = (...points: Point[]): Position[] =>
  points.map(([x, y]) => [X + x, Y + y]);
const ring = (...points: Point[]) => path(...points, points[0] as Point);
const box = (x0: number, y0: number, x1: number, y1: number) =>
  ring([x0, y0], [x1, y0], [x1, y1], [x0, y1]);
const square = box(0, 0, 100, 100);

describe("isValidPart", () => {
  it("knows simple rings from crossing and touching ones", () => {
    expect(isSimpleRing(square)).toBe(true);
    expect(isSimpleRing(ring([0, 0], [10, 10], [10, 0], [0, 10]))).toBe(false);
    // Touches itself in one place, and goes back along itself.
    expect(
      isSimpleRing(
        ring([0, 0], [50, 50], [100, 0], [100, 100], [50, 50], [0, 100]),
      ),
    ).toBe(false);
    expect(
      isSimpleRing(
        ring([0, 0], [100, 0], [100, 100], [100, 150], [100, 100], [0, 100]),
      ),
    ).toBe(false);
  });

  it("accepts holes that touch in one place only", () => {
    expect(isValidPart([square, ring([50, 0], [60, 30], [40, 30])])).toBe(true);
    expect(isValidPart([square, box(0, 20, 30, 40)])).toBe(false);
    expect(
      isValidPart([square, box(20, 20, 40, 40), box(40, 40, 60, 60)]),
    ).toBe(true);
    expect(
      isValidPart([square, box(20, 20, 40, 40), box(40, 20, 60, 40)]),
    ).toBe(false);
  });

  it("refuses holes that are outside, crossing or inside each other", () => {
    expect(isValidPart([square, box(200, 0, 210, 10)])).toBe(false);
    expect(isValidPart([square, box(90, 90, 110, 110)])).toBe(false);
    expect(
      isValidPart([square, box(20, 20, 80, 80), box(40, 40, 60, 60)]),
    ).toBe(false);
  });

  it("refuses holes that together cut the inside in two", () => {
    // Touches the outline at both ends.
    expect(
      isValidPart([square, ring([0, 50], [50, 40], [100, 50], [50, 60])]),
    ).toBe(false);
    // Four holes in a circle, each touching the next.
    const around = [
      ring([50, 20], [60, 30], [50, 40], [40, 30]),
      ring([60, 30], [80, 50], [70, 50]),
      ring([70, 50], [80, 50], [50, 80]),
    ];
    expect(isValidPart([square, around[0] as Position[]])).toBe(true);
    const loop = [
      ring([30, 30], [70, 30], [50, 20]),
      ring([70, 30], [70, 70], [80, 50]),
      ring([70, 70], [30, 70], [50, 80]),
      ring([30, 70], [30, 30], [20, 50]),
    ];
    expect(isValidPart([square, ...loop.slice(0, 3)])).toBe(true);
    expect(isValidPart([square, ...loop])).toBe(false);
  });
});

describe("parts of one geometry", () => {
  it("may touch in a point, but not overlap or share a side", () => {
    const one = [box(0, 0, 10, 10)];
    expect(partsApart(one, [box(10, 10, 20, 20)])).toBe(true);
    expect(partsApart(one, [box(10, 0, 20, 10)])).toBe(false);
    expect(partsApart(one, [box(5, 5, 20, 20)])).toBe(false);
    expect(partsApart(one, [box(2, 2, 4, 4)])).toBe(false);
    const overlapping: EditGeometry = {
      type: "MultiPolygon",
      coordinates: [one, [box(5, 5, 20, 20)]],
    };
    expect(isValid(overlapping)).toBe(false);
  });
});

describe("faces", () => {
  it("are found for lines that cross, overlap and lead nowhere", () => {
    const lines = [
      square,
      path([50, -10], [50, 110]),
      path([-10, 50], [110, 50]),
      path([50, 0], [50, 100]),
      path([20, 20], [30, 30]),
    ];
    const faces = facesOf(nodeSegments(segmentsOf(lines)));
    expect(faces.map(partArea)).toEqual(Array(4).fill(expect.closeTo(2500, 3)));
    for (const face of faces) {
      expect(isValidPart(face)).toBe(true);
      expect(inPart(interiorPoint(face), face)).toBe(true);
    }
  });
});

describe("large shapes", () => {
  const circle = (cx: number, count: number): EditGeometry => ({
    type: "Polygon",
    coordinates: [
      ring(
        ...Array.from({ length: count }, (_, i): Point => {
          const angle = (2 * Math.PI * i) / count;
          return [cx + 1000 * Math.cos(angle), 1000 * Math.sin(angle)];
        }),
      ),
    ],
  });
  const area = (geometry: EditGeometry) =>
    partsOf(geometry).reduce((sum, part) => sum + partArea(part), 0);

  it("are split and merged without a long wait", () => {
    const one = circle(0, 10_000);
    const two = circle(500, 10_000);
    const start = performance.now();
    const result = split(one, path([-1100, 3], [1100, 7]))!;
    const joined = merge([one, two])!;
    expect(performance.now() - start).toBeLessThan(5000);
    expect(area(result.kept) + area(result.pieces[0]!)).toBeCloseTo(
      area(one),
      0,
    );
    // Two circles of radius r at a distance d.
    const lens = 2 * 1e6 * Math.acos(0.25) - 250 * Math.sqrt(4e6 - 250_000);
    expect(area(joined) / (2 * Math.PI * 1e6 - lens)).toBeCloseTo(1, 4);
  });
});
