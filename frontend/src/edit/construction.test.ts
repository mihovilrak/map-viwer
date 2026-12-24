import { fromLonLat, toLonLat } from "ol/proj";
import { getLength } from "ol/sphere";
import { LineString } from "ol/geom";
import { describe, expect, it } from "vitest";

import {
  angleOf,
  type Base,
  constrain,
  directionAt,
  isDefined,
  NO_LOCKS,
  parseNumber,
  read,
} from "./construction";

const zagreb = fromLonLat([15.98, 45.81]);
const base: Base = { point: zagreb, previousAngle: 90 };
const away = [zagreb[0]! + 500, zagreb[1]! + 200];
const length = (p: number[]) => getLength(new LineString([zagreb, p]));

describe("constrain", () => {
  it("places a locked distance as the measure tool reads it", () => {
    for (const angle of [0, 90, 33, 210]) {
      const point = constrain(away, base, {
        ...NO_LOCKS,
        distance: 100,
        angle,
      });
      expect(length(point)).toBeCloseTo(100, 6);
      expect(angleOf(zagreb, point)).toBeCloseTo(angle, 6);
    }
  });

  it("stays exact over long distances", () => {
    const locks = { ...NO_LOCKS, distance: 500_000, angle: 90 };
    expect(length(constrain(away, base, locks))).toBeCloseTo(500_000, 2);
  });

  it("keeps the pointer's direction with only a distance", () => {
    const point = constrain(away, base, { ...NO_LOCKS, distance: 50 });
    expect(length(point)).toBeCloseTo(50, 6);
    expect(angleOf(zagreb, point)).toBeCloseTo(angleOf(zagreb, away), 6);
  });

  it("counts relative angles from the last segment", () => {
    const locks = { ...NO_LOCKS, distance: 10, angle: 90, relative: true };
    const point = constrain(away, base, locks);
    expect(angleOf(zagreb, point)).toBeCloseTo(180, 6);
    expect(read(point, base, true).angle).toBeCloseTo(90, 6);
  });

  it("follows the pointer to either side of a parallel", () => {
    const locks = { ...NO_LOCKS, direction: 0 };
    const [bx, by] = zagreb as [number, number];
    expect(constrain([bx - 30, by + 9], base, locks)).toEqual([bx - 30, by]);
    const typed = { ...NO_LOCKS, angle: 0 };
    expect(constrain([bx - 30, by + 9], base, typed)).toEqual([bx, by]);
  });

  it("combines a coordinate with an angle or a distance", () => {
    const x = 15.99;
    const angled = constrain(away, base, { ...NO_LOCKS, x, angle: 45 });
    expect(toLonLat(angled)[0]).toBeCloseTo(x, 9);
    expect(angleOf(zagreb, angled)).toBeCloseTo(45, 6);
    const far = constrain(away, base, { ...NO_LOCKS, x, distance: 2000 });
    expect(toLonLat(far)[0]).toBeCloseTo(x, 9);
    expect(length(far)).toBeCloseTo(2000, 3);
  });

  it("uses typed coordinates without a starting point", () => {
    const point = constrain(away, null, { ...NO_LOCKS, x: 16, y: 45 });
    expect(toLonLat(point)[0]).toBeCloseTo(16, 9);
    expect(toLonLat(point)[1]).toBeCloseTo(45, 9);
  });
});

describe("isDefined", () => {
  it("needs two values that fix one point", () => {
    const locked = (locks: object) =>
      isDefined(base, { ...NO_LOCKS, ...locks });
    expect(locked({ x: 1, y: 1 })).toBe(true);
    expect(locked({ distance: 1, angle: 1 })).toBe(true);
    expect(locked({ distance: 1 })).toBe(false);
    expect(locked({ distance: 1, direction: 1 })).toBe(false);
    expect(isDefined(null, { ...NO_LOCKS, distance: 1, angle: 1 })).toBe(false);
  });
});

it("finds the direction of the nearest segment", () => {
  const path = [
    [0, 0],
    [10, 0],
    [10, 10],
  ];
  expect(directionAt([5, 1], [path])).toBe(0);
  expect(directionAt([11, 5], [path])).toBe(90);
});

describe("parseNumber", () => {
  it("reads a number with a point or a comma", () => {
    expect(parseNumber(" 12.5 ")).toBe(12.5);
    expect(parseNumber("-12,5")).toBe(-12.5);
    expect(parseNumber("0")).toBe(0);
  });

  it("rejects everything else", () => {
    for (const text of ["", "  ", "-", "abc", "1,000,5", "Infinity"]) {
      expect(parseNumber(text), text).toBeNull();
    }
  });
});
