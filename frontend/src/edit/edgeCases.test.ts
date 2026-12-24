/**
 * Edge cases of the operations that cut and join shapes.
 *
 * Every result is checked with rules written separately from the code under
 * test: valid rings, no overlaps, and no area gained or lost.
 */
import { describe, expect, it } from "vitest";

import type { EditGeometry, Position } from "../api";
import { type Part, partsOf, splitLines } from "./geometryOps";
import { merge, split } from "./overlayOps";
import { addPart, addRing, reshape, simplify } from "./shapeOps";

// Zagreb in EPSG:3857, so that precision is tested on realistic numbers.
const X = 1778894.137;
const Y = 5749012.529;
type Point = [number, number];
const p = (x: number, y: number): Position => [X + x, Y + y];
const ring = (...points: Point[]): Position[] =>
  [...points, points[0] as Point].map(([x, y]) => p(x, y));
const path = (...points: Point[]): Position[] =>
  points.map(([x, y]) => p(x, y));
const box = (x0: number, y0: number, x1: number, y1: number): Position[] =>
  ring([x0, y0], [x1, y0], [x1, y1], [x0, y1]);
const polygon = (...rings: Position[][]): EditGeometry => ({
  type: "Polygon",
  coordinates: rings,
});
const multi = (...parts: Part[]): EditGeometry => ({
  type: "MultiPolygon",
  coordinates: parts,
});
const line = (...points: Point[]): EditGeometry => ({
  type: "LineString",
  coordinates: path(...points),
});

// --------------------------------------------------------------- the checks

const local = (q: Position): Point => [
  (q[0] as number) - X,
  (q[1] as number) - Y,
];
const cross = (a: Point, b: Point, c: Point) =>
  (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
const signedArea = (r: Point[]) =>
  r.slice(1).reduce((sum, b, i) => {
    const a = r[i] as Point;
    return sum + (a[0] * b[1] - b[0] * a[1]) / 2;
  }, 0);
const areaOf = (geometry: EditGeometry | null | undefined): number =>
  geometry
    ? partsOf(geometry).reduce((sum, part) => {
        const [shell = 0, ...holes] = part.map((r) =>
          Math.abs(signedArea(r.map(local))),
        );
        return sum + shell - holes.reduce((a, b) => a + b, 0);
      }, 0)
    : 0;
/** How far a point is from a segment. */
function offSegment(q: Point, a: Point, b: Point): number {
  const [dx, dy] = [b[0] - a[0], b[1] - a[1]];
  const size = dx * dx + dy * dy;
  const t = size
    ? Math.min(1, Math.max(0, ((q[0] - a[0]) * dx + (q[1] - a[1]) * dy) / size))
    : 0;
  return Math.hypot(a[0] + t * dx - q[0], a[1] + t * dy - q[1]);
}
const inside = (q: Point, r: Point[]) =>
  r.slice(1).reduce((within, b, i) => {
    const a = r[i] as Point;
    const hit =
      a[1] > q[1] !== b[1] > q[1] &&
      q[0] < a[0] + ((b[0] - a[0]) * (q[1] - a[1])) / (b[1] - a[1]);
    return hit ? !within : within;
  }, false);
const covers = (geometry: EditGeometry, q: Point) =>
  partsOf(geometry).some((part) => {
    const [shell, ...holes] = part.map((r) => r.map(local));
    return inside(q, shell as Point[]) && !holes.some((h) => inside(q, h));
  });

const NEAR = 1e-5;
/** What is wrong with a polygon geometry, or an empty list. */
function problems(geometry: EditGeometry): string[] {
  const found: string[] = [];
  for (const [n, part] of partsOf(geometry).entries()) {
    const rings = part.map((r) => r.map(local));
    rings.forEach((r, k) => {
      const name = `part ${n} ring ${k}`;
      const first = r[0] as Point;
      const last = r.at(-1) as Point;
      if (first[0] !== last[0] || first[1] !== last[1])
        found.push(`${name} is open`);
      if (r.length < 4) found.push(`${name} has too few positions`);
      if (Math.abs(signedArea(r)) < 1e-9) found.push(`${name} is flat`);
      const corners = r.slice(0, -1);
      corners.forEach((q, i) => {
        corners.forEach((a, j) => {
          const next = (j + 1) % corners.length;
          if (i === j || i === next) return;
          if (offSegment(q, a, corners[next] as Point) < NEAR / 100)
            found.push(`${name} touches itself at ${q.join(" ")}`);
        });
      });
    });
    // Segments may touch at their ends, but never pass through each other.
    const segments = rings.flatMap((r) =>
      r.slice(1).map((b, i) => [r[i] as Point, b] as const),
    );
    segments.forEach(([a, b], i) => {
      for (const [c, d] of segments.slice(i + 1)) {
        const touching = [
          offSegment(a, c, d),
          offSegment(b, c, d),
          offSegment(c, a, b),
          offSegment(d, a, b),
        ].some((off) => off < NEAR);
        if (
          !touching &&
          cross(a, b, c) > 0 !== cross(a, b, d) > 0 &&
          cross(c, d, a) > 0 !== cross(c, d, b) > 0
        )
          found.push(`part ${n} has crossing segments`);
      }
    });
    const [shell, ...holes] = rings;
    for (const [k, hole] of holes.entries()) {
      const free = hole.filter((q) =>
        (shell as Point[])
          .slice(1)
          .every((b, i) => offSegment(q, shell?.[i] as Point, b) > NEAR),
      );
      if (free.some((q) => !inside(q, shell as Point[])))
        found.push(`part ${n} hole ${k} is outside`);
    }
  }
  return found;
}

/** Repeatable random numbers, so that a failure can be repeated. */
function randomFrom(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Check a split: valid pieces that together are exactly the original. */
function checkSplit(
  geometry: EditGeometry,
  blade: Position[],
  pieces: number,
): EditGeometry[] {
  const result = split(geometry, blade);
  if (pieces === 0) {
    expect(result).toBeNull();
    return [];
  }
  const all = [result!.kept, ...result!.pieces];
  expect(all.flatMap(problems)).toEqual([]);
  expect(all.reduce((sum, g) => sum + areaOf(g), 0)).toBeCloseTo(
    areaOf(geometry),
    3,
  );
  expect(all.flatMap(partsOf)).toHaveLength(pieces);
  const random = randomFrom(7);
  for (let i = 0; i < 200; i += 1) {
    const q: Point = [random() * 300 - 50, random() * 200 - 50];
    expect(all.filter((g) => covers(g, q))).toHaveLength(
      covers(geometry, q) ? 1 : 0,
    );
  }
  return all;
}

const square = polygon(box(0, 0, 100, 100));
const holed = polygon(box(0, 0, 100, 100), box(40, 40, 60, 60));
const twoHoles = polygon(
  box(0, 0, 100, 100),
  box(10, 40, 30, 60),
  box(70, 40, 90, 60),
);
const U = polygon(
  ring(
    [0, 0],
    [100, 0],
    [100, 100],
    [70, 100],
    [70, 30],
    [30, 30],
    [30, 100],
    [0, 100],
  ),
);

describe("splitting polygons", () => {
  it("cuts every arm of a concave shape", () => {
    checkSplit(U, path([-10, 60], [110, 60]), 3);
  });

  it("cuts only what the line really crosses", () => {
    checkSplit(U, path([-10, 60], [50, 60]), 2);
    checkSplit(U, path([50, 60], [50, 200]), 0);
    checkSplit(U, path([-10, 100], [110, 100]), 0);
    checkSplit(U, path([-10, 30], [110, 30]), 3);
  });

  it("does not cut with a line that only links the outline to a hole", () => {
    checkSplit(holed, path([-10, 50], [50, 50]), 0);
    checkSplit(holed, path([0, 50], [40, 50]), 0);
  });

  it("does not cut with a line between two holes", () => {
    checkSplit(twoHoles, path([20, 50], [80, 50]), 0);
  });

  it("leaves no spikes when a linking line is part of a longer cut", () => {
    // Crosses the first hole, then ends in the second one.
    checkSplit(twoHoles, path([20, -10], [20, 110]), 2);
    checkSplit(twoHoles, path([20, -10], [20, 50], [80, 50]), 0);
    checkSplit(twoHoles, path([-10, 50], [110, 50]), 2);
    // Splits on the left, then links the outline to the hole on the right.
    checkSplit(
      twoHoles,
      path([5, -10], [5, 110], [50, 110], [50, 50], [80, 50]),
      2,
    );
  });

  it("cuts through two holes and between them", () => {
    const pieces = checkSplit(
      twoHoles,
      path([20, 50], [20, 80], [80, 80], [80, 20], [20, 20], [20, 50]),
      2,
    );
    expect(pieces).toHaveLength(2);
  });

  it("keeps corners exact when cutting from corner to corner", () => {
    const pieces = checkSplit(square, path([0, 0], [100, 100]), 2);
    for (const piece of pieces) expect(partsOf(piece)[0]?.[0]).toHaveLength(4);
    checkSplit(square, path([-50, -50], [150, 150]), 2);
  });

  it("ignores a line that touches a corner or runs along a side", () => {
    checkSplit(square, path([-50, 50], [50, -50]), 0);
    checkSplit(square, path([0, -10], [0, 110]), 0);
    checkSplit(square, path([100, 20], [100, 80]), 0);
  });

  it("cuts when the line runs along a side for a while", () => {
    checkSplit(square, path([0, 20], [0, 50], [100, 50]), 2);
    checkSplit(holed, path([-10, 40], [110, 40]), 2);
    checkSplit(holed, path([40, -10], [40, 110]), 2);
  });

  it("handles a hole that touches the outline in one place", () => {
    const corner = polygon(
      ring([0, 0], [50, 0], [100, 0], [100, 100], [0, 100]),
      ring([50, 0], [60, 30], [40, 30]),
    );
    checkSplit(corner, path([-10, 60], [110, 60]), 2);
    // Two pieces below, on either side of the hole, and one above.
    checkSplit(corner, path([-10, 20], [110, 20]), 3);
    checkSplit(corner, path([50, 30], [50, 110]), 2);
    // The same, but the outline has no corner at the place.
    const side = polygon(
      box(0, 0, 100, 100),
      ring([50, 0], [60, 30], [40, 30]),
    );
    checkSplit(side, path([-10, 60], [110, 60]), 2);
    checkSplit(side, path([50, 30], [50, 110]), 2);
  });

  it("handles holes that touch each other", () => {
    const touching = polygon(
      box(0, 0, 100, 100),
      box(30, 40, 50, 60),
      ring([50, 50], [70, 40], [70, 60]),
    );
    checkSplit(touching, path([-10, 20], [110, 20]), 2);
    checkSplit(touching, path([-10, 50], [110, 50]), 2);
    checkSplit(touching, path([50, -10], [50, 110]), 2);
  });

  it("cuts with lines that cross or retrace themselves", () => {
    checkSplit(square, path([20, -10], [20, 110], [80, 110], [80, -10]), 3);
    checkSplit(
      square,
      path([-10, 20], [80, 20], [80, 80], [50, 80], [50, -10]),
      3,
    );
    // Goes too far, back along itself, and then on.
    checkSplit(square, path([-10, 50], [70, 50], [40, 50], [40, 110]), 2);
    checkSplit(square, path([50, -10], [50, 110], [50, -10]), 2);
    // Passes twice through the same place.
    checkSplit(square, path([-10, -10], [110, 110], [110, -10], [-10, 110]), 4);
  });

  it("cuts out an area in the middle and leaves a hole", () => {
    checkSplit(holed, path([50, 50], [50, 80], [80, 50], [50, 50]), 2);
  });

  it("splits only the parts that are crossed", () => {
    const parts = multi(
      [box(0, 0, 50, 50)],
      [box(100, 0, 150, 50), box(110, 10, 120, 20)],
      [box(200, 0, 240, 50)],
    );
    const pieces = checkSplit(parts, path([-10, 40], [160, 40]), 5);
    expect(partsOf(pieces[0] as EditGeometry)).toHaveLength(3);
    // Links the outline of the second part to its hole on the way.
    const linked = split(parts, path([20, -10], [20, 60], [90, 15], [115, 15]));
    expect([linked!.kept, ...linked!.pieces].flatMap(problems)).toEqual([]);
    expect(partsOf(linked!.kept)[1]).toEqual(partsOf(parts)[1]);
  });

  it("puts a part that lies in the hole of another on its own", () => {
    const island = multi(
      [box(0, 0, 100, 100), box(20, 20, 80, 80)],
      [box(40, 40, 60, 60)],
    );
    checkSplit(island, path([50, -10], [50, 110]), 4);
    checkSplit(island, path([30, 50], [70, 50]), 3);
  });

  it("works whichever way the rings are drawn", () => {
    const reversed = polygon(
      box(0, 0, 100, 100).toReversed(),
      box(40, 40, 60, 60),
    );
    checkSplit(reversed, path([-10, 50], [110, 50]), 2);
    checkSplit(reversed, path([-10, 20], [110, 20]), 2);
  });

  it("copes with repeated and nearly equal positions", () => {
    const repeated = polygon(
      ring([0, 0], [0, 0], [100, 0], [100, 100], [100, 100], [0, 100]),
    );
    checkSplit(repeated, path([50, -10], [50, 50], [50, 50], [50, 110]), 2);
    checkSplit(square, path([1e-8, -1e-8], [100 + 1e-8, 100]), 2);
    checkSplit(square, path([-10, 1e-8], [110, 1e-8]), 0);
  });

  it("cuts thin slivers and very flat angles", () => {
    checkSplit(square, path([0, 0], [100, 0.01]), 2);
    checkSplit(square, path([-1000, 0.001], [1000, 0.003]), 2);
  });

  it("keeps the Z value of corners that are cut through", () => {
    const high = polygon(
      box(0, 0, 100, 100).map((q, i) => [...q, (i % 4) + 1]),
    );
    // Within the tolerance of the corners, but not exactly on them.
    const pieces = split(high, path([1e-8, 1e-8], [100, 100 + 1e-8]))!;
    const known = new Map(
      partsOf(high)[0]?.[0]?.map((q) => [`${q[0]},${q[1]}`, q[2]]),
    );
    for (const piece of [pieces.kept, ...pieces.pieces])
      for (const q of partsOf(piece)[0]?.[0] ?? [])
        expect(q[2]).toBe(known.get(`${q[0]},${q[1]}`));
  });

  it("never loses area with random shapes and cuts", () => {
    const random = randomFrom(42);
    const star = (cx: number, cy: number, r: number, n: number) =>
      ring(
        ...Array.from({ length: n }, (_, i): Point => {
          const angle = (i / n) * 2 * Math.PI;
          const size = r * (0.4 + 0.6 * random());
          return [cx + size * Math.cos(angle), cy + size * Math.sin(angle)];
        }),
      );
    let cuts = 0;
    for (let round = 0; round < 300; round += 1) {
      const shape = polygon(
        star(50, 50, 50, 5 + Math.floor(random() * 20)),
        star(50, 50, 18, 3 + Math.floor(random() * 6)),
      );
      // Half of the cuts go through existing corners.
      const corners = partsOf(shape)[0]?.flat() ?? [];
      const blade = Array.from({ length: 2 + Math.floor(random() * 5) }, () =>
        random() < 0.5
          ? (corners[Math.floor(random() * corners.length)] as Position)
          : p(random() * 140 - 20, random() * 140 - 20),
      );
      const result = split(shape, blade);
      if (!result) continue;
      cuts += 1;
      const all = [result.kept, ...result.pieces];
      expect(all.flatMap(problems), `round ${round}`).toEqual([]);
      expect(
        Math.abs(all.reduce((sum, g) => sum + areaOf(g), 0) - areaOf(shape)),
        `round ${round}`,
      ).toBeLessThan(1e-3);
    }
    expect(cuts).toBeGreaterThan(150);
  });
});

describe("splitting lines", () => {
  const lengths = (geometry: EditGeometry, blade: Position[]) => {
    const result = splitLines(geometry, blade);
    return result
      ? [result.kept, ...result.pieces]
          .flatMap(partsOf)
          .map(([q = []]) =>
            q.slice(1).reduce((sum, b, i) => {
              const [a, c] = [local(q[i] as Position), local(b)];
              return sum + Math.hypot(c[0] - a[0], c[1] - a[1]);
            }, 0),
          )
          .map((size) => Math.round(size * 1000) / 1000)
          .toSorted((a, b) => a - b)
      : null;
  };

  it("cuts at every crossing, and once at a vertex", () => {
    const zigzag = line([0, 0], [10, 10], [20, 0], [30, 10]);
    expect(lengths(zigzag, path([-5, 5], [35, 5]))).toHaveLength(4);
    expect(
      lengths(line([0, 0], [10, 0], [30, 0]), path([10, -5], [10, 5])),
    ).toEqual([10, 20]);
  });

  it("does not cut at an end or leave pieces without length", () => {
    expect(lengths(line([0, 0], [10, 0]), path([0, -5], [0, 5]))).toBeNull();
    expect(lengths(line([0, 0], [10, 0]), path([10, 0], [20, 0]))).toBeNull();
    expect(
      lengths(line([0, 0], [10, 0]), path([1e-8, -5], [1e-8, 5])),
    ).toBeNull();
  });

  it("cuts lines that cross themselves or are closed", () => {
    const eight = line([0, 0], [10, 10], [10, 0], [0, 10]);
    expect(lengths(eight, path([5, -5], [5, 15]))).toHaveLength(3);
    const loop = line([0, 0], [10, 0], [10, 10], [0, 10], [0, 0]);
    expect(lengths(loop, path([5, -5], [5, 15]))).toEqual([5, 15, 20]);
  });

  it("cuts where a line drawn along it begins and ends", () => {
    expect(lengths(line([0, 0], [100, 0]), path([20, 0], [50, 0]))).toEqual([
      20, 30, 50,
    ]);
  });

  it("keeps the Z value of a vertex that is cut", () => {
    const high: EditGeometry = {
      type: "LineString",
      coordinates: [
        [0, 0, 1],
        [10, 0, 2],
        [30, 0, 3],
      ],
    };
    const result = splitLines(high, [
      [10, -5],
      [10, 5],
    ])!;
    expect(result.kept.coordinates).toEqual([
      [10, 0, 2],
      [30, 0, 3],
    ]);
    expect(result.pieces[0]?.coordinates).toEqual([
      [0, 0, 1],
      [10, 0, 2],
    ]);
  });
});

describe("merging polygons", () => {
  const check = (geometries: EditGeometry[], area: number, parts = 1) => {
    const merged = merge(geometries)!;
    expect(problems(merged)).toEqual([]);
    expect(areaOf(merged)).toBeCloseTo(area, 3);
    expect(partsOf(merged)).toHaveLength(parts);
    return merged;
  };

  it("dissolves borders where one side has more corners", () => {
    const merged = check(
      [
        square,
        polygon(box(100, 0, 150, 33.3)),
        polygon(box(100, 33.3, 150, 100)),
      ],
      15_000,
    );
    expect(partsOf(merged)[0]).toHaveLength(1);
  });

  it("leaves no gaps where a slanted border is only nearly the same", () => {
    // The corner in the middle is rounded, so it is slightly off the side.
    const left = polygon(ring([0, 0], [70.1, 13.7], [31.3, 99.9]));
    const [a, b] = [p(70.1, 13.7), p(31.3, 99.9)];
    const t = 1 / 3;
    const middle = [
      (a[0] as number) + ((b[0] as number) - (a[0] as number)) * t + 3e-7,
      (a[1] as number) + ((b[1] as number) - (a[1] as number)) * t,
    ];
    const far = p(120, 80);
    const merged = merge([
      left,
      polygon([a, far, middle, a]),
      polygon([middle, far, b, middle]),
    ])!;
    expect(problems(merged)).toEqual([]);
    expect(partsOf(merged)).toHaveLength(1);
    expect(partsOf(merged)[0]).toHaveLength(1);
  });

  it("handles overlaps, equal shapes and one inside the other", () => {
    check([square, polygon(box(50, 50, 150, 150))], 17_500);
    check([square, square], 10_000);
    check([square, polygon(box(20, 20, 30, 30))], 10_000);
    check([square, polygon(box(0, 0, 30, 30))], 10_000);
  });

  it("fills a hole, in full or in part", () => {
    const full = check([holed, polygon(box(40, 40, 60, 60))], 10_000);
    expect(partsOf(full)[0]).toHaveLength(1);
    const half = check([holed, polygon(box(40, 40, 50, 60))], 9800);
    expect(partsOf(half)[0]).toHaveLength(2);
    check([holed, polygon(box(45, 45, 55, 55))], 9700, 2);
  });

  it("makes a hole where shapes enclose an empty area", () => {
    const bottom = polygon(
      ring(
        [0, 0],
        [100, 0],
        [100, 50],
        [70, 50],
        [70, 30],
        [30, 30],
        [30, 50],
        [0, 50],
      ),
    );
    const merged = check([bottom, polygon(box(0, 50, 100, 80))], 7200);
    expect(partsOf(merged)[0]).toHaveLength(2);
  });

  it("keeps shapes that touch only in a corner as parts", () => {
    check([square, polygon(box(100, 100, 150, 150))], 12_500, 2);
  });

  it("puts a split polygon together again", () => {
    for (const blade of [
      path([-10, 13.7], [110, 81.9]),
      path([13.7, -10], [55.1, 51.3], [81.9, 110]),
    ]) {
      const { kept, pieces } = split(holed, blade)!;
      check([kept, ...pieces], 9600);
    }
  });

  it("agrees with sampling for random shapes", () => {
    const random = randomFrom(5);
    for (let round = 0; round < 150; round += 1) {
      const shapes = Array.from({ length: 2 + (round % 4) }, () => {
        const [cx, cy] = [random() * 100, random() * 100];
        const n = 3 + Math.floor(random() * 9);
        return polygon(
          ring(
            ...Array.from({ length: n }, (_, i): Point => {
              const angle = (i / n) * 2 * Math.PI;
              const size = 10 + 40 * random();
              return [cx + size * Math.cos(angle), cy + size * Math.sin(angle)];
            }),
          ),
        );
      });
      const merged = merge(shapes)!;
      expect(problems(merged), `round ${round}`).toEqual([]);
      for (let i = 0; i < 100; i += 1) {
        const q: Point = [random() * 200 - 50, random() * 200 - 50];
        expect(covers(merged, q), `round ${round}`).toBe(
          shapes.some((shape) => covers(shape, q)),
        );
      }
    }
  });
});

describe("other shape changes", () => {
  const valid = (geometry: EditGeometry | null) => {
    if (geometry) expect(problems(geometry)).toEqual([]);
    return geometry;
  };

  it("never reshapes a polygon into an invalid one", () => {
    // Crosses the outline and the hole.
    valid(reshape(holed, path([50, -10], [50, 110])));
    // Moves the outline across the hole.
    valid(reshape(holed, path([-10, 0], [50, 50], [110, 0])));
    // Crosses the same side several times.
    valid(
      reshape(
        square,
        path([10, -10], [20, 10], [30, -10], [40, 10], [50, -10]),
      ),
    );
    // The drawn line crosses itself.
    expect(
      reshape(
        square,
        path([20, 10], [20, -50], [80, -20], [10, -20], [80, -50], [80, 10]),
      ),
    ).toBeNull();
  });

  it("still reshapes the usual cases", () => {
    const cut = reshape(square, path([20, -10], [20, 10], [80, 10], [80, -10]));
    expect(areaOf(valid(cut))).toBeCloseTo(9400, 3);
    const hole = reshape(holed, path([45, 50], [45, 70], [55, 70], [55, 50]));
    expect(areaOf(valid(hole))).toBeCloseTo(9500, 3);
    const corner = reshape(square, path([-10, 90], [10, 110]));
    expect(areaOf(valid(corner))).toBeLessThan(10_001);
  });

  it("refuses holes and parts that overlap something", () => {
    const eight = ring([10, 10], [30, 30], [30, 10], [10, 30]);
    expect(addRing(square, eight)).toBeNull();
    expect(addRing(holed, box(30, 30, 70, 70))).toBeNull();
    expect(addRing(holed, box(45, 45, 55, 55))).toBeNull();
    expect(addPart(holed, polygon(box(50, 50, 70, 70)))).toBeNull();
    expect(addPart(holed, polygon(box(10, 10, 20, 20)))).toBeNull();
    expect(addPart(holed, polygon(box(-10, -10, 110, 110)))).toBeNull();
    expect(addPart(holed, polygon(box(100, 0, 110, 100)))).toBeNull();
    // An island in the hole and a shared corner are both allowed.
    expect(addPart(holed, polygon(box(45, 45, 55, 55)))).not.toBeNull();
    expect(addPart(holed, polygon(box(100, 100, 110, 110)))).not.toBeNull();
  });

  it("does not simplify a shape into crossing itself", () => {
    // A thin bay reaches past the side that would be cut straight.
    const shape = polygon(
      ring(
        [0, 0],
        [50, -8],
        [100, 0],
        [100, 100],
        [52, 100],
        [50, -6],
        [48, 100],
        [0, 100],
      ),
    );
    expect(problems(shape)).toEqual([]);
    valid(simplify(shape, 10));
    // The hole would end up outside.
    const close = polygon(
      ring([0, 0], [50, -8], [100, 0], [100, 100], [0, 100]),
      ring([45, -5], [55, -5], [50, 50]),
    );
    expect(problems(close)).toEqual([]);
    valid(simplify(close, 10));
  });
});
