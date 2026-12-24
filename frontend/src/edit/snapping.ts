/** Snapping: settings, and finding the place that the pointer snaps to. */
import type { EditGeometry, Position } from "../api";
import {
  distance,
  forEachSegment,
  meetSegments,
  nearestOnSegment,
  pathsOf,
  samePlace,
} from "./geometryOps";

/** What can be snapped to. */
export const SNAP_TYPES = [
  "vertex",
  "midpoint",
  "intersection",
  "segment",
] as const;

/** One kind of snap target. */
export type SnapType = (typeof SNAP_TYPES)[number];

/** Targets and distance for one layer, or for all of them. */
export type SnapRule = {
  enabled: boolean;
  types: SnapType[];
  tolerance: number;
  /** Screen pixels or metres on the ground. */
  unit: "px" | "m";
};

/** All snapping settings. */
export type SnapSettings = {
  enabled: boolean;
  /** Whether `all` applies everywhere, or each layer has its own rule. */
  mode: "all" | "layers";
  all: SnapRule;
  /** Rules by layer id. Layers without one follow `all`. */
  layers: Record<string, SnapRule>;
  /** Change shared vertices in all features that have them. */
  topological: boolean;
};

const DEFAULT_RULE: SnapRule = {
  enabled: true,
  types: ["vertex", "segment"],
  tolerance: 12,
  unit: "px",
};

/** Settings before the user has changed anything. */
export const DEFAULT_SNAPPING: SnapSettings = {
  enabled: true,
  mode: "all",
  all: DEFAULT_RULE,
  layers: {},
  topological: false,
};

const isObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

function parseRule(value: unknown): SnapRule {
  if (!isObject(value)) return DEFAULT_RULE;
  const { enabled, types, tolerance, unit } = value;
  return {
    enabled: enabled !== false,
    types: Array.isArray(types)
      ? SNAP_TYPES.filter((type) => types.includes(type))
      : DEFAULT_RULE.types,
    tolerance:
      typeof tolerance === "number" && tolerance > 0
        ? tolerance
        : DEFAULT_RULE.tolerance,
    unit: unit === "m" ? "m" : "px",
  };
}

/** Read stored settings. Anything unusable gets its default. */
export function parseSnapping(value: unknown): SnapSettings {
  if (!isObject(value)) return DEFAULT_SNAPPING;
  const { enabled, mode, all, layers, topological } = value;
  return {
    enabled: enabled !== false,
    mode: mode === "layers" ? "layers" : "all",
    all: parseRule(all),
    layers: isObject(layers)
      ? Object.fromEntries(
          Object.entries(layers).map(([id, rule]) => [id, parseRule(rule)]),
        )
      : {},
    topological: topological === true,
  };
}

/** The rule for a layer, or `null` if it is not snapped to. */
export function ruleFor(
  settings: SnapSettings,
  layerId: string,
): SnapRule | null {
  if (!settings.enabled) return null;
  const rule =
    settings.mode === "layers"
      ? (settings.layers[layerId] ?? settings.all)
      : { ...settings.all, enabled: true };
  return rule.enabled && rule.types.length > 0 ? rule : null;
}

/** A geometry to snap to. */
export type SnapTarget = {
  geometry: EditGeometry;
  /** Vertex that is being moved. It and its segments are left out. */
  moving?: Position | null;
};

/** The targets of one layer near the pointer. */
export type SnapSource = {
  targets: SnapTarget[];
  types: readonly SnapType[];
  /** Tolerance in map units. */
  tolerance: number;
};

/** The place that was found. */
export type Snap = {
  point: Position;
  type: SnapType;
};

type Segment = { a: Position; b: Position; crossable: boolean };

// More segments than this near the pointer means that the view is zoomed far
// out. Comparing all pairs would then only slow the pointer down.
const MAX_CROSSED = 200;

/**
 * Find the best place to snap to.
 *
 * Vertices win over midpoints and intersections, and those win over segments.
 * Among equals, the nearest wins.
 */
export function findSnap(
  pointer: Position,
  sources: SnapSource[],
): Snap | null {
  const best = new Map<SnapType, { point: Position; off: number }>();
  const segments: Segment[] = [];
  const offer = (type: SnapType, point: Position, tolerance: number) => {
    const off = distance(pointer, point);
    if (off <= tolerance && off < (best.get(type)?.off ?? Infinity)) {
      best.set(type, { point: point.slice(0, 2), off });
    }
  };

  for (const { targets, types, tolerance } of sources) {
    const has = (type: SnapType) => types.includes(type);
    for (const { geometry, moving } of targets) {
      const moves = (p: Position) => !!moving && samePlace(p, moving);
      for (const path of pathsOf(geometry)) {
        if (has("vertex")) {
          for (const p of path) if (!moves(p)) offer("vertex", p, tolerance);
        }
        forEachSegment(path, (a, b) => {
          if (moves(a) || moves(b)) return;
          const { point } = nearestOnSegment(pointer, a, b);
          if (distance(pointer, point) > tolerance) return;
          if (has("segment")) offer("segment", point, tolerance);
          if (has("midpoint")) {
            const middle = [
              ((a[0] as number) + (b[0] as number)) / 2,
              ((a[1] as number) + (b[1] as number)) / 2,
            ];
            offer("midpoint", middle, tolerance);
          }
          segments.push({ a, b, crossable: has("intersection") });
        });
      }
    }
  }

  const crossed = segments.slice(0, MAX_CROSSED);
  const reach = Math.max(0, ...sources.map((source) => source.tolerance));
  crossed.forEach((one, i) => {
    for (const other of crossed.slice(i + 1)) {
      if (!one.crossable && !other.crossable) continue;
      for (const { point } of meetSegments(one.a, one.b, other.a, other.b)) {
        // Two segments of a path always meet at their shared vertex.
        const shared =
          [one.a, one.b].some((p) => samePlace(p, point)) &&
          [other.a, other.b].some((p) => samePlace(p, point));
        if (!shared) offer("intersection", point, reach);
      }
    }
  });

  const vertex = best.get("vertex");
  if (vertex) return { type: "vertex", point: vertex.point };
  const midpoint = best.get("midpoint");
  const intersection = best.get("intersection");
  if (intersection && intersection.off <= (midpoint?.off ?? Infinity)) {
    return { type: "intersection", point: intersection.point };
  }
  if (midpoint) return { type: "midpoint", point: midpoint.point };
  const segment = best.get("segment");
  return segment ? { type: "segment", point: segment.point } : null;
}
