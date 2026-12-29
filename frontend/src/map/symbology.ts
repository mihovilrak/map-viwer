/**
 * Layer symbology: per-layer style settings, defaults and persistence.
 *
 * Styles are plain data so they can be stored in `localStorage`, edited in the
 * properties dialog and turned into OpenLayers styles by the map controller.
 *
 * @module
 */

import {
  DEFAULT_SNAPPING,
  parseSnapping,
  type SnapSettings,
} from "../edit/snapping";
import type { ColorRamp, LayerMetadata } from "../api";

/** What a layer draws, used to pick the swatch and the style editor. */
export type GeometryKind =
  "point" | "line" | "polygon" | "raster" | "table" | "unknown";

/** Editable style of one layer. */
export type LayerStyle = {
  /** Checked in the layer tree. */
  visible: boolean;
  /** Layer opacity, 0-1. */
  opacity: number;
  /** Fill colour of polygons and point markers, `#rrggbb`. */
  fill: string;
  /** Opacity of polygon fills, 0-1. */
  fillOpacity: number;
  /** Outline / line colour, `#rrggbb`. */
  stroke: string;
  /** Outline / line width in pixels. */
  strokeWidth: number;
  /** Point marker radius in pixels. */
  pointSize: number;
  /** Attribute to label features with, or `null` for no labels. */
  labelField: string | null;
  /** Colour ramp for single-band rasters, or `null` for the default. */
  colormap: ColorRamp | null;
};

/** Tableau 10: distinct, print-friendly default colours. */
export const PALETTE = [
  "#4e79a7",
  "#f28e2b",
  "#e15759",
  "#76b7b2",
  "#59a14f",
  "#edc948",
  "#b07aa1",
  "#ff9da7",
  "#9c755f",
  "#bab0ac",
] as const;

/**
 * Classify a layer by its provider and PostGIS geometry type.
 *
 * @param layer - Layer metadata from the API.
 */
export function geometryKind(layer: LayerMetadata): GeometryKind {
  if (layer.provider === "cog") {
    return "raster";
  }
  if (layer.provider === "table") {
    return "table";
  }
  const type = (layer.geom_type ?? "").toUpperCase();
  if (type.includes("POINT")) {
    return "point";
  }
  if (type.includes("LINE")) {
    return "line";
  }
  if (type.includes("POLYGON") || type.includes("SURFACE")) {
    return "polygon";
  }
  return "unknown";
}

/**
 * Darken a `#rrggbb` colour.
 *
 * @param hex - Colour to darken.
 * @param amount - Fraction to darken by, 0-1.
 */
export function darken(hex: string, amount = 0.35): string {
  const value = Number.parseInt(hex.slice(1), 16);
  const channel = (shift: number): string =>
    Math.round(((value >> shift) & 0xff) * (1 - amount))
      .toString(16)
      .padStart(2, "0");
  return `#${channel(16)}${channel(8)}${channel(0)}`;
}

/**
 * Convert `#rrggbb` and an opacity to an `rgba()` string.
 *
 * @param hex - Colour.
 * @param alpha - Opacity, 0-1.
 */
export function withAlpha(hex: string, alpha: number): string {
  const value = Number.parseInt(hex.slice(1), 16);
  return `rgba(${(value >> 16) & 0xff}, ${(value >> 8) & 0xff}, ${value & 0xff}, ${alpha})`;
}

/**
 * Default style for a new layer; the colour rotates through {@link PALETTE}.
 *
 * @param layer - Layer metadata.
 * @param index - Position used to pick the colour.
 */
export function defaultStyle(layer: LayerMetadata, index: number): LayerStyle {
  const kind = geometryKind(layer);
  const colour = PALETTE[index % PALETTE.length];
  return {
    visible: true,
    opacity: 1,
    fill: colour,
    fillOpacity: kind === "polygon" ? 0.45 : 1,
    stroke: kind === "line" ? colour : darken(colour),
    strokeWidth: kind === "line" ? 2.5 : kind === "point" ? 1.5 : 1.2,
    pointSize: 6,
    labelField: null,
    colormap: null,
  };
}

/** Map view saved between sessions (EPSG:3857). */
export type SavedView = { center: [number, number]; zoom: number };

/** What the app keeps in `localStorage`. */
export type SavedState = {
  styles: Record<string, LayerStyle>;
  /** Layer ids, top of the tree (drawn on top) first. */
  order: string[];
  basemap: string;
  view: SavedView | null;
  /** Snapping settings of the geometry editor. */
  snapping: SnapSettings;
};

const STORAGE_KEY = "mapviewer:v1";

/** What a first visit starts with. */
export const EMPTY_STATE: SavedState = {
  styles: {},
  order: [],
  basemap: "osm",
  view: null,
  snapping: DEFAULT_SNAPPING,
};

/** Read the saved state; returns defaults when missing or unreadable. */
export function loadState(): SavedState {
  try {
    const raw = globalThis.localStorage?.getItem(STORAGE_KEY);
    if (!raw) {
      return { ...EMPTY_STATE };
    }
    const parsed = JSON.parse(raw) as Partial<SavedState>;
    return {
      styles:
        parsed.styles && typeof parsed.styles === "object" ? parsed.styles : {},
      order: Array.isArray(parsed.order) ? parsed.order : [],
      basemap:
        typeof parsed.basemap === "string"
          ? parsed.basemap
          : EMPTY_STATE.basemap,
      view:
        parsed.view &&
        Array.isArray(parsed.view.center) &&
        typeof parsed.view.zoom === "number"
          ? parsed.view
          : null,
      snapping: parseSnapping(parsed.snapping),
    };
  } catch {
    return { ...EMPTY_STATE };
  }
}

/**
 * Save the state; storage errors (quota, private mode) are ignored.
 *
 * @param state - State to save.
 */
export function saveState(state: SavedState): void {
  try {
    globalThis.localStorage?.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch {
    // Persistence is a convenience; the app works without it.
  }
}
