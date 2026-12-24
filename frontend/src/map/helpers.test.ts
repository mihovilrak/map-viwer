import { DEFAULT_SNAPPING } from "../edit/snapping";
import Feature from "ol/Feature";
import LineString from "ol/geom/LineString";
import Point from "ol/geom/Point";
import Polygon from "ol/geom/Polygon";
import Style from "ol/style/Style";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { LayerMetadata } from "../api";
import { BASEMAPS, basemapById } from "./basemaps";
import {
  formatArea,
  formatLength,
  formatLonLat,
  formatScale,
  parseScale,
  resolutionFromScale,
  scaleFromResolution,
} from "./measure";
import {
  PALETTE,
  darken,
  defaultStyle,
  geometryKind,
  EMPTY_STATE,
  loadState,
  saveState,
  withAlpha,
} from "./symbology";
import {
  SELECTION_COLOR,
  createStyleFunction,
  featureFamily,
  labelStyle,
  labelText,
} from "./vectorStyle";

const layer = (overrides: Partial<LayerMetadata>): LayerMetadata => ({
  id: "x",
  name: "x",
  source: "x.geojson",
  provider: "postgis",
  geom_type: "POINT",
  srid: 3857,
  bbox: null,
  bbox_lonlat: null,
  created_at: "2026-01-01T00:00:00Z",
  data_version: 1,
  ...overrides,
});

describe("measure", () => {
  it("formats lengths in m and km", () => {
    expect(formatLength(12.34)).toBe("12.3 m");
    expect(formatLength(1500)).toBe("1.5 km");
    expect(formatLength(123_456)).toBe("123.46 km");
  });

  it("formats areas in m², ha and km²", () => {
    expect(formatArea(250)).toBe("250 m²");
    expect(formatArea(25_000)).toBe("2.5 ha");
    expect(formatArea(3_500_000)).toBe("3.5 km²");
  });

  it("converts between scale and resolution", () => {
    const res = resolutionFromScale(25_000);
    expect(scaleFromResolution(res)).toBeCloseTo(25_000);
  });

  it("formats and rounds scales", () => {
    expect(formatScale(512.4)).toBe("1:512");
    expect(formatScale(2345)).toBe("1:2,350");
    expect(formatScale(25_049)).toBe("1:25,000");
  });

  it("parses scale input", () => {
    expect(parseScale("1:25,000")).toBe(25_000);
    expect(parseScale(" 1 : 50 000 ")).toBe(50_000);
    expect(parseScale("10'000")).toBe(10_000);
    expect(parseScale("abc")).toBeNull();
    expect(parseScale("-5")).toBeNull();
    expect(parseScale("0")).toBeNull();
  });

  it("formats coordinates as decimal degrees or DMS", () => {
    expect(formatLonLat(15.5, 45.25)).toBe("15.50000°, 45.25000°");
    expect(formatLonLat(15.5, 45.25, true)).toBe("45°15′00.0″N  15°30′00.0″E");
    expect(formatLonLat(-73.98, -33.5, true)).toBe(
      "33°30′00.0″S  73°58′48.0″W",
    );
    // Seconds that round up to 60 carry into minutes and degrees.
    expect(formatLonLat(10.999_999_9, 0, true)).toBe(
      "0°00′00.0″N  11°00′00.0″E",
    );
  });
});

describe("symbology", () => {
  beforeEach(() => localStorage.clear());

  it("classifies layers", () => {
    expect(geometryKind(layer({ provider: "cog", geom_type: null }))).toBe(
      "raster",
    );
    expect(geometryKind(layer({ geom_type: "MULTIPOINT" }))).toBe("point");
    expect(geometryKind(layer({ geom_type: "LINESTRING" }))).toBe("line");
    expect(geometryKind(layer({ geom_type: "MultiPolygon" }))).toBe("polygon");
    expect(geometryKind(layer({ geom_type: "MULTISURFACE" }))).toBe("polygon");
    expect(geometryKind(layer({ geom_type: "GEOMETRY" }))).toBe("unknown");
    expect(geometryKind(layer({ geom_type: null }))).toBe("unknown");
  });

  it("darkens and adds alpha to colours", () => {
    expect(darken("#ffffff", 0.5)).toBe("#808080");
    expect(darken("#000000")).toBe("#000000");
    expect(withAlpha("#ff8000", 0.5)).toBe("rgba(255, 128, 0, 0.5)");
  });

  it("builds default styles per geometry kind", () => {
    const poly = defaultStyle(layer({ geom_type: "POLYGON" }), 0);
    expect(poly.fill).toBe(PALETTE[0]);
    expect(poly.fillOpacity).toBe(0.45);
    expect(poly.stroke).toBe(darken(PALETTE[0]));

    const line = defaultStyle(layer({ geom_type: "LINESTRING" }), 1);
    expect(line.stroke).toBe(PALETTE[1]);
    expect(line.strokeWidth).toBe(2.5);

    const point = defaultStyle(layer({}), PALETTE.length + 2);
    expect(point.fill).toBe(PALETTE[2]);
    expect(point.strokeWidth).toBe(1.5);
    expect(point.visible).toBe(true);
    expect(point.labelField).toBeNull();
  });

  it("round-trips saved state and falls back on bad data", () => {
    expect(loadState()).toEqual({
      styles: {},
      order: [],
      basemap: "osm",
      view: null,
      snapping: DEFAULT_SNAPPING,
    });
    const state = {
      styles: { a: defaultStyle(layer({}), 0) },
      order: ["a"],
      basemap: "dark",
      view: { center: [1, 2] as [number, number], zoom: 5 },
      snapping: { ...DEFAULT_SNAPPING, enabled: false },
    };
    saveState(state);
    expect(loadState()).toEqual(state);

    localStorage.setItem(
      "mapviewer:v1",
      JSON.stringify({ styles: 3, order: "x", basemap: 1, view: { zoom: 2 } }),
    );
    expect(loadState()).toEqual({
      styles: {},
      order: [],
      basemap: "osm",
      view: null,
      snapping: DEFAULT_SNAPPING,
    });

    localStorage.setItem("mapviewer:v1", "{not json");
    expect(loadState().basemap).toBe("osm");
  });

  it("ignores storage errors when saving", () => {
    const spy = vi
      .spyOn(Storage.prototype, "setItem")
      .mockImplementation(() => {
        throw new Error("quota");
      });
    expect(() => saveState(EMPTY_STATE)).not.toThrow();
    spy.mockRestore();
  });
});

describe("basemaps", () => {
  it("finds basemaps and falls back to the first", () => {
    expect(basemapById("dark").title).toBe("Esri Dark Gray");
    expect(basemapById("missing")).toBe(BASEMAPS[0]);
    expect(
      BASEMAPS.every((b) => b.url === null || b.attributions.length > 0),
    ).toBe(true);
  });
});

describe("vectorStyle", () => {
  const style = {
    ...defaultStyle(layer({}), 0),
    labelField: "name",
  };

  it("maps OpenLayers geometry types to families", () => {
    expect(featureFamily("MultiPoint")).toBe("point");
    expect(featureFamily("LineString")).toBe("line");
    expect(featureFamily("MultiPolygon")).toBe("polygon");
    expect(featureFamily("GeometryCollection")).toBe("polygon");
  });

  it("formats label values", () => {
    expect(labelText(null)).toBe("");
    expect(labelText(undefined)).toBe("");
    expect(labelText(42)).toBe("42");
    expect(labelText(3.14159)).toBe("3.14");
    expect(labelText("Zagreb")).toBe("Zagreb");
    expect(labelText(true)).toBe("true");
  });

  it("places line labels along the line", () => {
    const text = labelStyle("A1", "line").getText();
    expect(text?.getPlacement()).toBe("line");
    expect(text?.getOverflow()).toBe(false);
    expect(labelStyle("x", "polygon").getText()?.getOverflow()).toBe(true);
  });

  it("caches base styles and adds labels per feature", () => {
    const fn = createStyleFunction(style);
    const a = new Feature({ geometry: new Point([0, 0]), name: "Zagreb" });
    const b = new Feature({ geometry: new Point([1, 1]), name: "Split" });
    const unnamed = new Feature({ geometry: new Point([2, 2]) });

    const styledA = fn(a) as Style[];
    const styledB = fn(b) as Style[];
    expect(styledA).toHaveLength(2);
    expect(styledA[0]).toBe(styledB[0]);
    expect(styledA[1].getText()?.getText()).toBe("Zagreb");
    expect(styledA[1].getText()?.getOffsetY()).toBeLessThan(0);
    expect(fn(unnamed)).toBe(styledA[0]);

    const line = fn(
      new Feature({
        geometry: new LineString([
          [0, 0],
          [1, 1],
        ]),
        name: "A1",
      }),
    ) as Style[];
    expect(line[0].getStroke()?.getColor()).toBe(style.stroke);
    expect(line[1].getText()?.getOffsetY()).toBe(0);

    const poly = fn(
      new Feature({
        geometry: new Polygon([
          [
            [0, 0],
            [1, 0],
            [1, 1],
            [0, 0],
          ],
        ]),
      }),
    ) as Style;
    expect(poly.getFill()?.getColor()).toBe(
      withAlpha(style.fill, style.fillOpacity),
    );
    // Features without geometry fall back to the polygon style.
    expect(fn(new Feature())).toBe(poly);
  });

  it("returns only the base style when labels are off", () => {
    const fn = createStyleFunction({ ...style, labelField: null });
    expect(fn(new Feature({ geometry: new Point([0, 0]) }))).toBeInstanceOf(
      Style,
    );
  });
});

describe("selection style", () => {
  const style = { ...defaultStyle(layer({}), 0), labelField: null };

  it("draws selected features in yellow, above the others", () => {
    const fn = createStyleFunction(style, new Set([7]));
    const feature = (id: number) => {
      const f = new Feature({
        geometry: new LineString([
          [0, 0],
          [1, 1],
        ]),
      });
      f.setId(id);
      return f;
    };
    const selected = fn(feature(7)) as Style;
    const other = fn(feature(8)) as Style;
    expect(selected.getStroke()?.getColor()).toBe(SELECTION_COLOR);
    expect(selected.getZIndex()).toBe(1);
    expect(other.getStroke()?.getColor()).toBe(style.stroke);
    expect(other.getZIndex()).toBeUndefined();
  });

  it("draws nothing for hidden features", () => {
    const fn = createStyleFunction(style, new Set([7]), new Set([7]));
    const feature = new Feature({ geometry: new LineString([[0, 0]]) });
    feature.setId(7);
    expect(fn(feature)).toBeUndefined();
    feature.setId(8);
    expect(fn(feature)).toBeDefined();
  });
});
