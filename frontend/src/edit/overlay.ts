/** Drawing the edited features, the sketch and the snap marker. */
import Feature from "ol/Feature";
import type Geometry from "ol/geom/Geometry";
import LineString from "ol/geom/LineString";
import MultiLineString from "ol/geom/MultiLineString";
import MultiPoint from "ol/geom/MultiPoint";
import MultiPolygon from "ol/geom/MultiPolygon";
import Point from "ol/geom/Point";
import Polygon from "ol/geom/Polygon";
import CircleStyle from "ol/style/Circle";
import Fill from "ol/style/Fill";
import RegularShape from "ol/style/RegularShape";
import Stroke from "ol/style/Stroke";
import Style from "ol/style/Style";

import type { EditGeometry, Position } from "../api";
import type { SnapType } from "./snapping";

const SKETCH = "#d6336c";
const SNAP = "#c2255c";

/** The OpenLayers version of a geometry. */
export function toOl(geometry: EditGeometry): Geometry {
  switch (geometry.type) {
    case "Point":
      return new Point(geometry.coordinates);
    case "MultiPoint":
      return new MultiPoint(geometry.coordinates);
    case "LineString":
      return new LineString(geometry.coordinates);
    case "MultiLineString":
      return new MultiLineString(geometry.coordinates);
    case "Polygon":
      return new Polygon(geometry.coordinates);
    case "MultiPolygon":
      return new MultiPolygon(geometry.coordinates);
  }
}

const halo = new Stroke({ color: "#ffffff", width: 4 });
const line = new Stroke({ color: SKETCH, width: 2 });

const SKETCH_STYLE = [
  new Style({ stroke: halo }),
  new Style({
    stroke: line,
    fill: new Fill({ color: "rgba(214, 51, 108, 0.15)" }),
    image: new CircleStyle({
      radius: 6,
      fill: new Fill({ color: SKETCH }),
      stroke: new Stroke({ color: "#ffffff", width: 2 }),
    }),
  }),
];

const BOX_STYLE = new Style({
  stroke: new Stroke({ color: SKETCH, width: 1.5, lineDash: [6, 4] }),
  fill: new Fill({ color: "rgba(214, 51, 108, 0.08)" }),
});

const VERTEX_STYLE = new Style({
  image: new RegularShape({
    points: 4,
    radius: 5.5,
    angle: Math.PI / 4,
    fill: new Fill({ color: "#ffffff" }),
    stroke: new Stroke({ color: SKETCH, width: 1.5 }),
  }),
});

const PICKED_STYLE = new Style({
  image: new RegularShape({
    points: 4,
    radius: 8,
    angle: Math.PI / 4,
    fill: new Fill({ color: SKETCH }),
    stroke: new Stroke({ color: "#ffffff", width: 2 }),
  }),
});

const CENTRE_STYLE = new Style({
  image: new RegularShape({
    points: 4,
    radius: 9,
    radius2: 0,
    stroke: new Stroke({ color: SKETCH, width: 2 }),
  }),
});

const marker = (points: number, angle: number, radius2?: number) =>
  new Style({
    zIndex: 10,
    image: new RegularShape({
      points,
      radius: 9,
      angle,
      ...(radius2 !== undefined && { radius2 }),
      stroke: new Stroke({ color: SNAP, width: 2.5 }),
    }),
  });

// The shape tells what the pointer snapped to, like in QGIS.
const SNAP_STYLES: Record<SnapType, Style> = {
  vertex: marker(4, Math.PI / 4),
  segment: marker(4, 0),
  midpoint: marker(3, 0),
  intersection: marker(4, Math.PI / 4, 0),
};

/** What a preview feature shows. */
export type PreviewKind =
  "sketch" | "box" | "vertices" | "picked" | "centre" | SnapType;

const STYLES: Record<PreviewKind, Style | Style[]> = {
  sketch: SKETCH_STYLE,
  box: BOX_STYLE,
  vertices: VERTEX_STYLE,
  picked: PICKED_STYLE,
  centre: CENTRE_STYLE,
  ...SNAP_STYLES,
};

/** A feature for the preview layer. */
export function previewFeature(kind: PreviewKind, geometry: Geometry): Feature {
  const feature = new Feature(geometry);
  feature.setStyle(STYLES[kind]);
  return feature;
}

/** A marker at a place. */
export const markerFeature = (kind: PreviewKind, place: Position): Feature =>
  previewFeature(kind, new Point(place.slice(0, 2)));
