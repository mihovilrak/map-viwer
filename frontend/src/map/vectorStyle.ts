/**
 * Turn a {@link LayerStyle} into an OpenLayers style function.
 *
 * @module
 */

import type { FeatureLike } from "ol/Feature";
import CircleStyle from "ol/style/Circle";
import Fill from "ol/style/Fill";
import Stroke from "ol/style/Stroke";
import Style from "ol/style/Style";
import Text from "ol/style/Text";

import { type LayerStyle, withAlpha } from "./symbology";

/** Geometry family of a feature, from its OpenLayers geometry type. */
export type FeatureFamily = "point" | "line" | "polygon";

/**
 * Map an OpenLayers geometry type to a family.
 *
 * @param type - e.g. `MultiPolygon`, `LineString`.
 */
export function featureFamily(type: string): FeatureFamily {
  if (type.endsWith("Point")) {
    return "point";
  }
  if (type.endsWith("LineString")) {
    return "line";
  }
  return "polygon";
}

/**
 * Format an attribute value for a label.
 *
 * @param value - Attribute value.
 */
export function labelText(value: unknown): string {
  if (value === null || value === undefined) {
    return "";
  }
  if (typeof value === "number") {
    return Number.isInteger(value)
      ? String(value)
      : value.toLocaleString("en", { maximumFractionDigits: 2 });
  }
  return String(value);
}

/** Colour of selected features (QGIS yellow). */
export const SELECTION_COLOR = "#ffff00";

/**
 * The layer style as drawn for selected features.
 *
 * @param style - Layer style.
 */
export function selectedStyle(style: LayerStyle): LayerStyle {
  return {
    ...style,
    fill: SELECTION_COLOR,
    fillOpacity: Math.max(style.fillOpacity, 0.6),
    stroke: "#b8a500",
    strokeWidth: style.strokeWidth + 1,
    pointSize: style.pointSize + 1,
  };
}

/**
 * Build the base (unlabelled) style of a geometry family.
 *
 * @param style - Layer style.
 * @param family - Geometry family.
 */
export function baseStyle(style: LayerStyle, family: FeatureFamily): Style {
  const stroke = new Stroke({
    color: style.stroke,
    width: style.strokeWidth,
    lineCap: "round",
    lineJoin: "round",
  });
  if (family === "point") {
    return new Style({
      image: new CircleStyle({
        radius: style.pointSize,
        fill: new Fill({ color: style.fill }),
        stroke,
        declutterMode: "none",
      }),
    });
  }
  if (family === "line") {
    return new Style({ stroke });
  }
  return new Style({
    fill: new Fill({ color: withAlpha(style.fill, style.fillOpacity) }),
    stroke,
  });
}

/**
 * Build the label style of a feature.
 *
 * @param text - Label text.
 * @param family - Geometry family; lines get labels along the line.
 * @param offsetY - Vertical offset (points: above the marker).
 */
export function labelStyle(
  text: string,
  family: FeatureFamily,
  offsetY = 0,
): Style {
  return new Style({
    text: new Text({
      text,
      font: "600 12px system-ui, -apple-system, 'Segoe UI', sans-serif",
      fill: new Fill({ color: "#1f2328" }),
      stroke: new Stroke({ color: "rgba(255, 255, 255, 0.95)", width: 3 }),
      placement: family === "line" ? "line" : "point",
      overflow: family === "polygon",
      offsetY,
    }),
  });
}

/**
 * Create a style function for a vector layer.
 *
 * Base styles are built once per geometry family; label styles are built per
 * feature because their text differs.
 *
 * @param style - Layer style.
 * @param selected - Ids of selected features, drawn in yellow on top.
 * @param hidden - Ids of features that are not drawn.
 */
export function createStyleFunction(
  style: LayerStyle,
  selected?: ReadonlySet<number>,
  hidden?: ReadonlySet<number>,
): (feature: FeatureLike) => Style | Style[] | undefined {
  const cache = new Map<string, Style>();
  const highlighted = selectedStyle(style);
  return (feature) => {
    if (hidden?.size && hidden.has(Number(feature.getId()))) {
      return undefined;
    }
    const isSelected =
      !!selected?.size && selected.has(Number(feature.getId()));
    const geometry = feature.getGeometry();
    const family = featureFamily(geometry ? geometry.getType() : "Polygon");
    const key = isSelected ? `${family}-selected` : family;
    let base = cache.get(key);
    if (!base) {
      base = baseStyle(isSelected ? highlighted : style, family);
      if (isSelected) {
        if (family === "line") {
          base.getStroke()?.setColor(SELECTION_COLOR);
        }
        base.setZIndex(1);
      }
      cache.set(key, base);
    }
    if (!style.labelField) {
      return base;
    }
    const text = labelText(feature.get(style.labelField));
    if (!text) {
      return base;
    }
    const offsetY =
      family === "point" ? -(style.pointSize + style.strokeWidth + 8) : 0;
    return [base, labelStyle(text, family, offsetY)];
  };
}
