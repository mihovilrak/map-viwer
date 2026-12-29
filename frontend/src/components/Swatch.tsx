/**
 * Legend swatches: the small symbol drawn next to a layer, like the
 * symbology preview in a desktop GIS layer tree.
 *
 * @module
 */

import type { RasterLegend } from "../api";
import {
  type GeometryKind,
  type LayerStyle,
  withAlpha,
} from "../map/symbology";
import { Icon } from "./Icons";

/** Props of {@link Swatch}. */
export type SwatchProps = {
  kind: GeometryKind;
  style: LayerStyle;
  /** Raster legend; continuous legends draw their ramp. */
  legend?: RasterLegend | null;
  /** Edge length in pixels. */
  size?: number;
};

/**
 * CSS gradient for a continuous raster legend.
 *
 * @param legend - Legend with colour stops, lowest value first.
 * @param direction - CSS gradient direction; the default runs left to right.
 */
export function rampGradient(
  legend: RasterLegend,
  direction = "90deg",
): string {
  const colours = legend.entries.map((e) => e.color);
  if (colours.length === 0) {
    return `linear-gradient(${direction}, #000, #fff)`;
  }
  return `linear-gradient(${direction}, ${colours.join(", ")})`;
}

/** Symbol of a layer, drawn as SVG from its style. */
export function Swatch({ kind, style, legend, size = 16 }: SwatchProps) {
  const sw = Math.min(style.strokeWidth, 3);
  const common = {
    class: "swatch",
    width: size,
    height: size,
    viewBox: "0 0 16 16",
    "aria-hidden": true as const,
  };
  if (kind === "table") {
    return <Icon name="table" size={size} class="swatch" />;
  }
  if (kind === "point") {
    const r = Math.max(2.5, Math.min(style.pointSize, 6.5) - sw / 2);
    return (
      <svg {...common}>
        <circle
          cx="8"
          cy="8"
          r={r}
          fill={style.fill}
          stroke={style.stroke}
          stroke-width={sw}
        />
      </svg>
    );
  }
  if (kind === "line") {
    return (
      <svg {...common}>
        <path
          d="M1.5 12.5 C 5 12.5, 6 4, 9.5 5.5 S 13 9, 14.5 3.5"
          fill="none"
          stroke={style.stroke}
          stroke-width={Math.max(1.5, sw)}
          stroke-linecap="round"
        />
      </svg>
    );
  }
  if (kind === "polygon") {
    return (
      <svg {...common}>
        <rect
          x="1.5"
          y="2.5"
          width="13"
          height="11"
          rx="1"
          fill={withAlpha(style.fill, Math.max(style.fillOpacity, 0.25))}
          stroke={style.stroke}
          stroke-width={Math.max(1, sw)}
        />
      </svg>
    );
  }
  if (kind === "raster") {
    const background =
      legend?.kind === "continuous"
        ? rampGradient(legend)
        : legend && legend.entries.length > 0
          ? `conic-gradient(${legend.entries
              .slice(0, 6)
              .map((e, i, all) => {
                const from = (i / all.length) * 100;
                const to = ((i + 1) / all.length) * 100;
                return `${e.color} ${from}% ${to}%`;
              })
              .join(", ")})`
          : "linear-gradient(135deg, #6b8e5a, #c9b27c 50%, #f2efe6)";
    return (
      <span
        class="swatch swatch-raster"
        style={{ width: `${size}px`, height: `${size}px`, background }}
        aria-hidden="true"
      />
    );
  }
  return (
    <svg {...common}>
      <rect
        x="2"
        y="2"
        width="12"
        height="12"
        fill="none"
        stroke="#8a8f98"
        stroke-dasharray="2 2"
      />
    </svg>
  );
}

/** Props of {@link RasterLegendRows}. */
export type RasterLegendRowsProps = { legend: RasterLegend };

/** Legend rows shown under an expanded raster layer. */
export function RasterLegendRows({ legend }: RasterLegendRowsProps) {
  if (legend.kind === "continuous") {
    const fmt = (v: number | null | undefined) =>
      v === null || v === undefined
        ? ""
        : v.toLocaleString("en", { maximumFractionDigits: 2 });
    return (
      <div class="legend-ramp">
        <span
          class="legend-ramp-bar"
          style={{ background: rampGradient(legend, "to top") }}
        />
        <span class="legend-ramp-labels">
          <span>{fmt(legend.max)}</span>
          <span>{fmt(legend.min)}</span>
        </span>
      </div>
    );
  }
  return (
    <ul class="legend-classes">
      {legend.entries.map((entry) => (
        <li key={`${entry.value}-${entry.label}`}>
          <span
            class="swatch swatch-class"
            style={{ background: entry.color }}
            aria-hidden="true"
          />
          <span class="legend-label">{entry.label}</span>
        </li>
      ))}
    </ul>
  );
}
