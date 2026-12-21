/**
 * Status bar along the bottom of the map, as in desktop GIS: pointer
 * coordinates, an editable scale, the zoom level and the map CRS.
 *
 * @module
 */

import { useEffect, useRef, useState } from "preact/hooks";

import { formatLonLat, formatScale, parseScale } from "../map/measure";

/** Props of {@link StatusBar}. */
export type StatusBarProps = {
  pointer: [number, number] | null;
  scale: number;
  zoom: number;
  /** Last measurement, if any. */
  measurement: string | null;
  onScale: (scale: number) => void;
};

/** Bottom status bar. */
export function StatusBar({
  pointer,
  scale,
  zoom,
  measurement,
  onScale,
}: StatusBarProps) {
  const [dms, setDms] = useState(false);
  const [text, setText] = useState(formatScale(scale));
  const [editing, setEditing] = useState(false);
  const cancelledRef = useRef(false);

  useEffect(() => {
    if (!editing) {
      setText(formatScale(scale));
    }
  }, [scale, editing]);

  const commit = () => {
    const parsed = cancelledRef.current ? null : parseScale(text);
    cancelledRef.current = false;
    setEditing(false);
    if (parsed) {
      onScale(parsed);
    } else {
      setText(formatScale(scale));
    }
  };

  return (
    <footer class="status-bar">
      {measurement && (
        <span class="status-item status-measure" title="Last measurement">
          {measurement}
        </span>
      )}
      <span class="status-spacer" />
      <span class="status-item">
        <span class="status-label">Coordinate</span>
        <button
          type="button"
          class="status-coords"
          title="Switch between decimal degrees and degrees/minutes/seconds"
          onClick={() => setDms((v) => !v)}
        >
          {pointer ? formatLonLat(pointer[0], pointer[1], dms) : "—"}
        </button>
      </span>
      <label class="status-item">
        <span class="status-label">Scale</span>
        <input
          class="status-scale"
          aria-label="Map scale"
          value={text}
          onFocus={(e) => {
            setEditing(true);
            e.currentTarget.select();
          }}
          onInput={(e) => setText(e.currentTarget.value)}
          onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.currentTarget.blur();
            } else if (e.key === "Escape") {
              cancelledRef.current = true;
              e.currentTarget.blur();
            }
          }}
        />
      </label>
      <span class="status-item">
        <span class="status-label">Zoom</span>
        {zoom.toFixed(1)}
      </span>
      <span class="status-item status-crs" title="WGS 84 / Pseudo-Mercator">
        EPSG:3857
      </span>
    </footer>
  );
}
