/**
 * Inline SVG icons (24×24, stroke-based, after the Lucide set).
 *
 * @module
 */

import type { JSX } from "preact";

/** Names of the available icons. */
export type IconName = keyof typeof PATHS;

const PATHS = {
  add: (
    <>
      <path d="M12 5v14" />
      <path d="M5 12h14" />
    </>
  ),
  addLayer: (
    <>
      <path d="m12 3 9 5-9 5-9-5z" />
      <path d="m3 13 9 5 4-2.2" />
      <path d="M19 14v6" />
      <path d="M16 17h6" />
    </>
  ),
  layers: (
    <>
      <path d="m12 3 9 5-9 5-9-5z" />
      <path d="m3 13 9 5 9-5" />
      <path d="m3 17.5 9 5 9-5" />
    </>
  ),
  trash: (
    <>
      <path d="M3 6h18" />
      <path d="M8 6V4h8v2" />
      <path d="M19 6l-1 14H6L5 6" />
      <path d="M10 11v6" />
      <path d="M14 11v6" />
    </>
  ),
  zoomLayer: (
    <>
      <path d="M3 8V3h5" />
      <path d="M16 3h5v5" />
      <path d="M21 16v5h-5" />
      <path d="M8 21H3v-5" />
      <rect x="8" y="8" width="8" height="8" rx="1" />
    </>
  ),
  properties: (
    <>
      <path d="M4 21v-7" />
      <path d="M4 10V3" />
      <path d="M12 21v-9" />
      <path d="M12 8V3" />
      <path d="M20 21v-5" />
      <path d="M20 12V3" />
      <path d="M2 14h4" />
      <path d="M10 8h4" />
      <path d="M18 16h4" />
    </>
  ),
  expand: (
    <>
      <path d="m7 15 5 5 5-5" />
      <path d="m7 9 5-5 5 5" />
    </>
  ),
  collapse: (
    <>
      <path d="m7 20 5-5 5 5" />
      <path d="m7 4 5 5 5-5" />
    </>
  ),
  pan: (
    <>
      <path d="M18 11V6a2 2 0 0 0-4 0" />
      <path d="M14 10V4a2 2 0 0 0-4 0v2" />
      <path d="M10 10.5V6a2 2 0 0 0-4 0v8" />
      <path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15" />
    </>
  ),
  zoomIn: (
    <>
      <circle cx="11" cy="11" r="7" />
      <path d="m21 21-4.3-4.3" />
      <path d="M11 8v6" />
      <path d="M8 11h6" />
    </>
  ),
  zoomOut: (
    <>
      <circle cx="11" cy="11" r="7" />
      <path d="m21 21-4.3-4.3" />
      <path d="M8 11h6" />
    </>
  ),
  fullExtent: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M3 12h18" />
      <path d="M12 3a14 14 0 0 1 0 18" />
      <path d="M12 3a14 14 0 0 0 0 18" />
    </>
  ),
  back: (
    <>
      <path d="m12 19-7-7 7-7" />
      <path d="M19 12H5" />
    </>
  ),
  forward: (
    <>
      <path d="M5 12h14" />
      <path d="m12 5 7 7-7 7" />
    </>
  ),
  identify: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 16v-4" />
      <path d="M12 8h.01" />
    </>
  ),
  measureLine: (
    <>
      <path d="M21.3 15.3a2.4 2.4 0 0 1 0 3.4l-2.6 2.6a2.4 2.4 0 0 1-3.4 0L2.7 8.7a2.4 2.4 0 0 1 0-3.4l2.6-2.6a2.4 2.4 0 0 1 3.4 0z" />
      <path d="m14.5 12.5 2-2" />
      <path d="m11.5 9.5 2-2" />
      <path d="m8.5 6.5 2-2" />
      <path d="m17.5 15.5 2-2" />
    </>
  ),
  measureArea: (
    <>
      <path d="M4 7 12 3l8 4v10l-8 4-8-4z" strokeDasharray="3 2.5" />
      <circle cx="4" cy="7" r="1.2" />
      <circle cx="12" cy="3" r="1.2" />
      <circle cx="20" cy="7" r="1.2" />
      <circle cx="20" cy="17" r="1.2" />
      <circle cx="12" cy="21" r="1.2" />
      <circle cx="4" cy="17" r="1.2" />
    </>
  ),
  eraser: (
    <>
      <path d="m7 21-4.3-4.3a1 1 0 0 1 0-1.4l9.6-9.6a1 1 0 0 1 1.4 0l5.6 5.6a1 1 0 0 1 0 1.4L13 21" />
      <path d="M22 21H7" />
      <path d="m5 11 9 9" />
    </>
  ),
  caret: <path d="m9 18 6-6-6-6" />,
  close: (
    <>
      <path d="M18 6 6 18" />
      <path d="m6 6 12 12" />
    </>
  ),
  moveTop: (
    <>
      <path d="M5 3h14" />
      <path d="m18 13-6-6-6 6" />
      <path d="M12 7v14" />
    </>
  ),
  moveBottom: (
    <>
      <path d="M12 17V3" />
      <path d="m6 11 6 6 6-6" />
      <path d="M19 21H5" />
    </>
  ),
  map: (
    <>
      <path d="m9 3-6 3v15l6-3 6 3 6-3V3l-6 3z" />
      <path d="M9 3v15" />
      <path d="M15 6v15" />
    </>
  ),
  upload: (
    <>
      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
      <path d="m17 8-5-5-5 5" />
      <path d="M12 3v12" />
    </>
  ),
  file: (
    <>
      <path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z" />
      <path d="M14 3v6h6" />
    </>
  ),
  check: <path d="M20 6 9 17l-5-5" />,
  alert: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 8v4" />
      <path d="M12 16h.01" />
    </>
  ),
  table: (
    <>
      <rect x="3" y="3" width="18" height="18" rx="2" />
      <path d="M3 9h18" />
      <path d="M3 15h18" />
      <path d="M12 3v18" />
    </>
  ),
  selectExpression: (
    <>
      <path d="M4 4h16v16H4z" strokeDasharray="3 2.5" />
      <path d="M15 8c-3-1-3 1-3 4s0 5-3 4" />
      <path d="M9.5 12h5" />
    </>
  ),
  selectAll: (
    <>
      <path d="M4 4h16v16H4z" strokeDasharray="3 2.5" />
      <rect x="8" y="8" width="8" height="8" fill="currentColor" />
    </>
  ),
  invertSelection: (
    <>
      <path d="M4 4h16v16H4z" />
      <path d="M4 20V4h16z" fill="currentColor" />
    </>
  ),
  deselect: (
    <>
      <path d="M4 4h16v16H4z" strokeDasharray="3 2.5" />
      <path d="m9 9 6 6" />
      <path d="m15 9-6 6" />
    </>
  ),
  onlySelected: (
    <>
      <path d="M3 5h18" />
      <rect x="3" y="9.5" width="18" height="5" fill="currentColor" />
      <path d="M3 19h18" />
    </>
  ),
  filter: (
    <>
      <path d="M3 4h18l-7 9v6l-4 2v-8z" />
    </>
  ),
  addColumn: (
    <>
      <path d="M4 3h7v18H4z" />
      <path d="M4 9h7" />
      <path d="M4 15h7" />
      <path d="M18 9v6" />
      <path d="M15 12h6" />
    </>
  ),
  deleteColumn: (
    <>
      <path d="M4 3h7v18H4z" />
      <path d="M4 9h7" />
      <path d="M4 15h7" />
      <path d="m15.5 9.5 5 5" />
      <path d="m20.5 9.5-5 5" />
    </>
  ),
  renameColumn: (
    <>
      <path d="M4 3h7v18H4z" />
      <path d="M4 9h7" />
      <path d="M4 15h7" />
      <path d="M15 7h6" />
      <path d="M18 7v10" />
      <path d="M15 17h6" />
    </>
  ),
  edit: (
    <>
      <path d="M4 20l1-4L16.5 4.5a2.1 2.1 0 0 1 3 3L8 19z" />
      <path d="m14 7 3 3" />
    </>
  ),
  download: (
    <>
      <path d="M12 3v12" />
      <path d="m7 10 5 5 5-5" />
      <path d="M4 20h16" />
    </>
  ),
  calculator: (
    <>
      <rect x="4" y="2" width="16" height="20" rx="2" />
      <path d="M8 6h8v3H8z" />
      <path d="M8 13h.01" />
      <path d="M12 13h.01" />
      <path d="M16 13h.01" />
      <path d="M8 17h.01" />
      <path d="M12 17h.01" />
      <path d="M16 17h.01" />
    </>
  ),
  reload: (
    <>
      <path d="M20 11a8 8 0 1 0-2.3 6.3" />
      <path d="M20 4v7h-7" />
    </>
  ),
  undo: (
    <>
      <path d="M9 14 4 9l5-5" />
      <path d="M4 9h10a6 6 0 0 1 0 12h-3" />
    </>
  ),
  redo: (
    <>
      <path d="m15 14 5-5-5-5" />
      <path d="M20 9H10a6 6 0 0 0 0 12h3" />
    </>
  ),
  save: (
    <>
      <path d="M5 3h11l5 5v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2Z" />
      <path d="M7 3v5h8V3M7 21v-7h10v7" />
    </>
  ),
  discard: (
    <>
      <path d="M4 5v5h5" />
      <path d="M5 10a8 8 0 1 1-1 5" />
      <path d="m10 11 5 5M15 11l-5 5" />
    </>
  ),
  stopEditing: (
    <>
      <path d="M4 20h4L18.5 9.5a2.1 2.1 0 0 0-3-3L5 17z" />
      <path d="M3 3l18 18" />
    </>
  ),
  newLayer: (
    <>
      <path d="m11 4-8 4.5 8 4.5 8-4.5z" />
      <path d="m3 14 8 4.5 2-1.1" />
      <path d="M18 14v7M14.5 17.5h7" />
    </>
  ),
  editSelect: (
    <>
      <path d="m5 3 6 17 2.5-7L20.5 10.5z" />
    </>
  ),
  editAdd: (
    <>
      <path d="m3 15 5-10 8 2 1 5" />
      <path d="M3 15l7 4" />
      <path d="M17 15v6M14 18h6" />
    </>
  ),
  editVertex: (
    <>
      <path d="M6.5 16 11 7.5M14 7l4.5 7" />
      <rect x="3" y="16" width="4" height="4" />
      <rect x="10.5" y="3.5" width="4" height="4" />
      <circle cx="19.5" cy="16.5" r="2.5" />
    </>
  ),
  editMove: (
    <>
      <path d="M12 3v18M3 12h18" />
      <path d="m9 6 3-3 3 3M9 18l3 3 3-3M6 9l-3 3 3 3M18 9l3 3-3 3" />
    </>
  ),
  editCopy: (
    <>
      <rect x="8" y="8" width="13" height="13" rx="2" />
      <path d="M4 16a1 1 0 0 1-1-1V5a2 2 0 0 1 2-2h10a1 1 0 0 1 1 1" />
    </>
  ),
  editRotate: (
    <>
      <path d="M20 11a8 8 0 1 0-2.3 6" />
      <path d="M20.5 5v6h-6" />
    </>
  ),
  editScale: (
    <>
      <rect x="3" y="12" width="9" height="9" />
      <path d="M3 8V3h18v18h-5" />
      <path d="m13 11 4-4M13.5 7H17v3.5" />
    </>
  ),
  editSplit: (
    <>
      <path d="M4 5h6v14H4zM14 5h6v14h-6z" />
      <path d="M12 2v20" stroke-dasharray="3 2" />
    </>
  ),
  editReshape: (
    <>
      <path d="M4 8v12h16V8" />
      <path d="M4 8c4-7 6 5 9 1s4-5 7-1" />
    </>
  ),
  editMerge: (
    <>
      <path d="M3 5h9v5h9v9h-9v-5H3z" />
      <path d="M12 10H7M12 14h5" stroke-dasharray="2 2" />
    </>
  ),
  editAddRing: (
    <>
      <path d="M3 4h18v16H3z" />
      <path d="M12 8.5v7M8.5 12h7" />
    </>
  ),
  editFillRing: (
    <>
      <path d="M3 4h18v16H3z" />
      <path d="M8 9h8v6H8z" fill="currentColor" />
    </>
  ),
  editDeleteRing: (
    <>
      <path d="M3 4h18v16H3z" />
      <path d="m9 9 6 6M15 9l-6 6" />
    </>
  ),
  editAddPart: (
    <>
      <path d="M3 4h8v8H3z" />
      <path d="M17 12v8M13 16h8" />
    </>
  ),
  editDeletePart: (
    <>
      <path d="M3 4h8v8H3z" />
      <path d="m14 13 6 6M20 13l-6 6" />
    </>
  ),
  editOffset: (
    <>
      <path d="M3 17c4-9 9-10 14-10" />
      <path d="M8 21c3-7 7-9 13-9" stroke-dasharray="3 2" />
    </>
  ),
  editSimplify: (
    <>
      <path d="m3 8 3-3 3 4 3-4 3 4 3-4 3 3" />
      <path d="m3 19 9-4 9 4" />
    </>
  ),
  magnet: (
    <>
      <path d="M5 3v9a7 7 0 0 0 14 0V3h-5v9a2 2 0 0 1-4 0V3z" />
      <path d="M5 7h5M14 7h5" />
    </>
  ),
  topology: (
    <>
      <path d="M12 3v18M3 8l9 4 9-4M3 19l9-7 9 7" />
      <circle cx="12" cy="12" r="2.5" fill="currentColor" />
    </>
  ),
  settings: (
    <>
      <path d="M4 7h9M17 7h3M4 17h3M11 17h9" />
      <circle cx="15" cy="7" r="2" />
      <circle cx="9" cy="17" r="2" />
    </>
  ),
  construct: (
    <>
      <path d="M4 20V4l16 16z" />
      <path d="M8 16v-3l3 3z" />
    </>
  ),
  lock: (
    <>
      <rect x="5" y="11" width="14" height="10" rx="2" />
      <path d="M8 11V7a4 4 0 0 1 8 0v4" />
    </>
  ),
  unlock: (
    <>
      <rect x="5" y="11" width="14" height="10" rx="2" />
      <path d="M8 11V7a4 4 0 0 1 7.5-2" />
    </>
  ),
  parallel: (
    <>
      <path d="M5 20 13 4M11 20l8-16" />
    </>
  ),
  perpendicular: (
    <>
      <path d="M4 20h16M12 20V4" />
      <path d="M12 16h4v4" />
    </>
  ),
  up: <path d="m6 15 6-6 6 6" />,
  down: <path d="m6 9 6 6 6-6" />,
  tools: (
    <path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z" />
  ),
} satisfies Record<string, JSX.Element>;

/** Props of {@link Icon}. */
export type IconProps = {
  name: IconName;
  /** Size in pixels. */
  size?: number;
  class?: string;
};

/** An inline SVG icon; decorative, so hidden from screen readers. */
export function Icon({ name, size = 18, class: className }: IconProps) {
  return (
    <svg
      class={className ? `icon ${className}` : "icon"}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      stroke-width="1.8"
      stroke-linecap="round"
      stroke-linejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {PATHS[name]}
    </svg>
  );
}
