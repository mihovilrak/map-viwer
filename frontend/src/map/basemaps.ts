/**
 * Basemap catalogue. Every entry is an XYZ raster tile service in EPSG:3857.
 *
 * Hosts used here must be allowed by the CSP in `frontend/nginx.conf`
 * (`img-src` and `connect-src`).
 *
 * @module
 */

/** A selectable basemap. */
export type Basemap = {
  id: string;
  title: string;
  /** XYZ URL template, or `null` for no basemap. */
  url: string | null;
  attributions: string[];
  maxZoom: number;
};

const OSM_ATTRIBUTION =
  '© <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap</a> contributors';

/*
 * Only keyless services are listed. CARTO's basemaps were dropped because
 * they now answer every tile with an "API key required" image.
 */
const ESRI_CANVAS_ATTRIBUTION =
  "Tiles © Esri, HERE, Garmin, © OpenStreetMap contributors, and the GIS user community";

/** Available basemaps, in the order shown in the layer tree. */
export const BASEMAPS: readonly Basemap[] = [
  {
    id: "osm",
    title: "OpenStreetMap",
    url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    attributions: [OSM_ATTRIBUTION],
    maxZoom: 19,
  },
  {
    id: "light",
    title: "Esri Light Gray",
    url: "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
    attributions: [ESRI_CANVAS_ATTRIBUTION],
    maxZoom: 16,
  },
  {
    id: "dark",
    title: "Esri Dark Gray",
    url: "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
    attributions: [ESRI_CANVAS_ATTRIBUTION],
    maxZoom: 16,
  },
  {
    id: "topo",
    title: "OpenTopoMap",
    url: "https://{a-c}.tile.opentopomap.org/{z}/{x}/{y}.png",
    attributions: [
      OSM_ATTRIBUTION,
      '© <a href="https://opentopomap.org" target="_blank" rel="noreferrer">OpenTopoMap</a> (CC-BY-SA)',
    ],
    maxZoom: 17,
  },
  {
    id: "imagery",
    title: "Esri World Imagery",
    url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attributions: [
      "Tiles © Esri, Maxar, Earthstar Geographics, and the GIS User Community",
    ],
    maxZoom: 19,
  },
  { id: "none", title: "No basemap", url: null, attributions: [], maxZoom: 22 },
];

/**
 * Find a basemap by id, falling back to OpenStreetMap.
 *
 * @param id - Basemap id.
 */
export function basemapById(id: string): Basemap {
  return BASEMAPS.find((b) => b.id === id) ?? BASEMAPS[0];
}
