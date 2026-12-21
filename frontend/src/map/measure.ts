/**
 * Formatting helpers for measurements, scales and coordinates.
 *
 * @module
 */

/** Inches per metre, for map scale at a given resolution. */
export const INCHES_PER_METRE = 39.37;

/** CSS pixels per inch. */
export const DPI = 96;

/**
 * Format a geodesic length.
 *
 * @param metres - Length in metres.
 */
export function formatLength(metres: number): string {
  if (metres >= 1000) {
    return `${(metres / 1000).toLocaleString("en", { maximumFractionDigits: 2 })} km`;
  }
  return `${metres.toLocaleString("en", { maximumFractionDigits: 1 })} m`;
}

/**
 * Format a geodesic area.
 *
 * @param squareMetres - Area in m².
 */
export function formatArea(squareMetres: number): string {
  if (squareMetres >= 1_000_000) {
    return `${(squareMetres / 1_000_000).toLocaleString("en", { maximumFractionDigits: 2 })} km²`;
  }
  if (squareMetres >= 10_000) {
    return `${(squareMetres / 10_000).toLocaleString("en", { maximumFractionDigits: 2 })} ha`;
  }
  return `${squareMetres.toLocaleString("en", { maximumFractionDigits: 1 })} m²`;
}

/**
 * Scale denominator for a ground resolution.
 *
 * @param metresPerPixel - Ground resolution at the view centre.
 */
export function scaleFromResolution(metresPerPixel: number): number {
  return metresPerPixel * INCHES_PER_METRE * DPI;
}

/**
 * Ground resolution for a scale denominator.
 *
 * @param scale - Scale denominator (the `x` in 1:x).
 */
export function resolutionFromScale(scale: number): number {
  return scale / (INCHES_PER_METRE * DPI);
}

/**
 * Format a scale denominator as `1:25,000`.
 *
 * @param scale - Scale denominator.
 */
export function formatScale(scale: number): string {
  const rounded =
    scale >= 10_000
      ? Math.round(scale / 100) * 100
      : scale >= 1000
        ? Math.round(scale / 10) * 10
        : Math.round(scale);
  return `1:${rounded.toLocaleString("en")}`;
}

/**
 * Parse `1:25000`, `1:25,000` or `25000` into a scale denominator.
 *
 * @param text - User input.
 * @returns The denominator, or `null` if the input is not a positive number.
 */
export function parseScale(text: string): number | null {
  const cleaned = text.replace(/^\s*1\s*:\s*/, "").replace(/[\s,']/g, "");
  const value = Number(cleaned);
  return Number.isFinite(value) && value > 0 ? value : null;
}

/**
 * Format one angle as degrees, minutes and seconds.
 *
 * @param value - Angle in decimal degrees.
 * @param positive - Hemisphere letter for positive values.
 * @param negative - Hemisphere letter for negative values.
 */
function toDms(value: number, positive: string, negative: string): string {
  const abs = Math.abs(value);
  let deg = Math.floor(abs);
  let min = Math.floor((abs - deg) * 60);
  let sec = Math.round(((abs - deg) * 60 - min) * 60 * 10) / 10;
  if (sec >= 60) {
    sec = 0;
    min += 1;
  }
  if (min >= 60) {
    min = 0;
    deg += 1;
  }
  return `${deg}°${String(min).padStart(2, "0")}′${sec.toFixed(1).padStart(4, "0")}″${value < 0 ? negative : positive}`;
}

/**
 * Format a longitude/latitude pair.
 *
 * @param lon - Longitude in degrees.
 * @param lat - Latitude in degrees.
 * @param dms - Use degrees/minutes/seconds instead of decimal degrees.
 */
export function formatLonLat(lon: number, lat: number, dms = false): string {
  if (dms) {
    return `${toDms(lat, "N", "S")}  ${toDms(lon, "E", "W")}`;
  }
  return `${lon.toFixed(5)}°, ${lat.toFixed(5)}°`;
}
