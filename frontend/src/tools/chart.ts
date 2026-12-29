/**
 * Numbers for the charts in reports: axis ticks and labels.
 *
 * @module
 */

/** An axis from `min` to `max` with ticks at round numbers. */
export type Axis = { min: number; max: number; ticks: number[] };

/**
 * Axis that covers some values.
 *
 * @param values - Values to cover; other than finite numbers are ignored.
 * @param zero - Start (or end) at zero, for bars.
 * @param count - About how many ticks to use.
 */
export function axisFor(values: unknown[], zero = false, count = 5): Axis {
  let min = Infinity;
  let max = -Infinity;
  for (const value of values) {
    if (typeof value === "number" && Number.isFinite(value)) {
      min = Math.min(min, value);
      max = Math.max(max, value);
    }
  }
  if (min > max) {
    min = 0;
    max = 1;
  }
  if (zero) {
    min = Math.min(0, min);
    max = Math.max(0, max);
  }
  if (min === max) {
    const pad = Math.abs(min) / 2 || 1;
    min -= zero ? 0 : pad;
    max += pad;
  }
  const rough = (max - min) / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step =
    power * ([1, 2, 2.5, 5, 10].find((s) => s * power >= rough) ?? 10);
  const first = Math.floor(min / step + 1e-9);
  const last = Math.ceil(max / step - 1e-9);
  const ticks: number[] = [];
  for (let i = first; i <= last; i++) {
    // Without the noise of 0.1 + 0.2.
    ticks.push(Number((i * step).toPrecision(12)));
  }
  return { min: ticks[0] ?? min, max: ticks.at(-1) ?? max, ticks };
}

/**
 * A number for reading: 1234.5678 is "1,234.57".
 *
 * @param grouping - Separate thousands; not for values that can be years or
 *   ids.
 */
export function formatNumber(value: number, grouping = true): string {
  if (!Number.isFinite(value)) {
    return String(value);
  }
  const size = Math.abs(value);
  if (size !== 0 && (size < 0.001 || size >= 1e15)) {
    return value.toExponential(3);
  }
  return value.toLocaleString("en", {
    useGrouping: grouping,
    maximumFractionDigits: size >= 100 ? 2 : size >= 1 ? 4 : 6,
  });
}

/** A tick label; long numbers are shortened, as in "25K". */
export const formatTick = (value: number): string =>
  Math.abs(value) >= 10_000 && Math.abs(value) < 1e15
    ? value.toLocaleString("en", {
        notation: "compact",
        maximumFractionDigits: 2,
      })
    : formatNumber(value);
