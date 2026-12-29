/**
 * Reports made by tools: values, small tables and charts.
 *
 * @module
 */

import { useId, useState } from "preact/hooks";

import { axisFor, formatNumber, formatTick } from "../tools/chart";
import type { ReportChart, ReportTable, ToolReport } from "../toolsApi";
import { show } from "./IdentifyPanel";

/** Most rows shown of a table. */
const MAX_ROWS = 500;

const WIDTH = 600;
const HEIGHT = 250;
const PLOT = { left: 56, right: 12, top: 10, bottom: 28 };
const PLOT_WIDTH = WIDTH - PLOT.left - PLOT.right;
const PLOT_HEIGHT = HEIGHT - PLOT.top - PLOT.bottom;

/** Series that can be told apart by colour; the table has the others. */
const MAX_SERIES = { bar: 8, line: 8, scatter: 3 };

/** Room for one label under the plot, in pixels. */
const LABEL_WIDTH = 72;
const LABEL_LENGTH = 11;
const MAX_BAR = 24;

const text = (value: unknown): string =>
  typeof value === "number" ? formatNumber(value, false) : show(value);

const shorten = (label: string): string =>
  label.length > LABEL_LENGTH ? `${label.slice(0, LABEL_LENGTH - 1)}…` : label;

const color = (series: number): string => `var(--chart-${series + 1})`;

/** A table; long ones are cut. */
export function ReportTableView({ table }: { table: ReportTable }) {
  const { title, columns, rows } = table;
  return (
    <figure class="report-table">
      {title && <figcaption>{title}</figcaption>}
      <div class="report-scroll" tabIndex={0} role="group" aria-label={title}>
        <table class="attr-table">
          <thead>
            <tr>
              {columns.map((c, i) => (
                <th key={i} scope="col">
                  {text(c)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.slice(0, MAX_ROWS).map((row, r) => (
              <tr key={r}>
                {row.map((value, i) => (
                  <td
                    key={i}
                    class={
                      value === null
                        ? "null"
                        : typeof value === "number"
                          ? "number"
                          : ""
                    }
                  >
                    {text(value)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {rows.length > MAX_ROWS && (
        <p class="hint">
          Showing {MAX_ROWS} of {formatNumber(rows.length)} rows. Export the
          report to get all of them.
        </p>
      )}
    </figure>
  );
}

/** Line segments through the values that exist. */
function linePath(points: ([number, number] | null)[]): string {
  let path = "";
  let pen = false;
  for (const point of points) {
    if (point) {
      path += `${pen ? "L" : "M"}${point[0].toFixed(1)} ${point[1].toFixed(1)}`;
    }
    pen = point !== null;
  }
  return path;
}

/** Bar from the baseline, with the corners of its end rounded. */
function barPath(x: number, width: number, from: number, to: number): string {
  const size = Math.min(4, width / 2, Math.abs(to - from));
  const r = to < from ? size : -size;
  return (
    `M${x} ${from}V${to + r}Q${x} ${to} ${x + size} ${to}` +
    `H${x + width - size}Q${x + width} ${to} ${x + width} ${to + r}V${from}Z`
  );
}

/** A bar, line or scatter chart, with its values as a table. */
export function ReportChartView({ chart }: { chart: ReportChart }) {
  const { title, kind, x } = chart;
  const id = useId();
  const [active, setActive] = useState<number | null>(null);

  const all = Object.entries(chart.series);
  const series = all.slice(0, MAX_SERIES[kind]);
  const values = series.flatMap(([, v]) => v);
  const yAxis = axisFor(values, kind === "bar");
  const xAxis = kind === "scatter" ? axisFor(x) : null;

  const band = PLOT_WIDTH / Math.max(1, x.length);
  const xOf = (index: number): number | null => {
    if (!xAxis) {
      return PLOT.left + (index + 0.5) * band;
    }
    const value = x[index];
    return typeof value === "number"
      ? PLOT.left + ((value - xAxis.min) / (xAxis.max - xAxis.min)) * PLOT_WIDTH
      : null;
  };
  const yOf = (value: number): number =>
    PLOT.top +
    (1 - (value - yAxis.min) / (yAxis.max - yAxis.min)) * PLOT_HEIGHT;
  const pointsOf = (list: (number | null)[]) =>
    x.map((_, i): [number, number] | null => {
      const px = xOf(i);
      const value = list[i];
      return px !== null && typeof value === "number" ? [px, yOf(value)] : null;
    });

  // Every nth label, so that they do not overlap.
  const every = Math.max(1, Math.ceil(LABEL_WIDTH / band));
  const gap = band > 6 * series.length ? 2 : 0;
  const barWidth = Math.max(
    0.5,
    Math.min(MAX_BAR, (band * 0.8) / Math.max(1, series.length) - gap),
  );
  const group = series.length * (barWidth + gap) - gap;

  const find = (event: MouseEvent, svg: SVGSVGElement) => {
    const box = svg.getBoundingClientRect();
    const px = ((event.clientX - box.left) / (box.width || 1)) * WIDTH;
    const py = ((event.clientY - box.top) / (box.height || 1)) * HEIGHT;
    let best: number | null = null;
    let distance = Infinity;
    x.forEach((_, i) => {
      for (const [, list] of series) {
        const value = list[i];
        const at = xOf(i);
        if (at === null || (xAxis && typeof value !== "number")) {
          continue;
        }
        const dy = xAxis ? yOf(value ?? 0) - py : 0;
        const d = Math.hypot(at - px, dy);
        if (d < distance) {
          distance = d;
          best = i;
        }
      }
    });
    setActive(best);
  };

  const activeX = active === null ? null : xOf(active);

  return (
    <figure class="report-chart">
      <figcaption id={`${id}-title`}>{title}</figcaption>
      {series.length > 1 && (
        <ul class="chart-legend" aria-label="Series">
          {series.map(([name], i) => (
            <li key={name}>
              <span
                class={`chart-key chart-key-${kind}`}
                style={{ background: color(i) }}
              />
              {name}
            </li>
          ))}
        </ul>
      )}
      <div class="chart-plot">
        <svg
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          role="img"
          aria-labelledby={`${id}-title`}
          onPointerMove={(e) => find(e, e.currentTarget)}
          onPointerLeave={() => setActive(null)}
        >
          {yAxis.ticks.map((tick) => (
            <g key={tick}>
              <line
                class={tick === 0 ? "chart-base" : "chart-grid"}
                x1={PLOT.left}
                x2={WIDTH - PLOT.right}
                y1={yOf(tick)}
                y2={yOf(tick)}
              />
              <text
                x={PLOT.left - 6}
                y={yOf(tick)}
                dy="0.32em"
                text-anchor="end"
              >
                {formatTick(tick)}
              </text>
            </g>
          ))}
          {xAxis
            ? xAxis.ticks.map((tick) => (
                <text
                  key={tick}
                  x={
                    PLOT.left +
                    ((tick - xAxis.min) / (xAxis.max - xAxis.min)) * PLOT_WIDTH
                  }
                  y={HEIGHT - 10}
                  text-anchor="middle"
                >
                  {formatTick(tick)}
                </text>
              ))
            : x.map((value, i) =>
                i % every === 0 ? (
                  <text
                    key={i}
                    x={xOf(i) ?? 0}
                    y={HEIGHT - 10}
                    text-anchor="middle"
                  >
                    {shorten(text(value))}
                  </text>
                ) : null,
              )}
          {activeX !== null && kind !== "scatter" && (
            <line
              class="chart-cursor"
              x1={activeX}
              x2={activeX}
              y1={PLOT.top}
              y2={HEIGHT - PLOT.bottom}
            />
          )}
          {series.map(([name, list], s) => {
            const points = pointsOf(list);
            if (kind === "bar") {
              return (
                <g key={name} fill={color(s)}>
                  {points.map((point, i) =>
                    point ? (
                      <path
                        key={i}
                        d={barPath(
                          point[0] - group / 2 + s * (barWidth + gap),
                          barWidth,
                          yOf(0),
                          point[1],
                        )}
                      />
                    ) : null,
                  )}
                </g>
              );
            }
            if (kind === "scatter") {
              return (
                <g key={name} class="chart-dots" fill={color(s)}>
                  {points.map((point, i) =>
                    point ? (
                      <circle
                        key={i}
                        cx={point[0]}
                        cy={point[1]}
                        r={i === active ? 6 : 4}
                      />
                    ) : null,
                  )}
                </g>
              );
            }
            const single = points.filter(
              (p, i) => p && !points[i - 1] && !points[i + 1],
            );
            const marked = active === null ? null : points[active];
            return (
              <g key={name} class="chart-dots" fill={color(s)}>
                <path
                  class="chart-line"
                  d={linePath(points)}
                  stroke={color(s)}
                />
                {[...single, marked].map((point, i) =>
                  point ? (
                    <circle key={i} cx={point[0]} cy={point[1]} r={4} />
                  ) : null,
                )}
              </g>
            );
          })}
        </svg>
        {active !== null && activeX !== null && (
          <div
            class={`chart-tip${activeX > WIDTH / 2 ? " left" : ""}`}
            style={{ left: `${(activeX / WIDTH) * 100}%` }}
          >
            <strong>{text(x[active])}</strong>
            {series.map(([name, list], i) => (
              <span key={name}>
                <span
                  class={`chart-key chart-key-${kind}`}
                  style={{ background: color(i) }}
                />
                {name}: {text(list[active])}
              </span>
            ))}
          </div>
        )}
      </div>
      {all.length > series.length && (
        <p class="hint">
          Showing {series.length} of {all.length} series; the table has all of
          them.
        </p>
      )}
      <details>
        <summary>Show the values</summary>
        <ReportTableView
          table={{
            title: "",
            columns: ["", ...all.map(([name]) => name)],
            rows: x.map((value, i) => [
              value,
              ...all.map(([, list]) => list[i] ?? null),
            ]),
          }}
        />
      </details>
    </figure>
  );
}

/** Everything in a report. */
export function ReportView({ report }: { report: ToolReport }) {
  const values = Object.entries(report.values);
  return (
    <section class="report" aria-label={report.name || "Report"}>
      {report.name && <h3>{report.name}</h3>}
      {values.length > 0 && (
        <dl class="info-grid">
          {values.map(([name, value]) => (
            <div key={name} class="info-row">
              <dt>{name}</dt>
              <dd>{text(value)}</dd>
            </div>
          ))}
        </dl>
      )}
      {report.charts.map((chart, i) => (
        <ReportChartView key={i} chart={chart} />
      ))}
      {report.tables.map((table, i) => (
        <ReportTableView key={i} table={table} />
      ))}
    </section>
  );
}
