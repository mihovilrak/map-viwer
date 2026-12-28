/**
 * What a run of a tool shows: its state, the log and the results.
 *
 * @module
 */

import { useEffect, useRef } from "preact/hooks";

import type { LayerMetadata } from "../api";
import { sourceName } from "../tools/form";
import { failedItems, isFinished, RUN_LABELS, runLabel } from "../tools/runs";
import type { RunRecord } from "../tools/useTools";
import { runFileUrl, type RunLogEntry, type ToolRun } from "../toolsApi";
import { Icon } from "./Icons";
import { ReportView } from "./ToolReport";

/** Whether a run has something to show besides its log. */
export const hasResults = (run: ToolRun): boolean =>
  run.items.length > 0 ||
  (isFinished(run.status) &&
    run.layers.length +
      run.files.length +
      run.reports.length +
      run.selections.length >
      0);

/** Progress, or how the run ended. */
export function RunState({ run }: { run: ToolRun }) {
  const { status, progress, error } = run;
  const failed = failedItems(run);
  if (!isFinished(status)) {
    const percent = Math.round(progress * 100);
    return (
      <div class="run-state">
        <div
          class="upload-progress-bar"
          role="progressbar"
          aria-label="Progress"
          aria-valuenow={percent}
          aria-valuemin={0}
          aria-valuemax={100}
        >
          <div class="upload-progress-fill" style={{ width: `${percent}%` }} />
        </div>
        <span class="upload-progress-text">{runLabel(status, progress)}</span>
        <span class="hint">You can close this window, the tool goes on.</span>
      </div>
    );
  }
  if (status === "failed" || (status === "completed" && failed > 0)) {
    return (
      <div class="run-state">
        <div class="upload-status error" role="alert">
          <Icon name="alert" size={16} />
          <span>
            {status === "failed"
              ? (error ?? "The tool failed.")
              : `${failed} of ${run.items.length} failed.`}
          </span>
        </div>
      </div>
    );
  }
  return (
    <div class="run-state">
      <div
        class={`upload-status${status === "completed" ? " success" : ""}`}
        role="status"
      >
        <Icon name={status === "completed" ? "check" : "close"} size={16} />
        {runLabel(status, progress)}
      </div>
    </div>
  );
}

const pad = (n: number): string => String(n).padStart(2, "0");

/** Local time of a log entry, `HH:MM:SS`. */
export function logTime(time: string): string {
  const date = new Date(time);
  return Number.isNaN(date.getTime())
    ? ""
    : [date.getHours(), date.getMinutes(), date.getSeconds()]
        .map(pad)
        .join(":");
}

/** The log; it follows new lines unless the user scrolled up. */
export function RunLog({ log }: { log: RunLogEntry[] }) {
  const ref = useRef<HTMLDivElement>(null);
  const followRef = useRef(true);
  useEffect(() => {
    if (ref.current && followRef.current) {
      ref.current.scrollTop = ref.current.scrollHeight;
    }
  }, [log]);
  if (log.length === 0) {
    return <p class="hint">Nothing in the log yet.</p>;
  }
  return (
    <div
      ref={ref}
      class="run-log"
      role="log"
      aria-label="Log"
      tabIndex={0}
      onScroll={(e) => {
        const { scrollTop, scrollHeight, clientHeight } = e.currentTarget;
        followRef.current = scrollHeight - scrollTop - clientHeight < 24;
      }}
    >
      <ol>
        {log.map((entry, i) => (
          <li key={i} class={`log-${entry.level}`}>
            <time dateTime={entry.time}>{logTime(entry.time)}</time>
            <span class="log-level">{entry.level}</span>
            <span class="log-text">
              {entry.source && <strong>{entry.source}: </strong>}
              {entry.message}
            </span>
          </li>
        ))}
      </ol>
    </div>
  );
}

/** Size of a file for reading. */
export const formatSize = (bytes: number): string =>
  bytes < 1024
    ? `${bytes} bytes`
    : bytes < 1024 ** 2
      ? `${(bytes / 1024).toFixed(1)} kB`
      : `${(bytes / 1024 ** 2).toFixed(1)} MB`;

/** Props of {@link RunResults}. */
export type RunResultsProps = { record: RunRecord; layers: LayerMetadata[] };

/** Layers, files, reports, selections and batch items of a run. */
export function RunResults({ record, layers }: RunResultsProps) {
  const { run, form, tool } = record;
  const { items, files, reports, selections } = run;
  const first = tool.inputs[0]?.name ?? "";
  const itemName = (index: number): string => {
    const source = form.inputs[first]?.[index];
    return source ? sourceName(source, layers) : `Item ${index + 1}`;
  };
  return (
    <div class="run-results">
      {items.length > 0 && (
        <section aria-label="Batch items">
          <h3>Batch</h3>
          <ol class="run-items">
            {items.map((item) => (
              <li key={item.index}>
                <span class="tree-name">{itemName(item.index)}</span>
                <span class={`run-${item.status}`}>
                  {RUN_LABELS[item.status]}
                </span>
                {item.error && <p class="form-error">{item.error}</p>}
              </li>
            ))}
          </ol>
        </section>
      )}
      {run.layers.length > 0 && (
        <section aria-label="Layers">
          <h3>Layers</h3>
          <ul>
            {run.layers.map((l) => (
              <li key={l.id}>
                {layers.find((known) => known.id === l.id)?.name ?? l.name}
              </li>
            ))}
          </ul>
          <p class="hint">
            {form.mode === "in_place"
              ? "Changed in place."
              : "Added to the layers panel."}
          </p>
        </section>
      )}
      {files.length > 0 && (
        <section aria-label="Files">
          <h3>Files</h3>
          <ul>
            {files.map((file) => (
              <li key={file.name}>
                <a href={runFileUrl(run.id, file.name)} download={file.name}>
                  {file.name}
                </a>{" "}
                <span class="hint">{formatSize(file.size)}</span>
              </li>
            ))}
          </ul>
          <p class="hint">The download starts by itself.</p>
        </section>
      )}
      {selections.length > 0 && (
        <section aria-label="Selections">
          <h3>Selected on the map</h3>
          <ul>
            {selections.map((s, i) => (
              <li key={i}>
                {layers.find((l) => l.id === s.layer_id)?.name ??
                  "Removed layer"}
                : {s.fids.length.toLocaleString("en")} features
              </li>
            ))}
          </ul>
        </section>
      )}
      {reports.map((report, i) => (
        <ReportView key={i} report={report} />
      ))}
    </div>
  );
}
