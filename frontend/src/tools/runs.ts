/**
 * Following a run until it ends.
 *
 * @module
 */

import axios from "axios";

import { errorMessage } from "../api";
import { getRun, type RunStatus, type ToolRun } from "../toolsApi";

/** Delay before the first question about a run. */
export const FIRST_POLL_MS = 700;

/** Longest delay between two questions. */
const LAST_POLL_MS = 5000;
const BACKOFF = 1.15;

/** Give up after this many failed requests in a row. */
const MAX_FAILURES = 8;

/** Whether nothing more will happen. */
export const isFinished = (status: RunStatus): boolean =>
  status === "completed" || status === "failed" || status === "cancelled";

/** Names of the states for the user. */
export const RUN_LABELS: Record<RunStatus, string> = {
  pending: "Waiting",
  processing: "Running",
  completed: "Done",
  failed: "Failed",
  cancelled: "Cancelled",
};

/** State of a run in a few words, such as "Running, 40 %". */
export const runLabel = (status: RunStatus, progress: number): string =>
  status === "processing"
    ? `${RUN_LABELS[status]}, ${Math.round(progress * 100)} %`
    : RUN_LABELS[status];

/** Number of batch items that failed. */
export const failedItems = (run: ToolRun): number =>
  run.items.filter((i) => i.status === "failed").length;

/**
 * Ask for the state of a run until it ends, less often the longer it takes.
 *
 * @param id - Run id.
 * @param onUpdate - Called with every state, last with a finished one.
 * @param onLost - Called if the state cannot be read any more.
 * @returns Function that stops asking.
 */
export function watchRun(
  id: string,
  onUpdate: (run: ToolRun) => void,
  onLost: (message: string) => void,
): () => void {
  let stopped = false;
  let timer: ReturnType<typeof setTimeout>;
  let delay = FIRST_POLL_MS;
  let failures = 0;

  const again = () => {
    timer = setTimeout(() => void ask(), delay);
    delay = Math.min(LAST_POLL_MS, delay * BACKOFF);
  };
  const ask = async () => {
    try {
      const run = await getRun(id);
      if (stopped) {
        return;
      }
      failures = 0;
      onUpdate(run);
      if (!isFinished(run.status)) {
        again();
      }
    } catch (err: unknown) {
      if (stopped) {
        return;
      }
      failures += 1;
      const gone = axios.isAxiosError(err) && err.response?.status === 404;
      if (gone || failures >= MAX_FAILURES) {
        onLost(errorMessage(err));
      } else {
        again();
      }
    }
  };
  again();
  return () => {
    stopped = true;
    clearTimeout(timer);
  };
}

/** Let the browser save a file from the server. */
export function startDownload(url: string, name: string): void {
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
}
