/**
 * Minimal toast notifications (replaces `react-hot-toast`).
 *
 * `toast.success / info / error / loading` push a message into a small module-level
 * store; `<Toaster />` renders it. Passing the same `id` replaces an existing
 * toast, so an upload can go "Uploading..." -> "Processing..." -> "Ready" in
 * one slot.
 *
 * @module toast
 */
import type { JSX } from "preact";
import { useEffect, useState } from "preact/hooks";

/** Visual style of a toast. */
export type ToastKind = "success" | "info" | "error" | "loading";

/** A visible notification. */
export interface ToastItem {
  id: string;
  kind: ToastKind;
  message: string;
}

/** Options accepted by the `toast.*` functions. */
export interface ToastOptions {
  /** Reuse a slot: a toast with the same id is replaced instead of stacked. */
  id?: string;
}

/** Auto-dismiss delays; loading toasts stay until replaced. */
export const TOAST_DURATION_MS: Record<ToastKind, number | null> = {
  success: 3000,
  info: 4000,
  error: 6000,
  loading: null,
};

let items: ToastItem[] = [];
let counter = 0;
const listeners = new Set<(items: ToastItem[]) => void>();
const timers = new Map<string, ReturnType<typeof setTimeout>>();

function emit(): void {
  for (const listener of listeners) {
    listener(items);
  }
}

/** Remove a toast (or all toasts when `id` is omitted). */
export function dismiss(id?: string): void {
  const ids = id === undefined ? [...timers.keys()] : [id];
  for (const key of ids) {
    clearTimeout(timers.get(key));
    timers.delete(key);
  }
  items = id === undefined ? [] : items.filter((t) => t.id !== id);
  emit();
}

function show(kind: ToastKind, message: string, opts?: ToastOptions): string {
  counter += 1;
  const id = opts?.id ?? `toast-${counter}`;
  const item = { id, kind, message };
  const index = items.findIndex((t) => t.id === id);
  items =
    index === -1
      ? [...items, item]
      : items.map((t, i) => (i === index ? item : t));

  clearTimeout(timers.get(id));
  timers.delete(id);
  const duration = TOAST_DURATION_MS[kind];
  if (duration !== null) {
    timers.set(
      id,
      setTimeout(() => dismiss(id), duration),
    );
  }
  emit();
  return id;
}

/** Show notifications. Each call returns the toast id. */
export const toast = {
  success: (message: string, opts?: ToastOptions) =>
    show("success", message, opts),
  info: (message: string, opts?: ToastOptions) => show("info", message, opts),
  error: (message: string, opts?: ToastOptions) => show("error", message, opts),
  loading: (message: string, opts?: ToastOptions) =>
    show("loading", message, opts),
  dismiss,
};

const ICONS: Record<ToastKind, string> = {
  success: "✓",
  info: "ℹ",
  error: "✗",
  loading: "⏳",
};

/**
 * Renders the active toasts in the top-right corner.
 *
 * Mount once, next to the app root.
 */
export function Toaster(): JSX.Element {
  const [current, setCurrent] = useState<ToastItem[]>(items);

  useEffect(() => {
    listeners.add(setCurrent);
    setCurrent(items);
    return () => {
      listeners.delete(setCurrent);
    };
  }, []);

  return (
    <div class="toaster" aria-live="polite">
      {current.map((t) => (
        <div
          key={t.id}
          class={`toast toast-${t.kind}`}
          role={t.kind === "error" ? "alert" : "status"}
          onClick={() => dismiss(t.id)}
        >
          <span aria-hidden="true">{ICONS[t.kind]}</span> {t.message}
        </div>
      ))}
    </div>
  );
}
