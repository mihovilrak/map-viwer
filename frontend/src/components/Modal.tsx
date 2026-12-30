/**
 * Small modal form dialog shared by the attribute table's dialogs.
 *
 * @module
 */

import type { ComponentChildren, RefObject } from "preact";
import { useEffect, useId, useLayoutEffect, useRef } from "preact/hooks";

import { Icon, type IconName } from "./Icons";

const FOCUSABLE =
  ":is(a[href], button, input, select, textarea, [tabindex='0']):not(:disabled, [hidden], [tabindex='-1'])";

/**
 * Keyboard behaviour of a modal dialog: Escape closes it, Tab stays inside,
 * and the focus goes back to where it was.
 *
 * @param dialogRef - The dialog element.
 * @param onClose - Close the dialog.
 */
export function useModal(
  dialogRef: RefObject<HTMLElement | null>,
  onClose: () => void,
): void {
  const closeRef = useRef(onClose);
  useLayoutEffect(() => {
    closeRef.current = onClose;
  });

  useEffect(() => {
    const previous = document.activeElement;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        closeRef.current();
        return;
      }
      const dialog = dialogRef.current;
      if (e.key !== "Tab" || !dialog) {
        return;
      }
      const items = [...dialog.querySelectorAll<HTMLElement>(FOCUSABLE)];
      const active = document.activeElement;
      const edge = e.shiftKey ? items[0] : items.at(-1);
      if (
        active === edge ||
        active === dialog ||
        !dialog.contains(active ?? null)
      ) {
        const target = e.shiftKey ? items.at(-1) : items[0];
        if (target) {
          e.preventDefault();
          target.focus();
        }
      }
    };
    document.addEventListener("keydown", onKey);
    const first = dialogRef.current?.querySelector<HTMLElement>(
      ".modal-body :is(input, select, textarea)",
    );
    (first ?? dialogRef.current)?.focus();
    return () => {
      document.removeEventListener("keydown", onKey);
      if (previous instanceof HTMLElement) {
        previous.focus();
      }
    };
  }, [dialogRef]);
}

/** Props of {@link Modal}. */
export type ModalProps = {
  title: string;
  icon: IconName;
  /** Label of the confirming button. */
  submitLabel: string;
  /** Draw the confirming button as destructive. */
  danger?: boolean;
  /** Disable the confirming button (incomplete form). */
  disabled?: boolean;
  /** A request is running. */
  busy?: boolean;
  /** Make room for the expression editor. */
  wide?: boolean;
  /** Another way to answer, next to the confirming button. */
  extra?: { label: string; danger?: boolean; onClick: () => void };
  onSubmit: () => void;
  onClose: () => void;
  children: ComponentChildren;
};

/** A modal form; Escape, Cancel and a click outside close it. */
export function Modal(props: ModalProps) {
  const { title, icon, submitLabel, danger, disabled, busy, wide } = props;
  const { extra, onSubmit, onClose, children } = props;
  const titleId = useId();
  const dialogRef = useRef<HTMLDivElement>(null);
  useModal(dialogRef, onClose);

  return (
    <div
      class="modal-backdrop"
      onPointerDown={(e) => {
        if (e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <div
        ref={dialogRef}
        class={wide ? "modal form-dialog wide" : "modal form-dialog"}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        tabIndex={-1}
      >
        <form
          noValidate
          onSubmit={(e) => {
            e.preventDefault();
            if (!disabled && !busy) {
              onSubmit();
            }
          }}
        >
          <header class="modal-header">
            <h2 id={titleId}>
              <Icon name={icon} size={16} />
              {title}
            </h2>
            <button
              type="button"
              class="icon-button"
              aria-label="Close"
              onClick={onClose}
            >
              <Icon name="close" size={16} />
            </button>
          </header>
          <div class="modal-body">{children}</div>
          <footer class="modal-footer">
            <button type="button" class="button" onClick={onClose}>
              Cancel
            </button>
            {extra && (
              <button
                type="button"
                class={extra.danger ? "button button-danger" : "button"}
                disabled={busy}
                onClick={extra.onClick}
              >
                {extra.label}
              </button>
            )}
            <button
              type="submit"
              class={danger ? "button button-danger" : "button button-primary"}
              disabled={disabled || busy}
            >
              {submitLabel}
            </button>
          </footer>
        </form>
      </div>
    </div>
  );
}
