import "@testing-library/jest-dom/vitest";
import { act, fireEvent, render, screen } from "@testing-library/preact";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { TOAST_DURATION_MS, Toaster, dismiss, toast } from "./toast";

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  act(() => dismiss());
  vi.useRealTimers();
});

describe("toast", () => {
  it("renders toasts pushed before and after mounting", () => {
    toast.success("early");
    render(<Toaster />);
    expect(screen.getByRole("status")).toHaveTextContent("early");

    act(() => {
      toast.error("boom");
    });
    expect(screen.getByRole("alert")).toHaveTextContent("boom");
  });

  it("does not show a hint as a success", () => {
    toast.info("select something first");
    render(<Toaster />);
    const hint = screen.getByRole("status");
    expect(hint).toHaveTextContent("ℹ select something first");
    expect(hint).toHaveClass("toast-info");
  });

  it("replaces a toast with the same id", () => {
    render(<Toaster />);
    act(() => {
      toast.loading("Uploading...", { id: "upload" });
      toast.loading("Processing...", { id: "upload" });
    });
    expect(screen.getAllByRole("status")).toHaveLength(1);
    expect(screen.getByRole("status")).toHaveTextContent("Processing...");
  });

  it("auto-dismisses success but keeps loading toasts", () => {
    render(<Toaster />);
    act(() => {
      toast.loading("working", { id: "a" });
      toast.success("done", { id: "b" });
    });
    act(() => {
      vi.advanceTimersByTime(TOAST_DURATION_MS.success ?? 0);
    });
    expect(screen.queryByText(/done/)).not.toBeInTheDocument();
    expect(screen.getByText(/working/)).toBeInTheDocument();
  });

  it("a replacement resets the dismiss timer", () => {
    render(<Toaster />);
    act(() => {
      toast.success("first", { id: "x" });
    });
    act(() => {
      vi.advanceTimersByTime(2000);
      toast.loading("second", { id: "x" });
      vi.advanceTimersByTime(TOAST_DURATION_MS.success ?? 0);
    });
    expect(screen.getByText(/second/)).toBeInTheDocument();
  });

  it("dismisses on click and returns generated ids", () => {
    render(<Toaster />);
    let id = "";
    act(() => {
      id = toast.error("click me");
    });
    expect(id).toMatch(/^toast-\d+$/);
    fireEvent.click(screen.getByRole("alert"));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});
