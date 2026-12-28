import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { axiosError, axiosSpies, resetMocks, toolRun } from "../test/mocks";
import { axisFor, formatNumber, formatTick } from "./chart";
import { isFinished, startDownload, watchRun } from "./runs";

vi.mock("axios", async () => (await import("../test/mocks")).axiosModule);

beforeEach(() => {
  resetMocks();
  vi.useFakeTimers();
});
afterEach(() => vi.useRealTimers());

describe("watchRun", () => {
  it("asks until the run ends, less often with time", async () => {
    axiosSpies.get.mockResolvedValue({ data: toolRun() });
    const onUpdate = vi.fn();
    watchRun("run1", onUpdate, vi.fn());
    expect(axiosSpies.get).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(700);
    expect(axiosSpies.get).toHaveBeenCalledWith(
      expect.stringMatching(/\/api\/tools\/runs\/run1$/),
    );
    await vi.advanceTimersByTimeAsync(60_000);
    const asked = axiosSpies.get.mock.calls.length;
    expect(asked).toBeGreaterThan(12);
    expect(asked).toBeLessThan(40);

    axiosSpies.get.mockResolvedValue({
      data: toolRun({ status: "completed" }),
    });
    await vi.advanceTimersByTimeAsync(6_000);
    expect(isFinished(onUpdate.mock.lastCall?.[0].status)).toBe(true);
    axiosSpies.get.mockClear();
    await vi.advanceTimersByTimeAsync(20_000);
    expect(axiosSpies.get).not.toHaveBeenCalled();
  });

  it("goes on after a failed request, but not for ever", async () => {
    const onLost = vi.fn();
    axiosSpies.get.mockRejectedValue(new Error("offline"));
    watchRun("run1", vi.fn(), onLost);
    await vi.advanceTimersByTimeAsync(1_600);
    expect(axiosSpies.get).toHaveBeenCalledTimes(2);
    expect(onLost).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(60_000);
    expect(onLost).toHaveBeenCalledTimes(1);
    expect(onLost).toHaveBeenCalledWith("offline");
  });

  it("gives up at once if the run is unknown, and can be stopped", async () => {
    const onLost = vi.fn();
    axiosSpies.get.mockRejectedValue(axiosError("Unknown run", 404));
    watchRun("run1", vi.fn(), onLost);
    await vi.advanceTimersByTimeAsync(700);
    expect(onLost).toHaveBeenCalledWith("Unknown run");

    axiosSpies.get.mockClear();
    watchRun("run1", vi.fn(), onLost)();
    await vi.advanceTimersByTimeAsync(5_000);
    expect(axiosSpies.get).not.toHaveBeenCalled();
  });
});

describe("startDownload", () => {
  it("clicks a link and removes it", () => {
    const click = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => undefined);
    startDownload("http://x/file", "a.csv");
    expect(click).toHaveBeenCalledTimes(1);
    expect(document.querySelector("a")).toBeNull();
    click.mockRestore();
  });
});

describe("chart numbers", () => {
  it("chooses round ticks", () => {
    expect(axisFor([3, 97, null]).ticks).toEqual([0, 20, 40, 60, 80, 100]);
    expect(axisFor([0.1, 0.3]).ticks).toEqual([0.1, 0.15, 0.2, 0.25, 0.3]);
    expect(axisFor([40, 50], true).min).toBe(0);
    expect(axisFor([-15, 50], true).min).toBeLessThan(0);
    expect(axisFor([]).ticks.length).toBeGreaterThan(1);
    const { min, max } = axisFor([5, 5]);
    expect(min).toBeLessThan(5);
    expect(max).toBeGreaterThan(5);
  });

  it("formats numbers", () => {
    expect(formatNumber(1234.5678)).toBe("1,234.57");
    expect(formatNumber(2024, false)).toBe("2024");
    expect(formatNumber(0.00001)).toBe("1.000e-5");
    expect(formatNumber(Number.NaN)).toBe("NaN");
    expect(formatTick(25_000)).toBe("25K");
    expect(formatTick(500)).toBe("500");
  });
});
