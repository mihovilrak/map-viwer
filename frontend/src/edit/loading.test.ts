import { beforeEach, describe, expect, it, vi } from "vitest";

import * as api from "../api";
import type { FeaturePage, StoredFeature } from "../api";
import { pointLayer, vectorLayer } from "../test/mocks";
import { FeatureLoader } from "./FeatureLoader";
import { SnapLayers } from "./SnapLayers";
import type { Box } from "./topology";

vi.mock("../api", async (original) => ({
  ...(await original<typeof api>()),
  queryFeatures: vi.fn(),
}));
const query = vi.mocked(api.queryFeatures);

const VIEW: Box = [0, 0, 100, 100];
const TOO_MANY: FeaturePage = { features: [], truncated: true };
const point = (fid: number, x: number, y: number): StoredFeature => ({
  fid,
  hash: `h${fid}`,
  geometry: { type: "Point", coordinates: [x, y] },
});
const page = (...features: StoredFeature[]): FeaturePage => ({
  features,
  truncated: false,
});
const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

beforeEach(() => query.mockReset());

describe("FeatureLoader", () => {
  it("loads more than the view, and not again for a short move", async () => {
    query.mockResolvedValue(page(point(1, 5, 5)));
    const onChange = vi.fn();
    const loader = new FeatureLoader("a", onChange);
    await loader.load(VIEW);
    expect(query).toHaveBeenCalledWith("a", { bbox: [-25, -25, 125, 125] });
    expect(loader.status).toBe("ready");
    await loader.load([10, 10, 110, 110]);
    expect(query).toHaveBeenCalledTimes(1);
    await loader.load([50, 50, 150, 150]);
    expect(query).toHaveBeenCalledTimes(2);
  });

  it("tries the view alone before giving up", async () => {
    query.mockResolvedValueOnce(TOO_MANY).mockResolvedValueOnce(page());
    const loader = new FeatureLoader("a", vi.fn());
    await loader.load(VIEW);
    expect(query).toHaveBeenLastCalledWith("a", { bbox: VIEW });
    expect(loader.status).toBe("ready");
  });

  it("reports too many features", async () => {
    query.mockResolvedValue(TOO_MANY);
    const onChange = vi.fn();
    const loader = new FeatureLoader("a", onChange);
    await loader.load(VIEW);
    expect(loader.status).toBe("tooMany");
    expect(onChange).toHaveBeenLastCalledWith([]);
  });

  it("ignores an answer that a newer request replaced", async () => {
    let answer: (value: FeaturePage) => void = () => {};
    query
      .mockImplementationOnce(() => new Promise((done) => (answer = done)))
      .mockResolvedValue(page(point(2, 0, 0)));
    const onChange = vi.fn();
    const loader = new FeatureLoader("a", onChange);
    const first = loader.load(VIEW);
    await loader.load([500, 500, 600, 600]);
    answer(page(point(1, 0, 0)));
    await first;
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(onChange.mock.calls[0]?.[0][0].fid).toBe(2);
  });

  it("keeps the reason of a failure, and can load again", async () => {
    query.mockRejectedValueOnce(new Error("offline"));
    const loader = new FeatureLoader("a", vi.fn());
    await loader.load(VIEW);
    expect(loader.status).toBe("error");
    expect(loader.error).not.toBe("");
    query.mockResolvedValue(page());
    await loader.load(VIEW);
    expect(loader.status).toBe("ready");
  });
});

describe("SnapLayers", () => {
  it("finds the geometries near a place, per layer", async () => {
    query.mockImplementation((id) =>
      Promise.resolve(id === "v1" ? page(point(1, 5, 5)) : TOO_MANY),
    );
    const layers = new SnapLayers(vi.fn());
    layers.sync([vectorLayer, pointLayer]);
    layers.load(VIEW);
    await settle();
    expect(layers.near("v1", [0, 0, 10, 10])).toHaveLength(1);
    expect(layers.near("v1", [20, 20, 30, 30])).toHaveLength(0);
    expect(layers.near("unknown", VIEW)).toEqual([]);
    expect(layers.tooMany).toEqual([pointLayer.id]);
  });

  it("drops hidden layers and reloads changed ones", async () => {
    query.mockResolvedValue(page());
    const layers = new SnapLayers(vi.fn());
    layers.sync([vectorLayer, pointLayer]);
    layers.load(VIEW);
    await settle();
    layers.sync([
      { ...vectorLayer, data_version: vectorLayer.data_version + 1 },
    ]);
    expect(layers.ids()).toEqual([vectorLayer.id]);
    query.mockClear();
    layers.load(VIEW);
    await settle();
    expect(query).toHaveBeenCalledTimes(1);
  });
});
