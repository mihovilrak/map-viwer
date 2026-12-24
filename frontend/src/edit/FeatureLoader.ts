/** Loads the stored geometries of one layer for the part of the map in view. */
import {
  type BBox,
  type StoredFeature,
  errorMessage,
  queryFeatures,
} from "../api";
import type { Box } from "./topology";

/** How far loading is. `tooMany` asks the user to zoom in. */
export type LoadStatus = "loading" | "ready" | "tooMany" | "error";

/** Share of the view that is loaded around it, so short moves need no request. */
const PADDING = 0.25;

const covers = (outer: Box, inner: Box): boolean =>
  outer[0] <= inner[0] &&
  outer[1] <= inner[1] &&
  outer[2] >= inner[2] &&
  outer[3] >= inner[3];

function padded(box: Box): Box {
  const dx = (box[2] - box[0]) * PADDING;
  const dy = (box[3] - box[1]) * PADDING;
  return [box[0] - dx, box[1] - dy, box[2] + dx, box[3] + dy];
}

/** Keeps the features of one layer in step with the view. */
export class FeatureLoader {
  /** Result of the last request. */
  status: LoadStatus = "loading";
  /** Why loading failed. */
  error = "";

  private loaded: Box | null = null;
  private request = 0;

  /**
   * @param layerId - Layer to load.
   * @param onChange - Called with the features, or with an empty list when
   *   there are too many. `null` means that only the status changed.
   */
  constructor(
    readonly layerId: string,
    private readonly onChange: (features: StoredFeature[] | null) => void,
  ) {}

  /** Forget what is loaded, and ignore a request that is under way. */
  reset(): void {
    this.request += 1;
    this.loaded = null;
  }

  /** Load the features in a box, unless they are loaded already. */
  async load(view: Box): Promise<void> {
    if (this.loaded && covers(this.loaded, view)) return;
    this.reset();
    const request = this.request;
    if (this.status !== "loading") {
      this.status = "loading";
      this.onChange(null);
    }
    try {
      for (const box of [padded(view), view]) {
        const page = await queryFeatures(this.layerId, { bbox: box as BBox });
        if (request !== this.request) return;
        if (page.truncated) continue;
        this.loaded = box;
        this.status = "ready";
        this.onChange(page.features);
        return;
      }
      this.status = "tooMany";
      this.onChange([]);
    } catch (err) {
      if (request !== this.request) return;
      this.status = "error";
      this.error = errorMessage(err);
      this.onChange(null);
    }
  }
}
