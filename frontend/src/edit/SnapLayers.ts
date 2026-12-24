/** The stored geometries of the other layers, to snap to. */
import Feature from "ol/Feature";
import VectorSource from "ol/source/Vector";

import type { EditGeometry, LayerMetadata, StoredFeature } from "../api";
import { FeatureLoader } from "./FeatureLoader";
import { toOl } from "./overlay";
import type { Box } from "./topology";

type Entry = { loader: FeatureLoader; source: VectorSource; version: number };

/** Loads and searches the layers that the pointer can snap to. */
export class SnapLayers {
  private readonly entries = new Map<string, Entry>();

  /** @param onChange - Called when a layer was loaded or failed to load. */
  constructor(private readonly onChange: () => void) {}

  /** Ids of the layers with too many features in view. */
  get tooMany(): string[] {
    return [...this.entries]
      .filter(([, { loader }]) => loader.status === "tooMany")
      .map(([id]) => id);
  }

  /** Use exactly these layers. */
  sync(layers: LayerMetadata[]): void {
    const wanted = new Set(layers.map((layer) => layer.id));
    for (const [id, { loader }] of this.entries) {
      if (wanted.has(id)) continue;
      loader.reset();
      this.entries.delete(id);
    }
    for (const { id, data_version: version } of layers) {
      const entry = this.entries.get(id);
      if (!entry) {
        const source = new VectorSource();
        const loader = new FeatureLoader(id, (features) => {
          if (features) this.fill(source, features);
          this.onChange();
        });
        this.entries.set(id, { loader, source, version });
      } else if (entry.version !== version) {
        entry.version = version;
        entry.loader.reset();
      }
    }
  }

  /** Load the features in view. */
  load(view: Box): void {
    for (const { loader } of this.entries.values()) void loader.load(view);
  }

  /** Geometries of a layer that touch a box. */
  near(id: string, box: Box): EditGeometry[] {
    const source = this.entries.get(id)?.source;
    if (!source) return [];
    return source
      .getFeaturesInExtent(box)
      .map((feature) => feature.get("stored") as EditGeometry);
  }

  /** Ids of the layers in use. */
  ids(): string[] {
    return [...this.entries.keys()];
  }

  private fill(source: VectorSource, features: StoredFeature[]): void {
    source.clear(true);
    source.addFeatures(
      features.map(
        ({ geometry }) =>
          new Feature({ geometry: toOl(geometry), stored: geometry }),
      ),
    );
  }
}
