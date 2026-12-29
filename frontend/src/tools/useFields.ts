/**
 * Fields of the layers that a tool's settings refer to.
 *
 * @module
 */

import { useEffect, useRef, useState } from "preact/hooks";

import { type LayerMetadata, listFields } from "../api";
import type { FieldsByLayer } from "./form";

/** A layer and the version of its data. */
type LayerKey = { id: string; key: string };

/**
 * Load the fields of layers, again when their data changes.
 *
 * @param layers - Vector layers and tables; others are ignored.
 * @returns The fields by layer id: missing while loading, `null` on errors.
 */
export function useFields(layers: LayerMetadata[]): FieldsByLayer {
  // By id and version, so that a changed layer is loaded again.
  const [loaded, setLoaded] = useState<FieldsByLayer>({});
  const askedRef = useRef(new Set<string>());

  const keys: LayerKey[] = layers
    .filter((l) => l.provider !== "cog")
    .map((l) => ({ id: l.id, key: `${l.id}:${l.data_version}` }));
  const wanted = JSON.stringify(keys);

  useEffect(() => {
    for (const { id, key } of JSON.parse(wanted) as LayerKey[]) {
      if (askedRef.current.has(key)) {
        continue;
      }
      askedRef.current.add(key);
      listFields(id)
        .then((fields) => setLoaded((cur) => ({ ...cur, [key]: fields })))
        .catch(() => setLoaded((cur) => ({ ...cur, [key]: null })));
    }
  }, [wanted]);

  return Object.fromEntries(keys.map(({ id, key }) => [id, loaded[key]]));
}
