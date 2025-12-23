const __vite__mapDeps = (
  i,
  m = __vite__mapDeps,
  d = m.f ||
    (m.f = [
      "./DocsRenderer-NNNQARDV-Bndewlzs.js",
      "./iframe-Cuyd2R4r.js",
      "./index-CleY8y_P.js",
      "./_commonjsHelpers-Cpj98o6Y.js",
      "./react-18-zBhv8yiv.js",
      "./index-Cu4lwwaE.js",
      "./_getPrototype-CKeWtou7.js",
      "./index-DrFu-skq.js",
    ]),
) => i.map((i) => d[i]);
import { _ as t } from "./iframe-Cuyd2R4r.js";
import "../sb-preview/runtime.js";
var _ = {
  docs: {
    renderer: async () => {
      let { DocsRenderer: r } = await t(
        () => import("./DocsRenderer-NNNQARDV-Bndewlzs.js").then((e) => e.D),
        __vite__mapDeps([0, 1, 2, 3, 4, 5, 6, 7]),
        import.meta.url,
      );
      return new r();
    },
  },
};
export { _ as parameters };
