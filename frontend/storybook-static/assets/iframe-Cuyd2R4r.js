const __vite__mapDeps = (
  i,
  m = __vite__mapDeps,
  d = m.f ||
    (m.f = [
      "./App.stories-DgvSvHrB.js",
      "./index-CleY8y_P.js",
      "./_commonjsHelpers-Cpj98o6Y.js",
      "./decorators-BGJPQwd5.js",
      "./entry-preview-BbdfW9fH.js",
      "./react-18-zBhv8yiv.js",
      "./entry-preview-docs-DSyEWaA6.js",
      "./_getPrototype-CKeWtou7.js",
      "./index-DrFu-skq.js",
      "./preview-FHoZfaOb.js",
      "./preview-BcxrGG1y.js",
      "./preview-BAz7FMXc.js",
      "./preview-_0szGVMb.js",
      "./preview-GWuD73zX.js",
      "./index-Cu4lwwaE.js",
      "./preview-B-r_xqRg.js",
      "./preview-1ImjnGE1.css",
    ]),
) => i.map((i) => d[i]);
import "../sb-preview/runtime.js";
(function () {
  const c = document.createElement("link").relList;
  if (c && c.supports && c.supports("modulepreload")) return;
  for (const e of document.querySelectorAll('link[rel="modulepreload"]')) u(e);
  new MutationObserver((e) => {
    for (const t of e)
      if (t.type === "childList")
        for (const i of t.addedNodes)
          i.tagName === "LINK" && i.rel === "modulepreload" && u(i);
  }).observe(document, { childList: !0, subtree: !0 });
  function l(e) {
    const t = {};
    return (
      e.integrity && (t.integrity = e.integrity),
      e.referrerPolicy && (t.referrerPolicy = e.referrerPolicy),
      e.crossOrigin === "use-credentials"
        ? (t.credentials = "include")
        : e.crossOrigin === "anonymous"
          ? (t.credentials = "omit")
          : (t.credentials = "same-origin"),
      t
    );
  }
  function u(e) {
    if (e.ep) return;
    e.ep = !0;
    const t = l(e);
    fetch(e.href, t);
  }
})();
const R = "modulepreload",
  w = function (s, c) {
    return new URL(s, c).href;
  },
  f = {},
  o = function (c, l, u) {
    let e = Promise.resolve();
    if (l && l.length > 0) {
      const i = document.getElementsByTagName("link"),
        r = document.querySelector("meta[property=csp-nonce]"),
        E =
          (r == null ? void 0 : r.nonce) ||
          (r == null ? void 0 : r.getAttribute("nonce"));
      e = Promise.allSettled(
        l.map((n) => {
          if (((n = w(n, u)), n in f)) return;
          f[n] = !0;
          const a = n.endsWith(".css"),
            p = a ? '[rel="stylesheet"]' : "";
          if (!!u)
            for (let O = i.length - 1; O >= 0; O--) {
              const m = i[O];
              if (m.href === n && (!a || m.rel === "stylesheet")) return;
            }
          else if (document.querySelector(`link[href="${n}"]${p}`)) return;
          const _ = document.createElement("link");
          if (
            ((_.rel = a ? "stylesheet" : R),
            a || (_.as = "script"),
            (_.crossOrigin = ""),
            (_.href = n),
            E && _.setAttribute("nonce", E),
            document.head.appendChild(_),
            a)
          )
            return new Promise((O, m) => {
              (_.addEventListener("load", O),
                _.addEventListener("error", () =>
                  m(new Error(`Unable to preload CSS for ${n}`)),
                ));
            });
        }),
      );
    }
    function t(i) {
      const r = new Event("vite:preloadError", { cancelable: !0 });
      if (((r.payload = i), window.dispatchEvent(r), !r.defaultPrevented))
        throw i;
    }
    return e.then((i) => {
      for (const r of i || []) r.status === "rejected" && t(r.reason);
      return c().catch(t);
    });
  },
  { createBrowserChannel: P } = __STORYBOOK_MODULE_CHANNELS__,
  { addons: T } = __STORYBOOK_MODULE_PREVIEW_API__,
  d = P({ page: "preview" });
T.setChannel(d);
window.__STORYBOOK_ADDONS_CHANNEL__ = d;
window.CONFIG_TYPE === "DEVELOPMENT" &&
  (window.__STORYBOOK_SERVER_CHANNEL__ = d);
const S = {
  "./src/App.stories.tsx": async () =>
    o(
      () => import("./App.stories-DgvSvHrB.js"),
      __vite__mapDeps([0, 1, 2, 3]),
      import.meta.url,
    ),
};
async function L(s) {
  return S[s]();
}
const {
    composeConfigs: h,
    PreviewWeb: I,
    ClientApi: v,
  } = __STORYBOOK_MODULE_PREVIEW_API__,
  A = async () => {
    const s = await Promise.all([
      o(
        () => import("./entry-preview-BbdfW9fH.js"),
        __vite__mapDeps([4, 1, 2, 5]),
        import.meta.url,
      ),
      o(
        () => import("./entry-preview-docs-DSyEWaA6.js"),
        __vite__mapDeps([6, 7, 2, 8, 1]),
        import.meta.url,
      ),
      o(() => import("./preview-gYLwYNAA.js"), [], import.meta.url),
      o(
        () => import("./preview-FHoZfaOb.js"),
        __vite__mapDeps([9, 8]),
        import.meta.url,
      ),
      o(
        () => import("./preview-BcxrGG1y.js"),
        __vite__mapDeps([10, 8]),
        import.meta.url,
      ),
      o(() => import("./preview-BJKiUloN.js"), [], import.meta.url),
      o(
        () => import("./preview-BAz7FMXc.js"),
        __vite__mapDeps([11, 8]),
        import.meta.url,
      ),
      o(() => import("./preview-Cv3rAi2i.js"), [], import.meta.url),
      o(
        () => import("./preview-_0szGVMb.js"),
        __vite__mapDeps([12, 2]),
        import.meta.url,
      ),
      o(
        () => import("./preview-GWuD73zX.js"),
        __vite__mapDeps([13, 14]),
        import.meta.url,
      ),
      o(
        () => import("./preview-B-r_xqRg.js"),
        __vite__mapDeps([15, 3, 16]),
        import.meta.url,
      ),
    ]);
    return h(s);
  };
window.__STORYBOOK_PREVIEW__ = window.__STORYBOOK_PREVIEW__ || new I();
window.__STORYBOOK_STORY_STORE__ =
  window.__STORYBOOK_STORY_STORE__ || window.__STORYBOOK_PREVIEW__.storyStore;
window.__STORYBOOK_CLIENT_API__ =
  window.__STORYBOOK_CLIENT_API__ ||
  new v({ storyStore: window.__STORYBOOK_PREVIEW__.storyStore });
window.__STORYBOOK_PREVIEW__.initialize({
  importFn: L,
  getProjectAnnotations: A,
});
export { o as _ };
