var Dt = Object.defineProperty;
var Ue = (e) => {
  throw TypeError(e);
};
var Ot = (e, t, r) =>
  t in e
    ? Dt(e, t, { enumerable: !0, configurable: !0, writable: !0, value: r })
    : (e[t] = r);
var g = (e, t, r) => Ot(e, typeof t != "symbol" ? t + "" : t, r),
  ve = (e, t, r) => t.has(e) || Ue("Cannot " + r);
var p = (e, t, r) => (
    ve(e, t, "read from private field"),
    r ? r.call(e) : t.get(e)
  ),
  L = (e, t, r) =>
    t.has(e)
      ? Ue("Cannot add the same private member more than once")
      : t instanceof WeakSet
        ? t.add(e)
        : t.set(e, r),
  O = (e, t, r, s) => (
    ve(e, t, "write to private field"),
    s ? s.call(e, r) : t.set(e, r),
    r
  ),
  v = (e, t, r) => (ve(e, t, "access private method"), r);
import {
  i as M,
  d,
  E as Pe,
  L as jt,
  t as fe,
  g as A,
  I as $e,
  k as Ht,
  c as Nt,
  R as Ut,
} from "./decorators-BGJPQwd5.js";
function $t(e, t) {
  const r = e.emit;
  if (r._isPiped) return;
  const s = function (n, ...i) {
    return (t.emit(n, ...i), r.call(this, n, ...i));
  };
  ((s._isPiped = !0), (e.emit = s));
}
function Bt(e) {
  const t = [...e];
  return (Object.freeze(t), t);
}
class Gt {
  constructor() {
    g(this, "subscriptions", []);
  }
  dispose() {
    let t;
    for (; (t = this.subscriptions.shift()); ) t();
  }
}
class Ft {
  constructor(t) {
    g(this, "handlers");
    ((this.initialHandlers = t), (this.handlers = [...t]));
  }
  prepend(t) {
    this.handlers.unshift(...t);
  }
  reset(t) {
    this.handlers = t.length > 0 ? [...t] : [...this.initialHandlers];
  }
  currentHandlers() {
    return this.handlers;
  }
}
class Xt extends Gt {
  constructor(...r) {
    super();
    g(this, "handlersController");
    g(this, "emitter");
    g(this, "publicEmitter");
    g(this, "events");
    (M(
      this.validateHandlers(r),
      d.formatMessage(
        "Failed to apply given request handlers: invalid input. Did you forget to spread the request handlers Array?",
      ),
    ),
      (this.handlersController = new Ft(r)),
      (this.emitter = new Pe()),
      (this.publicEmitter = new Pe()),
      $t(this.emitter, this.publicEmitter),
      (this.events = this.createLifeCycleEvents()),
      this.subscriptions.push(() => {
        (this.emitter.removeAllListeners(),
          this.publicEmitter.removeAllListeners());
      }));
  }
  validateHandlers(r) {
    return r.every((s) => !Array.isArray(s));
  }
  use(...r) {
    (M(
      this.validateHandlers(r),
      d.formatMessage(
        'Failed to call "use()" with the given request handlers: invalid input. Did you forget to spread the array of request handlers?',
      ),
    ),
      this.handlersController.prepend(r));
  }
  restoreHandlers() {
    this.handlersController.currentHandlers().forEach((r) => {
      "isUsed" in r && (r.isUsed = !1);
    });
  }
  resetHandlers(...r) {
    this.handlersController.reset(r);
  }
  listHandlers() {
    return Bt(this.handlersController.currentHandlers());
  }
  createLifeCycleEvents() {
    return {
      on: (...r) => this.publicEmitter.on(...r),
      removeListener: (...r) => this.publicEmitter.removeListener(...r),
      removeAllListeners: (...r) => this.publicEmitter.removeAllListeners(...r),
    };
  }
}
function Be(e) {
  return globalThis[e] || void 0;
}
function zt(e, t) {
  globalThis[e] = t;
}
function Vt(e) {
  delete globalThis[e];
}
var Kt = class {
  constructor(t) {
    ((this.symbol = t),
      (this.readyState = "INACTIVE"),
      (this.emitter = new Pe()),
      (this.subscriptions = []),
      (this.logger = new jt(t.description)),
      this.emitter.setMaxListeners(0),
      this.logger.info("constructing the interceptor..."));
  }
  checkEnvironment() {
    return !0;
  }
  apply() {
    const t = this.logger.extend("apply");
    if (
      (t.info("applying the interceptor..."), this.readyState === "APPLIED")
    ) {
      t.info("intercepted already applied!");
      return;
    }
    if (!this.checkEnvironment()) {
      t.info("the interceptor cannot be applied in this environment!");
      return;
    }
    this.readyState = "APPLYING";
    const s = this.getInstance();
    if (s) {
      (t.info("found a running instance, reusing..."),
        (this.on = (o, n) => (
          t.info('proxying the "%s" listener', o),
          s.emitter.addListener(o, n),
          this.subscriptions.push(() => {
            (s.emitter.removeListener(o, n),
              t.info('removed proxied "%s" listener!', o));
          }),
          this
        )),
        (this.readyState = "APPLIED"));
      return;
    }
    (t.info("no running instance found, setting up a new instance..."),
      this.setup(),
      this.setInstance(),
      (this.readyState = "APPLIED"));
  }
  setup() {}
  on(t, r) {
    const s = this.logger.extend("on");
    return this.readyState === "DISPOSING" || this.readyState === "DISPOSED"
      ? (s.info("cannot listen to events, already disposed!"), this)
      : (s.info('adding "%s" event listener:', t, r),
        this.emitter.on(t, r),
        this);
  }
  once(t, r) {
    return (this.emitter.once(t, r), this);
  }
  off(t, r) {
    return (this.emitter.off(t, r), this);
  }
  removeAllListeners(t) {
    return (this.emitter.removeAllListeners(t), this);
  }
  dispose() {
    const t = this.logger.extend("dispose");
    if (this.readyState === "DISPOSED") {
      t.info("cannot dispose, already disposed!");
      return;
    }
    if (
      (t.info("disposing the interceptor..."),
      (this.readyState = "DISPOSING"),
      !this.getInstance())
    ) {
      t.info("no interceptors running, skipping dispose...");
      return;
    }
    if (
      (this.clearInstance(),
      t.info("global symbol deleted:", Be(this.symbol)),
      this.subscriptions.length > 0)
    ) {
      t.info("disposing of %d subscriptions...", this.subscriptions.length);
      for (const r of this.subscriptions) r();
      ((this.subscriptions = []),
        t.info("disposed of all subscriptions!", this.subscriptions.length));
    }
    (this.emitter.removeAllListeners(),
      t.info("destroyed the listener!"),
      (this.readyState = "DISPOSED"));
  }
  getInstance() {
    var t;
    const r = Be(this.symbol);
    return (
      this.logger.info(
        "retrieved global instance:",
        (t = r == null ? void 0 : r.constructor) == null ? void 0 : t.name,
      ),
      r
    );
  }
  setInstance() {
    (zt(this.symbol, this),
      this.logger.info("set global instance!", this.symbol.description));
  }
  clearInstance() {
    (Vt(this.symbol),
      this.logger.info("cleared global instance!", this.symbol.description));
  }
};
function Yt() {
  return Math.random().toString(16).slice(2);
}
function Jt() {
  const e = (t, r) => {
    ((e.state = "pending"),
      (e.resolve = (s) => {
        if (e.state !== "pending") return;
        e.result = s;
        const o = (n) => ((e.state = "fulfilled"), n);
        return t(s instanceof Promise ? s : Promise.resolve(s).then(o));
      }),
      (e.reject = (s) => {
        if (e.state === "pending")
          return (
            queueMicrotask(() => {
              e.state = "rejected";
            }),
            r((e.rejectionReason = s))
          );
      }));
  };
  return e;
}
var q,
  B,
  oe,
  rt,
  Qt =
    ((rt = class extends Promise {
      constructor(r = null) {
        const s = Jt();
        super((o, n) => {
          (s(o, n), r == null || r(s.resolve, s.reject));
        });
        L(this, B);
        L(this, q);
        g(this, "resolve");
        g(this, "reject");
        (O(this, q, s),
          (this.resolve = p(this, q).resolve),
          (this.reject = p(this, q).reject));
      }
      get state() {
        return p(this, q).state;
      }
      get rejectionReason() {
        return p(this, q).rejectionReason;
      }
      then(r, s) {
        return v(this, B, oe).call(this, super.then(r, s));
      }
      catch(r) {
        return v(this, B, oe).call(this, super.catch(r));
      }
      finally(r) {
        return v(this, B, oe).call(this, super.finally(r));
      }
    }),
    (q = new WeakMap()),
    (B = new WeakSet()),
    (oe = function (r) {
      return Object.defineProperties(r, {
        resolve: { configurable: !0, value: this.resolve },
        reject: { configurable: !0, value: this.reject },
      });
    }),
    rt);
function Q(e) {
  return e != null && typeof e == "object" && !Array.isArray(e);
}
function pe(e) {
  return e instanceof Blob
    ? e.size
    : Q(e) && "byteLength" in e
      ? e.byteLength
      : new Blob([e]).size;
}
const Ge = 24;
function be(e) {
  return e.length <= Ge ? e : `${e.slice(0, Ge)}…`;
}
async function ge(e) {
  if (e instanceof Blob) {
    const t = await e.text();
    return `Blob(${be(t)})`;
  }
  if (Q(e)) {
    const t = new TextDecoder().decode(e);
    return `ArrayBuffer(${be(t)})`;
  }
  return be(e);
}
const _ = {
  system: "#3b82f6",
  outgoing: "#22c55e",
  incoming: "#ef4444",
  mocked: "#ff6a33",
};
function Zt(e) {
  const { client: t, server: r } = e;
  (er(t),
    t.addEventListener("message", (s) => {
      sr(s);
    }),
    t.addEventListener("close", (s) => {
      tr(s);
    }),
    t.socket.addEventListener("error", (s) => {
      rr(s);
    }),
    (t.send = new Proxy(t.send, {
      apply(s, o, n) {
        const [i] = n,
          l = new MessageEvent("message", { data: i });
        return (
          Object.defineProperties(l, {
            currentTarget: { enumerable: !0, writable: !1, value: t.socket },
            target: { enumerable: !0, writable: !1, value: t.socket },
          }),
          queueMicrotask(() => {
            or(l);
          }),
          Reflect.apply(s, o, n)
        );
      },
    })),
    r.addEventListener(
      "open",
      () => {
        r.addEventListener("message", (s) => {
          ir(s);
        });
      },
      { once: !0 },
    ),
    (r.send = new Proxy(r.send, {
      apply(s, o, n) {
        const [i] = n,
          l = new MessageEvent("message", { data: i });
        return (
          Object.defineProperties(l, {
            currentTarget: { enumerable: !0, writable: !1, value: r.socket },
            target: { enumerable: !0, writable: !1, value: r.socket },
          }),
          nr(l),
          Reflect.apply(s, o, n)
        );
      },
    })));
}
function er(e) {
  const t = fe(e.url);
  (console.groupCollapsed(
    d.formatMessage(`${A()} %c▶%c ${t}`),
    `color:${_.system}`,
    "color:inherit",
  ),
    console.log("Client:", e.socket),
    console.groupEnd());
}
function tr(e) {
  const t = e.target,
    r = fe(t.url);
  (console.groupCollapsed(
    d.formatMessage(`${A({ milliseconds: !0 })} %c■%c ${r}`),
    `color:${_.system}`,
    "color:inherit",
  ),
    console.log(e),
    console.groupEnd());
}
function rr(e) {
  const t = e.target,
    r = fe(t.url);
  (console.groupCollapsed(
    d.formatMessage(`${A({ milliseconds: !0 })} %c×%c ${r}`),
    `color:${_.system}`,
    "color:inherit",
  ),
    console.log(e),
    console.groupEnd());
}
async function sr(e) {
  const t = pe(e.data),
    r = await ge(e.data),
    s = e.defaultPrevented ? "⇡" : "⬆";
  (console.groupCollapsed(
    d.formatMessage(`${A({ milliseconds: !0 })} %c${s}%c ${r} %c${t}%c`),
    `color:${_.outgoing}`,
    "color:inherit",
    "color:gray;font-weight:normal",
    "color:inherit;font-weight:inherit",
  ),
    console.log(e),
    console.groupEnd());
}
async function nr(e) {
  const t = pe(e.data),
    r = await ge(e.data);
  (console.groupCollapsed(
    d.formatMessage(`${A({ milliseconds: !0 })} %c⬆%c ${r} %c${t}%c`),
    `color:${_.mocked}`,
    "color:inherit",
    "color:gray;font-weight:normal",
    "color:inherit;font-weight:inherit",
  ),
    console.log(e),
    console.groupEnd());
}
async function or(e) {
  const t = pe(e.data),
    r = await ge(e.data);
  (console.groupCollapsed(
    d.formatMessage(`${A({ milliseconds: !0 })} %c⬇%c ${r} %c${t}%c`),
    `color:${_.mocked}`,
    "color:inherit",
    "color:gray;font-weight:normal",
    "color:inherit;font-weight:inherit",
  ),
    console.log(e),
    console.groupEnd());
}
async function ir(e) {
  const t = pe(e.data),
    r = await ge(e.data),
    s = e.defaultPrevented ? "⇣" : "⬇";
  (console.groupCollapsed(
    d.formatMessage(`${A({ milliseconds: !0 })} %c${s}%c ${r} %c${t}%c`),
    `color:${_.incoming}`,
    "color:inherit",
    "color:gray;font-weight:normal",
    "color:inherit;font-weight:inherit",
  ),
    console.log(e),
    console.groupEnd());
}
async function ar(e) {
  try {
    return [
      null,
      await e().catch((t) => {
        throw t;
      }),
    ];
  } catch (t) {
    return [t, null];
  }
}
const lr = async ({
  request: e,
  requestId: t,
  handlers: r,
  resolutionContext: s,
}) => {
  let o = null,
    n = null;
  for (const i of r)
    if (
      ((n = await i.run({ request: e, requestId: t, resolutionContext: s })),
      n !== null && (o = i),
      n != null && n.response)
    )
      break;
  return o
    ? {
        handler: o,
        parsedResult: n == null ? void 0 : n.parsedResult,
        response: n == null ? void 0 : n.response,
      }
    : null;
};
function cr(e) {
  const t = new URL(e.url);
  return t.protocol === "file:" ||
    /(fonts\.googleapis\.com)/.test(t.hostname) ||
    /node_modules/.test(t.pathname) ||
    t.pathname.includes("@vite")
    ? !0
    : /\.(s?css|less|m?jsx?|m?tsx?|html|ttf|otf|woff|woff2|eot|gif|jpe?g|png|avif|webp|svg|mp4|webm|ogg|mov|mp3|wav|ogg|flac|aac|pdf|txt|csv|json|xml|md|zip|tar|gz|rar|7z)$/i.test(
        t.pathname,
      );
}
async function ht(e, t = "warn") {
  const r = new URL(e.url),
    s = fe(r) + r.search,
    o =
      e.method === "HEAD" || e.method === "GET" ? null : await e.clone().text(),
    i = `intercepted a request without a matching request handler:${`

  • ${e.method} ${s}

${
  o
    ? `  • Request body: ${o}

`
    : ""
}`}If you still wish to intercept this unhandled request, please create a request handler for it.
Read more: https://mswjs.io/docs/http/intercepting-requests`;
  function l(a) {
    switch (a) {
      case "error":
        throw (
          d.error("Error: %s", i),
          new $e(
            d.formatMessage(
              'Cannot bypass a request when using the "error" strategy for the "onUnhandledRequest" option.',
            ),
          )
        );
      case "warn": {
        d.warn("Warning: %s", i);
        break;
      }
      case "bypass":
        break;
      default:
        throw new $e(
          d.formatMessage(
            'Failed to react to an unhandled request: unknown strategy "%s". Please provide one of the supported strategies ("bypass", "warn", "error") or a custom callback function as the value of the "onUnhandledRequest" option.',
            a,
          ),
        );
    }
  }
  if (typeof t == "function") {
    t(e, { warning: l.bind(null, "warn"), error: l.bind(null, "error") });
    return;
  }
  cr(e) || l(t);
}
async function ur(e, t) {
  const r = Reflect.get(t, Ht);
  r && (await Nt.setCookie(r, e.url));
}
async function dt(e, t, r, s, o, n) {
  var u, h, f, w, He, Ne;
  if (
    (o.emit("request:start", { request: e, requestId: t }),
    (u = e.headers.get("accept")) != null && u.includes("msw/passthrough"))
  ) {
    (o.emit("request:end", { request: e, requestId: t }),
      (h = n == null ? void 0 : n.onPassthroughResponse) == null ||
        h.call(n, e));
    return;
  }
  const [i, l] = await ar(() =>
    lr({
      request: e,
      requestId: t,
      handlers: r,
      resolutionContext: n == null ? void 0 : n.resolutionContext,
    }),
  );
  if (i)
    throw (
      o.emit("unhandledException", { error: i, request: e, requestId: t }),
      i
    );
  if (!l) {
    (await ht(e, s.onUnhandledRequest),
      o.emit("request:unhandled", { request: e, requestId: t }),
      o.emit("request:end", { request: e, requestId: t }),
      (f = n == null ? void 0 : n.onPassthroughResponse) == null ||
        f.call(n, e));
    return;
  }
  const { response: a } = l;
  if (!a) {
    (o.emit("request:end", { request: e, requestId: t }),
      (w = n == null ? void 0 : n.onPassthroughResponse) == null ||
        w.call(n, e));
    return;
  }
  if (a.status === 302 && a.headers.get("x-msw-intention") === "passthrough") {
    (o.emit("request:end", { request: e, requestId: t }),
      (He = n == null ? void 0 : n.onPassthroughResponse) == null ||
        He.call(n, e));
    return;
  }
  (await ur(e, a), o.emit("request:match", { request: e, requestId: t }));
  const c = l;
  return (
    (Ne = n == null ? void 0 : n.onMockedResponse) == null || Ne.call(n, a, c),
    o.emit("request:end", { request: e, requestId: t }),
    a
  );
}
function ft(e, t) {
  return Object.entries(t).reduce(
    (r, [s, o]) => {
      const n = r[s];
      return Array.isArray(n) && Array.isArray(o)
        ? ((r[s] = n.concat(o)), r)
        : Q(n) && Q(o)
          ? ((r[s] = ft(n, o)), r)
          : ((r[s] = o), r);
    },
    Object.assign({}, e),
  );
}
function hr(e) {
  return {
    status: e.status,
    statusText: e.statusText,
    headers: Object.fromEntries(e.headers.entries()),
  };
}
function Ae(e) {
  return (t) =>
    t != null && typeof t == "object" && "__kind" in t && t.__kind === e;
}
async function dr(e, t, ...r) {
  const s = e.listeners(t);
  if (s.length !== 0) for (const o of s) await o.apply(e, r);
}
function fr(e) {
  const t = Object.getOwnPropertyDescriptor(globalThis, e);
  return typeof t > "u" ||
    (typeof t.get == "function" && typeof t.get() > "u") ||
    (typeof t.get > "u" && t.value == null)
    ? !1
    : typeof t.set > "u" && !t.configurable
      ? (console.error(
          `[MSW] Failed to apply interceptor: the global \`${e}\` property is non-configurable. This is likely an issue with your environment. If you are using a framework, please open an issue about this in their repository.`,
        ),
        !1)
      : !0;
}
function y(e, t) {
  return (
    Object.defineProperties(t, {
      target: { value: e, enumerable: !0, writable: !0 },
      currentTarget: { value: e, enumerable: !0, writable: !0 },
    }),
    t
  );
}
var U = Symbol("kCancelable"),
  k = Symbol("kDefaultPrevented"),
  _e = class extends MessageEvent {
    constructor(e, t) {
      (super(e, t), (this[U] = !!t.cancelable), (this[k] = !1));
    }
    get cancelable() {
      return this[U];
    }
    set cancelable(e) {
      this[U] = e;
    }
    get defaultPrevented() {
      return this[k];
    }
    set defaultPrevented(e) {
      this[k] = e;
    }
    preventDefault() {
      this.cancelable && !this[k] && (this[k] = !0);
    }
  },
  me = class extends Event {
    constructor(e, t = {}) {
      (super(e, t),
        (this.code = t.code === void 0 ? 0 : t.code),
        (this.reason = t.reason === void 0 ? "" : t.reason),
        (this.wasClean = t.wasClean === void 0 ? !1 : t.wasClean));
    }
  },
  Fe = class extends me {
    constructor(e, t = {}) {
      (super(e, t), (this[U] = !!t.cancelable), (this[k] = !1));
    }
    get cancelable() {
      return this[U];
    }
    set cancelable(e) {
      this[U] = e;
    }
    get defaultPrevented() {
      return this[k];
    }
    set defaultPrevented(e) {
      this[k] = e;
    }
    preventDefault() {
      this.cancelable && !this[k] && (this[k] = !0);
    }
  },
  X = Symbol("kEmitter"),
  re = Symbol("kBoundListener"),
  pr = class {
    constructor(e, t) {
      ((this.socket = e),
        (this.transport = t),
        (this.id = Yt()),
        (this.url = new URL(e.url)),
        (this[X] = new EventTarget()),
        this.transport.addEventListener("outgoing", (r) => {
          const s = y(
            this.socket,
            new _e("message", {
              data: r.data,
              origin: r.origin,
              cancelable: !0,
            }),
          );
          (this[X].dispatchEvent(s), s.defaultPrevented && r.preventDefault());
        }),
        this.transport.addEventListener("close", (r) => {
          this[X].dispatchEvent(y(this.socket, new me("close", r)));
        }));
    }
    addEventListener(e, t, r) {
      if (!Reflect.has(t, re)) {
        const s = t.bind(this.socket);
        Object.defineProperty(t, re, {
          value: s,
          enumerable: !1,
          configurable: !1,
        });
      }
      this[X].addEventListener(e, Reflect.get(t, re), r);
    }
    removeEventListener(e, t, r) {
      this[X].removeEventListener(e, Reflect.get(t, re), r);
    }
    send(e) {
      this.transport.send(e);
    }
    close(e, t) {
      this.transport.close(e, t);
    }
  },
  Xe = "InvalidAccessError: close code out of user configurable range",
  he = Symbol("kPassthroughPromise"),
  pt = Symbol("kOnSend"),
  Z = Symbol("kClose"),
  ee = class extends EventTarget {
    constructor(e, t) {
      (super(),
        (this.CONNECTING = 0),
        (this.OPEN = 1),
        (this.CLOSING = 2),
        (this.CLOSED = 3),
        (this._onopen = null),
        (this._onmessage = null),
        (this._onerror = null),
        (this._onclose = null),
        (this.url = e.toString()),
        (this.protocol = ""),
        (this.extensions = ""),
        (this.binaryType = "blob"),
        (this.readyState = this.CONNECTING),
        (this.bufferedAmount = 0),
        (this[he] = new Qt()),
        queueMicrotask(async () => {
          (await this[he]) ||
            ((this.protocol =
              typeof t == "string"
                ? t
                : Array.isArray(t) && t.length > 0
                  ? t[0]
                  : ""),
            this.readyState === this.CONNECTING &&
              ((this.readyState = this.OPEN),
              this.dispatchEvent(y(this, new Event("open")))));
        }));
    }
    set onopen(e) {
      (this.removeEventListener("open", this._onopen),
        (this._onopen = e),
        e !== null && this.addEventListener("open", e));
    }
    get onopen() {
      return this._onopen;
    }
    set onmessage(e) {
      (this.removeEventListener("message", this._onmessage),
        (this._onmessage = e),
        e !== null && this.addEventListener("message", e));
    }
    get onmessage() {
      return this._onmessage;
    }
    set onerror(e) {
      (this.removeEventListener("error", this._onerror),
        (this._onerror = e),
        e !== null && this.addEventListener("error", e));
    }
    get onerror() {
      return this._onerror;
    }
    set onclose(e) {
      (this.removeEventListener("close", this._onclose),
        (this._onclose = e),
        e !== null && this.addEventListener("close", e));
    }
    get onclose() {
      return this._onclose;
    }
    send(e) {
      if (this.readyState === this.CONNECTING)
        throw (this.close(), new DOMException("InvalidStateError"));
      this.readyState === this.CLOSING ||
        this.readyState === this.CLOSED ||
        ((this.bufferedAmount += gr(e)),
        queueMicrotask(() => {
          var t;
          ((this.bufferedAmount = 0),
            (t = this[pt]) == null || t.call(this, e));
        }));
    }
    close(e = 1e3, t) {
      (M(e, Xe), M(e === 1e3 || (e >= 3e3 && e <= 4999), Xe), this[Z](e, t));
    }
    [Z](e = 1e3, t, r = !0) {
      this.readyState === this.CLOSING ||
        this.readyState === this.CLOSED ||
        ((this.readyState = this.CLOSING),
        queueMicrotask(() => {
          ((this.readyState = this.CLOSED),
            this.dispatchEvent(
              y(this, new me("close", { code: e, reason: t, wasClean: r })),
            ),
            (this._onopen = null),
            (this._onmessage = null),
            (this._onerror = null),
            (this._onclose = null));
        }));
    }
    addEventListener(e, t, r) {
      return super.addEventListener(e, t, r);
    }
    removeEventListener(e, t, r) {
      return super.removeEventListener(e, t, r);
    }
  };
ee.CONNECTING = 0;
ee.OPEN = 1;
ee.CLOSING = 2;
ee.CLOSED = 3;
function gr(e) {
  return typeof e == "string"
    ? e.length
    : e instanceof Blob
      ? e.size
      : e.byteLength;
}
var C = Symbol("kEmitter"),
  se = Symbol("kBoundListener"),
  we = Symbol("kSend"),
  mr = class {
    constructor(e, t, r) {
      ((this.client = e),
        (this.transport = t),
        (this.createConnection = r),
        (this[C] = new EventTarget()),
        (this.mockCloseController = new AbortController()),
        (this.realCloseController = new AbortController()),
        this.transport.addEventListener("outgoing", (s) => {
          typeof this.realWebSocket > "u" ||
            queueMicrotask(() => {
              s.defaultPrevented || this[we](s.data);
            });
        }),
        this.transport.addEventListener(
          "incoming",
          this.handleIncomingMessage.bind(this),
        ));
    }
    get socket() {
      return (
        M(
          this.realWebSocket,
          'Cannot access "socket" on the original WebSocket server object: the connection is not open. Did you forget to call `server.connect()`?',
        ),
        this.realWebSocket
      );
    }
    connect() {
      M(
        !this.realWebSocket || this.realWebSocket.readyState !== WebSocket.OPEN,
        'Failed to call "connect()" on the original WebSocket instance: the connection already open',
      );
      const e = this.createConnection();
      ((e.binaryType = this.client.binaryType),
        e.addEventListener(
          "open",
          (t) => {
            this[C].dispatchEvent(y(this.realWebSocket, new Event("open", t)));
          },
          { once: !0 },
        ),
        e.addEventListener("message", (t) => {
          this.transport.dispatchEvent(
            y(
              this.realWebSocket,
              new MessageEvent("incoming", { data: t.data, origin: t.origin }),
            ),
          );
        }),
        this.client.addEventListener(
          "close",
          (t) => {
            this.handleMockClose(t);
          },
          { signal: this.mockCloseController.signal },
        ),
        e.addEventListener(
          "close",
          (t) => {
            this.handleRealClose(t);
          },
          { signal: this.realCloseController.signal },
        ),
        e.addEventListener("error", () => {
          const t = y(e, new Event("error", { cancelable: !0 }));
          (this[C].dispatchEvent(t),
            t.defaultPrevented ||
              this.client.dispatchEvent(y(this.client, new Event("error"))));
        }),
        (this.realWebSocket = e));
    }
    addEventListener(e, t, r) {
      if (!Reflect.has(t, se)) {
        const s = t.bind(this.client);
        Object.defineProperty(t, se, { value: s, enumerable: !1 });
      }
      this[C].addEventListener(e, Reflect.get(t, se), r);
    }
    removeEventListener(e, t, r) {
      this[C].removeEventListener(e, Reflect.get(t, se), r);
    }
    send(e) {
      this[we](e);
    }
    [we](e) {
      const { realWebSocket: t } = this;
      if (
        (M(
          t,
          'Failed to call "server.send()" for "%s": the connection is not open. Did you forget to call "server.connect()"?',
          this.client.url,
        ),
        !(
          t.readyState === WebSocket.CLOSING ||
          t.readyState === WebSocket.CLOSED
        ))
      ) {
        if (t.readyState === WebSocket.CONNECTING) {
          t.addEventListener(
            "open",
            () => {
              t.send(e);
            },
            { once: !0 },
          );
          return;
        }
        t.send(e);
      }
    }
    close() {
      const { realWebSocket: e } = this;
      (M(
        e,
        'Failed to close server connection for "%s": the connection is not open. Did you forget to call "server.connect()"?',
        this.client.url,
      ),
        this.realCloseController.abort(),
        !(
          e.readyState === WebSocket.CLOSING ||
          e.readyState === WebSocket.CLOSED
        ) &&
          (e.close(),
          queueMicrotask(() => {
            this[C].dispatchEvent(
              y(
                this.realWebSocket,
                new Fe("close", { code: 1e3, cancelable: !0 }),
              ),
            );
          })));
    }
    handleIncomingMessage(e) {
      const t = y(
        e.target,
        new _e("message", { data: e.data, origin: e.origin, cancelable: !0 }),
      );
      (this[C].dispatchEvent(t),
        t.defaultPrevented ||
          this.client.dispatchEvent(
            y(
              this.client,
              new MessageEvent("message", { data: e.data, origin: e.origin }),
            ),
          ));
    }
    handleMockClose(e) {
      this.realWebSocket && this.realWebSocket.close();
    }
    handleRealClose(e) {
      this.mockCloseController.abort();
      const t = y(
        this.realWebSocket,
        new Fe("close", {
          code: e.code,
          reason: e.reason,
          wasClean: e.wasClean,
          cancelable: !0,
        }),
      );
      (this[C].dispatchEvent(t),
        t.defaultPrevented || this.client[Z](e.code, e.reason));
    }
  },
  yr = class extends EventTarget {
    constructor(e) {
      (super(),
        (this.socket = e),
        this.socket.addEventListener("close", (t) => {
          this.dispatchEvent(y(this.socket, new me("close", t)));
        }),
        (this.socket[pt] = (t) => {
          this.dispatchEvent(
            y(
              this.socket,
              new _e("outgoing", {
                data: t,
                origin: this.socket.url,
                cancelable: !0,
              }),
            ),
          );
        }));
    }
    addEventListener(e, t, r) {
      return super.addEventListener(e, t, r);
    }
    dispatchEvent(e) {
      return super.dispatchEvent(e);
    }
    send(e) {
      queueMicrotask(() => {
        if (
          this.socket.readyState === this.socket.CLOSING ||
          this.socket.readyState === this.socket.CLOSED
        )
          return;
        const t = () => {
          this.socket.dispatchEvent(
            y(
              this.socket,
              new MessageEvent("message", { data: e, origin: this.socket.url }),
            ),
          );
        };
        this.socket.readyState === this.socket.CONNECTING
          ? this.socket.addEventListener(
              "open",
              () => {
                t();
              },
              { once: !0 },
            )
          : t();
      });
    }
    close(e, t) {
      this.socket[Z](e, t);
    }
  },
  gt = class extends Kt {
    constructor() {
      super(gt.symbol);
    }
    checkEnvironment() {
      return fr("WebSocket");
    }
    setup() {
      const e = Object.getOwnPropertyDescriptor(globalThis, "WebSocket"),
        t = new Proxy(globalThis.WebSocket, {
          construct: (r, s, o) => {
            const [n, i] = s,
              l = () => Reflect.construct(r, s, o),
              a = new ee(n, i),
              c = new yr(a);
            return (
              queueMicrotask(async () => {
                try {
                  const u = new mr(a, c, l),
                    h = this.emitter.listenerCount("connection") > 0;
                  (await dr(this.emitter, "connection", {
                    client: new pr(a, c),
                    server: u,
                    info: { protocols: i },
                  }),
                    h
                      ? a[he].resolve(!1)
                      : (a[he].resolve(!0),
                        u.connect(),
                        u.addEventListener("open", () => {
                          (a.dispatchEvent(y(a, new Event("open"))),
                            u.realWebSocket &&
                              (a.protocol = u.realWebSocket.protocol));
                        })));
                } catch (u) {
                  u instanceof Error &&
                    (a.dispatchEvent(new Event("error")),
                    a.readyState !== WebSocket.CLOSING &&
                      a.readyState !== WebSocket.CLOSED &&
                      a[Z](1011, u.message, !1),
                    console.error(u));
                }
              }),
              a
            );
          },
        });
      (Object.defineProperty(globalThis, "WebSocket", {
        value: t,
        configurable: !0,
      }),
        this.subscriptions.push(() => {
          Object.defineProperty(globalThis, "WebSocket", e);
        }));
    }
  },
  mt = gt;
mt.symbol = Symbol("websocket");
const Ce = new mt();
function vr(e) {
  Ce.on("connection", async (t) => {
    const r = e.getHandlers().filter(Ae("EventHandler"));
    if (r.length > 0) {
      (e == null || e.onMockedConnection(t),
        await Promise.all(r.map((o) => o.run(t))));
      return;
    }
    const s = new Request(t.client.url, {
      headers: { upgrade: "websocket", connection: "upgrade" },
    });
    (await ht(s, e.getUnhandledRequestStrategy()).catch((o) => {
      const n = new Event("error");
      (Object.defineProperty(n, "cause", {
        enumerable: !0,
        configurable: !1,
        value: o,
      }),
        t.client.socket.dispatchEvent(n));
    }),
      e == null || e.onPassthroughConnection(t),
      t.server.connect());
  });
}
var br = {},
  wr = /(%?)(%([sdijo]))/g;
function Er(e, t) {
  switch (t) {
    case "s":
      return e;
    case "d":
    case "i":
      return Number(e);
    case "j":
      return JSON.stringify(e);
    case "o": {
      if (typeof e == "string") return e;
      const r = JSON.stringify(e);
      return r === "{}" || r === "[]" || /^\[object .+?\]$/.test(r) ? e : r;
    }
  }
}
function te(e, ...t) {
  if (t.length === 0) return e;
  let r = 0,
    s = e.replace(wr, (o, n, i, l) => {
      const a = t[r],
        c = Er(a, l);
      return n ? o : (r++, c);
    });
  return (
    r < t.length && (s += ` ${t.slice(r).join(" ")}`),
    (s = s.replace(/%{2,2}/g, "%")),
    s
  );
}
var kr = 2;
function Sr(e) {
  if (!e.stack) return;
  const t = e.stack.split(`
`);
  (t.splice(1, kr),
    (e.stack = t.join(`
`)));
}
var Lr = class extends Error {
    constructor(e, ...t) {
      (super(e),
        (this.message = e),
        (this.name = "Invariant Violation"),
        (this.message = te(e, ...t)),
        Sr(this));
    }
  },
  S = (e, t, ...r) => {
    if (!e) throw new Lr(t, ...r);
  };
S.as = (e, t, r, ...s) => {
  if (!t) {
    const o = s.length === 0 ? r : te(r, ...s);
    let n;
    try {
      n = Reflect.construct(e, [o]);
    } catch {
      n = e(o);
    }
    throw n;
  }
};
function De() {
  if (typeof navigator < "u" && navigator.product === "ReactNative") return !0;
  if (typeof process < "u") {
    const e = process.type;
    return e === "renderer" || e === "worker"
      ? !1
      : !!(process.versions && process.versions.node);
  }
  return !1;
}
function Rr() {
  const e = (t, r) => {
    ((e.state = "pending"),
      (e.resolve = (s) => {
        if (e.state !== "pending") return;
        e.result = s;
        const o = (n) => ((e.state = "fulfilled"), n);
        return t(s instanceof Promise ? s : Promise.resolve(s).then(o));
      }),
      (e.reject = (s) => {
        if (e.state === "pending")
          return (
            queueMicrotask(() => {
              e.state = "rejected";
            }),
            r((e.rejectionReason = s))
          );
      }));
  };
  return e;
}
var I,
  G,
  ie,
  st,
  D =
    ((st = class extends Promise {
      constructor(t = null) {
        const r = Rr();
        super((s, o) => {
          (r(s, o), t == null || t(r.resolve, r.reject));
        });
        L(this, G);
        L(this, I);
        g(this, "resolve");
        g(this, "reject");
        (O(this, I, r),
          (this.resolve = p(this, I).resolve),
          (this.reject = p(this, I).reject));
      }
      get state() {
        return p(this, I).state;
      }
      get rejectionReason() {
        return p(this, I).rejectionReason;
      }
      then(t, r) {
        return v(this, G, ie).call(this, super.then(t, r));
      }
      catch(t) {
        return v(this, G, ie).call(this, super.catch(t));
      }
      finally(t) {
        return v(this, G, ie).call(this, super.finally(t));
      }
    }),
    (I = new WeakMap()),
    (G = new WeakSet()),
    (ie = function (t) {
      return Object.defineProperties(t, {
        resolve: { configurable: !0, value: this.resolve },
        reject: { configurable: !0, value: this.reject },
      });
    }),
    st),
  Pr = {
    serviceWorker: { url: "/mockServiceWorker.js", options: null },
    quiet: !1,
    waitUntilReady: !0,
    onUnhandledRequest: "warn",
    findWorker(e, t) {
      return e === t;
    },
  };
async function Cr(e) {
  try {
    return [
      null,
      await e().catch((t) => {
        throw t;
      }),
    ];
  } catch (t) {
    return [t, null];
  }
}
function Tr(e) {
  return new URL(e, location.href).href;
}
function Ee(e, t, r) {
  return (
    [e.active, e.installing, e.waiting]
      .filter((i) => i != null)
      .find((i) => r(i.scriptURL, t)) || null
  );
}
var xr = async (e, t = {}, r) => {
  const s = Tr(e),
    o = await navigator.serviceWorker
      .getRegistrations()
      .then((a) => a.filter((c) => Ee(c, s, r)));
  !navigator.serviceWorker.controller && o.length > 0 && location.reload();
  const [n] = o;
  if (n) return (n.update(), [Ee(n, s, r), n]);
  const [i, l] = await Cr(async () => {
    const a = await navigator.serviceWorker.register(e, t);
    return [Ee(a, s, r), a];
  });
  if (i) {
    if (i.message.includes("(404)")) {
      const c = new URL((t == null ? void 0 : t.scope) || "/", location.href);
      throw new Error(
        d.formatMessage(`Failed to register a Service Worker for scope ('${c.href}') with script ('${s}'): Service Worker script does not exist at the given path.

Did you forget to run "npx msw init <PUBLIC_DIR>"?

Learn more about creating the Service Worker script: https://mswjs.io/docs/cli/init`),
      );
    }
    throw new Error(
      d.formatMessage(
        `Failed to register the Service Worker:

%s`,
        i.message,
      ),
    );
  }
  return l;
};
function yt(e = {}) {
  if (e.quiet) return;
  const t = e.message || "Mocking enabled.";
  (console.groupCollapsed(
    `%c${d.formatMessage(t)}`,
    "color:orangered;font-weight:bold;",
  ),
    console.log(
      "%cDocumentation: %chttps://mswjs.io/docs",
      "font-weight:bold",
      "font-weight:normal",
    ),
    console.log("Found an issue? https://github.com/mswjs/msw/issues"),
    e.workerUrl && console.log("Worker script URL:", e.workerUrl),
    e.workerScope && console.log("Worker scope:", e.workerScope),
    e.client &&
      console.log("Client ID: %s (%s)", e.client.id, e.client.frameType),
    console.groupEnd());
}
function qr(e, t) {
  const r = new D();
  return (
    e.workerChannel.postMessage("MOCK_ACTIVATE"),
    e.workerChannel.once("MOCKING_ENABLED", async (s) => {
      var n;
      e.isMockingEnabled = !0;
      const o = await e.workerPromise;
      (yt({
        quiet: t.quiet,
        workerScope: (n = e.registration) == null ? void 0 : n.scope,
        workerUrl: o.scriptURL,
        client: s.data.client,
      }),
        r.resolve(!0));
    }),
    r
  );
}
function Ir(e) {
  if (!["HEAD", "GET"].includes(e.method)) return e.body;
}
function vt(e) {
  return new Request(e.url, { ...e, body: Ir(e) });
}
function Te() {
  return (
    typeof navigator < "u" &&
    "serviceWorker" in navigator &&
    typeof location < "u" &&
    location.protocol !== "file:"
  );
}
function Mr() {
  try {
    const e = new ReadableStream({ start: (r) => r.close() });
    return (new MessageChannel().port1.postMessage(e, [e]), !0);
  } catch {
    return !1;
  }
}
var Wr = Mr(),
  Ar = (e, t) => async (r) => {
    if (
      !e.isMockingEnabled &&
      e.workerStoppedAt &&
      r.data.interceptedAt > e.workerStoppedAt
    ) {
      r.postMessage("PASSTHROUGH");
      return;
    }
    const s = r.data.id,
      o = vt(r.data),
      n = o.clone(),
      i = o.clone();
    Ut.cache.set(o, i);
    try {
      await dt(
        o,
        s,
        e.getRequestHandlers().filter(Ae("RequestHandler")),
        t,
        e.emitter,
        {
          onPassthroughResponse() {
            r.postMessage("PASSTHROUGH");
          },
          async onMockedResponse(l, { handler: a, parsedResult: c }) {
            const u = l.clone(),
              h = l.clone(),
              f = hr(l);
            if (Wr) {
              const w = l.body;
              r.postMessage(
                "MOCK_RESPONSE",
                { ...f, body: w },
                w ? [w] : void 0,
              );
            } else {
              const w = l.body === null ? null : await u.arrayBuffer();
              r.postMessage("MOCK_RESPONSE", { ...f, body: w });
            }
            t.quiet ||
              e.emitter.once("response:mocked", () => {
                a.log({ request: n, response: h, parsedResult: c });
              });
          },
        },
      );
    } catch (l) {
      l instanceof Error &&
        (d.error(
          `Uncaught exception in the request handler for "%s %s":

%s

This exception has been gracefully handled as a 500 response, however, it's strongly recommended to resolve this error, as it indicates a mistake in your code. If you wish to mock an error response, please see this guide: https://mswjs.io/docs/http/mocking-responses/error-responses`,
          o.method,
          o.url,
          l.stack ?? l,
        ),
        r.postMessage("MOCK_RESPONSE", {
          status: 500,
          statusText: "Request Handler Error",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: l.name,
            message: l.message,
            stack: l.stack,
          }),
        }));
    }
  };
function _r(e) {
  const t = new D();
  return (
    e.workerChannel.postMessage("INTEGRITY_CHECK_REQUEST"),
    e.workerChannel.once("INTEGRITY_CHECK_RESPONSE", (r) => {
      const { checksum: s, packageVersion: o } = r.data;
      (s !== "4db4a41e972cec1b64cc569c66952d82" &&
        d.warn(`The currently registered Service Worker has been generated by a different version of MSW (${o}) and may not be fully compatible with the installed version.

It's recommended you update your worker script by running this command:

  • npx msw init <PUBLIC_DIR>

You can also automate this process and make the worker script update automatically upon the library installations. Read more: https://mswjs.io/docs/cli/init.`),
        t.resolve());
    }),
    t
  );
}
var Dr = new TextEncoder();
function Or(e) {
  return Dr.encode(e);
}
function jr(e, t) {
  return new TextDecoder(t).decode(e);
}
function Hr(e) {
  return e.buffer.slice(e.byteOffset, e.byteOffset + e.byteLength);
}
var Nr = Object.defineProperty,
  Ur = (e, t) => {
    for (var r in t) Nr(e, r, { get: t[r], enumerable: !0 });
  },
  xe = {};
Ur(xe, {
  blue: () => Br,
  gray: () => qe,
  green: () => Fr,
  red: () => Gr,
  yellow: () => $r,
});
function $r(e) {
  return `\x1B[33m${e}\x1B[0m`;
}
function Br(e) {
  return `\x1B[34m${e}\x1B[0m`;
}
function qe(e) {
  return `\x1B[90m${e}\x1B[0m`;
}
function Gr(e) {
  return `\x1B[31m${e}\x1B[0m`;
}
function Fr(e) {
  return `\x1B[32m${e}\x1B[0m`;
}
var ye = De(),
  bt = class {
    constructor(e) {
      g(this, "prefix");
      ((this.name = e), (this.prefix = `[${this.name}]`));
      const t = ze("DEBUG"),
        r = ze("LOG_LEVEL");
      t === "1" || t === "true" || (typeof t < "u" && this.name.startsWith(t))
        ? ((this.debug = z(r, "debug") ? E : this.debug),
          (this.info = z(r, "info") ? E : this.info),
          (this.success = z(r, "success") ? E : this.success),
          (this.warning = z(r, "warning") ? E : this.warning),
          (this.error = z(r, "error") ? E : this.error))
        : ((this.info = E),
          (this.success = E),
          (this.warning = E),
          (this.error = E),
          (this.only = E));
    }
    extend(e) {
      return new bt(`${this.name}:${e}`);
    }
    debug(e, ...t) {
      this.logEntry({
        level: "debug",
        message: qe(e),
        positionals: t,
        prefix: this.prefix,
        colors: { prefix: "gray" },
      });
    }
    info(e, ...t) {
      this.logEntry({
        level: "info",
        message: e,
        positionals: t,
        prefix: this.prefix,
        colors: { prefix: "blue" },
      });
      const r = new Xr();
      return (s, ...o) => {
        (r.measure(),
          this.logEntry({
            level: "info",
            message: `${s} ${qe(`${r.deltaTime}ms`)}`,
            positionals: o,
            prefix: this.prefix,
            colors: { prefix: "blue" },
          }));
      };
    }
    success(e, ...t) {
      this.logEntry({
        level: "info",
        message: e,
        positionals: t,
        prefix: `✔ ${this.prefix}`,
        colors: { timestamp: "green", prefix: "green" },
      });
    }
    warning(e, ...t) {
      this.logEntry({
        level: "warning",
        message: e,
        positionals: t,
        prefix: `⚠ ${this.prefix}`,
        colors: { timestamp: "yellow", prefix: "yellow" },
      });
    }
    error(e, ...t) {
      this.logEntry({
        level: "error",
        message: e,
        positionals: t,
        prefix: `✖ ${this.prefix}`,
        colors: { timestamp: "red", prefix: "red" },
      });
    }
    only(e) {
      e();
    }
    createEntry(e, t) {
      return { timestamp: new Date(), level: e, message: t };
    }
    logEntry(e) {
      const {
          level: t,
          message: r,
          prefix: s,
          colors: o,
          positionals: n = [],
        } = e,
        i = this.createEntry(t, r),
        l = (o == null ? void 0 : o.timestamp) || "gray",
        a = (o == null ? void 0 : o.prefix) || "gray",
        c = { timestamp: xe[l], prefix: xe[a] };
      this.getWriter(t)(
        [c.timestamp(this.formatTimestamp(i.timestamp))]
          .concat(s != null ? c.prefix(s) : [])
          .concat(Ve(r))
          .join(" "),
        ...n.map(Ve),
      );
    }
    formatTimestamp(e) {
      return `${e.toLocaleTimeString("en-GB")}:${e.getMilliseconds()}`;
    }
    getWriter(e) {
      switch (e) {
        case "debug":
        case "success":
        case "info":
          return zr;
        case "warning":
          return Vr;
        case "error":
          return Kr;
      }
    }
  },
  Xr = class {
    constructor() {
      g(this, "startTime");
      g(this, "endTime");
      g(this, "deltaTime");
      this.startTime = performance.now();
    }
    measure() {
      this.endTime = performance.now();
      const e = this.endTime - this.startTime;
      this.deltaTime = e.toFixed(2);
    }
  },
  E = () => {};
function zr(e, ...t) {
  if (ye) {
    process.stdout.write(
      te(e, ...t) +
        `
`,
    );
    return;
  }
  console.log(e, ...t);
}
function Vr(e, ...t) {
  if (ye) {
    process.stderr.write(
      te(e, ...t) +
        `
`,
    );
    return;
  }
  console.warn(e, ...t);
}
function Kr(e, ...t) {
  if (ye) {
    process.stderr.write(
      te(e, ...t) +
        `
`,
    );
    return;
  }
  console.error(e, ...t);
}
function ze(e) {
  var t;
  return ye ? br[e] : (t = globalThis[e]) == null ? void 0 : t.toString();
}
function z(e, t) {
  return e !== void 0 && e !== t;
}
function Ve(e) {
  return typeof e > "u"
    ? "undefined"
    : e === null
      ? "null"
      : typeof e == "string"
        ? e
        : typeof e == "object"
          ? JSON.stringify(e)
          : e.toString();
}
var Yr = class extends Error {
    constructor(e, t, r) {
      (super(
        `Possible EventEmitter memory leak detected. ${r} ${t.toString()} listeners added. Use emitter.setMaxListeners() to increase limit`,
      ),
        (this.emitter = e),
        (this.type = t),
        (this.count = r),
        (this.name = "MaxListenersExceededWarning"));
    }
  },
  wt = class {
    static listenerCount(e, t) {
      return e.listenerCount(t);
    }
    constructor() {
      ((this.events = new Map()),
        (this.maxListeners = wt.defaultMaxListeners),
        (this.hasWarnedAboutPotentialMemoryLeak = !1));
    }
    _emitInternalEvent(e, t, r) {
      this.emit(e, t, r);
    }
    _getListeners(e) {
      return Array.prototype.concat.apply([], this.events.get(e)) || [];
    }
    _removeListener(e, t) {
      const r = e.indexOf(t);
      return (r > -1 && e.splice(r, 1), []);
    }
    _wrapOnceListener(e, t) {
      const r = (...s) => (this.removeListener(e, r), t.apply(this, s));
      return (Object.defineProperty(r, "name", { value: t.name }), r);
    }
    setMaxListeners(e) {
      return ((this.maxListeners = e), this);
    }
    getMaxListeners() {
      return this.maxListeners;
    }
    eventNames() {
      return Array.from(this.events.keys());
    }
    emit(e, ...t) {
      const r = this._getListeners(e);
      return (
        r.forEach((s) => {
          s.apply(this, t);
        }),
        r.length > 0
      );
    }
    addListener(e, t) {
      this._emitInternalEvent("newListener", e, t);
      const r = this._getListeners(e).concat(t);
      if (
        (this.events.set(e, r),
        this.maxListeners > 0 &&
          this.listenerCount(e) > this.maxListeners &&
          !this.hasWarnedAboutPotentialMemoryLeak)
      ) {
        this.hasWarnedAboutPotentialMemoryLeak = !0;
        const s = new Yr(this, e, this.listenerCount(e));
        console.warn(s);
      }
      return this;
    }
    on(e, t) {
      return this.addListener(e, t);
    }
    once(e, t) {
      return this.addListener(e, this._wrapOnceListener(e, t));
    }
    prependListener(e, t) {
      const r = this._getListeners(e);
      if (r.length > 0) {
        const s = [t].concat(r);
        this.events.set(e, s);
      } else this.events.set(e, r.concat(t));
      return this;
    }
    prependOnceListener(e, t) {
      return this.prependListener(e, this._wrapOnceListener(e, t));
    }
    removeListener(e, t) {
      const r = this._getListeners(e);
      return (
        r.length > 0 &&
          (this._removeListener(r, t),
          this.events.set(e, r),
          this._emitInternalEvent("removeListener", e, t)),
        this
      );
    }
    off(e, t) {
      return this.removeListener(e, t);
    }
    removeAllListeners(e) {
      return (e ? this.events.delete(e) : this.events.clear(), this);
    }
    listeners(e) {
      return Array.from(this._getListeners(e));
    }
    listenerCount(e) {
      return this._getListeners(e).length;
    }
    rawListeners(e) {
      return this.listeners(e);
    }
  },
  Et = wt;
Et.defaultMaxListeners = 10;
var Jr = (e, t, r) => {
    if (!t.has(e)) throw TypeError("Cannot " + r);
  },
  ke = (e, t, r) => (
    Jr(e, t, "read from private field"),
    r ? r.call(e) : t.get(e)
  ),
  Qr = (e, t, r) => {
    if (t.has(e))
      throw TypeError("Cannot add the same private member more than once");
    t instanceof WeakSet ? t.add(e) : t.set(e, r);
  },
  Zr = "x-interceptors-internal-request-id";
function Ke(e) {
  return globalThis[e] || void 0;
}
function es(e, t) {
  globalThis[e] = t;
}
function ts(e) {
  delete globalThis[e];
}
var Oe = class {
  constructor(e) {
    ((this.symbol = e),
      (this.readyState = "INACTIVE"),
      (this.emitter = new Et()),
      (this.subscriptions = []),
      (this.logger = new bt(e.description)),
      this.emitter.setMaxListeners(0),
      this.logger.info("constructing the interceptor..."));
  }
  checkEnvironment() {
    return !0;
  }
  apply() {
    const e = this.logger.extend("apply");
    if (
      (e.info("applying the interceptor..."), this.readyState === "APPLIED")
    ) {
      e.info("intercepted already applied!");
      return;
    }
    if (!this.checkEnvironment()) {
      e.info("the interceptor cannot be applied in this environment!");
      return;
    }
    this.readyState = "APPLYING";
    const r = this.getInstance();
    if (r) {
      (e.info("found a running instance, reusing..."),
        (this.on = (s, o) => (
          e.info('proxying the "%s" listener', s),
          r.emitter.addListener(s, o),
          this.subscriptions.push(() => {
            (r.emitter.removeListener(s, o),
              e.info('removed proxied "%s" listener!', s));
          }),
          this
        )),
        (this.readyState = "APPLIED"));
      return;
    }
    (e.info("no running instance found, setting up a new instance..."),
      this.setup(),
      this.setInstance(),
      (this.readyState = "APPLIED"));
  }
  setup() {}
  on(e, t) {
    const r = this.logger.extend("on");
    return this.readyState === "DISPOSING" || this.readyState === "DISPOSED"
      ? (r.info("cannot listen to events, already disposed!"), this)
      : (r.info('adding "%s" event listener:', e, t),
        this.emitter.on(e, t),
        this);
  }
  once(e, t) {
    return (this.emitter.once(e, t), this);
  }
  off(e, t) {
    return (this.emitter.off(e, t), this);
  }
  removeAllListeners(e) {
    return (this.emitter.removeAllListeners(e), this);
  }
  dispose() {
    const e = this.logger.extend("dispose");
    if (this.readyState === "DISPOSED") {
      e.info("cannot dispose, already disposed!");
      return;
    }
    if (
      (e.info("disposing the interceptor..."),
      (this.readyState = "DISPOSING"),
      !this.getInstance())
    ) {
      e.info("no interceptors running, skipping dispose...");
      return;
    }
    if (
      (this.clearInstance(),
      e.info("global symbol deleted:", Ke(this.symbol)),
      this.subscriptions.length > 0)
    ) {
      e.info("disposing of %d subscriptions...", this.subscriptions.length);
      for (const t of this.subscriptions) t();
      ((this.subscriptions = []),
        e.info("disposed of all subscriptions!", this.subscriptions.length));
    }
    (this.emitter.removeAllListeners(),
      e.info("destroyed the listener!"),
      (this.readyState = "DISPOSED"));
  }
  getInstance() {
    var e;
    const t = Ke(this.symbol);
    return (
      this.logger.info(
        "retrieved global instance:",
        (e = t == null ? void 0 : t.constructor) == null ? void 0 : e.name,
      ),
      t
    );
  }
  setInstance() {
    (es(this.symbol, this),
      this.logger.info("set global instance!", this.symbol.description));
  }
  clearInstance() {
    (ts(this.symbol),
      this.logger.info("cleared global instance!", this.symbol.description));
  }
};
function kt() {
  return Math.random().toString(16).slice(2);
}
var $ = Symbol("isPatchedModule"),
  Y = class extends Error {
    constructor(e) {
      (super(e),
        (this.name = "InterceptorError"),
        Object.setPrototypeOf(this, Y.prototype));
    }
  },
  K,
  ae,
  T = class {
    constructor(e, t) {
      ((this.request = e),
        (this.source = t),
        Qr(this, K),
        (this.readyState = T.PENDING),
        (this.handled = new D()));
    }
    async passthrough() {
      (S.as(
        Y,
        this.readyState === T.PENDING,
        'Failed to passthrough the "%s %s" request: the request has already been handled',
        this.request.method,
        this.request.url,
      ),
        (this.readyState = T.PASSTHROUGH),
        await this.source.passthrough(),
        ke(this, K, ae).resolve());
    }
    respondWith(e) {
      (S.as(
        Y,
        this.readyState === T.PENDING,
        'Failed to respond to the "%s %s" request with "%d %s": the request has already been handled (%d)',
        this.request.method,
        this.request.url,
        e.status,
        e.statusText || "OK",
        this.readyState,
      ),
        (this.readyState = T.RESPONSE),
        ke(this, K, ae).resolve(),
        this.source.respondWith(e));
    }
    errorWith(e) {
      (S.as(
        Y,
        this.readyState === T.PENDING,
        'Failed to error the "%s %s" request with "%s": the request has already been handled (%d)',
        this.request.method,
        this.request.url,
        e == null ? void 0 : e.toString(),
        this.readyState,
      ),
        (this.readyState = T.ERROR),
        this.source.errorWith(e),
        ke(this, K, ae).resolve());
    }
  },
  R = T;
K = new WeakSet();
ae = function () {
  return this.handled;
};
R.PENDING = 0;
R.PASSTHROUGH = 1;
R.RESPONSE = 2;
R.ERROR = 3;
function St(e) {
  try {
    return (new URL(e), !0);
  } catch {
    return !1;
  }
}
function Ye(e, t) {
  const s = Object.getOwnPropertySymbols(t).find((o) => o.description === e);
  if (s) return Reflect.get(t, s);
}
var H = class extends Response {
    static isConfigurableStatusCode(e) {
      return e >= 200 && e <= 599;
    }
    static isRedirectResponse(e) {
      return H.STATUS_CODES_WITH_REDIRECT.includes(e);
    }
    static isResponseWithBody(e) {
      return !H.STATUS_CODES_WITHOUT_BODY.includes(e);
    }
    static setUrl(e, t) {
      if (!e || e === "about:" || !St(e)) return;
      const r = Ye("state", t);
      r
        ? r.urlList.push(new URL(e))
        : Object.defineProperty(t, "url", {
            value: e,
            enumerable: !0,
            configurable: !0,
            writable: !1,
          });
    }
    static parseRawHeaders(e) {
      const t = new Headers();
      for (let r = 0; r < e.length; r += 2) t.append(e[r], e[r + 1]);
      return t;
    }
    constructor(e, t = {}) {
      var r;
      const s = (r = t.status) != null ? r : 200,
        o = H.isConfigurableStatusCode(s) ? s : 200,
        n = H.isResponseWithBody(s) ? e : null;
      if (
        (super(n, { status: o, statusText: t.statusText, headers: t.headers }),
        s !== o)
      ) {
        const i = Ye("state", this);
        i
          ? (i.status = s)
          : Object.defineProperty(this, "status", {
              value: s,
              enumerable: !0,
              configurable: !0,
              writable: !1,
            });
      }
      H.setUrl(t.url, this);
    }
  },
  P = H;
P.STATUS_CODES_WITHOUT_BODY = [101, 103, 204, 205, 304];
P.STATUS_CODES_WITH_REDIRECT = [301, 302, 303, 307, 308];
var rs = Symbol("kRawRequest");
function Lt(e, t) {
  Reflect.set(e, rs, t);
}
var Ie = class extends Oe {
  constructor(e) {
    ((Ie.symbol = Symbol(e.name)),
      super(Ie.symbol),
      (this.interceptors = e.interceptors));
  }
  setup() {
    const e = this.logger.extend("setup");
    e.info("applying all %d interceptors...", this.interceptors.length);
    for (const t of this.interceptors)
      (e.info('applying "%s" interceptor...', t.constructor.name),
        t.apply(),
        e.info("adding interceptor dispose subscription"),
        this.subscriptions.push(() => t.dispose()));
  }
  on(e, t) {
    for (const r of this.interceptors) r.on(e, t);
    return this;
  }
  once(e, t) {
    for (const r of this.interceptors) r.once(e, t);
    return this;
  }
  off(e, t) {
    for (const r of this.interceptors) r.off(e, t);
    return this;
  }
  removeAllListeners(e) {
    for (const t of this.interceptors) t.removeAllListeners(e);
    return this;
  }
};
function ss(e) {
  return (t) => {
    var n;
    const r = t.data,
      s = vt(r.request);
    if ((n = r.response.type) != null && n.includes("opaque")) return;
    const o =
      r.response.status === 0
        ? Response.error()
        : new P(
            P.isResponseWithBody(r.response.status) ? r.response.body : null,
            { ...r.response, url: s.url },
          );
    e.emitter.emit(r.isMockedResponse ? "response:mocked" : "response:bypass", {
      requestId: r.request.id,
      request: s,
      response: o,
    });
  };
}
function ns(e, t) {
  !(t != null && t.quiet) &&
    !location.href.startsWith(e.scope) &&
    d.warn(`Cannot intercept requests on this page because it's outside of the worker's scope ("${e.scope}"). If you wish to mock API requests on this page, you must resolve this scope issue.

- (Recommended) Register the worker at the root level ("/") of your application.
- Set the "Service-Worker-Allowed" response header to allow out-of-scope workers.`);
}
var os = (e) =>
    function (r, s) {
      return (async () => {
        (e.workerChannel.removeAllListeners(),
          e.workerChannel.on("REQUEST", Ar(e, r)),
          e.workerChannel.on("RESPONSE", ss(e)));
        const i = await xr(
            r.serviceWorker.url,
            r.serviceWorker.options,
            r.findWorker,
          ),
          [l, a] = i;
        if (!l) {
          const c =
            s != null && s.findWorker
              ? d.formatMessage(
                  `Failed to locate the Service Worker registration using a custom "findWorker" predicate.

Please ensure that the custom predicate properly locates the Service Worker registration at "%s".
More details: https://mswjs.io/docs/api/setup-worker/start#findworker
`,
                  r.serviceWorker.url,
                )
              : d.formatMessage(
                  `Failed to locate the Service Worker registration.

This most likely means that the worker script URL "%s" cannot resolve against the actual public hostname (%s). This may happen if your application runs behind a proxy, or has a dynamic hostname.

Please consider using a custom "serviceWorker.url" option to point to the actual worker script location, or a custom "findWorker" option to resolve the Service Worker registration manually. More details: https://mswjs.io/docs/api/setup-worker/start`,
                  r.serviceWorker.url,
                  location.host,
                );
          throw new Error(c);
        }
        return (
          e.workerPromise.resolve(l),
          (e.registration = a),
          window.addEventListener("beforeunload", () => {
            (l.state !== "redundant" &&
              e.workerChannel.postMessage("CLIENT_CLOSED"),
              window.clearInterval(e.keepAliveInterval),
              window.postMessage({ type: "msw/worker:stop" }));
          }),
          await _r(e).catch((c) => {
            (d.error(
              "Error while checking the worker script integrity. Please report this on GitHub (https://github.com/mswjs/msw/issues) and include the original error below.",
            ),
              console.error(c));
          }),
          (e.keepAliveInterval = window.setInterval(
            () => e.workerChannel.postMessage("KEEPALIVE_REQUEST"),
            5e3,
          )),
          ns(a, e.startOptions),
          a
        );
      })().then(async (i) => {
        const l = i.installing || i.waiting;
        if (l) {
          const a = new D();
          (l.addEventListener("statechange", () => {
            l.state === "activated" && a.resolve();
          }),
            await a);
        }
        return (
          await qr(e, r).catch((a) => {
            throw (
              d.error(
                "Failed to enable mocking. Please report this on GitHub (https://github.com/mswjs/msw/issues) and include the original error below.",
              ),
              a
            );
          }),
          i
        );
      });
    },
  ne = Symbol("kDefaultPrevented"),
  x = Symbol("kPropagationStopped"),
  J = Symbol("kImmediatePropagationStopped"),
  nt,
  ot,
  it,
  at,
  We,
  lt,
  is =
    ((lt = class extends (
      ((at = MessageEvent), (it = ne), (ot = x), (nt = J), at)
    ) {
      constructor(...t) {
        super(t[0], t[1]);
        L(this, We);
        g(this, it);
        g(this, ot);
        g(this, nt);
        this[ne] = !1;
      }
      get defaultPrevented() {
        return this[ne];
      }
      preventDefault() {
        (super.preventDefault(), (this[ne] = !0));
      }
      stopImmediatePropagation() {
        (super.stopImmediatePropagation(), (this[J] = !0));
      }
    }),
    (We = new WeakMap()),
    lt),
  Je = Symbol("kListenerOptions"),
  m,
  b,
  Me,
  le,
  ce,
  ct,
  as =
    ((ct = class {
      constructor() {
        L(this, b);
        L(this, m);
        O(this, m, {});
      }
      on(e, t, r) {
        return v(this, b, Me).call(this, e, t, r);
      }
      once(e, t, r) {
        return this.on(e, t, { ...(r || {}), once: !0 });
      }
      earlyOn(e, t, r) {
        return v(this, b, Me).call(this, e, t, r, "prepend");
      }
      earlyOnce(e, t, r) {
        return this.earlyOn(e, t, { ...(r || {}), once: !0 });
      }
      emit(e) {
        if (this.listenerCount(e.type) === 0) return !1;
        const t = v(this, b, le).call(this, e);
        for (const r of p(this, m)[e.type]) {
          if (t.event[x] != null && t.event[x] !== this) return !1;
          if (t.event[J]) break;
          v(this, b, ce).call(this, t.event, r);
        }
        return (t.revoke(), !0);
      }
      async emitAsPromise(e) {
        if (this.listenerCount(e.type) === 0) return [];
        const t = [],
          r = v(this, b, le).call(this, e);
        for (const s of p(this, m)[e.type]) {
          if (r.event[x] != null && r.event[x] !== this) return [];
          if (r.event[J]) break;
          t.push(await Promise.resolve(v(this, b, ce).call(this, r.event, s)));
        }
        return (
          r.revoke(),
          Promise.allSettled(t).then((s) =>
            s.map((o) => (o.status === "fulfilled" ? o.value : o.reason)),
          )
        );
      }
      *emitAsGenerator(e) {
        if (this.listenerCount(e.type) === 0) return;
        const t = v(this, b, le).call(this, e);
        for (const r of p(this, m)[e.type]) {
          if (t.event[x] != null && t.event[x] !== this) return;
          if (t.event[J]) break;
          yield v(this, b, ce).call(this, t.event, r);
        }
        t.revoke();
      }
      removeListener(e, t) {
        if (this.listenerCount(e) === 0) return;
        const r = [];
        for (const s of p(this, m)[e]) s !== t && r.push(s);
        p(this, m)[e] = r;
      }
      removeAllListeners(e) {
        if (e == null) {
          O(this, m, {});
          return;
        }
        p(this, m)[e] = [];
      }
      listeners(e) {
        return e == null
          ? Object.values(p(this, m)).flat()
          : p(this, m)[e] || [];
      }
      listenerCount(e) {
        return this.listeners(e).length;
      }
    }),
    (m = new WeakMap()),
    (b = new WeakSet()),
    (Me = function (e, t, r, s = "append") {
      var o;
      return (
        (o = p(this, m))[e] ?? (o[e] = []),
        s === "prepend" ? p(this, m)[e].unshift(t) : p(this, m)[e].push(t),
        r &&
          (Object.defineProperty(t, Je, {
            value: r,
            enumerable: !1,
            writable: !1,
          }),
          r.signal &&
            r.signal.addEventListener(
              "abort",
              () => {
                this.removeListener(e, t);
              },
              { once: !0 },
            )),
        this
      );
    }),
    (le = function (e) {
      const { stopPropagation: t } = e;
      return (
        (e.stopPropagation = new Proxy(e.stopPropagation, {
          apply: (r, s, o) => ((e[x] = this), Reflect.apply(r, s, o)),
        })),
        {
          event: e,
          revoke() {
            e.stopPropagation = t;
          },
        }
      );
    }),
    (ce = function (e, t) {
      var s;
      const r = t.call(this, e);
      return (
        (s = t[Je]) != null && s.once && this.removeListener(e.type, t),
        r
      );
    }),
    ct),
  Qe = Te(),
  F,
  ut,
  ls =
    ((ut = class extends is {
      constructor(t) {
        const r = t.data.type,
          s = t.data.payload;
        super(r, { data: s });
        L(this, F);
        O(this, F, t);
      }
      get ports() {
        return p(this, F).ports;
      }
      postMessage(t, ...r) {
        p(this, F).ports[0].postMessage(
          { type: t, data: r[0] },
          { transfer: r[1] },
        );
      }
    }),
    (F = new WeakMap()),
    ut),
  cs = class extends as {
    constructor(e) {
      (super(),
        (this.options = e),
        Qe &&
          navigator.serviceWorker.addEventListener("message", async (t) => {
            const r = await this.options.worker;
            (t.source != null && t.source !== r) ||
              (t.data && Q(t.data) && "type" in t.data && this.emit(new ls(t)));
          }));
    }
    postMessage(e) {
      (S(
        Qe,
        "Failed to post message on a WorkerChannel: the Service Worker API is unavailable in this context. This is likely an issue with MSW. Please report it on GitHub: https://github.com/mswjs/msw/issues",
      ),
        this.options.worker.then((t) => {
          t.postMessage(e);
        }));
    }
  };
async function de(e, t, ...r) {
  const s = e.listeners(t);
  if (s.length !== 0) for (const o of s) await o.apply(e, r);
}
function Rt(e) {
  const t = Object.getOwnPropertyDescriptor(globalThis, e);
  return typeof t > "u" ||
    (typeof t.get == "function" && typeof t.get() > "u") ||
    (typeof t.get > "u" && t.value == null)
    ? !1
    : typeof t.set > "u" && !t.configurable
      ? (console.error(
          `[MSW] Failed to apply interceptor: the global \`${e}\` property is non-configurable. This is likely an issue with your environment. If you are using a framework, please open an issue about this in their repository.`,
        ),
        !1)
      : !0;
}
var Pt = async (e) => {
  try {
    return {
      error: null,
      data: await e().catch((r) => {
        throw r;
      }),
    };
  } catch (t) {
    return { error: t, data: null };
  }
};
function Ct(e, t = !1) {
  return t
    ? Object.prototype.toString.call(e).startsWith("[object ")
    : Object.prototype.toString.call(e) === "[object Object]";
}
function ue(e, t) {
  try {
    return (e[t], !0);
  } catch {
    return !1;
  }
}
function us(e) {
  return new Response(
    JSON.stringify(
      e instanceof Error
        ? { name: e.name, message: e.message, stack: e.stack }
        : e,
    ),
    {
      status: 500,
      statusText: "Unhandled Exception",
      headers: { "Content-Type": "application/json" },
    },
  );
}
function je(e) {
  return (
    e != null && e instanceof Response && ue(e, "type") && e.type === "error"
  );
}
function hs(e) {
  return (
    Ct(e, !0) && ue(e, "status") && ue(e, "statusText") && ue(e, "bodyUsed")
  );
}
function ds(e) {
  return e == null || !(e instanceof Error) ? !1 : "code" in e && "errno" in e;
}
async function Tt(e) {
  const t = async (n) =>
      n instanceof Error
        ? (await e.controller.errorWith(n), !0)
        : je(n)
          ? (await e.controller.respondWith(n), !0)
          : hs(n)
            ? (await e.controller.respondWith(n), !0)
            : Ct(n)
              ? (await e.controller.errorWith(n), !0)
              : !1,
    r = async (n) => {
      if (n instanceof Y) throw o.error;
      return ds(n)
        ? (await e.controller.errorWith(n), !0)
        : n instanceof Response
          ? await t(n)
          : !1;
    },
    s = new D();
  if (e.request.signal) {
    if (e.request.signal.aborted) {
      await e.controller.errorWith(e.request.signal.reason);
      return;
    }
    e.request.signal.addEventListener(
      "abort",
      () => {
        s.reject(e.request.signal.reason);
      },
      { once: !0 },
    );
  }
  const o = await Pt(async () => {
    const n = de(e.emitter, "request", {
      requestId: e.requestId,
      request: e.request,
      controller: e.controller,
    });
    await Promise.race([s, n, e.controller.handled]);
  });
  if (s.state === "rejected") {
    await e.controller.errorWith(s.rejectionReason);
    return;
  }
  if (o.error) {
    if (await r(o.error)) return;
    if (e.emitter.listenerCount("unhandledException") > 0) {
      const n = new R(e.request, {
        passthrough() {},
        async respondWith(i) {
          await t(i);
        },
        async errorWith(i) {
          await e.controller.errorWith(i);
        },
      });
      if (
        (await de(e.emitter, "unhandledException", {
          error: o.error,
          request: e.request,
          requestId: e.requestId,
          controller: n,
        }),
        n.readyState !== R.PENDING)
      )
        return;
    }
    await e.controller.respondWith(us(o.error));
    return;
  }
  return e.controller.readyState === R.PENDING
    ? await e.controller.passthrough()
    : e.controller.handled;
}
function W(e) {
  return Object.assign(new TypeError("Failed to fetch"), { cause: e });
}
var fs = [
    "content-encoding",
    "content-language",
    "content-location",
    "content-type",
    "content-length",
  ],
  Se = Symbol("kRedirectCount");
async function ps(e, t) {
  if (t.status !== 303 && e.body != null) return Promise.reject(W());
  const r = new URL(e.url);
  let s;
  try {
    s = new URL(t.headers.get("location"), e.url);
  } catch (i) {
    return Promise.reject(W(i));
  }
  if (!(s.protocol === "http:" || s.protocol === "https:"))
    return Promise.reject(W("URL scheme must be a HTTP(S) scheme"));
  if (Reflect.get(e, Se) > 20)
    return Promise.reject(W("redirect count exceeded"));
  if (
    (Object.defineProperty(e, Se, { value: (Reflect.get(e, Se) || 0) + 1 }),
    e.mode === "cors" && (s.username || s.password) && !Ze(r, s))
  )
    return Promise.reject(
      W('cross origin not allowed for request mode "cors"'),
    );
  const o = {};
  ((([301, 302].includes(t.status) && e.method === "POST") ||
    (t.status === 303 && !["HEAD", "GET"].includes(e.method))) &&
    ((o.method = "GET"),
    (o.body = null),
    fs.forEach((i) => {
      e.headers.delete(i);
    })),
    Ze(r, s) ||
      (e.headers.delete("authorization"),
      e.headers.delete("proxy-authorization"),
      e.headers.delete("cookie"),
      e.headers.delete("host")),
    (o.headers = e.headers));
  const n = await fetch(new Request(s, o));
  return (
    Object.defineProperty(n, "redirected", { value: !0, configurable: !0 }),
    n
  );
}
function Ze(e, t) {
  return (
    (e.origin === t.origin && e.origin === "null") ||
    (e.protocol === t.protocol &&
      e.hostname === t.hostname &&
      e.port === t.port)
  );
}
var gs = class extends TransformStream {
    constructor() {
      (console.warn(
        "[Interceptors]: Brotli decompression of response streams is not supported in the browser",
      ),
        super({
          transform(e, t) {
            t.enqueue(e);
          },
        }));
    }
  },
  ms = class extends TransformStream {
    constructor(e, ...t) {
      super({}, ...t);
      const r = [super.readable, ...e].reduce((s, o) => s.pipeThrough(o));
      Object.defineProperty(this, "readable", {
        get() {
          return r;
        },
      });
    }
  };
function ys(e) {
  return e
    .toLowerCase()
    .split(",")
    .map((t) => t.trim());
}
function vs(e) {
  if (e === "") return null;
  const t = ys(e);
  if (t.length === 0) return null;
  const r = t.reduceRight(
    (s, o) =>
      o === "gzip" || o === "x-gzip"
        ? s.concat(new DecompressionStream("gzip"))
        : o === "deflate"
          ? s.concat(new DecompressionStream("deflate"))
          : o === "br"
            ? s.concat(new gs())
            : ((s.length = 0), s),
    [],
  );
  return new ms(r);
}
function bs(e) {
  if (e.body === null) return null;
  const t = vs(e.headers.get("content-encoding") || "");
  return t ? (e.body.pipeTo(t.writable), t.readable) : null;
}
var xt = class extends Oe {
    constructor() {
      super(xt.symbol);
    }
    checkEnvironment() {
      return Rt("fetch");
    }
    async setup() {
      const e = globalThis.fetch;
      (S(!e[$], 'Failed to patch the "fetch" module: already patched.'),
        (globalThis.fetch = async (t, r) => {
          const s = kt(),
            o =
              typeof t == "string" && typeof location < "u" && !St(t)
                ? new URL(t, location.href)
                : t,
            n = new Request(o, r);
          t instanceof Request && Lt(n, t);
          const i = new D(),
            l = new R(n, {
              passthrough: async () => {
                this.logger.info(
                  "request has not been handled, passthrough...",
                );
                const a = n.clone(),
                  { error: c, data: u } = await Pt(() => e(n));
                if (c) return i.reject(c);
                if (
                  (this.logger.info("original fetch performed", u),
                  this.emitter.listenerCount("response") > 0)
                ) {
                  this.logger.info('emitting the "response" event...');
                  const h = u.clone();
                  await de(this.emitter, "response", {
                    response: h,
                    isMockedResponse: !1,
                    request: a,
                    requestId: s,
                  });
                }
                i.resolve(u);
              },
              respondWith: async (a) => {
                if (je(a)) {
                  (this.logger.info("request has errored!", { response: a }),
                    i.reject(W(a)));
                  return;
                }
                this.logger.info("received mocked response!", {
                  rawResponse: a,
                });
                const c = bs(a),
                  u = c === null ? a : new P(c, a);
                if ((P.setUrl(n.url, u), P.isRedirectResponse(u.status))) {
                  if (n.redirect === "error") {
                    i.reject(W("unexpected redirect"));
                    return;
                  }
                  if (n.redirect === "follow") {
                    ps(n, u).then(
                      (h) => {
                        i.resolve(h);
                      },
                      (h) => {
                        i.reject(h);
                      },
                    );
                    return;
                  }
                }
                (this.emitter.listenerCount("response") > 0 &&
                  (this.logger.info('emitting the "response" event...'),
                  await de(this.emitter, "response", {
                    response: u.clone(),
                    isMockedResponse: !0,
                    request: n,
                    requestId: s,
                  })),
                  i.resolve(u));
              },
              errorWith: (a) => {
                (this.logger.info("request has been aborted!", { reason: a }),
                  i.reject(a));
              },
            });
          return (
            this.logger.info("[%s] %s", n.method, n.url),
            this.logger.info("awaiting for the mocked response..."),
            this.logger.info(
              'emitting the "request" event for %s listener(s)...',
              this.emitter.listenerCount("request"),
            ),
            await Tt({
              request: n,
              requestId: s,
              emitter: this.emitter,
              controller: l,
            }),
            i
          );
        }),
        Object.defineProperty(globalThis.fetch, $, {
          enumerable: !0,
          configurable: !0,
          value: !0,
        }),
        this.subscriptions.push(() => {
          (Object.defineProperty(globalThis.fetch, $, { value: void 0 }),
            (globalThis.fetch = e),
            this.logger.info(
              'restored native "globalThis.fetch"!',
              globalThis.fetch.name,
            ));
        }));
    }
  },
  qt = xt;
qt.symbol = Symbol("fetch");
function ws(e, t) {
  const r = new Uint8Array(e.byteLength + t.byteLength);
  return (r.set(e, 0), r.set(t, e.byteLength), r);
}
var It = class {
    constructor(e, t) {
      ((this.NONE = 0),
        (this.CAPTURING_PHASE = 1),
        (this.AT_TARGET = 2),
        (this.BUBBLING_PHASE = 3),
        (this.type = ""),
        (this.srcElement = null),
        (this.currentTarget = null),
        (this.eventPhase = 0),
        (this.isTrusted = !0),
        (this.composed = !1),
        (this.cancelable = !0),
        (this.defaultPrevented = !1),
        (this.bubbles = !0),
        (this.lengthComputable = !0),
        (this.loaded = 0),
        (this.total = 0),
        (this.cancelBubble = !1),
        (this.returnValue = !0),
        (this.type = e),
        (this.target = (t == null ? void 0 : t.target) || null),
        (this.currentTarget = (t == null ? void 0 : t.currentTarget) || null),
        (this.timeStamp = Date.now()));
    }
    composedPath() {
      return [];
    }
    initEvent(e, t, r) {
      ((this.type = e), (this.bubbles = !!t), (this.cancelable = !!r));
    }
    preventDefault() {
      this.defaultPrevented = !0;
    }
    stopPropagation() {}
    stopImmediatePropagation() {}
  },
  Es = class extends It {
    constructor(e, t) {
      (super(e),
        (this.lengthComputable =
          (t == null ? void 0 : t.lengthComputable) || !1),
        (this.composed = (t == null ? void 0 : t.composed) || !1),
        (this.loaded = (t == null ? void 0 : t.loaded) || 0),
        (this.total = (t == null ? void 0 : t.total) || 0));
    }
  },
  ks = typeof ProgressEvent < "u";
function Ss(e, t, r) {
  const s = [
      "error",
      "progress",
      "loadstart",
      "loadend",
      "load",
      "timeout",
      "abort",
    ],
    o = ks ? ProgressEvent : Es;
  return s.includes(t)
    ? new o(t, {
        lengthComputable: !0,
        loaded: (r == null ? void 0 : r.loaded) || 0,
        total: (r == null ? void 0 : r.total) || 0,
      })
    : new It(t, { target: e, currentTarget: e });
}
function Mt(e, t) {
  if (!(t in e)) return null;
  if (Object.prototype.hasOwnProperty.call(e, t)) return e;
  const s = Reflect.getPrototypeOf(e);
  return s ? Mt(s, t) : null;
}
function Le(e, t) {
  return new Proxy(e, Ls(t));
}
function Ls(e) {
  const {
      constructorCall: t,
      methodCall: r,
      getProperty: s,
      setProperty: o,
    } = e,
    n = {};
  return (
    typeof t < "u" &&
      (n.construct = function (i, l, a) {
        const c = Reflect.construct.bind(null, i, l, a);
        return t.call(a, l, c);
      }),
    (n.set = function (i, l, a) {
      const c = () => {
        const u = Mt(i, l) || i,
          h = Reflect.getOwnPropertyDescriptor(u, l);
        return typeof (h == null ? void 0 : h.set) < "u"
          ? (h.set.apply(i, [a]), !0)
          : Reflect.defineProperty(u, l, {
              writable: !0,
              enumerable: !0,
              configurable: !0,
              value: a,
            });
      };
      return typeof o < "u" ? o.call(i, [l, a], c) : c();
    }),
    (n.get = function (i, l, a) {
      const c = () => i[l],
        u = typeof s < "u" ? s.call(i, [l, a], c) : c();
      return typeof u == "function"
        ? (...h) => {
            const f = u.bind(i, ...h);
            return typeof r < "u" ? r.call(i, [l, h], f) : f();
          }
        : u;
    }),
    n
  );
}
function Rs(e) {
  return [
    "application/xhtml+xml",
    "application/xml",
    "image/svg+xml",
    "text/html",
    "text/xml",
  ].some((r) => e.startsWith(r));
}
function Ps(e) {
  try {
    return JSON.parse(e);
  } catch {
    return null;
  }
}
function Cs(e, t) {
  const r = P.isResponseWithBody(e.status) ? t : null;
  return new P(r, {
    url: e.responseURL,
    status: e.status,
    statusText: e.statusText,
    headers: Ts(e.getAllResponseHeaders()),
  });
}
function Ts(e) {
  const t = new Headers(),
    r = e.split(/[\r\n]+/);
  for (const s of r) {
    if (s.trim() === "") continue;
    const [o, ...n] = s.split(": "),
      i = n.join(": ");
    t.append(o, i);
  }
  return t;
}
async function et(e) {
  const t = e.headers.get("content-length");
  return t != null && t !== "" ? Number(t) : (await e.arrayBuffer()).byteLength;
}
var V = Symbol("kIsRequestHandled"),
  xs = De(),
  Re = Symbol("kFetchRequest"),
  qs = class {
    constructor(e, t) {
      ((this.initialRequest = e),
        (this.logger = t),
        (this.method = "GET"),
        (this.url = null),
        (this[V] = !1),
        (this.events = new Map()),
        (this.uploadEvents = new Map()),
        (this.requestId = kt()),
        (this.requestHeaders = new Headers()),
        (this.responseBuffer = new Uint8Array()),
        (this.request = Le(e, {
          setProperty: ([r, s], o) => {
            switch (r) {
              case "ontimeout": {
                const n = r.slice(2);
                return (this.request.addEventListener(n, s), o());
              }
              default:
                return o();
            }
          },
          methodCall: ([r, s], o) => {
            switch (r) {
              case "open": {
                const [n, i] = s;
                return (
                  typeof i > "u"
                    ? ((this.method = "GET"), (this.url = tt(n)))
                    : ((this.method = n), (this.url = tt(i))),
                  (this.logger = this.logger.extend(
                    `${this.method} ${this.url.href}`,
                  )),
                  this.logger.info("open", this.method, this.url.href),
                  o()
                );
              }
              case "addEventListener": {
                const [n, i] = s;
                return (
                  this.registerEvent(n, i),
                  this.logger.info("addEventListener", n, i),
                  o()
                );
              }
              case "setRequestHeader": {
                const [n, i] = s;
                return (
                  this.requestHeaders.set(n, i),
                  this.logger.info("setRequestHeader", n, i),
                  o()
                );
              }
              case "send": {
                const [n] = s;
                this.request.addEventListener("load", () => {
                  if (typeof this.onResponse < "u") {
                    const a = Cs(this.request, this.request.response);
                    this.onResponse.call(this, {
                      response: a,
                      isMockedResponse: this[V],
                      request: l,
                      requestId: this.requestId,
                    });
                  }
                });
                const i = typeof n == "string" ? Or(n) : n,
                  l = this.toFetchApiRequest(i);
                ((this[Re] = l.clone()),
                  queueMicrotask(() => {
                    var a;
                    (
                      ((a = this.onRequest) == null
                        ? void 0
                        : a.call(this, {
                            request: l,
                            requestId: this.requestId,
                          })) || Promise.resolve()
                    ).finally(() => {
                      if (!this[V])
                        return (
                          this.logger.info(
                            "request callback settled but request has not been handled (readystate %d), performing as-is...",
                            this.request.readyState,
                          ),
                          xs &&
                            this.request.setRequestHeader(Zr, this.requestId),
                          o()
                        );
                    });
                  }));
                break;
              }
              default:
                return o();
            }
          },
        })),
        j(
          this.request,
          "upload",
          Le(this.request.upload, {
            setProperty: ([r, s], o) => {
              switch (r) {
                case "onloadstart":
                case "onprogress":
                case "onaboart":
                case "onerror":
                case "onload":
                case "ontimeout":
                case "onloadend": {
                  const n = r.slice(2);
                  this.registerUploadEvent(n, s);
                }
              }
              return o();
            },
            methodCall: ([r, s], o) => {
              switch (r) {
                case "addEventListener": {
                  const [n, i] = s;
                  return (
                    this.registerUploadEvent(n, i),
                    this.logger.info("upload.addEventListener", n, i),
                    o()
                  );
                }
              }
            },
          }),
        ));
    }
    registerEvent(e, t) {
      const s = (this.events.get(e) || []).concat(t);
      (this.events.set(e, s), this.logger.info('registered event "%s"', e, t));
    }
    registerUploadEvent(e, t) {
      const s = (this.uploadEvents.get(e) || []).concat(t);
      (this.uploadEvents.set(e, s),
        this.logger.info('registered upload event "%s"', e, t));
    }
    async respondWith(e) {
      if (((this[V] = !0), this[Re])) {
        const s = await et(this[Re]);
        (this.trigger("loadstart", this.request.upload, {
          loaded: 0,
          total: s,
        }),
          this.trigger("progress", this.request.upload, {
            loaded: s,
            total: s,
          }),
          this.trigger("load", this.request.upload, { loaded: s, total: s }),
          this.trigger("loadend", this.request.upload, {
            loaded: s,
            total: s,
          }));
      }
      (this.logger.info(
        "responding with a mocked response: %d %s",
        e.status,
        e.statusText,
      ),
        j(this.request, "status", e.status),
        j(this.request, "statusText", e.statusText),
        j(this.request, "responseURL", this.url.href),
        (this.request.getResponseHeader = new Proxy(
          this.request.getResponseHeader,
          {
            apply: (s, o, n) => {
              if (
                (this.logger.info("getResponseHeader", n[0]),
                this.request.readyState < this.request.HEADERS_RECEIVED)
              )
                return (
                  this.logger.info("headers not received yet, returning null"),
                  null
                );
              const i = e.headers.get(n[0]);
              return (
                this.logger.info('resolved response header "%s" to', n[0], i),
                i
              );
            },
          },
        )),
        (this.request.getAllResponseHeaders = new Proxy(
          this.request.getAllResponseHeaders,
          {
            apply: () => {
              if (
                (this.logger.info("getAllResponseHeaders"),
                this.request.readyState < this.request.HEADERS_RECEIVED)
              )
                return (
                  this.logger.info(
                    "headers not received yet, returning empty string",
                  ),
                  ""
                );
              const o = Array.from(e.headers.entries()).map(
                ([n, i]) => `${n}: ${i}`,
              ).join(`\r
`);
              return (
                this.logger.info("resolved all response headers to", o),
                o
              );
            },
          },
        )),
        Object.defineProperties(this.request, {
          response: {
            enumerable: !0,
            configurable: !1,
            get: () => this.response,
          },
          responseText: {
            enumerable: !0,
            configurable: !1,
            get: () => this.responseText,
          },
          responseXML: {
            enumerable: !0,
            configurable: !1,
            get: () => this.responseXML,
          },
        }));
      const t = await et(e.clone());
      (this.logger.info("calculated response body length", t),
        this.trigger("loadstart", this.request, { loaded: 0, total: t }),
        this.setReadyState(this.request.HEADERS_RECEIVED),
        this.setReadyState(this.request.LOADING));
      const r = () => {
        (this.logger.info("finalizing the mocked response..."),
          this.setReadyState(this.request.DONE),
          this.trigger("load", this.request, {
            loaded: this.responseBuffer.byteLength,
            total: t,
          }),
          this.trigger("loadend", this.request, {
            loaded: this.responseBuffer.byteLength,
            total: t,
          }));
      };
      if (e.body) {
        this.logger.info("mocked response has body, streaming...");
        const s = e.body.getReader(),
          o = async () => {
            const { value: n, done: i } = await s.read();
            if (i) {
              (this.logger.info("response body stream done!"), r());
              return;
            }
            (n &&
              (this.logger.info("read response body chunk:", n),
              (this.responseBuffer = ws(this.responseBuffer, n)),
              this.trigger("progress", this.request, {
                loaded: this.responseBuffer.byteLength,
                total: t,
              })),
              o());
          };
        o();
      } else r();
    }
    responseBufferToText() {
      return jr(this.responseBuffer);
    }
    get response() {
      if (
        (this.logger.info(
          "getResponse (responseType: %s)",
          this.request.responseType,
        ),
        this.request.readyState !== this.request.DONE)
      )
        return null;
      switch (this.request.responseType) {
        case "json": {
          const e = Ps(this.responseBufferToText());
          return (this.logger.info("resolved response JSON", e), e);
        }
        case "arraybuffer": {
          const e = Hr(this.responseBuffer);
          return (this.logger.info("resolved response ArrayBuffer", e), e);
        }
        case "blob": {
          const e =
              this.request.getResponseHeader("Content-Type") || "text/plain",
            t = new Blob([this.responseBufferToText()], { type: e });
          return (
            this.logger.info("resolved response Blob (mime type: %s)", t, e),
            t
          );
        }
        default: {
          const e = this.responseBufferToText();
          return (
            this.logger.info(
              'resolving "%s" response type as text',
              this.request.responseType,
              e,
            ),
            e
          );
        }
      }
    }
    get responseText() {
      if (
        (S(
          this.request.responseType === "" ||
            this.request.responseType === "text",
          "InvalidStateError: The object is in invalid state.",
        ),
        this.request.readyState !== this.request.LOADING &&
          this.request.readyState !== this.request.DONE)
      )
        return "";
      const e = this.responseBufferToText();
      return (this.logger.info('getResponseText: "%s"', e), e);
    }
    get responseXML() {
      if (
        (S(
          this.request.responseType === "" ||
            this.request.responseType === "document",
          "InvalidStateError: The object is in invalid state.",
        ),
        this.request.readyState !== this.request.DONE)
      )
        return null;
      const e = this.request.getResponseHeader("Content-Type") || "";
      return typeof DOMParser > "u"
        ? (console.warn(
            "Cannot retrieve XMLHttpRequest response body as XML: DOMParser is not defined. You are likely using an environment that is not browser or does not polyfill browser globals correctly.",
          ),
          null)
        : Rs(e)
          ? new DOMParser().parseFromString(this.responseBufferToText(), e)
          : null;
    }
    errorWith(e) {
      ((this[V] = !0),
        this.logger.info("responding with an error"),
        this.setReadyState(this.request.DONE),
        this.trigger("error", this.request),
        this.trigger("loadend", this.request));
    }
    setReadyState(e) {
      if (
        (this.logger.info(
          "setReadyState: %d -> %d",
          this.request.readyState,
          e,
        ),
        this.request.readyState === e)
      ) {
        this.logger.info("ready state identical, skipping transition...");
        return;
      }
      (j(this.request, "readyState", e),
        this.logger.info("set readyState to: %d", e),
        e !== this.request.UNSENT &&
          (this.logger.info('triggering "readystatechange" event...'),
          this.trigger("readystatechange", this.request)));
    }
    trigger(e, t, r) {
      const s = t[`on${e}`],
        o = Ss(t, e, r);
      (this.logger.info('trigger "%s"', e, r || ""),
        typeof s == "function" &&
          (this.logger.info('found a direct "%s" callback, calling...', e),
          s.call(t, o)));
      const n =
        t instanceof XMLHttpRequestUpload ? this.uploadEvents : this.events;
      for (const [i, l] of n)
        i === e &&
          (this.logger.info(
            'found %d listener(s) for "%s" event, calling...',
            l.length,
            e,
          ),
          l.forEach((a) => a.call(t, o)));
    }
    toFetchApiRequest(e) {
      this.logger.info("converting request to a Fetch API Request...");
      const t = e instanceof Document ? e.documentElement.innerText : e,
        r = new Request(this.url.href, {
          method: this.method,
          headers: this.requestHeaders,
          credentials: this.request.withCredentials ? "include" : "same-origin",
          body: ["GET", "HEAD"].includes(this.method.toUpperCase()) ? null : t,
        }),
        s = Le(r.headers, {
          methodCall: ([o, n], i) => {
            switch (o) {
              case "append":
              case "set": {
                const [l, a] = n;
                this.request.setRequestHeader(l, a);
                break;
              }
              case "delete": {
                const [l] = n;
                console.warn(
                  `XMLHttpRequest: Cannot remove a "${l}" header from the Fetch API representation of the "${r.method} ${r.url}" request. XMLHttpRequest headers cannot be removed.`,
                );
                break;
              }
            }
            return i();
          },
        });
      return (
        j(r, "headers", s),
        Lt(r, this.request),
        this.logger.info("converted request to a Fetch API Request!", r),
        r
      );
    }
  };
function tt(e) {
  return typeof location > "u"
    ? new URL(e)
    : new URL(e.toString(), location.href);
}
function j(e, t, r) {
  Reflect.defineProperty(e, t, { writable: !0, enumerable: !0, value: r });
}
function Is({ emitter: e, logger: t }) {
  return new Proxy(globalThis.XMLHttpRequest, {
    construct(s, o, n) {
      t.info("constructed new XMLHttpRequest");
      const i = Reflect.construct(s, o, n),
        l = Object.getOwnPropertyDescriptors(s.prototype);
      for (const c in l) Reflect.defineProperty(i, c, l[c]);
      const a = new qs(i, t);
      return (
        (a.onRequest = async function ({ request: c, requestId: u }) {
          const h = new R(c, {
            passthrough: () => {
              this.logger.info(
                "no mocked response received, performing request as-is...",
              );
            },
            respondWith: async (f) => {
              if (je(f)) {
                this.errorWith(new TypeError("Network error"));
                return;
              }
              await this.respondWith(f);
            },
            errorWith: (f) => {
              (this.logger.info("request errored!", { error: f }),
                f instanceof Error && this.errorWith(f));
            },
          });
          (this.logger.info("awaiting mocked response..."),
            this.logger.info(
              'emitting the "request" event for %s listener(s)...',
              e.listenerCount("request"),
            ),
            await Tt({ request: c, requestId: u, controller: h, emitter: e }));
        }),
        (a.onResponse = async function ({
          response: c,
          isMockedResponse: u,
          request: h,
          requestId: f,
        }) {
          (this.logger.info(
            'emitting the "response" event for %s listener(s)...',
            e.listenerCount("response"),
          ),
            e.emit("response", {
              response: c,
              isMockedResponse: u,
              request: h,
              requestId: f,
            }));
        }),
        a.request
      );
    },
  });
}
var Wt = class extends Oe {
    constructor() {
      super(Wt.interceptorSymbol);
    }
    checkEnvironment() {
      return Rt("XMLHttpRequest");
    }
    setup() {
      const e = this.logger.extend("setup");
      e.info('patching "XMLHttpRequest" module...');
      const t = globalThis.XMLHttpRequest;
      (S(
        !t[$],
        'Failed to patch the "XMLHttpRequest" module: already patched.',
      ),
        (globalThis.XMLHttpRequest = Is({
          emitter: this.emitter,
          logger: this.logger,
        })),
        e.info(
          'native "XMLHttpRequest" module patched!',
          globalThis.XMLHttpRequest.name,
        ),
        Object.defineProperty(globalThis.XMLHttpRequest, $, {
          enumerable: !0,
          configurable: !0,
          value: !0,
        }),
        this.subscriptions.push(() => {
          (Object.defineProperty(globalThis.XMLHttpRequest, $, {
            value: void 0,
          }),
            (globalThis.XMLHttpRequest = t),
            e.info(
              'native "XMLHttpRequest" module restored!',
              globalThis.XMLHttpRequest.name,
            ));
        }));
    }
  },
  At = Wt;
At.interceptorSymbol = Symbol("xhr");
function Ms(e, t) {
  const r = new Ie({ name: "fallback", interceptors: [new qt(), new At()] });
  return (
    r.on("request", async ({ request: s, requestId: o, controller: n }) => {
      const i = s.clone(),
        l = await dt(
          s,
          o,
          e.getRequestHandlers().filter(Ae("RequestHandler")),
          t,
          e.emitter,
          {
            onMockedResponse(a, { handler: c, parsedResult: u }) {
              t.quiet ||
                e.emitter.once("response:mocked", ({ response: h }) => {
                  c.log({ request: i, response: h, parsedResult: u });
                });
            },
          },
        );
      l && n.respondWith(l);
    }),
    r.on(
      "response",
      ({ response: s, isMockedResponse: o, request: n, requestId: i }) => {
        e.emitter.emit(o ? "response:mocked" : "response:bypass", {
          response: s,
          request: n,
          requestId: i,
        });
      },
    ),
    r.apply(),
    r
  );
}
function Ws(e = {}) {
  e.quiet ||
    console.log(
      `%c${d.formatMessage("Mocking disabled.")}`,
      "color:orangered;font-weight:bold;",
    );
}
var As = class extends Xt {
  constructor(...t) {
    super(...t);
    g(this, "context");
    (S(
      !De(),
      d.formatMessage(
        "Failed to execute `setupWorker` in a non-browser environment. Consider using `setupServer` for Node.js environment instead.",
      ),
    ),
      (this.context = this.createWorkerContext()));
  }
  createWorkerContext() {
    const t = new D();
    return {
      isMockingEnabled: !1,
      startOptions: null,
      workerPromise: t,
      registration: void 0,
      getRequestHandlers: () => this.handlersController.currentHandlers(),
      emitter: this.emitter,
      workerChannel: new cs({ worker: t }),
    };
  }
  async start(t = {}) {
    if (
      ("waitUntilReady" in t &&
        d.warn(
          'The "waitUntilReady" option has been deprecated. Please remove it from this "worker.start()" call. Follow the recommended Browser integration (https://mswjs.io/docs/integrations/browser) to eliminate any race conditions between the Service Worker registration and any requests made by your application on initial render.',
        ),
      this.context.isMockingEnabled)
    )
      return (
        d.warn(
          'Found a redundant "worker.start()" call. Note that starting the worker while mocking is already enabled will have no effect. Consider removing this "worker.start()" call.',
        ),
        this.context.registration
      );
    if (
      ((this.context.workerStoppedAt = void 0),
      (this.context.startOptions = ft(Pr, t)),
      vr({
        getUnhandledRequestStrategy: () =>
          this.context.startOptions.onUnhandledRequest,
        getHandlers: () => this.handlersController.currentHandlers(),
        onMockedConnection: (o) => {
          this.context.startOptions.quiet || Zt(o);
        },
        onPassthroughConnection() {},
      }),
      Ce.apply(),
      this.subscriptions.push(() => {
        Ce.dispose();
      }),
      !Te())
    ) {
      const o = Ms(this.context, this.context.startOptions);
      (this.subscriptions.push(() => {
        o.dispose();
      }),
        (this.context.isMockingEnabled = !0),
        yt({
          message: "Mocking enabled (fallback mode).",
          quiet: this.context.startOptions.quiet,
        }));
      return;
    }
    const s = await os(this.context)(this.context.startOptions, t);
    return ((this.context.isMockingEnabled = !0), s);
  }
  stop() {
    var t;
    if ((super.dispose(), !this.context.isMockingEnabled)) {
      d.warn(
        'Found a redundant "worker.stop()" call. Notice that stopping the worker after it has already been stopped has no effect. Consider removing this "worker.stop()" call.',
      );
      return;
    }
    ((this.context.isMockingEnabled = !1),
      (this.context.workerStoppedAt = Date.now()),
      this.context.emitter.removeAllListeners(),
      Te() &&
        (this.context.workerChannel.removeAllListeners("RESPONSE"),
        window.clearInterval(this.context.keepAliveInterval)),
      window.postMessage({ type: "msw/worker:stop" }),
      Ws({
        quiet: (t = this.context.startOptions) == null ? void 0 : t.quiet,
      }));
  }
};
function _s(...e) {
  return new As(...e);
}
var Ds = /\.(js|jsx|ts|tsx|mjs|woff|woff2|ttf|otf|eot)$/,
  Os = [
    "sb-common-assets",
    "node_modules",
    "node-modules",
    "hot-update.json",
    "__webpack_hmr",
    "iframe.html",
    "sb-vite",
    "@vite",
    "@react-refresh",
    "/virtual:",
    ".stories.",
    ".mdx",
  ],
  js = (e) => !!(Ds.test(e) || Os.some((r) => e.includes(r))),
  Hs = (e) =>
    typeof (e == null ? void 0 : e.onUnhandledRequest) == "string"
      ? e
      : {
          ...e,
          onUnhandledRequest: (...t) => {
            const [{ url: r }, s] = t;
            if (!js(r)) {
              if (!(e != null && e.onUnhandledRequest)) {
                s.warning();
                return;
              }
              typeof (e == null ? void 0 : e.onUnhandledRequest) ==
                "function" && e.onUnhandledRequest(...t);
            }
          },
        },
  N;
function Ns(e, t = []) {
  const r = _s(...t);
  return ((r.context.activationPromise = r.start(Hs(e))), (N = r), r);
}
function Us(e) {
  for (var t = [], r = 1; r < arguments.length; r++) t[r - 1] = arguments[r];
  var s = Array.from(typeof e == "string" ? [e] : e);
  s[s.length - 1] = s[s.length - 1].replace(/\r?\n([\t ]*)$/, "");
  var o = s.reduce(function (l, a) {
    var c = a.match(/\n([\t ]+|(?!\s).)/g);
    return c
      ? l.concat(
          c.map(function (u) {
            var h, f;
            return (f =
              (h = u.match(/[\t ]/g)) === null || h === void 0
                ? void 0
                : h.length) !== null && f !== void 0
              ? f
              : 0;
          }),
        )
      : l;
  }, []);
  if (o.length) {
    var n = new RegExp(
      `
[	 ]{` +
        Math.min.apply(Math, o) +
        "}",
      "g",
    );
    s = s.map(function (l) {
      return l.replace(
        n,
        `
`,
      );
    });
  }
  s[0] = s[0].replace(/^\r?\n/, "");
  var i = s[0];
  return (
    t.forEach(function (l, a) {
      var c = i.match(/(?:^|\n)( *)$/),
        u = c ? c[1] : "",
        h = l;
      (typeof l == "string" &&
        l.includes(`
`) &&
        (h = String(l)
          .split(
            `
`,
          )
          .map(function (f, w) {
            return w === 0 ? f : "" + u + f;
          }).join(`
`)),
        (i += h + s[a + 1]));
    }),
    i
  );
}
function $s(e) {
  let t = !1,
    r;
  return (...o) => (t || ((t = !0), (r = e(...o))), r);
}
function _t(e) {
  return $s(() => {
    console.warn(Us(e));
  });
}
var Bs = _t(`
[msw-storybook-addon] You are using parameters.msw as an Array instead of an Object with a property "handlers". This usage is deprecated and will be removed in the next release. Please use the Object syntax instead.

More info: https://github.com/mswjs/msw-storybook-addon/blob/main/MIGRATION.md#parametersmsw-array-notation-deprecated-in-favor-of-object-notation
`);
function Gs(e) {
  if ((N == null || N.resetHandlers(), e != null)) {
    if (Array.isArray(e) && e.length > 0) {
      (Bs(), N.use(...e));
      return;
    }
    if ("handlers" in e && e.handlers) {
      const t = Object.values(e.handlers)
        .filter(Boolean)
        .reduce((r, s) => r.concat(s), []);
      t.length > 0 && N.use(...t);
      return;
    }
  }
}
var Fs = _t(`
[msw-storybook-addon] The mswDecorator is deprecated and will be removed in the next release. Please use the mswLoader instead.

More info: https://github.com/mswjs/msw-storybook-addon/blob/main/MIGRATION.md#mswdecorator-is-deprecated-in-favor-of-mswloader
`),
  Xs = (e, t) => (Fs(), Gs(t.parameters.msw), e());
Ns({
  onUnhandledRequest: "bypass",
  serviceWorker: { url: "/mockServiceWorker.js" },
});
const Js = {
  decorators: [Xs],
  parameters: {
    actions: { argTypesRegex: "^on[A-Z].*" },
    controls: {
      matchers: { color: /(background|color)$/i, date: /Date$/i },
      hideNoControlsWarning: !0,
    },
    docs: { toc: !0 },
  },
};
export { Js as default };
