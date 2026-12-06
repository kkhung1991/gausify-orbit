// The gallery of a training host (/gallery.html): every test's pictures with
// their notes, and the model files, each with the pictures of the tests it
// belongs to. The host sends the index and the files (host/server.mjs,
// /api/gallery); docs/reports/tests/gallery.py writes the index. A splat
// opens in the shared-link viewer (web/src/share/). Independent of the app:
// it loads neither React nor the pipeline.

import "./gallery.css";
import { CATALOGS, initialLocale } from "../../../src/i18n/catalogs";
import { fmtBytes } from "../../../src/lib/format";
import { loadTrainHost, normalizeHostUrl } from "../../../src/lib/trainhost";
import type { ShareView } from "../../../src/lib/share";

interface Picture {
  file: string;
  name: string;
  note: string;
  width?: number;
  height?: number;
}
interface Test {
  id: string;
  number: number;
  folder: string;
  when: string;
  title: string;
  verdict?: string;
  cost?: string;
  where?: string;
  commit?: string;
  files?: string;
  tested?: string;
  settings?: string;
  result?: string;
  pictures: Picture[];
  models: string[];
}
interface Model {
  id: string;
  group: string;
  path: string;
  name: string;
  subject: string;
  size: string;
  note: string;
  tests: number[];
  research: boolean;
  kind: "splat" | "mesh";
  format: string;
  here?: boolean;
  bytes?: number;
  view?: ShareView;
}
interface Index {
  made: string;
  bucket: string;
  research: string;
  groups: { id: string; title: string; note: string }[];
  models: Model[];
  picks: { for: string; models: string[]; which: string; why: string }[];
  tests: Test[];
}
/** A picture as the lightbox pages through them. */
interface Shown {
  test: Test;
  picture: Picture;
}

const locale = initialLocale();
const t = CATALOGS[locale].gallery;
document.documentElement.lang = locale;
document.title = `${t.title} · Gausify Orbit`;

const page = document.getElementById("page")!;
const tabs = document.getElementById("tabs")!;
const light = document.getElementById("light")!;

type Child = Node | string | null | undefined | false;
function h<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, string | boolean | (() => void)> = {}, ...children: Child[]): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (typeof value === "function") el.addEventListener(key, value);
    else if (value === true) el.setAttribute(key, "");
    else if (value !== false) el.setAttribute(key, value);
  }
  for (const c of children) if (c) el.append(c);
  return el;
}

/** The notes' own marks, `code` and **bold**, and nothing else of HTML. */
function marked(text: string): DocumentFragment {
  const out = document.createDocumentFragment();
  for (const piece of text.split(/(\*\*[^*]+\*\*|`[^`]+`)/)) {
    if (piece.startsWith("**") && piece.length > 4) out.append(h("b", {}, piece.slice(2, -2)));
    else if (piece.startsWith("`") && piece.length > 2) out.append(h("code", {}, piece.slice(1, -1)));
    else out.append(piece);
  }
  return out;
}

/** A long note as paragraphs: a new one at each sentence that opens in bold. */
function paragraphs(text: string): HTMLElement[] {
  return text
    .replace(/([.:]) \*\*/g, "$1\n\n**")
    .split(/\n\s*\n/)
    .map((p) => h("p", {}, marked(p)));
}

// ---------- the host ----------

/** Where the gallery is: this page's own address when a host serves it, else
 *  the training host of the app's settings, with its access token. */
interface Host {
  base: string;
  token: string;
  remote: boolean;
}
let host: Host = { base: "", token: "", remote: false };
let index: Index;

async function connect(): Promise<Index> {
  const stored = loadTrainHost();
  const url = normalizeHostUrl(stored.url);
  const tries: Host[] = [{ base: "", token: url === location.origin ? stored.token : "", remote: false }];
  if (stored.backend !== "browser" && url && url !== location.origin) tries.push({ base: url, token: stored.token, remote: true });
  let last = "";
  for (const one of tries) {
    try {
      const res = await fetch(`${one.base}/api/gallery`, { headers: one.token ? { Authorization: `Bearer ${one.token}` } : {} });
      if (res.ok && (res.headers.get("content-type") ?? "").includes("json")) {
        host = one;
        return (await res.json()) as Index;
      }
      last = `HTTP ${res.status}`;
    } catch (e) {
      last = e instanceof Error ? e.message : String(e);
    }
  }
  throw new Error(last);
}

const kept = new Map<string, Promise<string>>();
/** An address an <img> or a link can use: the host's own, or, where the host
 *  wants its token (which neither can send), the file fetched with it. */
function address(path: string): Promise<string> {
  if (!host.token) return Promise.resolve(host.base + path);
  let got = kept.get(path);
  if (!got) {
    got = fetch(host.base + path, { headers: { Authorization: `Bearer ${host.token}` } })
      .then((res) => (res.ok ? res.blob() : Promise.reject(new Error(`HTTP ${res.status}`))))
      .then((blob) => URL.createObjectURL(blob));
    kept.set(path, got);
  }
  return got;
}
const encoded = (test: Test, picture: Picture) => `${encodeURIComponent(test.folder)}/${encodeURIComponent(picture.file)}`;

function image(path: string, alt: string): HTMLImageElement {
  const img = h("img", { alt, loading: "lazy", decoding: "async" });
  if (!host.token) img.src = host.base + path;
  else void address(path).then((url) => (img.src = url), () => img.classList.add("broken"));
  return img;
}

// ---------- pieces ----------

const testOf = (n: number) => index.tests.find((x) => x.number === n);
const modelOf = (id: string) => index.models.find((m) => m.id === id);
const sizeOf = (m: Model) => (m.bytes ? fmtBytes(m.bytes) : m.size);
/** The first picture of a model's tests: its face in the lists. */
function faceOf(m: Model): Shown | null {
  for (const n of m.tests) {
    const test = testOf(n);
    if (test?.pictures.length) return { test, picture: test.pictures[0] };
  }
  return null;
}

function badges(m: Model): HTMLElement {
  return h(
    "span",
    { class: "badges" },
    h("span", { class: "badge" }, m.kind === "mesh" ? t.mesh : t.splat),
    sizeOf(m) && h("span", { class: "badge" }, sizeOf(m)),
    m.research && h("span", { class: "badge warn", title: index.research }, t.researchOnly),
    !m.here && h("span", { class: "badge dim", title: t.notHereTitle }, t.notHere),
  );
}

function modelCard(m: Model): HTMLElement {
  const face = faceOf(m);
  return h(
    "a",
    { class: "card", href: `#/model/${encodeURIComponent(m.id)}` },
    h("div", { class: "thumb" }, face ? image(`/api/gallery/thumb/${encoded(face.test, face.picture)}`, "") : null),
    h("div", { class: "card-body" }, h("div", { class: "card-title" }, h("span", { class: "id" }, m.id), m.subject), h("p", { class: "clamp" }, marked(m.note)), badges(m)),
  );
}

function testCard(test: Test): HTMLElement {
  const first = test.pictures[0];
  return h(
    "a",
    { class: "card", href: `#/test/${test.number}` },
    h("div", { class: "thumb" }, first ? image(`/api/gallery/thumb/${encoded(test, first)}`, "") : null),
    h(
      "div",
      { class: "card-body" },
      h("div", { class: "card-title" }, h("span", { class: "id" }, test.id), test.title),
      test.verdict ? h("p", { class: "clamp" }, marked(test.verdict)) : null,
      h("span", { class: "badges" }, h("span", { class: "badge" }, test.when), test.cost ? h("span", { class: "badge" }, test.cost) : null, h("span", { class: "badge" }, t.pictures(test.pictures.length))),
    ),
  );
}

/** A test's pictures, each with its note under it; a click opens it large. */
function pictureGrid(test: Test, all: Shown[]): HTMLElement {
  return h(
    "div",
    { class: "pictures" },
    ...test.pictures.map((picture) => {
      const at = all.findIndex((s) => s.test === test && s.picture === picture);
      return h(
        "figure",
        {},
        h("button", { class: "thumb", type: "button", title: t.open, click: () => openLight(all, at) }, image(`/api/gallery/thumb/${encoded(test, picture)}`, picture.name)),
        h("figcaption", {}, h("b", {}, picture.name), " · ", marked(picture.note)),
      );
    }),
  );
}

// ---------- the lightbox ----------

let showing: { all: Shown[]; at: number; full: boolean } | null = null;

function openLight(all: Shown[], at: number) {
  showing = { all, at, full: false };
  drawLight();
}
function closeLight() {
  showing = null;
  light.hidden = true;
  light.replaceChildren();
}
function step(by: number) {
  if (!showing) return;
  showing = { ...showing, at: (showing.at + by + showing.all.length) % showing.all.length, full: false };
  drawLight();
}
function drawLight() {
  if (!showing) return;
  const { all, at, full } = showing;
  const { test, picture } = all[at];
  const path = `/api/gallery/picture/${encoded(test, picture)}`;
  const img = image(path, picture.name);
  img.removeAttribute("loading");
  img.title = full ? t.fit : t.fullSize;
  img.addEventListener("click", () => {
    if (!showing) return;
    showing = { ...showing, full: !showing.full };
    drawLight();
  });
  const fullLink = h("a", { class: "btn", target: "_blank", rel: "noreferrer" }, t.newTab);
  void address(path).then((url) => (fullLink.href = url));
  light.replaceChildren(
    h("div", { class: `stage${full ? " full" : ""}` }, img),
    h(
      "div",
      { class: "caption" },
      h(
        "div",
        { class: "caption-text" },
        h("div", { class: "caption-title" }, h("a", { href: `#/test/${test.number}`, click: closeLight }, `${test.id} · ${test.title}`), ` · ${picture.name} · ${t.count(at + 1, all.length)}`),
        h("p", {}, marked(picture.note)),
        test.verdict ? h("p", { class: "muted" }, h("b", {}, `${t.verdict}: `), marked(test.verdict)) : null,
      ),
      h(
        "div",
        { class: "caption-tools" },
        h("button", { class: "btn", type: "button", click: () => step(-1) }, `← ${t.prev}`),
        h("button", { class: "btn", type: "button", click: () => step(1) }, `${t.next} →`),
        fullLink,
        h("button", { class: "btn", type: "button", click: closeLight }, t.close),
      ),
    ),
  );
  light.hidden = false;
}
addEventListener("keydown", (e) => {
  if (!showing) return;
  if (e.key === "Escape") closeLight();
  else if (e.key === "ArrowLeft") step(-1);
  else if (e.key === "ArrowRight") step(1);
});

// ---------- the pages ----------

let subject = "";

function modelsPage(): Child[] {
  const subjects = [...new Set(index.models.map((m) => m.subject))];
  const filter = h(
    "div",
    { class: "filter" },
    ...["", ...subjects].map((s) =>
      h(
        "button",
        {
          class: `chip${s === subject ? " on" : ""}`,
          type: "button",
          click: () => {
            subject = s;
            draw();
          },
        },
        s || t.allSubjects,
      ),
    ),
  );
  const picks =
    !subject && index.picks.length
      ? h(
          "section",
          {},
          h("h2", {}, t.whichOne),
          h(
            "div",
            { class: "picks" },
            ...index.picks.map((p) =>
              h(
                "div",
                { class: "pick" },
                h("div", { class: "pick-for" }, p.for),
                h(
                  "div",
                  { class: "badges" },
                  ...p.models.map((id) => {
                    const m = modelOf(id);
                    return h("a", { class: "badge link", href: m ? `#/model/${encodeURIComponent(id)}` : `#group-${id}` }, id);
                  }),
                ),
                h("p", {}, marked(p.why)),
              ),
            ),
          ),
        )
      : null;
  const groups = index.groups.map((g) => {
    const mine = index.models.filter((m) => m.group === g.id && (!subject || m.subject === subject));
    if (!mine.length) return null;
    return h("section", { id: `group-${g.id}` }, h("h2", {}, h("span", { class: "id" }, g.id), g.title), g.note ? h("p", { class: "muted" }, marked(g.note)) : null, h("div", { class: "cards" }, ...mine.map(modelCard)));
  });
  return [h("p", { class: "note" }, index.research), filter, picks, ...groups];
}

function testsPage(): Child[] {
  return [h("div", { class: "cards" }, ...[...index.tests].reverse().map(testCard))];
}

function modelPage(m: Model): Child[] {
  const group = index.groups.find((g) => g.id === m.group);
  const tests = m.tests.map(testOf).filter((x): x is Test => !!x);
  const all = tests.flatMap((test) => test.pictures.map((picture) => ({ test, picture })));
  const download = h("a", { class: "btn" }, `${t.download} · ${sizeOf(m)}`);
  if (m.here) {
    if (!host.token) download.href = `${host.base}/api/gallery/model/${encodeURIComponent(m.id)}/file?download`;
    else {
      // The token can't ride on a link: fetched when asked for, then saved.
      download.href = "#";
      download.addEventListener("click", (e) => {
        e.preventDefault();
        void address(`/api/gallery/model/${encodeURIComponent(m.id)}/file`).then((url) => h("a", { href: url, download: m.name }).click());
      });
    }
  }
  return [
    h("a", { class: "back", href: "#/models" }, `← ${t.models}`),
    h("h1", {}, h("span", { class: "id" }, m.id), `${m.subject} · ${group?.title ?? ""}`),
    badges(m),
    h("p", { class: "lead" }, marked(m.note)),
    h("p", { class: "muted" }, h("code", {}, index.bucket + m.path)),
    m.research ? h("p", { class: "note" }, index.research) : null,
    m.here
      ? h("div", { class: "tools" }, m.kind === "splat" && m.format === "ply" ? h("a", { class: "btn primary", href: `/share.html?gallery=${encodeURIComponent(m.id)}${host.remote ? "&host=1" : ""}` }, t.open3d) : null, download)
      : h("p", { class: "muted" }, t.notHereTitle),
    ...tests.flatMap((test) => [
      h("h2", {}, h("a", { href: `#/test/${test.number}` }, h("span", { class: "id" }, test.id), test.title)),
      test.verdict ? h("p", {}, h("b", {}, `${t.verdict}: `), marked(test.verdict)) : null,
      pictureGrid(test, all),
    ]),
    tests.length ? null : h("p", { class: "muted" }, t.noPictures),
  ];
}

function testPage(test: Test): Child[] {
  const all = test.pictures.map((picture) => ({ test, picture }));
  const part = (title: string, text: string | undefined, open = false) => (text ? h("details", { open }, h("summary", {}, title), ...paragraphs(text)) : null);
  const models = test.models.map(modelOf).filter((m): m is Model => !!m);
  return [
    h("a", { class: "back", href: "#/tests" }, `← ${t.tests}`),
    h("h1", {}, h("span", { class: "id" }, test.id), test.title),
    h(
      "span",
      { class: "badges" },
      h("span", { class: "badge" }, `${test.when} UTC`),
      test.cost ? h("span", { class: "badge" }, test.cost) : null,
      test.where ? h("span", { class: "badge" }, test.where) : null,
      test.commit ? h("span", { class: "badge" }, `${t.code} ${test.commit}`) : null,
    ),
    test.verdict ? h("p", { class: "lead" }, h("b", {}, `${t.verdict}: `), marked(test.verdict)) : null,
    models.length ? h("div", { class: "badges" }, h("span", { class: "muted" }, `${t.models}:`), ...models.map((m) => h("a", { class: "badge link", href: `#/model/${encodeURIComponent(m.id)}`, title: m.note }, m.id))) : null,
    part(t.tested, test.tested),
    part(t.settings, test.settings),
    part(t.result, test.result, true),
    test.files ? h("p", { class: "muted" }, `${t.files}: `, h("code", {}, test.files)) : null,
    h("h2", {}, t.pictures(test.pictures.length)),
    pictureGrid(test, all),
  ];
}

function draw() {
  closeLight();
  const [, kind = "models", id = ""] = decodeURIComponent(location.hash).split("/");
  const model = kind === "model" ? modelOf(id) : undefined;
  const test = kind === "test" ? testOf(Number(id)) : undefined;
  const tab = model || kind === "models" ? "models" : "tests";
  tabs.replaceChildren(
    h("a", { class: `tab${tab === "models" ? " on" : ""}`, href: "#/models" }, `${t.models} · ${index.models.length}`),
    h("a", { class: `tab${tab === "tests" ? " on" : ""}`, href: "#/tests" }, `${t.tests} · ${index.tests.length}`),
  );
  page.replaceChildren(...(model ? modelPage(model) : test ? testPage(test) : tab === "tests" ? testsPage() : modelsPage()).filter((c): c is Node | string => !!c));
  if (model || test) scrollTo(0, 0);
}

connect().then(
  (got) => {
    index = got;
    addEventListener("hashchange", draw);
    draw();
  },
  (e) => page.replaceChildren(h("div", { class: "empty" }, h("h1", {}, t.none), h("p", {}, t.noneBody), h("p", { class: "muted" }, e instanceof Error ? e.message : String(e)), h("a", { class: "btn primary", href: "/" }, t.toApp))),
);
