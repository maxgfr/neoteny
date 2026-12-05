// The page: panels of SPEC §11.2 (Talk, Memory off, Pebbles, Visits, Own life). All work happens in
// the one Worker (src/worker.ts); this file renders and forwards.

import "./style.css";
import { type Key, applyStrings, formatBytes, formatDuration, formatNumber, t } from "./i18n";
import type {
  Addressed,
  Answer,
  Device,
  EventReport,
  InitOptions,
  PebbleView,
  Progress,
  Mode,
  ReadyInfo,
  Request,
  Runtime,
  StoreSummary,
  TokenTrace,
  WorkerMessage,
} from "./protocol";
import { type Examples, type QuickResult, type Step, examplesScenario, parseScenario, readSet, runQuickTest, summarise } from "./quicktest";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const params = new URLSearchParams(location.search);

// ------------------------------------------------------------------ worker client

let worker: Worker | undefined;
let nextId = 1;
const pending = new Map<
  number,
  { resolve: (v: unknown) => void; reject: (e: Error) => void; onProgress?: (p: Progress) => void; onToken?: (lane: "open" | "closed", t: TokenTrace) => void }
>();

function request<T>(
  req: Request,
  hooks: { onProgress?: (p: Progress) => void; onToken?: (lane: "open" | "closed", t: TokenTrace) => void } = {},
): Promise<T> {
  if (!worker) throw new Error("not started");
  const id = nextId++;
  return new Promise<T>((resolve, reject) => {
    pending.set(id, { resolve: resolve as (v: unknown) => void, reject, ...hooks });
    worker!.postMessage({ id, req });
  });
}

function startWorker(): void {
  worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  worker.addEventListener("message", (ev: MessageEvent<WorkerMessage>) => {
    const m = ev.data;
    const p = pending.get(m.id);
    if (!p) return;
    if (m.kind === "progress") p.onProgress?.(m.progress);
    else if (m.kind === "token") p.onToken?.(m.lane, m.token);
    else {
      pending.delete(m.id);
      if (m.ok) p.resolve(m.value);
      else p.reject(new Error(m.error));
    }
  });
}

// ------------------------------------------------------------------ settings

const RUNTIME_KEY = "poucet.runtime";
const DEVICE_KEY = "poucet.device";
const STARTED_KEY = "poucet.started";
const EXPLORATORY_KEY = "poucet.exploratory.habit";
const MODEL_KEY = "poucet.model";
const SHOW_ALL_KEY = "poucet.showAll";
const FAST_KEY = "poucet.fast";

/** "Show everything": the detailed view (reserve, the full ledger, read sets, timings). */
const showAll = () => localStorage.getItem(SHOW_ALL_KEY) === "1";
/** Fast mode: no memory-cut twin answer. */
const fastMode = () => localStorage.getItem(FAST_KEY) === "1";

/**
 * Model source: `demo` (default) is the demo build of issue #24 (maxgfr/poucet-demo, exploratory,
 * not pre-registered, trained on visitor-style lines); `canonical` is the canonical base of M2
 * (maxgfr/poucet). Each has its own manifest with its day constants.
 */
type ModelSource = "demo" | "canonical";
const MANIFESTS: Record<ModelSource, string> = { demo: "manifest.json", canonical: "manifest-canonical.json" };

function settings(): { runtime: Runtime; device: Device; model: ModelSource; mode?: Mode } {
  const runtime = (params.get("runtime") ?? localStorage.getItem(RUNTIME_KEY) ?? "webslm") as Runtime;
  const device = (params.get("device") ?? localStorage.getItem(DEVICE_KEY) ?? "auto") as Device;
  const model = params.get("model") ?? localStorage.getItem(MODEL_KEY) ?? "demo";
  // chat mode, chat mode by meaning or the stream path (issue #38): the manifest's default unless `?mode=` says otherwise
  const mode = params.get("mode");
  return {
    runtime: runtime === "engine" ? "engine" : "webslm",
    device: device === "cpu" || device === "webgpu" ? device : "auto",
    model: model === "canonical" ? "canonical" : "demo",
    mode: mode === "chat" || mode === "chat-meaning" || mode === "stream" ? mode : undefined,
  };
}

function testGates(): Record<string, number> | undefined {
  const g: Record<string, number> = {};
  for (const k of ["liveCap", "reserveCap", "tauOpen"]) {
    const v = params.get(k);
    if (v !== null) g[k] = Number(v);
  }
  return Object.keys(g).length ? g : undefined;
}

// ------------------------------------------------------------------ state

let ready: ReadyInfo | undefined;
let lastStore: StoreSummary | undefined;
let showReserve = false;
let examples: Examples | undefined;
/** The quick test: running, a stop asked, and its last result (re-rendered when the view changes). */
let testing = false;
let stopAsked = false;
let lastQuick: QuickResult | undefined;

// ------------------------------------------------------------------ rendering helpers

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function receipt(reports: EventReport[]): string {
  const parts: string[] = [];
  for (const r of reports) {
    if (r.wrote) parts.push(t("receipt.wrote", { id: r.wrote }));
    for (const c of r.credited) {
      if (c.relief > 0) parts.push(t("receipt.credited", { id: c.pebble, nats: formatNumber(c.relief, 1) }));
      else parts.push(t("receipt.harmed", { id: c.pebble, nats: formatNumber(c.relief, 1) }));
    }
    if (r.reinstated) parts.push(t("receipt.reinstated", { id: r.reinstated }));
    for (const id of r.toReserve) parts.push(t("receipt.toReserve", { id }));
    for (const id of r.erased) parts.push(t("receipt.erased", { id }));
  }
  return parts.length ? parts.join(" · ") : t("receipt.nothing");
}

const tip = () => $("tip");

function showTip(target: HTMLElement, tr: TokenTrace): void {
  const box = tip();
  box.replaceChildren();
  const dl = el("dl");
  const add = (k: Key, v: string) => {
    dl.append(el("dt", undefined, t(k)), el("dd", undefined, v));
  };
  add("tip.readout", t(`readout.${tr.readout}` as Key));
  add("tip.pOpen", formatNumber(tr.pOpen, 3));
  add("tip.pClosed", formatNumber(tr.pClosed, 3));
  add("tip.mass", formatNumber(tr.memoryMass, 3));
  box.append(dl);
  const head = el("div", undefined, tr.sources.length ? t("tip.sources") : t("tip.noSources"));
  head.style.marginTop = "0.35rem";
  box.append(head);
  if (tr.sources.length) {
    const ul = el("ul");
    for (const s of tr.sources) ul.append(el("li", undefined, `#${s.pebble} (${formatNumber(s.mass, 2)}): ${s.text.trim()}`));
    box.append(ul);
  }
  box.hidden = false;
  const r = target.getBoundingClientRect();
  const w = box.offsetWidth;
  box.style.left = `${Math.max(8, Math.min(window.innerWidth - w - 8, r.left))}px`;
  box.style.top = `${r.bottom + 6}px`;
}

function tokenSpan(tr: TokenTrace): HTMLSpanElement {
  const s = el("span", `tok ${tr.readout}`, tr.text);
  s.tabIndex = 0;
  s.dataset.readout = tr.readout;
  s.addEventListener("mouseenter", () => showTip(s, tr));
  s.addEventListener("focus", () => showTip(s, tr));
  s.addEventListener("mouseleave", () => (tip().hidden = true));
  s.addEventListener("blur", () => (tip().hidden = true));
  return s;
}

function answerBox(labelKey: Key, lane: "open" | "closed"): { box: HTMLDivElement; body: HTMLSpanElement } {
  const box = el("div", "answer");
  box.dataset.lane = lane;
  box.append(el("span", "label", t(labelKey)));
  const body = el("span", "body");
  box.append(body);
  return { box, body };
}

function finishAnswer(box: HTMLDivElement, body: HTMLSpanElement, a: Answer): void {
  body.replaceChildren();
  if (a.unknown) {
    body.append(el("span", "dk", t("talk.unknown")));
    box.dataset.unknown = "true";
  } else {
    for (const tr of a.tokens) body.append(tokenSpan(tr));
  }
  box.dataset.text = a.text;
  box.dataset.ids = a.tokens.map((x) => x.id).join(",");
  const sp = el("span", "speed", t("talk.speed", { rate: formatNumber(a.tokensPerSecond, 0) }));
  box.insertBefore(sp, box.firstChild);
  // shown with "Show everything": what the pointer read, and the time of the answer
  const reads = readSet(a);
  const d = el("p", "detail small muted");
  d.textContent = `${
    reads.length
      ? t("detail.reads", { list: reads.map((r) => `#${r.pebble} ${formatNumber(r.weight, 2)} "${r.text}"`).join(" · ") })
      : t("detail.noReads")
  } · ${t("detail.time", { s: formatNumber(a.seconds, 2) })}`;
  box.append(d);
}

function skippedAnswer(box: HTMLDivElement, body: HTMLSpanElement): void {
  body.replaceChildren(el("span", "muted", t("talk.skipped")));
  box.dataset.skipped = "true";
}

// ------------------------------------------------------------------ talk

async function say(text: string): Promise<void> {
  const lines = text
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);
  for (const line of lines) {
    if (line.endsWith("?")) await askLine(line);
    else await feedLine(line);
  }
  await refresh();
}

async function feedLine(line: string): Promise<EventReport[]> {
  const li = el("li", "entry");
  li.dataset.kind = "fed";
  const p = el("p", "said");
  p.append(el("span", "who", t("talk.you")), document.createTextNode(line));
  const rc = el("p", "receipt", t("talk.thinking"));
  li.append(p, rc);
  addEntry(li);
  const reports = await request<EventReport[]>({ type: "feed", text: `${line}\n` });
  rc.textContent = receipt(reports);
  li.dataset.wrote = reports.filter((r) => r.wrote).map((r) => r.wrote).join(",");
  return reports;
}

async function askLine(q: string, twin = !fastMode()): Promise<{ open: Answer; closed?: Answer; address?: Addressed[] }> {
  const li = el("li", "entry");
  li.dataset.kind = "asked";
  const p = el("p", "said");
  p.append(el("span", "who", t("talk.you")), document.createTextNode(q));
  const answers = el("div", "answers");
  const open = answerBox("talk.withMemory", "open");
  const closed = answerBox("talk.memoryOff", "closed");
  answers.append(open.box, closed.box);
  li.append(p, answers);
  addEntry(li);
  const res = await request<{ open: Answer; closed?: Answer; address?: Addressed[] }>(
    { type: "ask", question: q, twin },
    {
      onToken: (lane, tr) => (lane === "open" ? open : closed).body.append(tokenSpan(tr)),
    },
  );
  finishAnswer(open.box, open.body, res.open);
  if (res.closed) finishAnswer(closed.box, closed.body, res.closed);
  else skippedAnswer(closed.box, closed.body);
  if (res.address) {
    li.dataset.address = res.address.map((x) => x.pebble).join(",");
    li.append(
      el("p", "detail small muted", t("detail.address", { list: res.address.map((x) => `#${x.pebble} ${formatNumber(x.cos, 3)}`).join(" · ") || "—" })),
    );
  }
  li.dataset.done = "true";
  return res;
}

/** Poucet's own preamble (issue #33): read at the start of every visit, never stored. */
function renderPreamble(text: string | undefined): void {
  if (!text) return;
  const li = el("li", "entry");
  li.dataset.kind = "preamble";
  for (const line of text.split("\n").filter(Boolean)) {
    const p = el("p", "said");
    p.append(el("span", "who", t("talk.poucet")), document.createTextNode(line));
    li.append(p);
  }
  li.append(el("p", "receipt", t("talk.preamble")));
  addEntry(li);
}

function addEntry(li: HTMLLIElement): void {
  const list = $("transcript");
  list.append(li);
  $("transcript-empty").hidden = true;
  list.scrollTop = list.scrollHeight;
}

// ------------------------------------------------------------------ pebbles and life

async function refresh(): Promise<void> {
  const [rows, store] = await Promise.all([
    request<PebbleView[]>({ type: "pebbles", reserve: showReserve || showAll() }),
    request<StoreSummary>({ type: "store" }),
  ]);
  lastStore = store;
  renderPebbles(rows);
  renderLife(store);
  renderQuickNote();
}

function renderPebbles(rows: PebbleView[]): void {
  const body = $("pebble-table").querySelector("tbody")!;
  body.replaceChildren();
  for (const p of [...rows].reverse()) {
    const tr = el("tr");
    tr.dataset.id = p.id;
    tr.dataset.status = p.status;
    if (p.pinned) tr.classList.add("pinned");
    const text = el("td", undefined, p.text.trim());
    text.title = `#${p.id}`;
    const status = el("td");
    status.append(el("span", `status ${p.status}`, t(`status.${p.status}` as Key)));
    const actions = el("td", "actions");
    const pin = el("button", "ghost", p.pinned ? t("pebbles.unpin") : t("pebbles.pin"));
    pin.type = "button";
    pin.disabled = testing;
    pin.addEventListener("click", async () => {
      await request({ type: "pin", id: p.id, on: !p.pinned });
      await refresh();
    });
    const forget = el("button", "ghost danger", t("pebbles.forget"));
    forget.type = "button";
    forget.disabled = testing;
    forget.addEventListener("click", async () => {
      if (!confirm(t("pebbles.forget.confirm", { id: p.id }))) return;
      await request({ type: "forget", id: p.id });
      await refresh();
    });
    actions.append(pin, forget);
    tr.append(
      text,
      el("td", undefined, t(`origin.${p.origin}` as Key)),
      status,
      el("td", "num", formatNumber(p.E, 1)),
      el("td", "num", String(p.r - p.h)),
      // the full ledger, shown with "Show everything"
      el("td", "num detail", String(p.r)),
      el("td", "num detail", String(p.h)),
      el("td", "num detail", String(p.hits)),
      el("td", "num detail", String(p.recur)),
      el("td", "num detail", Number.isFinite(p.surprise) ? formatNumber(p.surprise, 1) : "—"),
      el("td", "num", t("pebbles.age.days", { n: p.ageDays })),
      actions,
    );
    body.append(tr);
  }
  $("pebbles-empty").hidden = rows.length > 0;
}

function renderLife(s: StoreSummary): void {
  $("pebble-count").textContent = t("pebbles.count", { live: s.live, reserve: s.reserve });
  $("life-day").textContent = t("life.day", { day: s.day });
  $("life-store").textContent = t("life.store", { bytes: formatBytes(s.bytes) });
  document.body.dataset.stateHash = s.stateHash;
}

function renderVisit(info: ReadyInfo): void {
  const v = info.visit;
  const b = $("visits");
  b.replaceChildren();
  b.classList.toggle("warn", !v.first && !v.verified);
  const say = (s: string) => b.append(el("div", undefined, s));
  if (v.first) say(t("visits.first"));
  else {
    const days = formatDuration(v.secondsAway);
    say(v.folded ? t("visits.back.folded", { days, pebbles: v.pebbles, folded: v.folded }) : t("visits.back", { days, pebbles: v.pebbles }));
    if (v.recoveredFromBackup) say(t("visits.recovered"));
    if (v.verified) say(t("visits.verified", { hash: v.foundHash.slice(0, 12) }));
    else if (v.expectedHash) say(t("visits.mismatch", { expected: v.expectedHash.slice(0, 12), found: v.foundHash.slice(0, 12) }));
  }
  b.dataset.verified = String(v.verified);
  b.hidden = false;
}

/**
 * "Try these": example facts and questions in English (the model is English-only), rendered from
 * dev frames of the visitor world (web/public/examples.json; never test frames or probe items).
 * A click puts the line in the box; the visitor sends it.
 */
async function renderExamples(): Promise<void> {
  try {
    const r = await fetch(new URL("examples.json", document.baseURI).href);
    if (!r.ok) return;
    const ex = (await r.json()) as Examples;
    examples = ex;
    $("quick-run").hidden = false;
    const fill = (id: string, lines: string[]) => {
      const ul = $(id);
      ul.replaceChildren();
      for (const s of lines) {
        const b = el("button", undefined, s);
        b.type = "button";
        b.lang = "en";
        b.addEventListener("click", () => {
          const line = $<HTMLTextAreaElement>("line");
          line.value = s;
          line.focus();
        });
        const li = el("li");
        li.append(b);
        ul.append(li);
      }
    };
    fill("examples-facts", ex.facts);
    fill("examples-questions", ex.questions);
    $("examples").hidden = false;
  } catch {
    // no examples: the page works without them
  }
}

function renderExploratory(info: ReadyInfo): void {
  const x = info.exploratory;
  // the exploratory habits were folded on the canonical base: never offered with another model
  $("exploratory").hidden = !x.available || settings().model !== "canonical";
  // one entry per habit file, set by set and nights in order; each file is the whole habit up to its night
  const sel = $<HTMLSelectElement>("exploratory-select");
  sel.replaceChildren();
  const none = document.createElement("option");
  none.value = "";
  none.textContent = t("life.nights.exploratory.none");
  sel.append(none);
  for (const h of x.habits) {
    const o = document.createElement("option");
    o.value = h.id;
    o.textContent = t("life.nights.exploratory.option", { set: h.set.toUpperCase(), night: h.night });
    sel.append(o);
  }
  sel.value = x.applied && x.appliedId ? x.appliedId : "";
  const msg = $("exploratory-msg");
  msg.textContent = x.error
    ? t("life.nights.exploratory.failed", { error: x.error })
    : x.applied
      ? t("life.nights.exploratory.applied", { night: x.night ?? "?" })
      : "";
  if (x.refused) console.warn(`exploratory habit not offered: ${x.refused}`);
  document.body.dataset.exploratory = x.applied ? "applied" : x.available ? "available" : x.refused ? "refused" : "none";
}

/** Chat mode, chat mode by meaning or the stream path (issue #38), said under the Talk box. */
function renderMode(info: ReadyInfo): void {
  const p = $("talk-mode");
  document.body.dataset.mode = info.mode;
  if (info.mode === "chat-meaning" && info.address)
    p.textContent = t("talk.mode.chatMeaning", { repo: info.address.repo, license: info.address.license });
  else if (info.mode === "chat") p.textContent = t("talk.mode.chat");
  else if (info.chatAvailable) p.textContent = t("talk.mode.stream");
  p.hidden = !(info.mode !== "stream" || info.chatAvailable);
}

function renderFooter(info: ReadyInfo): void {
  const m = $("foot-model");
  const sha = info.baseSha256.slice(0, 12);
  m.textContent = `${t("footer.model")}: ${info.modelRepo} · ${info.modelFile} ${sha}… · ${
    info.filesVerified ? t("footer.verified") : ""
  }`;
  $("foot-runtime").textContent = `${t("footer.runtime")}: ${info.backend}`;
  const a = info.address;
  $("foot-address").textContent = a ? `${t("footer.address")}: ${a.repo} @ ${a.revision.slice(0, 8)} (${a.license}), τ = ${formatNumber(a.tau, 3)}` : "";
  $("foot-address").hidden = !a;
  document.body.dataset.runtime = info.runtime;
  document.body.dataset.backend = info.backend;
}

// ------------------------------------------------------------------ quick test

/** The controls that would act on the visitor's memory, off while the test runs on a clean one. */
function setTesting(on: boolean): void {
  testing = on;
  document.body.dataset.testing = String(on);
  for (const id of ["send", "quick-run", "quick-own-run", "reset", "export"]) $<HTMLButtonElement>(id).disabled = on;
  $<HTMLInputElement>("import").disabled = on;
  $("quick-stop").hidden = !on;
  $<HTMLButtonElement>("quick-stop").disabled = false;
}

function noteEntry(text: string): void {
  const li = el("li", "entry note");
  li.dataset.kind = "note";
  li.append(el("p", "receipt", text));
  addEntry(li);
}

/**
 * Run a scenario as the visitor would type it, on a clean memory: the worker keeps the visitor's
 * store aside (nothing is saved meanwhile), starts a fresh visit on an empty store, and puts the
 * visitor's store back at the end, even after an error or a stop.
 */
async function quickTest(steps: Step[]): Promise<void> {
  if (testing || !steps.length) return;
  setTesting(true);
  stopAsked = false;
  lastQuick = undefined;
  renderQuick();
  const twin = !fastMode();
  const progress = $("quick-progress");
  progress.textContent = t("quick.progress", { done: 0, total: steps.length });
  noteEntry(t("quick.started"));
  try {
    await request({ type: "scratch", on: true });
    await refresh();
    lastQuick = await runQuickTest(
      steps,
      { feed: (line) => feedLine(line), ask: (line, tw) => askLine(line, tw) },
      {
        twin,
        stopped: () => stopAsked,
        onStep: (r) => {
          lastQuick = r;
          progress.textContent = t("quick.progress", { done: r.done, total: r.total });
          renderQuick();
          void refresh();
        },
      },
    );
    progress.textContent =
      lastQuick.done < lastQuick.total ? t("quick.stopped", { done: lastQuick.done, total: lastQuick.total }) : t("quick.done");
  } catch (e) {
    progress.textContent = t("error.generic", { error: (e as Error).message });
  } finally {
    try {
      await request({ type: "scratch", on: false });
      noteEntry(t("quick.restored"));
    } catch (e) {
      noteEntry(t("error.generic", { error: (e as Error).message }));
    }
    renderQuick();
    setTesting(false);
    await refresh();
  }
}

function mark(ok: boolean | undefined): HTMLSpanElement {
  if (ok === undefined) return el("span", "muted", "—");
  const s = el("span", ok ? "ok" : "bad", ok ? "✓" : "✗");
  s.title = t(ok ? "quick.right" : "quick.wrong");
  return s;
}

function shownAnswer(a: Answer | undefined): string {
  if (!a) return "—";
  return a.unknown ? t("talk.unknown") : a.text.trim();
}

function renderQuick(): void {
  const r = lastQuick;
  const table = $("quick-table");
  const body = table.querySelector("tbody")!;
  body.replaceChildren();
  $("quick-results").hidden = !r?.rows.length;
  $("quick-summary").hidden = !r;
  $("quick-fast").hidden = !r || r.twin;
  if (!r) return;
  // the visitor's own lines have no expected answer: no expected or match column
  const own = r.rows.every((x) => x.expected === undefined);
  table.classList.toggle("own", own);
  for (const x of r.rows) {
    const tr = el("tr");
    const top = x.reads[0];
    const pebble = el("td");
    if (top) {
      pebble.append(el("span", undefined, top.text));
      const meta = [`#${top.pebble}`, t("quick.weight", { w: formatNumber(top.weight, 2) })];
      if (x.relief !== undefined) meta.push(t("quick.relief", { nats: formatNumber(x.relief, 2) }));
      pebble.append(el("span", "small muted block", meta.join(" · ")));
    } else pebble.textContent = "—";
    const match = el("td", "q-match");
    match.append(mark(x.okOpen), document.createTextNode(" / "), mark(r.twin ? x.okClosed : undefined));
    tr.append(
      el("td", undefined, x.line),
      el("td", "q-exp", x.expected === undefined ? "" : x.expected === null ? t("talk.unknown") : x.expected),
      el("td", undefined, shownAnswer(x.open)),
      el("td", undefined, shownAnswer(x.closed)),
      match,
      pebble,
      el("td", "num", t("quick.seconds", { s: formatNumber(x.seconds, 1) })),
    );
    body.append(tr);
  }
  const s = summarise(r);
  const rate = formatNumber(s.tokensPerSecond, 0);
  $("quick-summary").textContent = own
    ? t("quick.summary.own", { asked: s.asked, wrote: s.wrote, rate })
    : t("quick.summary", { open: s.rightOpen, closed: s.rightClosed ?? "—", n: s.checked, wrote: s.wrote, rate });
}

function renderQuickNote(): void {
  const empty = !lastStore || lastStore.live + lastStore.reserve === 0;
  if (!testing) $("quick-note").textContent = t(empty ? "quick.note.empty" : "quick.note");
}

/** "Show everything": a class on the body reveals every `.detail` element (CSS). */
function applyShowAll(): void {
  document.body.classList.toggle("show-all", showAll());
}

// ------------------------------------------------------------------ start

const PHASES: Record<Progress["phase"], Key> = {
  base: "load.base",
  backbone: "load.backbone",
  engine: "load.engine",
  store: "load.store",
  habit: "load.habit",
  embedder: "load.embedder",
};

async function start(): Promise<void> {
  const btn = $<HTMLButtonElement>("start");
  btn.disabled = true;
  $("progress").hidden = false;
  $("load-error").hidden = true;
  startWorker();
  const s = settings();
  const options: InitOptions = {
    manifestUrl: new URL(MANIFESTS[s.model], document.baseURI).href,
    runtime: s.runtime,
    device: s.device,
    gates: testGates(),
    clockOffset: Number(params.get("clockOffset") ?? 0),
    exploratory: s.model === "canonical" ? (localStorage.getItem(EXPLORATORY_KEY) ?? undefined) : undefined,
    lookForHabit: s.model === "canonical",
    mode: s.mode,
  };
  try {
    ready = await request<ReadyInfo>(
      { type: "init", options },
      {
        onProgress: (p) => {
          $("progress-label").textContent = t(PHASES[p.phase]);
          const bar = $<HTMLProgressElement>("progress-bar");
          if (p.total) {
            bar.value = (p.loaded ?? 0) / p.total;
            $("progress-mb").textContent = t("load.mb", {
              done: formatNumber((p.loaded ?? 0) / 1e6, 0),
              total: formatNumber(p.total / 1e6, 0),
            });
          } else {
            bar.removeAttribute("value");
            $("progress-mb").textContent = "";
          }
        },
      },
    );
  } catch (e) {
    $("progress").hidden = true;
    const err = $("load-error");
    err.textContent = t("load.failed", { error: (e as Error).message });
    err.hidden = false;
    btn.disabled = false;
    return;
  }
  localStorage.setItem(STARTED_KEY, "1");
  $("progress").hidden = true;
  btn.hidden = true;
  $("app").hidden = false;
  $("intro").classList.add("compact");
  renderVisit(ready);
  renderFooter(ready);
  renderMode(ready);
  renderExploratory(ready);
  renderPreamble(ready.preamble);
  void renderExamples();
  await refresh();
  document.body.dataset.ready = "true";
  if (location.hash === "#quick") {
    $("quick").scrollIntoView();
    $("quick-run").focus();
  } else $<HTMLTextAreaElement>("line").focus();
}

function wire(): void {
  applyStrings();
  $("intro-size").textContent = t("intro.size", { mb: 153 });
  $("intro-build").textContent = t(settings().model === "demo" ? "intro.build.demo" : "intro.build.canonical");
  const all = $<HTMLInputElement>("show-all");
  const fast = $<HTMLInputElement>("fast-mode");
  all.checked = showAll();
  fast.checked = fastMode();
  applyShowAll();
  all.addEventListener("change", () => {
    localStorage.setItem(SHOW_ALL_KEY, all.checked ? "1" : "0");
    applyShowAll();
    if (ready) void refresh();
  });
  fast.addEventListener("change", () => localStorage.setItem(FAST_KEY, fast.checked ? "1" : "0"));
  $("quick-run").addEventListener("click", () => {
    if (examples) void quickTest(examplesScenario(examples));
  });
  $("quick-own-run").addEventListener("click", () => void quickTest(parseScenario($<HTMLTextAreaElement>("quick-lines").value)));
  $("quick-stop").addEventListener("click", () => {
    stopAsked = true;
    $<HTMLButtonElement>("quick-stop").disabled = true;
  });
  $("start").addEventListener("click", () => void start());
  const form = $<HTMLFormElement>("say");
  const line = $<HTMLTextAreaElement>("line");
  const send = $<HTMLButtonElement>("send");
  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const text = line.value;
    if (!text.trim() || send.disabled || testing) return;
    line.value = "";
    send.disabled = true;
    try {
      await say(text);
    } catch (e) {
      addEntry(Object.assign(el("li", "entry error"), { textContent: t("error.generic", { error: (e as Error).message }) }));
    } finally {
      send.disabled = false;
      line.focus();
    }
  });
  line.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      form.requestSubmit();
    }
  });
  $<HTMLInputElement>("show-reserve").addEventListener("change", (ev) => {
    showReserve = (ev.target as HTMLInputElement).checked;
    void refresh();
  });
  $("export").addEventListener("click", async () => {
    const bytes = await request<Uint8Array>({ type: "exportDay" });
    const url = URL.createObjectURL(new Blob([bytes as unknown as BlobPart], { type: "application/octet-stream" }));
    const a = el("a");
    a.href = url;
    a.download = `poucet-day-${new Date().toISOString().slice(0, 10)}.pbs`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
  });
  $<HTMLInputElement>("import").addEventListener("change", async (ev) => {
    const f = (ev.target as HTMLInputElement).files?.[0];
    if (!f) return;
    try {
      const s = await request<StoreSummary>({ type: "importDay", bytes: new Uint8Array(await f.arrayBuffer()) });
      $("life-msg").textContent = t("life.import.done", { pebbles: s.live + s.reserve });
    } catch (e) {
      $("life-msg").textContent = t("life.import.failed", { error: (e as Error).message });
    }
    await refresh();
  });
  $("reset").addEventListener("click", async () => {
    if (!confirm(t("life.reset.confirm"))) return;
    await request({ type: "resetStore" });
    await refresh();
  });
  $<HTMLSelectElement>("exploratory-select").addEventListener("change", (ev) => {
    localStorage.setItem(EXPLORATORY_KEY, (ev.target as HTMLSelectElement).value);
    location.reload();
  });
  const dlg = $<HTMLDialogElement>("settings");
  $("open-settings").addEventListener("click", () => {
    const s = settings();
    for (const r of dlg.querySelectorAll<HTMLInputElement>("input[name=runtime]")) r.checked = r.value === s.runtime;
    for (const r of dlg.querySelectorAll<HTMLInputElement>("input[name=device]")) r.checked = r.value === s.device;
    for (const r of dlg.querySelectorAll<HTMLInputElement>("input[name=model]")) r.checked = r.value === s.model;
    dlg.showModal();
  });
  dlg.addEventListener("close", () => {
    if (dlg.returnValue !== "apply") return;
    const rt = dlg.querySelector<HTMLInputElement>("input[name=runtime]:checked")?.value;
    const dv = dlg.querySelector<HTMLInputElement>("input[name=device]:checked")?.value;
    if (rt) localStorage.setItem(RUNTIME_KEY, rt);
    if (dv) localStorage.setItem(DEVICE_KEY, dv);
    const md = dlg.querySelector<HTMLInputElement>("input[name=model]:checked")?.value;
    if (md) localStorage.setItem(MODEL_KEY, md);
    location.reload();
  });
  const flush = () => {
    if (worker && ready) void request({ type: "save" }).catch(() => undefined);
  };
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") flush();
  });
  window.addEventListener("pagehide", flush);
  if (params.get("autostart") === "1" || localStorage.getItem(STARTED_KEY) === "1") void start();
}

// Programmatic access for the Playwright gates (tests/) and for curious visitors.
declare global {
  interface Window {
    poucetDemo: {
      request: typeof request;
      say: typeof say;
      feedLine: typeof feedLine;
      askLine: typeof askLine;
      quickTest: typeof quickTest;
      ready: () => ReadyInfo | undefined;
      store: () => StoreSummary | undefined;
    };
  }
}
window.poucetDemo = { request, say, feedLine, askLine, quickTest, ready: () => ready, store: () => lastStore };

wire();
