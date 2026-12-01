/// <reference lib="webworker" />
// The page's one Worker. It owns the poucet-web engine (port, store, ledger, day; and, in the
// reference runtime, the backbone too) and, in the webslm runtime, the webslm model on this same
// thread. Persistence: OPFS (src/storage.ts).

import initPoucet, { Poucet } from "@poucet/web";
import poucetWasmUrl from "../../target/wasm-pkg/poucet_web_bg.wasm?url";
import { type Backbone, EngineBackbone, type Lane, type PlannedSegment, WebslmBackbone } from "./backbone";
import type {
  Answer,
  BenchResult,
  EventReport,
  ExploratoryHabit,
  ExploratoryInfo,
  InitOptions,
  PebbleView,
  ReadyInfo,
  Request,
  StoreSummary,
  TokenTrace,
  VisitReport,
  WorkerMessage,
} from "./protocol";
import { cachedDownload, readFile, removeFile, sha256Hex, writeFile } from "./storage";

declare const self: DedicatedWorkerGlobalScope;

interface Manifest {
  model: {
    repo: string;
    revision: string;
    base: { file: string; bytes: number; sha256: string };
    backbone: { readerLayers: number; quant: "f32" | "q8"; files: Record<string, string> };
  };
  gates: Record<string, number | boolean | string>;
}

let poucet: Poucet | undefined;
let bb: Backbone | undefined;
let manifest: Manifest | undefined;
let clockOffset = 0;
let saveTimer: ReturnType<typeof setTimeout> | undefined;
let busy: Promise<unknown> = Promise.resolve();
let newlineId = -1;
let emptyStore: Uint8Array | undefined;

const post = (m: WorkerMessage) => self.postMessage(m);

function engine(): Poucet {
  if (!poucet) throw new Error("the engine is not started");
  return poucet;
}

function tick(): void {
  engine().setClock(Date.now() / 1000 + clockOffset);
}

const str = (x: unknown) => (typeof x === "bigint" ? x.toString() : String(x));

// ------------------------------------------------------------------ backbone-aware operations

async function run(plan: PlannedSegment[], lane: Lane): Promise<void> {
  if (bb?.external) await bb.run(engine(), plan, lane);
}

async function resetContext(lane: Lane): Promise<void> {
  const p = engine();
  await run(p.planReset() as PlannedSegment[], lane);
  p.resetContext();
}

async function append(ids: Uint32Array, lane: Lane): Promise<void> {
  const p = engine();
  await run(p.planAppend(ids) as PlannedSegment[], lane);
  p.appendTokens(ids);
}

function toEvent(r: Record<string, unknown>): EventReport {
  const credited = (r.credited as Record<string, unknown>[]).map((c) => ({
    pebble: str(c.pebble),
    relief: c.relief as number,
    distinct: c.distinct as boolean,
    shadow: c.shadow as boolean,
  }));
  return {
    tokens: r.tokens as number,
    surprise: r.surprise as number,
    need: r.need as number,
    threshold: r.threshold as number | undefined,
    wrote: r.wrote === undefined ? undefined : str(r.wrote),
    credited,
    reinstated: r.reinstated === undefined ? undefined : str(r.reinstated),
    erased: (r.erased as unknown[]).map(str),
    toReserve: (r.toReserve as unknown[]).map(str),
    superseded: (r.superseded as unknown[]).map(str),
  };
}

/** Feed text as user events in the running context (SPEC §2.5). */
async function feed(text: string, origin: "user" | "world"): Promise<EventReport[]> {
  const p = engine();
  tick();
  const out: EventReport[] = [];
  for (const chunk of p.planFeed(text) as Uint32Array[]) {
    await run(p.planAppend(chunk) as PlannedSegment[], "main");
    out.push(toEvent(p.feedEvent(chunk, { origin, learn: true }) as Record<string, unknown>));
  }
  scheduleSave();
  return out;
}

const pebbleText = new Map<string, string>();

function sourceText(id: string): string {
  let s = pebbleText.get(id);
  if (s === undefined) {
    const v = (engine().pebbles({}) as Record<string, unknown>[]).find((x) => str(x.id) === id);
    s = v ? String(v.text) : "";
    pebbleText.set(id, s);
  }
  return s;
}

function toTrace(t: Record<string, unknown>): TokenTrace {
  return {
    id: t.id as number,
    text: t.text as string,
    pOpen: t.pOpen as number,
    pClosed: t.pClosed as number,
    memoryMass: t.memoryMass as number,
    readout: t.readout as TokenTrace["readout"],
    sources: (t.sources as Record<string, unknown>[]).map((s) => ({
      pebble: str(s.pebble),
      mass: s.mass as number,
      text: sourceText(str(s.pebble)),
    })),
  };
}

/** Greedy answer from the running context, until a newline, end of text or `max` tokens. */
async function generate(lane: Lane, memory: boolean, max: number, reqId: number): Promise<Answer> {
  const p = engine();
  p.genBegin();
  const tokens: TokenTrace[] = [];
  const t0 = performance.now();
  let n = 0;
  for (let i = 0; i < max; i++) {
    const raw = p.genNext({ memory, temperature: 0 }) as Record<string, unknown>;
    n++;
    if (raw.eos || raw.id === newlineId || String(raw.text).includes("\n")) break;
    const tr = toTrace(raw);
    tokens.push(tr);
    post({ kind: "token", id: reqId, lane: memory ? "open" : "closed", token: tr });
    await append(Uint32Array.of(tr.id), lane);
  }
  const secs = (performance.now() - t0) / 1000;
  return {
    tokens,
    text: tokens.map((x) => x.text).join(""),
    unknown: tokens.length === 0 || tokens[0]!.readout === "unknown",
    tokensPerSecond: n / Math.max(secs, 1e-9),
  };
}

/**
 * Answer a question in a fresh context (`<|bos|>` + question, as in every reading of the
 * project), with memory and, from the same prompt, with the port closed. The running context of
 * the fed lines is kept aside and put back afterwards. Generation never touches the ledger.
 */
async function ask(question: string, max: number, reqId: number): Promise<{ open: Answer; closed: Answer }> {
  const p = engine();
  tick();
  pebbleText.clear();
  const main = p.contextSave();
  try {
    await resetContext("qa");
    await append(p.tokenize(question), "qa");
    const prompt = p.contextSave();
    await bb!.fork("qa", "twin");
    const open = await generate("qa", true, max, reqId);
    p.contextRestore(prompt);
    p.contextDrop(prompt);
    const closed = await generate("twin", false, max, reqId);
    return { open, closed };
  } finally {
    p.contextRestore(main);
    p.contextDrop(main);
  }
}

// ------------------------------------------------------------------ store and persistence

function pebbles(reserve: boolean): PebbleView[] {
  return (engine().pebbles({ liveOnly: !reserve }) as Record<string, unknown>[]).map((x) => ({
    id: str(x.id),
    text: x.text as string,
    cue: x.cue as string,
    origin: x.origin as string,
    status: x.status as PebbleView["status"],
    pinned: x.pinned as boolean,
    lapsed: x.lapsed as boolean,
    folded: x.folded as boolean,
    superseded: x.superseded as boolean,
    E: x.E as number,
    r: x.r as number,
    h: x.h as number,
    hits: x.hits as number,
    ageDays: x.ageDays as number,
    day: x.day as number,
  }));
}

function summary(): StoreSummary {
  const p = engine();
  const info = p.info() as Record<string, unknown>;
  const bytes = p.snapshot();
  return {
    live: info.livePebbles as number,
    reserve: info.reservePebbles as number,
    day: info.day as number,
    bytes: bytes.length,
    stateHash: p.stateHash(),
  };
}

interface VisitsFile {
  firstVisit: number;
  lastSaved: number;
  stateHash: string;
  pebbles: number;
  habitNight: number;
  folded: number;
}

/** Save the store: a temporary copy first, the previous file to `.bak`, then the store. */
async function save(): Promise<void> {
  if (!poucet) return;
  const bytes = poucet.snapshot();
  await writeFile("store.pbs.tmp", bytes);
  const prev = await readFile("store.pbs");
  if (prev) await writeFile("store.pbs.bak", prev);
  await writeFile("store.pbs", bytes);
  await removeFile("store.pbs.tmp");
  const info = poucet.info() as Record<string, unknown>;
  const all = pebbles(true);
  const old = await readVisits();
  const v: VisitsFile = {
    firstVisit: old?.firstVisit ?? Date.now() / 1000,
    lastSaved: Date.now() / 1000 + clockOffset,
    stateHash: await sha256Hex(bytes),
    pebbles: all.length,
    habitNight: (info.habitNight as number | undefined) ?? 0,
    folded: all.filter((x) => x.folded).length,
  };
  await writeFile("visits.json", new TextEncoder().encode(JSON.stringify(v)));
}

function scheduleSave(): void {
  if (saveTimer) clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    saveTimer = undefined;
    void serial(save);
  }, 2000);
}

async function readVisits(): Promise<VisitsFile | null> {
  const b = await readFile("visits.json");
  if (!b) return null;
  try {
    return JSON.parse(new TextDecoder().decode(b)) as VisitsFile;
  } catch {
    return null;
  }
}

async function restoreBytes(bytes: Uint8Array): Promise<void> {
  const p = engine();
  await run(p.planRestore(bytes) as PlannedSegment[], "scratch");
  p.restore(bytes);
}

async function restoreStore(): Promise<VisitReport> {
  const visits = await readVisits();
  let recovered = false;
  let restored = false;
  for (const name of ["store.pbs", "store.pbs.bak", "store.pbs.tmp"]) {
    const b = await readFile(name);
    if (!b) continue;
    try {
      await restoreBytes(b);
      restored = true;
      recovered = name !== "store.pbs";
      break;
    } catch {
      engine().clearSegments();
    }
  }
  const found = engine().stateHash();
  const all = pebbles(true);
  const now = Date.now() / 1000 + clockOffset;
  return {
    first: !restored,
    secondsAway: visits ? Math.max(0, now - visits.lastSaved) : 0,
    pebbles: all.length,
    folded: Math.max(0, all.filter((x) => x.folded).length - (visits?.folded ?? 0)),
    verified: !!visits && restored && visits.stateHash === found,
    expectedHash: visits?.stateHash,
    foundHash: found,
    recoveredFromBackup: recovered,
  };
}

// ------------------------------------------------------------------ exploratory night

const EXPLORATORY_SETS = ["m3b", "m5a"];

/**
 * The model repository may hold exploratory, non-pre-registered habits under exploratory/<set>/:
 * m3b (issue #22, one night) and m5a (issue #26, the habit after each committed night of five
 * consecutive nights; each file holds the whole habit up to that night, so one file is applied,
 * never several on top of each other). A set may hold a PEFT LoRA (adapter_config.json,
 * adapter_model.safetensors) for webslm, and habit GGUF files for the reference engine. Only the
 * weights are applied: the pebble ids a habit file names belong to the store it was made from,
 * not to this browser's store.
 */
async function exploratory(want: string | undefined, reqId: number): Promise<ExploratoryInfo> {
  const m = manifest!.model;
  const info: ExploratoryInfo = { available: false, applied: false, files: [], habits: [] };
  try {
    const rev = await fetch(`https://huggingface.co/api/models/${m.repo}/revision/main`);
    if (!rev.ok) return info;
    const sha = ((await rev.json()) as { sha: string }).sha;
    info.revision = sha;
    // A habit is a change of the weights of one base: it must only be applied to the base it was
    // folded on. Each set's manifest names that base (base.sha256); the habit GGUF names it too
    // (poucet.habit.base_sha256), and the engine refuses a GGUF folded on another base. The PEFT
    // adapter carries no such key, so without a manifest naming the loaded base nothing is offered.
    const loaded = String((engine().info() as Record<string, unknown>).baseSha256);
    const peftOf: Record<string, boolean> = {};
    const refused: string[] = [];
    for (const set of EXPLORATORY_SETS) {
      const dir = `exploratory/${set}`;
      const res = await fetch(`https://huggingface.co/api/models/${m.repo}/tree/${sha}/${dir}`);
      if (!res.ok) continue;
      const files = ((await res.json()) as { path: string; type: string }[])
        .filter((x) => x.type === "file")
        .map((x) => x.path.slice(dir.length + 1));
      info.files.push(...files.map((f) => `${set}/${f}`));
      let folded: string | undefined;
      if (files.includes("manifest.json")) {
        const r = await fetch(`https://huggingface.co/${m.repo}/resolve/${sha}/${dir}/manifest.json`);
        if (r.ok) folded = ((await r.json()) as { base?: { sha256?: string } }).base?.sha256;
      }
      if (folded !== loaded) {
        refused.push(
          folded
            ? `${set}: the habit was folded on base ${folded.slice(0, 12)}…, the loaded base is ${loaded.slice(0, 12)}…`
            : `${set}: the habit's manifest does not name the base it was folded on`,
        );
        continue;
      }
      const peft = files.includes("adapter_config.json") && files.includes("adapter_model.safetensors");
      peftOf[set] = peft;
      // webslm needs the PEFT adapter; the reference engine reads the habit GGUF files
      const ggufs = files.filter((f) => /^habit-\d+\.gguf$/.test(f)).sort();
      const offered: ExploratoryHabit[] = bb!.external
        ? peft
          ? [{ id: `${set}/peft`, set, file: ggufs[0] ?? "", night: ggufs.length ? Number(ggufs[0]!.slice(6, 10)) : 1 }]
          : []
        : ggufs.map((f) => ({ id: `${set}/${f}`, set, file: f, night: Number(f.slice(6, 10)) }));
      info.habits.push(...offered);
    }
    if (refused.length && !info.habits.length) info.refused = refused.join("; ");
    info.available = info.habits.length > 0;
    const chosen = info.habits.find((h) => h.id === want);
    if (!chosen) return info;
    post({ kind: "progress", id: reqId, progress: { phase: "habit" } });
    const get = async (f: string) => {
      const r = await fetch(`https://huggingface.co/${m.repo}/resolve/${sha}/exploratory/${chosen.set}/${f}`);
      if (!r.ok) throw new Error(`${f}: HTTP ${r.status}`);
      return new Uint8Array(await r.arrayBuffer());
    };
    if (bb!.external) {
      if (chosen.file) engine().applyHabitWeights(await get(chosen.file));
      await bb!.applyAdapter({
        "adapter_config.json": await get("adapter_config.json"),
        "adapter_model.safetensors": await get("adapter_model.safetensors"),
      });
      await resetContext("main");
      info.night = chosen.night;
    } else {
      const rep = engine().applyHabitWeights(await get(chosen.file)) as Record<string, unknown>;
      info.night = rep.night as number;
    }
    info.applied = true;
    info.appliedId = chosen.id;
  } catch (e) {
    info.error = e instanceof Error ? e.message : String(e);
  }
  return info;
}

// ------------------------------------------------------------------ start

async function init(o: InitOptions, reqId: number): Promise<ReadyInfo> {
  clockOffset = o.clockOffset ?? 0;
  const mres = await fetch(o.manifestUrl);
  manifest = (await mres.json()) as Manifest;
  const m = manifest.model;
  const hub = `https://huggingface.co/${m.repo}/resolve/${m.revision}/`;
  const base = await cachedDownload(hub + m.base.file, `base-${m.base.sha256}.gguf`, m.base.sha256, m.base.bytes, (l, t) =>
    post({ kind: "progress", id: reqId, progress: { phase: "base", loaded: l, total: t } }),
  );
  post({ kind: "progress", id: reqId, progress: { phase: "engine" } });
  await initPoucet({ module_or_path: poucetWasmUrl });
  if (o.runtime === "engine") {
    poucet = Poucet.load(base, undefined);
    bb = new EngineBackbone("poucet-engine (WebAssembly SIMD128, 1 thread)");
  } else {
    poucet = Poucet.loadPort(base);
    bb = await WebslmBackbone.load(m.repo, m.revision, m.backbone.readerLayers, o.device, m.backbone.quant, (l, t) =>
      post({ kind: "progress", id: reqId, progress: { phase: "backbone", loaded: l, total: t } }),
    );
  }
  const gates = { ...manifest.gates, ...(o.gates ?? {}) };
  delete (gates as Record<string, unknown>).source;
  poucet.setGates(gates);
  const nl = poucet.tokenize("\n");
  newlineId = nl.length === 1 ? nl[0]! : -1;
  tick();
  await resetContext("main");
  emptyStore = poucet.snapshot();
  post({ kind: "progress", id: reqId, progress: { phase: "store" } });
  const visit = await restoreStore();
  const expl: ExploratoryInfo = o.lookForHabit === false
    ? { available: false, applied: false, files: [], habits: [] }
    : await exploratory(o.exploratory, reqId);
  tick();
  const files = bb.files.map((f) => {
    const expected = m.backbone.files[f.file];
    return { file: f.file, sha256: f.sha256, expected, ok: expected === undefined || expected === f.sha256 };
  });
  files.unshift({ file: m.base.file, sha256: m.base.sha256, expected: m.base.sha256, ok: true });
  return {
    modelRepo: m.repo,
    modelFile: m.base.file,
    runtime: o.runtime,
    backend: bb.backend,
    device: bb.device,
    baseSha256: (poucet.info() as Record<string, unknown>).baseSha256 as string,
    filesVerified: files.every((f) => f.ok && f.sha256 !== undefined),
    files,
    visit,
    store: summary(),
    gates: gates as Record<string, number | boolean>,
    exploratory: expl,
  };
}

/** Generation speed with the port (SPEC §9.6, gate W4): `tokens` greedy steps from a prompt. */
async function bench(tokens: number, memory: boolean): Promise<BenchResult> {
  const p = engine();
  const main = p.contextSave();
  try {
    await resetContext("qa");
    await append(p.tokenize(" Once upon a time, a little boy found a pebble by the river."), "qa");
    bb!.takeTime();
    p.genBegin();
    const t0 = performance.now();
    let portMs = 0;
    for (let i = 0; i < tokens; i++) {
      const tp = performance.now();
      const t = p.genNext({ memory, temperature: 0 }) as Record<string, unknown>;
      portMs += performance.now() - tp;
      const ids = Uint32Array.of(t.id as number);
      await run(p.planAppend(ids) as PlannedSegment[], "qa");
      const ta = performance.now();
      p.appendTokens(ids);
      portMs += performance.now() - ta;
    }
    const secs = (performance.now() - t0) / 1000;
    const backboneMs = bb!.external ? bb!.takeTime() : 0;
    return {
      tokens,
      seconds: secs,
      tokensPerSecond: tokens / secs,
      backboneSeconds: backboneMs / 1000,
      portSeconds: portMs / 1000,
      livePebbles: (p.info() as Record<string, unknown>).livePebbles as number,
      backend: bb!.backend,
    };
  } finally {
    p.contextRestore(main);
    p.contextDrop(main);
  }
}

async function handle(req: Request, id: number): Promise<unknown> {
  switch (req.type) {
    case "init":
      return init(req.options, id);
    case "feed":
      return feed(req.text, req.origin ?? "user");
    case "ask":
      return ask(req.question, req.maxTokens ?? 16, id);
    case "pebbles":
      return pebbles(!!req.reserve);
    case "pin":
      engine().pin(BigInt(req.id), req.on);
      scheduleSave();
      return null;
    case "forget":
      engine().forget(BigInt(req.id));
      scheduleSave();
      return null;
    case "store":
      return summary();
    case "save":
      if (saveTimer) clearTimeout(saveTimer);
      saveTimer = undefined;
      await save();
      return summary();
    case "exportDay":
      return engine().exportDay();
    case "importDay": {
      await restoreBytes(req.bytes);
      await save();
      return summary();
    }
    case "resetStore": {
      if (emptyStore) await restoreBytes(emptyStore);
      await save();
      return summary();
    }
    case "advanceClock":
      clockOffset += req.seconds;
      tick();
      return summary();
    case "bench":
      return bench(req.tokens, req.memory);
    case "tokenize":
      return Array.from(engine().tokenize(req.text));
    case "fillRandom":
      // benchmarks only (gate W4 at a full live store); never saved
      if (saveTimer) clearTimeout(saveTimer);
      engine().fillRandomPebbles(req.live, 0, 1);
      return summary();
  }
}

function serial<T>(f: () => Promise<T>): Promise<T> {
  const r = busy.then(f, f);
  busy = r.catch(() => undefined);
  return r;
}

self.addEventListener("message", (ev: MessageEvent<{ id: number; req: Request }>) => {
  const { id, req } = ev.data;
  serial(() => handle(req, id)).then(
    (value) => {
      const transfer = value instanceof Uint8Array ? [value.buffer] : [];
      self.postMessage({ kind: "result", id, ok: true, value } satisfies WorkerMessage, transfer);
    },
    (e: unknown) => post({ kind: "result", id, ok: false, error: e instanceof Error ? e.message : String(e) }),
  );
});
