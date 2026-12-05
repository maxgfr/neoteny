// Replay of visitor sessions through the page's own code (src/session.ts, src/backbone.ts) in Node,
// on the model the page loads (web/public/manifest.json: the demo build at its pinned revision, files
// checked against the manifest's sha256), held to the answers of the Python reference day path
// (fixtures/demo_sessions.json, written by jobs/demo_session.py). Issue #31. Run by CI (job
// "demo session"); not a Playwright test.
//
// Checks, for each runtime of the page (`engine`: poucet-engine runs the backbone; `webslm`: the
// Hugging Face export runs in webslm on the CPU and feeds the port, its weights loaded as the
// manifest says; `webslm:f32`, `webslm:q8:f32`: f32 weights, or Q8_0 weights with f32 activations):
// 1. the rule that ends an answer (`decide`) on the cases Python's test also reads
//    (fixtures/answer_cut.json);
// 2. the session of issue #31 and the "Try these" session (every suggested fact, then every
//    suggested question, in one visit) give the reference's answers: same pebbles written, same
//    "does not know yet" flags, same answer tokens, memory on and off;
// 3. every suggested question passes in that session, in the page's default mode: its answer is
//    shown and matches examples.json exactly (the question about a fact never stated: "does not
//    know yet");
// 4. the chat modes (issue #38), those the manifest has: checks 2 and 3 hold in chat mode (`chat`:
//    every statement written) and in chat mode by meaning (`chatMeaning`: every statement written,
//    the read set of a question chosen by meaning, the same pebbles as the reference), and the
//    static embedder (src/embed.ts) gives the token ids of the Python reference
//    (fixtures/embed_tokens.json);
// 5. the page's quick test (src/quicktest.ts) on the "Try these" lines, in the default mode: its
//    scenario is that session, its runner gives the replay's answers (memory on and off; in fast
//    mode, memory on only), its exact match and summary say every suggested question is right with
//    memory, and its pure helpers (scenario of typed lines, exact match, read set) behave.
//
//   node --experimental-transform-types tests/session.node.ts --pkg ../target/wasm-pkg/node \
//     --webslm ../target/webslm --models DIR [--runtimes engine,webslm,webslm:f32,webslm:q8:f32] [--out FILE]
//
// DIR holds the manifest's base file and backbone files (downloaded by CI from the Hub at the
// manifest's revision), and the files of the embedding model of chat mode by meaning
// (`chatMeaning.address.files`).

import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import type { Poucet } from "@poucet/web";
import { EngineBackbone, WebslmBackbone, type Backbone, type WebslmModule } from "../src/backbone.ts";
import type { Answer, Mode, Readout } from "../src/protocol.ts";
import { StaticEmbedder } from "../src/embed.ts";
import { type ChatMode, decide, MAX_ANSWER_TOKENS, newCut, Session, type Stop } from "../src/session.ts";
import { examplesScenario, matches, normaliseAnswer, parseScenario, readSet, runQuickTest, summarise } from "../src/quicktest.ts";

type PoucetWeb = typeof import("@poucet/web");

const here = fileURLToPath(new URL(".", import.meta.url));
const args: Record<string, string> = {};
for (let i = 2; i < process.argv.length; i += 2) args[process.argv[i]!.replace(/^--/, "")] = process.argv[i + 1]!;
for (const k of ["pkg", "models"]) if (!args[k]) throw new Error(`--${k} is required`);
const runtimes = (args.runtimes ?? "engine,webslm,webslm:f32,webslm:q8:f32").split(",");

const json = (p: string) => JSON.parse(readFileSync(p, "utf8"));
const manifest = json(resolve(here, "../public/manifest.json"));
const examples = json(resolve(here, "../public/examples.json"));
const reference = json(resolve(here, "fixtures/demo_sessions.json"));
const cutCases = json(resolve(here, "fixtures/answer_cut.json"));
const embedCases = json(resolve(here, "fixtures/embed_tokens.json"));

const failures: string[] = [];
const check = (ok: boolean, what: string) => {
  if (!ok) failures.push(what);
};

// ------------------------------------------------------------------ 1. the cut

check(cutCases.max === MAX_ANSWER_TOKENS, `answer_cut.json max ${cutCases.max} != ${MAX_ANSWER_TOKENS}`);
for (const c of cutCases.cases as { name: string; pieces: string[]; readouts: Readout[]; end: Stop; n: number; stop: Stop }[]) {
  const cut = newCut();
  let n = 0;
  let stop: Stop | undefined;
  for (let i = 0; i < MAX_ANSWER_TOKENS && stop === undefined; i++) {
    if (i >= c.pieces.length) {
      stop = c.end;
      break;
    }
    const d = decide(cut, { text: c.pieces[i]!, readout: c.readouts[i]!, eos: false, newline: false });
    if (d.keep) n++;
    stop = d.stop;
  }
  stop ??= "max";
  check(n === c.n && stop === c.stop, `cut "${c.name}": ${n} ${stop}, expected ${c.n} ${c.stop}`);
}

// ------------------------------------------------------------------ 2. the sessions

function file(name: string, sha256: string, dir = ""): Uint8Array {
  const b = new Uint8Array(readFileSync(resolve(args.models!, dir, name)));
  const h = createHash("sha256").update(b).digest("hex");
  if (h !== sha256) throw new Error(`${name}: sha256 ${h}, expected ${sha256}`);
  return b;
}

const require = createRequire(import.meta.url);
const web = require(resolve(args.pkg!, "poucet_web.js")) as PoucetWeb;
const m = manifest.model;
const base = file(m.base.file, m.base.sha256);
const gates = { ...manifest.gates };
delete gates.source;

async function start(runtime: string): Promise<{ poucet: Poucet; bb: Backbone }> {
  if (runtime === "engine") return { poucet: web.Poucet.load(base, undefined), bb: new EngineBackbone("poucet-engine") };
  const webslm = (await import(pathToFileURL(resolve(args.webslm!, "dist/index.js")).href)) as WebslmModule;
  const files: Record<string, Uint8Array> = {};
  for (const [f, sha] of Object.entries(m.backbone.files as Record<string, string>)) files[f] = file(f, sha);
  // "webslm:<quant>[:<activations>]"; plain "webslm" loads the backbone as the manifest says
  const [, quant, activations] = runtime.split(":");
  const weights = quant
    ? { quant: quant as "f32" | "q8", activations: activations as "quantized" | "f32" | undefined }
    : m.backbone;
  const bb = await WebslmBackbone.load(m.repo, m.revision, m.backbone.readerLayers, "cpu", weights, () => {}, {
    webslm,
    files,
  });
  return { poucet: web.Poucet.loadPort(base), bb };
}

// ------------------------------------------------------------------ 4. the static embedder

interface ChatBlock {
  default: boolean;
  writeEveryStatement: boolean;
  coldStart?: { ringPrior?: number[]; preamble?: string };
  address?: { files: Record<string, { sha256: string }>; tauEmb: number; topK: number; repo: string; revision: string };
}
/** The manifest's chat modes and the reference's key for each. */
const chatBlocks: Record<Exclude<Mode, "stream">, { block?: ChatBlock; ref: string }> = {
  chat: { block: manifest.chat as ChatBlock | undefined, ref: "chat_mode" },
  "chat-meaning": { block: manifest.chatMeaning as ChatBlock | undefined, ref: "chat_meaning_mode" },
};
const chatModes: Partial<Record<Mode, ChatMode>> = {};
for (const [mode, { block, ref }] of Object.entries(chatBlocks) as [Exclude<Mode, "stream">, { block?: ChatBlock; ref: string }][]) {
  check(!!block === !!reference[ref], `fixtures/demo_sessions.json and public/manifest.json disagree on ${mode} mode`);
  check(
    !block || JSON.stringify(reference[ref]?.chat) === JSON.stringify(block),
    `fixtures/demo_sessions.json was not written with the ${mode} block of public/manifest.json`,
  );
  if (!block) continue;
  const cm: ChatMode = { writeAll: block.writeEveryStatement };
  if (block.address) {
    const f = block.address.files;
    check(
      embedCases.repo === block.address.repo && embedCases.revision === block.address.revision,
      "fixtures/embed_tokens.json was not written for the embedding model of public/manifest.json",
    );
    const embedder = StaticEmbedder.fromFiles({
      "tokenizer.json": file("tokenizer.json", f["tokenizer.json"]!.sha256, block.address.repo),
      "model.safetensors": file("model.safetensors", f["model.safetensors"]!.sha256, block.address.repo),
      "config.json": file("config.json", f["config.json"]!.sha256, block.address.repo),
    });
    for (const c of embedCases.cases as { text: string; ids: number[] }[]) {
      const got = embedder.ids(c.text);
      check(JSON.stringify(got) === JSON.stringify(c.ids), `embed ids of ${JSON.stringify(c.text)}: ${JSON.stringify(got)}, reference ${JSON.stringify(c.ids)}`);
    }
    cm.address = { embedder, tau: block.address.tauEmb, topK: block.address.topK };
  }
  chatModes[mode] = cm;
}
const defaultMode: Mode = chatBlocks.chat.block?.default ? "chat" : chatBlocks["chat-meaning"].block?.default ? "chat-meaning" : "stream";

interface Ref {
  line: string;
  wrote?: number;
  by_meaning?: number[];
  open?: { unknown: boolean; answer: string; ids: number[]; stop: string };
  closed?: { unknown: boolean; answer: string; ids: number[]; stop: string };
  expected?: string | null;
}

const norm = normaliseAnswer;
const show = (a: Answer) => (a.unknown ? "does not know yet" : a.text.trim());

/** A fresh visit, as the page: the Worker's init (gates, clock, `<|bos|>`); `next` moves the clock
 * on by one line. */
async function visit(runtime: string, mode: Mode): Promise<{ s: Session; next: () => void }> {
  const { poucet, bb } = await start(runtime);
  poucet.setGates(gates);
  let clock = reference.clock as number;
  const s = new Session(poucet, bb, () => poucet.setClock(clock), chatModes[mode]);
  s.tick();
  await s.startVisit(mode === "stream" ? manifest.coldStart : chatBlocks[mode].block!.coldStart);
  return { s, next: () => void (clock += reference.clock_step as number) };
}

/** One fresh visit, then each line. */
async function replay(runtime: string, lines: string[], mode: Mode): Promise<Record<string, unknown>[]> {
  const { s, next } = await visit(runtime, mode);
  const out: Record<string, unknown>[] = [];
  for (const line of lines) {
    next();
    if (line.endsWith("?")) {
      const { open, closed, address } = await s.ask(line);
      out.push({ line, open, closed, address });
    } else {
      const reps = await s.feed(`${line}\n`, "user");
      out.push({ line, wrote: reps.filter((r) => r.wrote !== undefined).length });
    }
  }
  return out;
}

const report: Record<string, unknown> = {};
const sessions: Record<string, string[]> = {
  issue31: (reference.sessions.issue31 as Ref[]).map((x) => x.line),
  examples_together: [...examples.facts, ...examples.questions],
};
check(
  JSON.stringify((reference.sessions.examples_together as Ref[]).map((x) => x.line)) ===
    JSON.stringify(sessions.examples_together),
  "fixtures/demo_sessions.json was not written for the suggested lines of public/examples.json",
);
check(
  JSON.stringify(reference.cold_start ?? null) === JSON.stringify(manifest.coldStart ?? null),
  "fixtures/demo_sessions.json was not written with the start of a visit of public/manifest.json (coldStart)",
);

const modes: { mode: Mode; sessions: Record<string, Ref[]> }[] = [{ mode: "stream", sessions: reference.sessions }];
for (const [mode, { block, ref }] of Object.entries(chatBlocks) as [Mode, { block?: ChatBlock; ref: string }][])
  if (block) modes.push({ mode, sessions: reference[ref].sessions });

const runs = modes.flatMap((m) => Object.entries(sessions).map(([name, lines]) => ({ ...m, name, lines })));
/** The replay of the "Try these" session in the default mode, by runtime (checked by section 5). */
const replayed: Record<string, Record<string, unknown>[]> = {};

for (const runtime of runtimes) {
  for (const { mode, sessions: refs, name, lines } of runs) {
    const t0 = performance.now();
    const got = await replay(runtime, lines, mode);
    if (name === "examples_together" && mode === defaultMode) replayed[runtime] = got;
    const ref = refs[name]!;
    check(
      JSON.stringify(ref.map((x) => x.line)) === JSON.stringify(lines),
      `fixtures/demo_sessions.json (${mode}) was not written for the lines of session ${name}`,
    );
    const rows = [];
    for (let i = 0; i < got.length; i++) {
      const g = got[i]!;
      const r = ref[i]!;
      const where = `${runtime} ${mode} ${name} "${r.line}"`;
      if (r.wrote !== undefined) {
        check(g.wrote === r.wrote, `${where}: wrote ${g.wrote} pebbles, reference ${r.wrote}`);
        rows.push({ line: r.line, wrote: g.wrote, reference: r.wrote });
        continue;
      }
      const row: Record<string, unknown> = { line: r.line };
      if (chatModes[mode]?.address) {
        const ids = ((g.address as { pebble: string }[] | undefined) ?? []).map((x) => Number(x.pebble));
        check(
          JSON.stringify(ids) === JSON.stringify(r.by_meaning ?? []),
          `${where}: read set by meaning ${JSON.stringify(ids)}, reference ${JSON.stringify(r.by_meaning)}`,
        );
        row.by_meaning = ids;
      }
      for (const lane of ["open", "closed"] as const) {
        const a = g[lane] as Answer;
        const want = r[lane]!;
        const ids = a.tokens.map((t) => t.id);
        check(
          a.unknown === want.unknown && JSON.stringify(ids) === JSON.stringify(want.ids),
          `${where} ${lane}: ${JSON.stringify(show(a))} ${JSON.stringify(ids)} (${a.stop}), reference ` +
            `${JSON.stringify(want.unknown ? "does not know yet" : want.answer.trim())} ${JSON.stringify(want.ids)} (${want.stop})`,
        );
        row[lane] = { page: show(a), stop: a.stop, reference: want.unknown ? "does not know yet" : want.answer.trim() };
      }
      if (name === "examples_together" && mode === defaultMode) {
        const exp = examples.expected[r.line] as string | null;
        const a = g.open as Answer;
        const ok = exp === null ? a.unknown : !a.unknown && norm(a.text) === norm(exp);
        check(ok, `${where}: suggested question fails (${JSON.stringify(show(a))}, expected ${JSON.stringify(exp)})`);
        row.pass = ok;
      }
      rows.push(row);
    }
    report[`${runtime}/${mode}/${name}`] = rows;
    console.log(`${runtime} ${mode} ${name} (${((performance.now() - t0) / 1000).toFixed(1)} s)`);
    for (const row of rows) console.log("  " + JSON.stringify(row));
  }
}

// ------------------------------------------------------------------ 5. the quick test

const scenario = examplesScenario(examples);
check(
  JSON.stringify(scenario.map((x) => x.line)) === JSON.stringify(sessions.examples_together) &&
    scenario.every((x) => x.ask === examples.questions.includes(x.line)) &&
    scenario.filter((x) => x.ask).every((x) => x.expected === examples.expected[x.line]),
  "quick test: its scenario is not the \"Try these\" session of public/examples.json",
);
check(
  JSON.stringify(parseScenario(`  ${sessions.examples_together!.join("\n\n")}\n`)) ===
    JSON.stringify(scenario.map(({ line, ask }) => ({ line, ask }))),
  "quick test: typed lines are not read as the Talk box reads them",
);
const fake = (text: string, unknown = false): Answer => ({
  tokens: [], text, unknown, stop: "newline", tokensPerSecond: 0, seconds: 0,
});
check(
  normaliseAnswer(" Mandarin  Chinese.\nmore") === "mandarin chinese" && matches(fake("an Auto shop!"), "an auto shop") &&
    !matches(fake("auto shop"), "an auto shop") && matches(fake("", true), null) && !matches(fake("Paul"), null) &&
    !matches(fake("32", true), "32"),
  "quick test: exact match differs from neoteny.data.episodes.normalise_answer",
);
const traced: Answer = {
  ...fake("mom basa"),
  tokens: [
    { id: 1, text: " mom", pOpen: 0, pClosed: 0, memoryMass: 1, readout: "memory", sources: [{ pebble: "4", mass: 0.75, text: "trip " }, { pebble: "2", mass: 0.25, text: "owl" }] },
    { id: 2, text: "basa", pOpen: 0, pClosed: 0, memoryMass: 1, readout: "memory", sources: [{ pebble: "4", mass: 1, text: "trip " }] },
  ],
};
check(
  JSON.stringify(readSet(traced)) === JSON.stringify([{ pebble: "4", text: "trip", weight: 0.875 }, { pebble: "2", text: "owl", weight: 0.125 }]),
  `quick test: read set ${JSON.stringify(readSet(traced))}`,
);

const idsOf = (a: unknown) => (a ? JSON.stringify((a as Answer).tokens.map((t) => t.id)) : "none");
for (const runtime of runtimes) {
  const ref = replayed[runtime];
  if (!ref) continue;
  const asked = ref.filter((x) => x.open !== undefined);
  const wrote = ref.reduce((n, x) => n + ((x.wrote as number | undefined) ?? 0), 0);
  for (const twin of [true, false]) {
    const t0 = performance.now();
    const where = `${runtime} quick test${twin ? "" : " (fast mode)"}`;
    const { s, next } = await visit(runtime, defaultMode);
    const q = await runQuickTest(
      scenario,
      {
        feed: (line) => {
          next();
          return s.feed(`${line}\n`, "user");
        },
        ask: (line, tw) => {
          next();
          return s.ask(line, MAX_ANSWER_TOKENS, undefined, tw);
        },
      },
      { twin },
    );
    check(q.done === scenario.length && q.rows.length === asked.length, `${where}: ran ${q.done} lines, asked ${q.rows.length}`);
    q.rows.forEach((row, i) => {
      const r = asked[i]!;
      check(row.line === r.line && idsOf(row.open) === idsOf(r.open), `${where} "${row.line}": answer with memory ${idsOf(row.open)}, replay ${idsOf(r.open)}`);
      check(
        twin ? idsOf(row.closed) === idsOf(r.closed) : row.closed === undefined,
        `${where} "${row.line}": memory-off answer ${idsOf(row.closed)}, replay ${twin ? idsOf(r.closed) : "none"}`,
      );
    });
    const sum = summarise(q);
    check(
      sum.checked === examples.questions.length && sum.rightOpen === sum.checked,
      `${where}: ${sum.rightOpen}/${sum.checked} right with memory, every suggested question passes in the replay`,
    );
    check(twin === (sum.rightClosed !== undefined), `${where}: memory-off score ${sum.rightClosed}`);
    check(sum.wrote === wrote && sum.tokensPerSecond > 0, `${where}: ${sum.wrote} pebbles written (replay ${wrote}), ${sum.tokensPerSecond} tokens/s`);
    report[`${runtime}/quick-test${twin ? "" : "-fast"}`] = sum;
    console.log(
      `${where} (${((performance.now() - t0) / 1000).toFixed(1)} s): with memory ${sum.rightOpen}/${sum.checked}, ` +
        `memory off ${sum.rightClosed ?? "—"}/${sum.checked}, ${sum.wrote} pebbles, ${sum.tokensPerSecond.toFixed(0)} tokens/s`,
    );
  }
}

if (args.out) writeFileSync(args.out, JSON.stringify({ report, failures }, null, 1));
if (failures.length) {
  console.error(`${failures.length} failure(s):\n` + failures.map((f) => `- ${f}`).join("\n"));
  process.exit(1);
}
console.log("all checks passed");
