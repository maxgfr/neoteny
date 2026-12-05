// What the page does with a typed line, outside the Worker plumbing: feed a line through the day,
// answer a question (memory on and off), and where an answer ends (issue #31). The Worker
// (src/worker.ts) and the Node replay of CI (tests/session.node.ts) run this same code.
//
// Type-only imports: this file must load in Node with its types stripped.

import type { Poucet } from "@poucet/web";
import type { Backbone, Lane, PlannedSegment } from "./backbone";
import type { StaticEmbedder } from "./embed";
import type { Addressed, Answer, EventReport, Readout, TokenTrace } from "./protocol";

// ------------------------------------------------------------------ where an answer ends

/** At most this many tokens per answer. */
export const MAX_ANSWER_TOKENS = 16;

export type Stop = "newline" | "eos" | "left_memory" | "sentence" | "max";

export interface Cut {
  text: string;
  n: number;
  seenMemory: boolean;
}

export const newCut = (): Cut => ({ text: "", n: 0, seenMemory: false });

/**
 * Decide on the next generated token, by the rule of neoteny/demo/answer.py that every reading of
 * the demo build applies before exact match (docs/DEMO-BUILD.md, "Where an answer ends"). The
 * answer ends at the first of:
 * 1. a newline or the end of text (the token is dropped);
 * 2. the copied span has ended: after a memory token, a token that starts a new word (its text
 *    begins with a space) and whose readout is not memory (dropped); a token that continues a
 *    word is kept whatever its readout;
 * 3. a sentence end: the answer, trailing spaces dropped, ends with `.`, `!` or `?` (kept);
 * 4. `max` tokens (kept).
 */
export function decide(
  cut: Cut,
  tok: { text: string; readout: Readout; eos: boolean; newline: boolean },
  max = MAX_ANSWER_TOKENS,
): { keep: boolean; stop?: Stop } {
  if (tok.eos) return { keep: false, stop: "eos" };
  if (tok.newline || tok.text.includes("\n")) return { keep: false, stop: "newline" };
  if (cut.seenMemory && tok.readout !== "memory" && /^\s/.test(tok.text)) return { keep: false, stop: "left_memory" };
  cut.text += tok.text;
  cut.n += 1;
  cut.seenMemory ||= tok.readout === "memory";
  if (/[.!?]$/.test(cut.text.trimEnd())) return { keep: true, stop: "sentence" };
  if (cut.n >= max) return { keep: true, stop: "max" };
  return { keep: true };
}

// ------------------------------------------------------------------ the engine and its backbone

const str = (x: unknown) => (typeof x === "bigint" ? x.toString() : String(x));

export function toEvent(r: Record<string, unknown>): EventReport {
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

export type OnToken = (lane: "open" | "closed", t: TokenTrace) => void;

/**
 * The start of a visit (issue #33, neoteny/demo/cold_start.py; web/public/manifest.json,
 * `coldStart`): surprise values for the write gate's ring of a fresh store, and Poucet's own
 * preamble, fed before the visitor's first line.
 */
export interface ColdStart {
  ringPrior?: number[];
  preamble?: string;
}

/**
 * The demo's chat mode (issue #38, docs/DEMO-BUILD.md section 9): every statement written as a
 * pebble (the write gate bypassed; credit decides what stays), and, with `address`, the read set
 * of a question chosen by a static embedding (at most `topK` live pebbles at or above `tau`).
 */
export interface ChatMode {
  writeAll: boolean;
  address?: { embedder: StaticEmbedder; tau: number; topK: number };
}

export class Session {
  readonly #text = new Map<string, string>();
  /** Embeddings of pebble texts, keyed by text: ids restart when a store is restored (reset, import, quick test). */
  readonly #emb = new Map<string, Float64Array>();
  readonly newlineId: number;

  constructor(
    readonly poucet: Poucet,
    readonly bb: Backbone,
    /** Called before each line: sets the engine's clock. */
    readonly tick: () => void = () => {},
    /** Chat mode (issue #38); the stream path of section 8 without it. */
    readonly mode?: ChatMode,
  ) {
    const nl = poucet.tokenize("\n");
    this.newlineId = nl.length === 1 ? nl[0]! : -1;
  }

  async run(plan: PlannedSegment[], lane: Lane): Promise<void> {
    if (this.bb.external) await this.bb.run(this.poucet, plan, lane);
  }

  async resetContext(lane: Lane): Promise<void> {
    await this.run(this.poucet.planReset() as PlannedSegment[], lane);
    this.poucet.resetContext();
  }

  async append(ids: Uint32Array, lane: Lane): Promise<void> {
    await this.run(this.poucet.planAppend(ids) as PlannedSegment[], lane);
    this.poucet.appendTokens(ids);
  }

  /** Fill the ring of a fresh store with the prior (nothing happens if it holds values). */
  seedRing(cold: ColdStart | undefined): boolean {
    return cold?.ringPrior?.length ? this.poucet.seedRing(Float32Array.from(cold.ringPrior)) : false;
  }

  /**
   * The start of a visit, as neoteny.demo.cold_start.start_visit: seed the ring of a fresh store,
   * then a fresh running context (`<|bos|>`) and, if there is one, the preamble fed as Poucet's
   * own events (origin `self`, no learning: nothing is written, credited or pushed into the ring).
   */
  async startVisit(cold: ColdStart | undefined): Promise<EventReport[]> {
    this.seedRing(cold);
    await this.resetContext("main");
    if (!cold?.preamble) return [];
    this.tick();
    const p = this.poucet;
    const out: EventReport[] = [];
    for (const chunk of p.planFeed(cold.preamble) as Uint32Array[]) {
      await this.run(p.planAppend(chunk) as PlannedSegment[], "main");
      out.push(toEvent(p.feedEvent(chunk, { origin: "self", learn: false }) as Record<string, unknown>));
    }
    return out;
  }

  /** Feed text as user events in the running context (SPEC §2.5). */
  async feed(text: string, origin: "user" | "world"): Promise<EventReport[]> {
    const p = this.poucet;
    this.tick();
    const out: EventReport[] = [];
    for (const chunk of p.planFeed(text) as Uint32Array[]) {
      await this.run(p.planAppend(chunk) as PlannedSegment[], "main");
      out.push(toEvent(p.feedEvent(chunk, { origin, learn: true, write: !!this.mode?.writeAll }) as Record<string, unknown>));
    }
    return out;
  }

  /**
   * The read set of a question by meaning (neoteny.demo.embed): the embedding cosine of the
   * question to the text of every live pebble, then the at most K highest at or above τ_emb.
   */
  address(question: string): Addressed[] | undefined {
    const a = this.mode?.address;
    if (!a) return undefined;
    const q = a.embedder.encode(question);
    const scored: Addressed[] = [];
    for (const x of this.poucet.pebbles({ liveOnly: true }) as Record<string, unknown>[]) {
      const id = str(x.id);
      const text = String(x.text);
      let v = this.#emb.get(text);
      if (!v) {
        v = a.embedder.encode(text);
        this.#emb.set(text, v);
      }
      scored.push({ pebble: id, cos: a.embedder.dot(q, v) });
    }
    return a.embedder.choose(scored, a.tau, a.topK);
  }

  #sourceText(id: string): string {
    let s = this.#text.get(id);
    if (s === undefined) {
      const v = (this.poucet.pebbles({}) as Record<string, unknown>[]).find((x) => str(x.id) === id);
      s = v ? String(v.text) : "";
      this.#text.set(id, s);
    }
    return s;
  }

  #trace(t: Record<string, unknown>): TokenTrace {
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
        text: this.#sourceText(str(s.pebble)),
      })),
    };
  }

  /** Greedy answer from the running context, cut by `decide`; `readSet`: pebbles chosen by meaning. */
  async generate(lane: Lane, memory: boolean, max: number, onToken?: OnToken, readSet?: string[]): Promise<Answer> {
    const p = this.poucet;
    p.genBegin();
    const tokens: TokenTrace[] = [];
    const cut = newCut();
    const t0 = performance.now();
    let n = 0;
    let stop: Stop = "max";
    for (let i = 0; i < max; i++) {
      const raw = p.genNext(readSet && memory ? { memory, temperature: 0, readSet } : { memory, temperature: 0 }) as Record<
        string,
        unknown
      >;
      n++;
      const tr = this.#trace(raw);
      const d = decide(cut, { text: tr.text, readout: tr.readout, eos: !!raw.eos, newline: raw.id === this.newlineId }, max);
      if (!d.keep) {
        stop = d.stop!;
        break;
      }
      tokens.push(tr);
      onToken?.(memory ? "open" : "closed", tr);
      if (d.stop) {
        stop = d.stop;
        break;
      }
      await this.append(Uint32Array.of(tr.id), lane);
    }
    const secs = (performance.now() - t0) / 1000;
    return {
      tokens,
      text: tokens.map((x) => x.text).join(""),
      unknown: tokens.length === 0 || tokens[0]!.readout === "unknown",
      stop,
      tokensPerSecond: n / Math.max(secs, 1e-9),
      seconds: secs,
    };
  }

  /**
   * Answer a question in a fresh context (`<|bos|>` + question, as in every reading of the
   * project), with memory and, from the same prompt, with the port closed. The running context of
   * the fed lines is kept aside and put back afterwards. Generation never touches the ledger. In
   * chat mode with an address by meaning, `address` is the read set chosen for the question.
   * `twin: false` (the page's fast mode) skips the answer with the port closed.
   */
  async ask(
    question: string,
    max = MAX_ANSWER_TOKENS,
    onToken?: OnToken,
    twin = true,
  ): Promise<{ open: Answer; closed?: Answer; address?: Addressed[] }> {
    const p = this.poucet;
    this.tick();
    this.#text.clear();
    const address = this.address(question);
    const main = p.contextSave();
    try {
      await this.resetContext("qa");
      await this.append(p.tokenize(question), "qa");
      if (!twin) {
        const open = await this.generate("qa", true, max, onToken, address?.map((x) => x.pebble));
        return address ? { open, address } : { open };
      }
      const prompt = p.contextSave();
      await this.bb.fork("qa", "twin");
      const open = await this.generate("qa", true, max, onToken, address?.map((x) => x.pebble));
      p.contextRestore(prompt);
      p.contextDrop(prompt);
      const closed = await this.generate("twin", false, max, onToken);
      return address ? { open, closed, address } : { open, closed };
    } finally {
      p.contextRestore(main);
      p.contextDrop(main);
    }
  }
}
