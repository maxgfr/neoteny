// The page's quick test, outside the Worker plumbing and the DOM: a scenario of lines (facts told,
// then questions asked), run line by line, each answer matched against the expected one by the
// project's exact match, and a summary of what was measured. The page (src/main.ts) and the Node
// replay of CI (tests/session.node.ts) run this same code.
//
// Type-only imports: this file must load in Node with its types stripped.

import type { Addressed, Answer, EventReport } from "./protocol";

/** web/public/examples.json: the "Try these" lines and the answer expected for each question
 * (`null`: a fact never stated, the right answer is "does not know yet"). */
export interface Examples {
  facts: string[];
  questions: string[];
  expected: Record<string, string | null>;
}

/** One line of a scenario. `expected` is absent when nobody knows the answer (the visitor's lines). */
export interface Step {
  line: string;
  ask: boolean;
  expected?: string | null;
}

export interface Asked {
  open: Answer;
  closed?: Answer;
  address?: Addressed[];
}

/** What the quick test needs from the page (or from a Session in Node). */
export interface QuickIO {
  feed(line: string): Promise<EventReport[]>;
  ask(line: string, twin: boolean): Promise<Asked>;
}

/** A pebble read by an answer, its pointer weight averaged over the answer's tokens. */
export interface Read {
  pebble: string;
  text: string;
  weight: number;
}

export interface Row extends Asked {
  line: string;
  expected?: string | null;
  /** Right with memory / with the memory cut; absent when nothing is expected or the twin was skipped. */
  okOpen?: boolean;
  okClosed?: boolean;
  /** The pebbles the pointer read for the answer with memory, most read first. */
  reads: Read[];
  /** Relief credited to the most read pebble by the lines fed during the test, nats (absent: none). */
  relief?: number;
  /** Wall time of the question, both answers, seconds. */
  seconds: number;
}

export interface QuickResult {
  rows: Row[];
  /** Every report of the lines fed. */
  reports: EventReport[];
  /** Lines run, out of `total`. */
  done: number;
  total: number;
  twin: boolean;
}

export interface Summary {
  asked: number;
  /** Questions with an expected answer. */
  checked: number;
  rightOpen: number;
  /** Absent when the twin was skipped (fast mode). */
  rightClosed?: number;
  wrote: number;
  /** All answers' generated tokens over their generation time. */
  tokensPerSecond: number;
}

/** "Try these" as a scenario: every fact told, then every question asked (the session CI replays). */
export function examplesScenario(ex: Examples): Step[] {
  return [
    ...ex.facts.map((line) => ({ line, ask: false })),
    ...ex.questions.map((line) => ({ line, ask: true, expected: line in ex.expected ? ex.expected[line] : undefined })),
  ];
}

/** The visitor's own lines: a line ending with `?` is asked, any other line is told (as the Talk box). */
export function parseScenario(text: string): Step[] {
  return text
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean)
    .map((line) => ({ line, ask: line.endsWith("?") }));
}

/** neoteny.data.episodes.normalise_answer: first line, trailing punctuation off, spaces folded, lower case. */
export function normaliseAnswer(s: string): string {
  return s.split("\n")[0]!.trim().replace(/[.,;:!?]+$/, "").trim().split(/\s+/).filter(Boolean).join(" ").toLowerCase();
}

/** Exact match as the project reads it (neoteny/demo/reading.py); `null` expects "does not know yet". */
export function matches(a: Answer, expected: string | null): boolean {
  return expected === null ? a.unknown : !a.unknown && normaliseAnswer(a.text) === normaliseAnswer(expected);
}

/** The pebbles the pointer read for an answer: each pebble's mass summed over the answer's tokens,
 * divided by the number of tokens; most read first. */
export function readSet(a: Answer): Read[] {
  const by = new Map<string, Read>();
  for (const tok of a.tokens)
    for (const s of tok.sources) {
      const r = by.get(s.pebble) ?? { pebble: s.pebble, text: s.text.trim(), weight: 0 };
      r.weight += s.mass / a.tokens.length;
      by.set(s.pebble, r);
    }
  return [...by.values()].sort((x, y) => y.weight - x.weight);
}

/** Relief credited to `pebble` in these reports, nats; undefined if it was never credited. */
export function reliefOf(reports: EventReport[], pebble: string): number | undefined {
  let sum: number | undefined;
  for (const r of reports) for (const c of r.credited) if (c.pebble === pebble) sum = (sum ?? 0) + c.relief;
  return sum;
}

/**
 * Run a scenario line by line. `twin: false` (fast mode) skips the answer with the memory cut.
 * `stopped` is read before each line; `onStep` is called after each.
 */
export async function runQuickTest(
  steps: Step[],
  io: QuickIO,
  opts: { twin: boolean; stopped?: () => boolean; onStep?: (r: QuickResult) => void },
): Promise<QuickResult> {
  const res: QuickResult = { rows: [], reports: [], done: 0, total: steps.length, twin: opts.twin };
  for (const step of steps) {
    if (opts.stopped?.()) break;
    if (step.ask) {
      const t0 = performance.now();
      const a = await io.ask(step.line, opts.twin);
      const row: Row = { ...a, line: step.line, expected: step.expected, reads: readSet(a.open), seconds: (performance.now() - t0) / 1000 };
      if (step.expected !== undefined) {
        row.okOpen = matches(a.open, step.expected);
        if (a.closed) row.okClosed = matches(a.closed, step.expected);
      }
      res.rows.push(row);
    } else {
      res.reports.push(...(await io.feed(step.line)));
    }
    res.done++;
    for (const row of res.rows) row.relief = row.reads[0] ? reliefOf(res.reports, row.reads[0].pebble) : undefined;
    opts.onStep?.(res);
  }
  return res;
}

export function summarise(r: QuickResult): Summary {
  const answers = r.rows.flatMap((x) => (x.closed ? [x.open, x.closed] : [x.open]));
  const secs = answers.reduce((s, a) => s + a.seconds, 0);
  const toks = answers.reduce((s, a) => s + a.tokensPerSecond * a.seconds, 0);
  const checked = r.rows.filter((x) => x.expected !== undefined);
  return {
    asked: r.rows.length,
    checked: checked.length,
    rightOpen: checked.filter((x) => x.okOpen).length,
    rightClosed: r.twin ? checked.filter((x) => x.okClosed).length : undefined,
    wrote: r.reports.filter((x) => x.wrote !== undefined).length,
    tokensPerSecond: secs > 0 ? toks / secs : 0,
  };
}
