// Messages between the page and its one Worker (src/worker.ts), which owns the engine.

export type Runtime = "webslm" | "engine";
export type Device = "auto" | "cpu" | "webgpu";
export type Readout = "memory" | "habit" | "unknown";

/** How the page writes and reads (issue #38): the write gate and Poucet's address (`stream`), every
 * statement written (`chat`), and the read set chosen by a static embedding too (`chat-meaning`). */
export type Mode = "stream" | "chat" | "chat-meaning";

export interface InitOptions {
  manifestUrl: string;
  runtime: Runtime;
  device: Device;
  /** Test and debugging overrides of gate constants (e.g. a small live cap). */
  gates?: Record<string, number | boolean>;
  /** Seconds added to the wall clock (tests: advance days). */
  clockOffset?: number;
  /** The exploratory habit to apply (an `ExploratoryHabit.id`), or none. */
  exploratory?: string;
  /** Look for an exploratory habit at all (only with the canonical base: the habits were folded on it). */
  lookForHabit?: boolean;
  /** Chat mode, chat mode by meaning or the stream path (issue #38); the manifest's default when absent. */
  mode?: Mode;
}

/** A pebble of the read set chosen by meaning (chat mode, issue #38), with its embedding cosine. */
export interface Addressed {
  pebble: string;
  cos: number;
}

/** One exploratory habit file: the habit after a given night of one exploratory set. */
export interface ExploratoryHabit {
  /** `<set>/<file>`, e.g. "m5a/habit-0002.gguf". */
  id: string;
  /** The set's directory under exploratory/ (m3b, m5a). */
  set: string;
  file: string;
  /** Night number, from the file name (habit-NNNN.gguf). */
  night: number;
}

export interface ExploratoryInfo {
  /** An exploratory, non-pre-registered habit exists in the model repository. */
  available: boolean;
  applied: boolean;
  /** Habits offered, set by set (m3b, then m5a), nights in order. */
  habits: ExploratoryHabit[];
  /** The id of the habit applied. */
  appliedId?: string;
  revision?: string;
  files: string[];
  night?: number;
  error?: string;
  /** Why a habit found in the model repository is not offered: it was folded on another base. */
  refused?: string;
}

export interface Source {
  pebble: string;
  mass: number;
  text: string;
}

export interface TokenTrace {
  id: number;
  text: string;
  pOpen: number;
  pClosed: number;
  memoryMass: number;
  readout: Readout;
  sources: Source[];
}

export interface Answer {
  /** Tokens shown, newline and end-of-text excluded. */
  tokens: TokenTrace[];
  text: string;
  /** The readout at the first answer token is unknown: the page shows "does not know yet". */
  unknown: boolean;
  /** Why the answer ends (src/session.ts, `decide`): a newline, the end of text, the copied span
   * has ended (the readout left memory), a sentence end, or the token limit. */
  stop: "newline" | "eos" | "left_memory" | "sentence" | "max";
  /** Generation speed of this answer, tokens per second (backbone and port together). */
  tokensPerSecond: number;
  /** Generation time of this answer, seconds. */
  seconds: number;
}

export interface Credit {
  pebble: string;
  relief: number;
  distinct: boolean;
  shadow: boolean;
}

export interface EventReport {
  tokens: number;
  surprise: number;
  need: number;
  threshold?: number;
  wrote?: string;
  credited: Credit[];
  reinstated?: string;
  erased: string[];
  toReserve: string[];
  superseded: string[];
}

export interface PebbleView {
  id: string;
  text: string;
  cue: string;
  origin: string;
  status: "quarantine" | "earned" | "reserve" | "retired";
  pinned: boolean;
  lapsed: boolean;
  folded: boolean;
  superseded: boolean;
  E: number;
  r: number;
  h: number;
  hits: number;
  /** Times the pebble's text came back in what was fed later. */
  recur: number;
  /** Surprise of the event when it was written, nats. */
  surprise: number;
  ageDays: number;
  day: number;
}

export interface StoreSummary {
  live: number;
  reserve: number;
  day: number;
  bytes: number;
  stateHash: string;
}

export interface VisitReport {
  first: boolean;
  secondsAway: number;
  pebbles: number;
  folded: number;
  /** stateHash() after restoring equals the hash saved at the end of the last visit. */
  verified: boolean;
  expectedHash?: string;
  foundHash: string;
  recoveredFromBackup: boolean;
}

export interface ReadyInfo {
  /** The model repository and base file the manifest names (the demo build or the canonical base). */
  modelRepo: string;
  modelFile: string;
  runtime: Runtime;
  backend: string;
  device: string;
  baseSha256: string;
  filesVerified: boolean;
  files: { file: string; sha256?: string; expected?: string; ok: boolean }[];
  visit: VisitReport;
  store: StoreSummary;
  gates: Record<string, number | boolean>;
  exploratory: ExploratoryInfo;
  /** Poucet's own preamble, fed at the start of the visit (issue #33), if the model has one. */
  preamble?: string;
  /** Chat mode (every statement written, issue #38), chat mode by meaning, or the stream path (the write gate). */
  mode: Mode;
  /** The model's manifest offers a chat mode. */
  chatAvailable: boolean;
  /** The static embedding model that chooses what a question reads (chat mode by meaning). */
  address?: { repo: string; revision: string; license: string; tau: number };
}

export type Request =
  | { type: "init"; options: InitOptions }
  | { type: "feed"; text: string; origin?: "user" | "world" }
  | { type: "ask"; question: string; maxTokens?: number; twin?: boolean }
  | { type: "pebbles"; reserve?: boolean }
  | { type: "pin"; id: string; on: boolean }
  | { type: "forget"; id: string }
  | { type: "store" }
  | { type: "save" }
  | { type: "exportDay" }
  | { type: "importDay"; bytes: Uint8Array }
  | { type: "resetStore" }
  | { type: "advanceClock"; seconds: number }
  | { type: "bench"; tokens: number; memory: boolean }
  | { type: "tokenize"; text: string }
  | { type: "fillRandom"; live: number }
  /** The quick test's clean memory: `on` keeps the visitor's store aside (never saved while on) and
   * starts a fresh visit on an empty store; `off` puts the visitor's store back. */
  | { type: "scratch"; on: boolean };

export type Progress = {
  phase: "base" | "backbone" | "engine" | "store" | "habit" | "embedder";
  loaded?: number;
  total?: number;
};

export type WorkerMessage =
  | { kind: "result"; id: number; ok: true; value: unknown }
  | { kind: "result"; id: number; ok: false; error: string }
  | { kind: "progress"; id: number; progress: Progress }
  | { kind: "token"; id: number; lane: "open" | "closed"; token: TokenTrace };

export interface BenchResult {
  tokens: number;
  seconds: number;
  tokensPerSecond: number;
  backboneSeconds: number;
  portSeconds: number;
  livePebbles: number;
  backend: string;
}
