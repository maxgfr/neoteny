// The backbone behind the port (Amendment 1). With webslm, the Hugging Face llama export runs in
// webslm on this thread (no second worker) and hands the engine, for every token, the residual
// stream after the reader blocks (`hidden_states[n_reader]`) and the closed-book logits. With the
// reference engine (poucet-engine), the backbone runs inside the poucet-web module and nothing
// needs to be passed.

import type { Poucet } from "@poucet/web";
import type { Device } from "./protocol";

export type Lane = "main" | "qa" | "twin" | "scratch";

export interface PlannedSegment {
  kind: "rows" | "shift";
  fresh: boolean;
  tokens: Uint32Array;
}

export interface Backbone {
  readonly external: boolean;
  readonly backend: string;
  readonly device: string;
  readonly files: { file: string; sha256?: string }[];
  /** Compute the planned segments on `lane` and queue them in the engine. */
  run(poucet: Poucet, plan: PlannedSegment[], lane: Lane): Promise<void>;
  /** Make `to` a copy of `from` (same cached prefix). */
  fork(from: Lane, to: Lane): Promise<void>;
  /** Time spent in the backbone since the last call, in milliseconds. */
  takeTime(): number;
  /** Merge a PEFT LoRA adapter (a habit, Amendment 1) into the backbone's weights. */
  applyAdapter(files: Record<string, Uint8Array>): Promise<void>;
}

/** The reference engine runs its own backbone: nothing to compute or queue. */
export class EngineBackbone implements Backbone {
  readonly external = false;
  readonly device = "cpu";
  readonly files = [];
  constructor(readonly backend: string) {}
  async run(): Promise<void> {}
  async fork(): Promise<void> {}
  takeTime(): number {
    return 0;
  }
  async applyAdapter(): Promise<void> {
    throw new Error("the reference engine applies habit files, not PEFT adapters");
  }
}

export type WebslmModule = typeof import("webslm");
type Model = Awaited<ReturnType<WebslmModule["loadModel"]>>;
type Session = Awaited<ReturnType<Model["session"]>>;

export class WebslmBackbone implements Backbone {
  readonly external = true;
  #sessions = new Map<Lane, Session>();
  #ms = 0;
  private constructor(
    readonly model: Model,
    readonly readerLayers: number,
    readonly backend: string,
    readonly device: string,
    readonly files: { file: string; sha256?: string }[],
  ) {}

  /**
   * The page reads the export from the Hub (`repo` at `revision`). The Node replay of CI
   * (tests/session.node.ts) passes the same files it downloaded and the webslm module it loaded
   * (`local`), and otherwise runs this same code.
   */
  static async load(
    repo: string,
    revision: string,
    readerLayers: number,
    device: Device,
    /** Weights as loaded (`q8`: quantised to Q8_0 at load) and the precision of the activations
     * multiplied against quantised weights (webslm's default: `quantized`). */
    weights: { quant: "f32" | "q8"; activations?: "quantized" | "f32" },
    onProgress: (loaded: number, total: number) => void,
    local?: { webslm: WebslmModule; files: Record<string, Uint8Array> },
  ): Promise<WebslmBackbone> {
    const webslm: WebslmModule = local?.webslm ?? (await import("webslm"));
    const relaxed = await supportsRelaxed();
    const model = await webslm.loadModel(
      local ? { files: local.files } : { hub: repo, revision },
      {
        worker: false,
        device,
        quant: weights.quant,
        ...(weights.activations ? { activations: weights.activations } : {}),
        contextLength: 256,
        wasmFlavour: relaxed ? "relaxed" : "simd",
        onProgress: (p: { overallLoadedBytes?: number; overallTotalBytes?: number }) => {
          if (p.overallTotalBytes) onProgress(p.overallLoadedBytes ?? 0, p.overallTotalBytes);
        },
      },
    );
    const info = model.info();
    const files = info.files.map((f: { file: string; sha256?: string }) => ({ file: f.file, sha256: f.sha256 }));
    return new WebslmBackbone(model, readerLayers, `webslm, ${info.backend}`, info.device, files);
  }

  async #session(lane: Lane): Promise<Session> {
    let s = this.#sessions.get(lane);
    if (!s) {
      s = await this.model.session();
      this.#sessions.set(lane, s);
    }
    return s;
  }

  async run(poucet: Poucet, plan: PlannedSegment[], lane: Lane): Promise<void> {
    const t0 = performance.now();
    const s = await this.#session(lane);
    const R = this.readerLayers;
    for (const seg of plan) {
      const rows = seg.kind === "rows";
      if (seg.fresh) await s.reset();
      const out =
        rows && seg.tokens.length === 1 && !seg.fresh
          ? await s.step(seg.tokens[0]!, { logits: true, hiddenStates: [R] })
          : await s.score(seg.tokens, { logits: rows ? "all" : "none", hiddenStates: [R] });
      const hidden = out.hidden[R];
      if (!hidden) throw new Error(`webslm returned no hidden state ${R}`);
      poucet.pushSegment(seg.tokens, hidden, rows ? out.logits : undefined);
    }
    this.#ms += performance.now() - t0;
  }

  async fork(from: Lane, to: Lane): Promise<void> {
    const src = await this.#session(from);
    const old = this.#sessions.get(to);
    if (old) await old.dispose();
    this.#sessions.set(to, await src.fork());
  }

  takeTime(): number {
    const x = this.#ms;
    this.#ms = 0;
    return x;
  }

  async applyAdapter(files: Record<string, Uint8Array>): Promise<void> {
    await this.model.applyAdapter({ files });
    // sessions start over after a change of weights
    for (const s of this.#sessions.values()) await s.dispose();
    this.#sessions.clear();
  }
}

async function supportsRelaxed(): Promise<boolean> {
  // (func (result v128) (f32x4.relaxed_madd (v128.const 0) (v128.const 0) (v128.const 0)))
  const z = [0xfd, 0x0c, ...new Array<number>(16).fill(0)];
  const body = [0x00, ...z, ...z, ...z, 0xfd, 0x85, 0x02, 0x0b];
  const bytes = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b, 0x03, 0x02, 0x01,
    0x00, 0x0a, body.length + 2, 0x01, body.length, ...body,
  ]);
  try {
    return WebAssembly.validate(bytes);
  } catch {
    return false;
  }
}
