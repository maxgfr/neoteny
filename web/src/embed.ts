// The address by meaning of the demo's chat mode (issue #38, docs/DEMO-BUILD.md section 9): a small
// static embedding model (model2vec, minishlab/potion-base-8M, MIT) chooses the pebbles a question
// reads; Poucet's own keys still point at the span inside them. A static embedding is a token
// lookup and a mean, so it runs here in plain TypeScript: the BERT normaliser, pre-tokeniser and
// WordPiece of the model's tokenizer.json, then the mean of the rows of its `embeddings` table,
// normalised. Every sum is float64 in the order of neoteny/demo/embed.py, which gives the same
// cosines bit for bit (CI: tests/session.node.ts).
//
// No imports: this file must load in Node with its types stripped.

/** Unicode White_Space (Rust's `char::is_whitespace`). */
const WHITESPACE = /\p{White_Space}/u;
/** Other (Cc, Cf, Cs, Co, Cn): removed by the normaliser, except tab, newline and carriage return. */
const CONTROL = /\p{C}/u;
const MARK = /\p{Mn}/u;
/** BERT punctuation: ASCII punctuation or any Unicode punctuation. */
const PUNCT = /[!-\/:-@\[-`{-~]|\p{P}/u;

function isCjk(cp: number): boolean {
  return (
    (cp >= 0x4e00 && cp <= 0x9fff) ||
    (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0x20000 && cp <= 0x2a6df) ||
    (cp >= 0x2a700 && cp <= 0x2b73f) ||
    (cp >= 0x2b740 && cp <= 0x2b81f) ||
    (cp >= 0x2b920 && cp <= 0x2ceaf) ||
    (cp >= 0xf900 && cp <= 0xfaff) ||
    (cp >= 0x2f800 && cp <= 0x2fa1f)
  );
}

interface TokenizerJson {
  normalizer?: { type: string; clean_text?: boolean; handle_chinese_chars?: boolean; strip_accents?: boolean | null; lowercase?: boolean };
  pre_tokenizer?: { type: string };
  model: { type: string; vocab: Record<string, number>; unk_token: string; continuing_subword_prefix?: string; max_input_chars_per_word?: number };
}

export class StaticEmbedder {
  readonly #vocab: Map<string, number>;
  readonly #unk: number | undefined;
  readonly #prefix: string;
  readonly #maxChars: number;
  readonly #lower: boolean;
  readonly #strip: boolean;
  readonly #clean: boolean;
  readonly #cjk: boolean;
  readonly dim: number;
  readonly table: Float32Array;
  readonly rows: number;
  readonly normalize: boolean;

  private constructor(tj: TokenizerJson, table: Float32Array, rows: number, normalize: boolean) {
    this.table = table;
    this.rows = rows;
    this.normalize = normalize;
    if (tj.model.type !== "WordPiece") throw new Error(`static embedder: unsupported tokenizer model ${tj.model.type}`);
    if (tj.pre_tokenizer && tj.pre_tokenizer.type !== "BertPreTokenizer")
      throw new Error(`static embedder: unsupported pre-tokenizer ${tj.pre_tokenizer.type}`);
    const n = tj.normalizer;
    if (n && n.type !== "BertNormalizer") throw new Error(`static embedder: unsupported normalizer ${n.type}`);
    this.#vocab = new Map(Object.entries(tj.model.vocab));
    this.#unk = this.#vocab.get(tj.model.unk_token);
    this.#prefix = tj.model.continuing_subword_prefix ?? "##";
    this.#maxChars = tj.model.max_input_chars_per_word ?? 100;
    this.#lower = n?.lowercase ?? false;
    this.#strip = n ? (n.strip_accents ?? this.#lower) : false;
    this.#clean = n?.clean_text ?? false;
    this.#cjk = n?.handle_chinese_chars ?? false;
    this.dim = table.length / rows;
  }

  /** From the model's files: `tokenizer.json` (text), `model.safetensors` and `config.json`. */
  static fromFiles(files: { "tokenizer.json": Uint8Array; "model.safetensors": Uint8Array; "config.json"?: Uint8Array }): StaticEmbedder {
    const dec = new TextDecoder();
    const tj = JSON.parse(dec.decode(files["tokenizer.json"])) as TokenizerJson;
    const cfg = files["config.json"] ? (JSON.parse(dec.decode(files["config.json"])) as { normalize?: boolean }) : {};
    const st = files["model.safetensors"];
    const view = new DataView(st.buffer, st.byteOffset, st.byteLength);
    const n = Number(view.getBigUint64(0, true));
    const header = JSON.parse(dec.decode(st.subarray(8, 8 + n))) as Record<
      string,
      { dtype: string; shape: number[]; data_offsets: [number, number] }
    >;
    const e = header.embeddings;
    if (!e || e.dtype !== "F32" || e.shape.length !== 2) throw new Error("static embedder: no F32 `embeddings` table");
    const [a, b] = e.data_offsets;
    const start = st.byteOffset + 8 + n + a;
    const len = (b - a) / 4;
    const table =
      start % 4 === 0
        ? new Float32Array(st.buffer, start, len)
        : new Float32Array(st.slice(8 + n + a, 8 + n + b).buffer);
    return new StaticEmbedder(tj, table, e.shape[0]!, cfg.normalize ?? true);
  }

  /** The BERT normaliser (clean text, CJK spacing, accents stripped, lowercase). */
  normalise(text: string): string {
    let out = "";
    for (const ch of text) {
      const cp = ch.codePointAt(0)!;
      if (this.#clean) {
        if (cp === 0 || cp === 0xfffd || (ch !== "\t" && ch !== "\n" && ch !== "\r" && CONTROL.test(ch))) continue;
        if (WHITESPACE.test(ch)) {
          out += " ";
          continue;
        }
      }
      out += this.#cjk && isCjk(cp) ? ` ${ch} ` : ch;
    }
    if (this.#strip) {
      let s = "";
      for (const ch of out.normalize("NFD")) if (!MARK.test(ch)) s += ch;
      out = s;
    }
    if (this.#lower) {
      let s = "";
      for (const ch of out) s += ch.toLowerCase();
      out = s;
    }
    return out;
  }

  /** Words of the BERT pre-tokeniser: split on whitespace (dropped) and on punctuation (kept alone). */
  words(text: string): string[] {
    const out: string[] = [];
    let cur = "";
    for (const ch of text) {
      if (WHITESPACE.test(ch)) {
        if (cur) out.push(cur);
        cur = "";
      } else if (PUNCT.test(ch)) {
        if (cur) out.push(cur);
        out.push(ch);
        cur = "";
      } else cur += ch;
    }
    if (cur) out.push(cur);
    return out;
  }

  /** WordPiece: greedy longest match from the left; a word with no full match is the unknown token. */
  wordpiece(word: string): number[] {
    const chars = Array.from(word);
    if (chars.length > this.#maxChars) return this.#unk === undefined ? [] : [this.#unk];
    const out: number[] = [];
    let start = 0;
    while (start < chars.length) {
      let end = chars.length;
      let found: number | undefined;
      while (start < end) {
        const sub = (start > 0 ? this.#prefix : "") + chars.slice(start, end).join("");
        found = this.#vocab.get(sub);
        if (found !== undefined) break;
        end--;
      }
      if (found === undefined) return this.#unk === undefined ? [] : [this.#unk];
      out.push(found);
      start = end;
    }
    return out;
  }

  /** Token ids as model2vec reads them: no special tokens, the unknown token dropped. */
  ids(text: string): number[] {
    const out: number[] = [];
    for (const w of this.words(this.normalise(text))) for (const id of this.wordpiece(w)) if (id !== this.#unk) out.push(id);
    return out;
  }

  /** The mean of the token rows (summed in token order), normalised; zero for an empty text. */
  encode(text: string): Float64Array {
    const d = this.dim;
    const v = new Float64Array(d);
    const ids = this.ids(text);
    if (!ids.length) return v;
    for (const id of ids) {
      const o = id * d;
      for (let k = 0; k < d; k++) v[k] = v[k]! + this.table[o + k]!;
    }
    for (let k = 0; k < d; k++) v[k] = v[k]! / ids.length;
    if (this.normalize) {
      const norm = Math.sqrt(dot(v, v));
      if (norm > 0) for (let k = 0; k < d; k++) v[k] = v[k]! / norm;
    }
    return v;
  }

  /** {@link dot}, for callers that import this module's types only. */
  dot(a: Float64Array, b: Float64Array): number {
    return dot(a, b);
  }

  /** {@link choose}, for callers that import this module's types only. */
  choose(scored: { pebble: string; cos: number }[], tau: number, k: number): { pebble: string; cos: number }[] {
    return choose(scored, tau, k);
  }
}

/** Sequential float64 dot product (the order of neoteny/demo/embed.py). */
export function dot(a: Float64Array, b: Float64Array): number {
  let s = 0;
  for (let k = 0; k < a.length; k++) s += a[k]! * b[k]!;
  return s;
}

/**
 * The read set of a question: the at most `k` pebbles with the highest cosine, kept if at least
 * `tau`; ties go to the lower id (neoteny.demo.embed.choose).
 */
export function choose(scored: { pebble: string; cos: number }[], tau: number, k: number): { pebble: string; cos: number }[] {
  return [...scored]
    .sort((x, y) => y.cos - x.cos || Number(x.pebble) - Number(y.pebble))
    .slice(0, k)
    .filter((x) => x.cos >= tau);
}
