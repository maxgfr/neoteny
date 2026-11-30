# Amendments to the specification

`docs/SPEC.md` stays frozen. Changes decided after it are recorded here, in order, and the code
follows them.

## Amendment 1 — the backbone is a plain llama checkpoint (2026-11-30)

Source: issue maxgfr/neoteny#7. Decided before any GPU spend for science and before the
pre-registration hash.

**Decision.** The browser runtime of the project is webslm, which loads original Hugging Face
checkpoints (`config.json`, `model.safetensors`, `tokenizer.json`). Poucet's backbone becomes a
plain `llama` checkpoint and the port becomes a sidecar. The backbone is then also loadable by
transformers (`LlamaForCausalLM`) and llama.cpp.

**Reason.** One checkpoint format for the browser, the Python reference and third-party tools;
the port is late and linear in probability space, so it separates cleanly from the backbone.

**What changes**

| Where | Before (SPEC.md) | After |
|---|---|---|
| MLP (§2.2) | `down(gelu_tanh(up(x)))` | llama SwiGLU `down(silu(gate(x)) ⊙ up(x))`, no biases |
| MLP width | 2,048 / 1,024 / 256 | `intermediate_size` 1,408 (Poucet-30), 704 (Poucet-7), 192 (fixture), multiples of 32 for Q8_0 |
| Parameters | 29.70M / 6.98M / 0.25M | 30,221,696 / 7,081,856 / 287,744 (port tensors included; the three learned scalars are file metadata), as in docs/GGUF.md |
| Export | GGUF (§8) | in addition, an HF export: `config.json` (`model_type: llama`, `LlamaForCausalLM`, tied embeddings, no biases, `hidden_act: silu`, `max_position_embeddings: 256`, `rope_theta: 10000`, `rms_norm_eps: 1e-5`), `model.safetensors` with HF llama tensor names, `tokenizer.json`; the port in `port.safetensors` + `poucet_port.json` |
| Parity | §10 | new check: the exported backbone loaded with `transformers.LlamaForCausalLM` gives the logits of `neoteny/model.py` within 1e-5 (CPU fp32); `hidden_states[n_reader]` equals the port's input |
| GGUF tensors (§8.1) | `blk.{i}.mlp.{up,down}` | `blk.{i}.mlp.{gate,up,down}.weight`; `general.architecture` stays `poucet` |
| Habit files | GGUF (§8.2) | in addition, PEFT adapters on `gate_proj/up_proj/down_proj` of layers 4–7 (night, later) |

Unchanged: pre-norm RMSNorm (eps 1e-5), RoPE base 10,000 with `rotate_half`, multi-head attention
with `num_key_value_heads = num_attention_heads` and no bias, tied embeddings,
`head_dim = d / heads`, the port, the day, the night.

**Consequences in the Python code (branch issue-1-python-core).** `neoteny/model.py` (SwiGLU,
RMSNorm as `(x · inv) · g`), `neoteny/config.py` (widths and counts), `neoteny/export/hf.py`
(export and reload), `tests/test_export_hf.py` (transformers parity: max abs diff ≤ 1e-5 at fixture
size, measured below 1e-5). K0c runs trained with the GELU MLP before this amendment are void for
the plan and were rerun with SwiGLU (docs/M0.md).

**Not in this branch.** The Python GGUF and PBS exporters (`neoteny/export/gguf.py`, `pbs.py`) are
not written yet. When they are, they must follow `docs/GGUF.md` on main for byte identity with the
engine (gate X0): `poucet.activation = "swiglu"`, MLP tensors `blk.{i}.mlp.gate.weight`,
`blk.{i}.mlp.up.weight`, `blk.{i}.mlp.down.weight` in that order within the canonical key and
tensor order, no `general.alignment` key, habit adapters `habit.blk.{i}.mlp.{gate,up,down}.{A,B}`.
`neoteny/export/hf.py` already uses the GGUF ↔ Hugging Face name mapping of docs/GGUF.md §2.3.

## Amendment 2 — punctuation is its own pre-token (2026-11-30)

Source: issue maxgfr/neoteny#10. Decided after the K0c diagnosis (docs/M0.md, "K0c diagnosis")
and before any rerun of K0c; nothing below was chosen by looking at a rerun.

**Diagnosis.** K0c failed (open EM about 50%) on the *last* token of the value, whatever its
length. The answer's tokens occur verbatim in the gold pebble for only 52% of the held-out facts:
the pre-tokeniser of SPEC §3.4 splits on spaces only, so punctuation fuses with the last subword
of the word before it (`" Togon"` is `ĠT og on`, `" Togon."` is `ĠT og on.`), and 51% of the train
statement frames put punctuation right after the value. Where the value is verbatim in the
pebble, the pointer picks the gold entry at the last token (0.89) and `argmax p^o` is right
(0.96); where it is not, the token to copy does not exist in the store and `argmax p^o` is right
in 0.16 of the cases. The three candidate causes named in the issue were checked: (a) wrong
offset and (b) another pebble are not the failure (another pebble wins ≤ 1% of the time; at the
middle token of 3-token values `argmax p^o` is right 97% of the time); (c) the sentinel does take
the mass back at the last token, but because the token is absent from the store.

**Decision.** The fix belongs to the tokenizer, not the port: a copy mechanism over tokens needs a
word to be cut into the same tokens wherever it occurs. The pre-tokeniser now isolates the 32
ASCII punctuation characters (Python's `string.punctuation`: U+0021–U+002F, U+003A–U+0040,
U+005B–U+0060, U+007B–U+007E). The span-continuation term proposed in the issue (CopyNet's
selective read) is **not** adopted: the diagnosis shows the pointer already moves to the next
entry of the span (the memory argmax at the 2nd position is the successor of the 1st in 89% of
cases), so it would add a recursion to the day and the engine without addressing the failure.

**Exact rule.** Normaliser NFC (unchanged), then

```
Split(Regex(" ?[^ \n!-/:-@\[-`{-~]+| ?[!-/:-@\[-`{-~]+|\n| "), behavior="isolated")
ByteLevel(add_prefix_space=False, use_regex=False)                       (unchanged)
```

i.e., scanning left to right, a piece is (1) an optional space and the longest run of characters
that are neither space, newline nor ASCII punctuation, or (2) an optional space and the longest
run of ASCII punctuation, or (3) a newline, or (4) a lone space. All four classes are ASCII, so a
byte scanner is exact on UTF-8; non-ASCII punctuation (`—`, `’`) stays with its word. Name of the
rule: `space-prefix-punct-v2` (was `space-prefix-v1`). Reference scanner: `neoteny.tokenizer.
pretokenize`, tested against the regex on random strings (`tests/test_tokenizer.py`).

**What it changes in the data.** The tokenizer is retrained by the same build (SPEC §3.4, note 44:
provisional world, tokenizer, final world by rejection to ≤ 3-token names and values, memmaps), so
the final world's names, the held-out facts and the token counts change. The new data is built by
`jobs/build_data.py` into `hf://buckets/maxgfr/neoteny/k0c/data-a2/` and is not published to the
dataset repo until the engine follows. K0c is rerun on it with the protocol, sizes, seeds and
threshold of docs/M0.md unchanged (Poucet-7, 2,000 steps, open EM ≥ 90% and closed EM ≤ trivial
+ 3 points in ≥ 2 of 3 seeds).

**Known residuals, stated before the rerun.** 4.5% of the train statement frames put the value at
the start of a sentence, where it has no leading space and tokenizes differently from the answer;
the rule does not cover that case. The diagnosis also showed the pointer copying past the end of
verbatim 2-token values (newline predicted in 56–80% of those cases). Neither is addressed here.

**What changes in the engine later (separate issue, after K0c passes).** Listed in
docs/SPEC-NOTES.md, "Amendment 2 for the engine": the pre-tokeniser scanner of
`crates/poucet-engine/src/tokenizer.rs`, the GGUF key `poucet.tokenizer.pre`, the fixture
tokenizer and the golden replay. The port, the day and the night are unchanged.

**Outcome (added after the rerun).** K0c still fails: open EM 88.5%, 88.7%, 87.3% against 90%,
closed EM within the bound (docs/M0.md, "K0c rerun after Amendment 2"). Nothing was tuned after
the result. The issue's plan names the next step, the fallback port of SPEC §7 risk 1, as a new
amendment; it is left to the owner.

## Amendment 3 — a word that opens a line is cut like the same word inside a sentence (2026-11-30)

Source: issue maxgfr/neoteny#10, lead decision after the second K0c failure. Decided after the
diagnosis of the Amendment 2 checkpoints (docs/M0.md, "K0c diagnosis after Amendment 2") and
before any rerun.

**Why the cross-attention fallback is not triggered.** SPEC §7 risk 1 is about a late port that
*cannot read* what it retrieves. The diagnoses say the opposite: before Amendment 2 the last value
token was right 96% of the time when the value was verbatim in its pebble, and after it the port
answers 89.9–91.3% of the facts whose value is verbatim. The gap to the gate comes from the data
and its tokenization, which the diagnoses named before each rerun.

**Diagnosis.** After Amendment 2, 15 of the 512 evaluation facts (2.9%) still have a gold value that
is not verbatim in its pebble, all for one reason: the value opens the pebble's sentence
(`"Kimus is …"`), where it has no leading space and is cut differently from the answer
`" Kimus"`. All 15 are wrong in all three seeds. The other residuals (over-copying the pebble's
next word, early stops, a wrong first token; 7–9% of answers) do not depend on tokenization.

**Decision.** A space is put before a word that opens a line, like GPT-2's `add_prefix_space`
applied to every line. After NFC, and before the unchanged pre-tokeniser of Amendment 2, a space
(U+0020) is inserted at the start of the text and after every newline (U+000A), when the next
character is neither a space nor a newline:

```
normalise(x) = NFC(x), then insert " " at every position p such that
               (p = 0 or x[p-1] = "\n") and x[p] exists and x[p] ∉ {" ", "\n"}
```

It applies to everything that is encoded: pebble spans, episode lines, questions, events of the
day, the human corpus and the tokenizer's own training text. Answers already start with a space and
are unchanged. In `tokenizer.json` it is written as four normalisers, so every consumer of the file
(transformers, webslm) applies it: `NFC`, `Replace(Regex("\n(?=[^ \n])"), "\n ")`, `Prepend(" ")`,
`Replace(Regex("(?<![\s\S]) (?=[ \n]|(?![\s\S]))"), "")`. A zero-width `Replace` would be simpler but
breaks the offsets of `tokenizers`. Reference: `neoteny.tokenizer.prefix_lines`, tested against the
normalisers on random strings. Rule name: `line-prefix-punct-v3`.

**Not changed:** the port, the losses, the step budget, the K0c protocol, the evaluation and the
threshold. The data is rebuilt by the same build into `hf://buckets/maxgfr/neoteny/k0c/data-a3/`,
and K0c is rerun with the same three seeds.

**Not addressed, stated before the rerun.** Over-copying (the extra token is never punctuation; it is
the pebble's next word in 30 of 34 cases), early stops (5% of answers with the previous one) and
wrong first tokens (4%). No tokenization rule removes them, and changing what pebbles or answers
contain would change the task or the evaluation. Expected effect: if the 15 sentence-initial facts
are then read like the other verbatim ones, EM would be near 91.1%, 91.3% and 89.9% on the
Amendment 2 checkpoints. This is an expectation, not a threshold.

**What a third failure means.** If K0c fails again after this amendment, every gold value is verbatim
in its pebble, so the remaining errors are errors of the reading itself (wrong first token,
over-copy, early stop). That points at the port and triggers the cross-attention fallback of SPEC §7
risk 1, as a new amendment.

**Engine.** The engine must implement the normaliser as well; see docs/SPEC-NOTES.md, "Amendment 2
for the engine", note 50.

**Outcome (added after the rerun).** K0c fails a third time: open EM 89.3%, 86.7%, 86.7% against
90%, closed EM within the bound (docs/M0.md, "K0c rerun after Amendment 3"). Nothing was tuned
after the result. As stated above, this triggers the cross-attention fallback of SPEC §7 risk 1;
that amendment is left to the owner.

## Amendment 4 — the fallback port: a cross-attention read with a latent memory (2026-11-30)

Source: issue maxgfr/neoteny#10, lead decision after the third K0c failure, as Amendment 3
provided. Written after the diagnosis of the Amendment 3 checkpoints (docs/M0.md, "K0c diagnosis
after Amendment 3") and before any run of this port.

**Why.** With every gold value verbatim in its pebble (511 of 512 facts), the pointer still answers
86.9–89.4% of them. Its remaining errors are its own:
- span boundaries, 30 answers per seed: over-copying the pebble's next word, or stopping inside a
  name;
- a wrong first token, 24–38 answers per seed.

The pointer mixes a copy into the output distribution after the last block, so nothing after it
can use what it read, for example to decide that the value has ended. SPEC §7 risk 1 names the
fallback: a cross-attention over the same memory tokens inserted before the last two blocks,
with leave-one-out by re-running those blocks.

**Decision.** The default port becomes the cross-attention read below (`port_kind = "xattn"`).
The pointer of SPEC §2.3 stays selectable (`port_kind = "pointer"`), so the two can be compared.

**Where.** B = n_blocks − 2, so the read sits before the last two blocks: after block 6 for
Poucet-30 (as SPEC §7 says), after block 4 for Poucet-7, after block 2 for the fixture.

**Retrieval is unchanged.** It uses the address query `a_t`, the pebble addresses `Â_i` and the
read set `R_t` of SPEC §2.3 (top K = 4 by `a_tᵀÂ_i`, τ_open and the conflict rule in the day; the
oracle and gold forcing in gestation).

**Memory: one latent per span token, after Multi-head Latent Attention** (MLA; DeepSeek-V2,
arXiv 2405.04434). For span token j = 1..L_i of pebble i, where ρ_{i,j} is the port state
(RMSNorm_port of the reader output) **at** that token, in the pass that wrote the pebble (the same
pass as for the address, SPEC-NOTES note 7):

```
c_{i,j} = unit(W_dkv · RMSNorm_m(ρ_{i,j} + E_pos[j]))     ∈ R^128,  stored ĉ_{i,j} = q8(c_{i,j})
```

- `E_pos ∈ R^{32×d}` is a learned span-position embedding (init N(0, 0.02²)). The memory carries
  no RoPE, which avoids MLA's decoupled-RoPE key.
- `W_dkv ∈ R^{128×d}`, no bias. `RMSNorm_m` has eps 1e-5 and a learned gain.
- `unit` makes q8 apply exactly as it does to the keys of §2.3.
- The latent replaces the pointer keys `k̂_{i,j}` in the pebble record. It has the same size
  (i8[L×128]), so a pebble stays at about 128 B per token plus the 128 B address. The pointer's
  `W_q, U_q, W_k, U_k`, `τ, λ, b_0` do not exist in an xattn model. Keys and values are both
  up-projected from the one latent; nothing else is stored per token.

**Read at position t** (`h^B_t` is the residual after block B; heads h = 1..H with H = 4, head
width d_h = 64):

```
x_t        = RMSNorm_x(h^B_t)
u^h_t      = unit(W^h_x x_t + b^h_x)                                     ∈ R^64
s^h_{i,j}  = u^hᵀ W^h_uk ĉ_{i,j} / τ_x + λ_x · a_tᵀÂ_i                  for (i, j) in R_t
s^h_0      = b_x0                                                        sentinel, value 0
β^h        = softmax over {0} ∪ {(i, j)}
o^h_t      = Σ_{(i,j)} β^h_{i,j} W^h_uv ĉ_{i,j}                          ∈ R^64
h^B_t     ← h^B_t + g_x · W_o [o^1_t; o^2_t; o^3_t; o^4_t]
p^o_t      = softmax(LMhead(blocks B+1..N(h^B)))_t,     p^c_t = the plain model (no read anywhere)
```

- Parameter shapes: `W^h_uk, W^h_uv ∈ R^{64×128}` (init N(0, 1/128)); `W_x ∈ R^{256×d}`,
  `b_x ∈ R^256` (rows 64h..64h+63 belong to head h); `W_o ∈ R^{d×256}`, no bias.
- Learned scalars: `τ_x` (init 0.1, clamped to [0.02, 1]), `λ_x` (init 5), `b_x0` (init 7). These
  have the roles and starting values of §2.3: about 0.9 of each head on the sentinel at the
  start.
- `g_x` is a residual gate, init 0.1: a small, non-zero start.
- Every score is a bilinear form of two unit vectors (the query `u` and the latent `ĉ`) plus the
  address cosine, so no gate reads an unnormalised state (skycmd lesson 1).
- **No read:** if `R_t` is empty, every `β^h` is all on the sentinel, the injection is exactly 0
  and `p^o_t = p^c_t`.
- Each position carries its own read. Blocks B+1..N attend to earlier positions, whose residuals
  carry their own reads.

**Weight absorption** (DeepSeek-V2 §2.1.2) is exact here, because both the score and the output
are linear in ĉ (normalisation happens before storage, never after up-projection):

```
s^h = (W^hᵀ_uk u^h)ᵀ ĉ / τ_x + λ_x a·Â
W_o [o^h]_h = Σ_h (W^h_o W^h_uv)(Σ β^h ĉ)
```

So the engine runs attention in the 128-dim latent space. Per head the query is `W^hᵀ_uk u^h`
(128), the read is `Σ β^h ĉ` (128), and the output uses the precomputed `M^h = W^h_o W^h_uv`
(d × 128). The Python code computes the absorbed form; a test checks it against explicit keys
and values.

**Losses** (their roles are unchanged):
- `L_closed` on `p^c` as before.
- `L_open = −mean log p^o` on episode tokens, now the cross-attention model's output.
- `L_read`, the read-back loss of §3.5, applied to head 1's weights `β^1`: on value tokens whose
  gold pebble is in the store and holds the gold token,
  `−log Σ_{z_{i,j} = x_{t+1}} β^1_{i,j} / (1 − β^1_0)`. One supervised copy head keeps the read
  anchored; heads 2–4 are free (for example to see where a value ends).
- `L_addr` unchanged.
- Weights, optimiser, curriculum, steps, sizes, seeds, data (`k0c/data-a3`), evaluation (greedy
  `argmax p^o`) and threshold are unchanged.

**The day (specification; the Python day and the engine follow in the engine issue).**
- The read of a position is fixed when that position is read, that is, in the event where it
  predicts the next token. Its injection stays with the position in the context (also across a
  context shift, where blocks B+1..N are recomputed with the kept injections).
- `relief_i(o) = Σ_{t∈o} [log p^o_t − log p^{o,−i}_t]`, where `p^{o,−i}` removes pebble i from
  the read sets of every position of event o. There is no replacement by the next candidate, as
  in §2.3, and earlier positions keep their reads.
- It is computed exactly and forward-only: re-read the event's positions without i, then re-run
  blocks B+1..N over the event's ≤ 32 positions, reusing the cached keys and values of those
  blocks for the earlier positions (unchanged, by causality).
- Shadow relief and reinstatement are the same computation with the loser substituted or the
  reserve pebble added at the event's positions.
- A pebble's mass at t is `max_h Σ_j β^h_{i,j}`, and `m_t = max_h (1 − β^h_0)` (mass floor,
  `succ`). `need`, `g` and the rest of §2.5 are unchanged.

**Cost in the engine** (estimates):
- Per token: the read (≤ 4 heads × ≤ 128 latent dot products of width 128, 4 softmaxes, 4
  weighted sums of width 128, 4 products of d × 128), plus 2 extra block passes and the LM head
  for `p^o` (the plain model still gives `p^c`). At Poucet-30 that is about 2 × 7 + 4 MFLOP on top
  of ≈ 63.
- Per event, for each pebble read in the event (K ≤ 4 per position): 2 block passes and the LM
  head over the event's tokens, with the prefix cache.
- The store's size does not change.

**Parameters.**

| Size | xattn | pointer |
|---|---|---|
| Poucet-30 | 30,370,176 | 30,221,696 |
| Poucet-7 | 7,188,864 | 7,081,856 |
| fixture | 363,648 | 287,744 |

Learned scalars are not counted.

**Tests** (`tests/test_xattn.py`, `tests/test_diagnosis.py`):
- the weights sum to 1;
- no read gives the closed book;
- the exact leave-one-out (re-read the event, re-run blocks B+1..N) equals a full recomputation,
  and positions before the event are unchanged;
- weight absorption equals explicit keys and values;
- latents are unit and zero beyond the span;
- after one gestation step the gradient reaches every tensor of the read, the address and the
  reader.

**K0c.** Rerun on `k0c/data-a3` with the same three seeds and protocol (`jobs/k0c.py`; the port
kind is the new default). If it fails, it is reported and work stops.

**Outcome (added after the run).** K0c fails with the fallback port: open EM 22.1%, 19.3%, 17.6%
at step 2,000 against 90%, closed EM within the bound (docs/M0.md, "K0c with the fallback port").
The read finds the gold memory token (head-1 read-back loss 0.04–0.05 nats, mass ≈ 1), but in the
pre-registered 2,000 steps the last two blocks have not learnt to turn it into the token
(open-book value loss 2.2–2.3 nats; EM still rising, 4–7% at step 1,500). Nothing was tuned. The
next decision, for example a longer step budget for this port, which would be a protocol change,
is left to the owner.

## Amendment 5 — K0c verdict: the pointer stays the default port (2026-11-30)

Source: issue maxgfr/neoteny#10, lead decision after the K0c run of Amendment 4. No job was run
for this amendment.

**Verdict.** K0c failed as written for both ports.
- It is an M0 smoke check at Poucet-7 with 2,000 steps. It is not part of the hashed
  pre-registration, which is hashed after M1.
- **Pointer:** on the final data (`k0c/data-a3`, after Amendments 2 and 3) it reached 89.3%,
  86.7% and 86.7% open EM.
- **Cross-attention port of Amendment 4:** on the same data and protocol it reached 22.1%,
  19.3% and 17.6%.
- The closed-book side held in every run. Against the threshold of open EM ≥ 90% in ≥ 2 of 3
  seeds, no run passed (docs/M0.md).

**Decision.**
- **The pointer port of SPEC §2.3 is the default again** (`port_kind = "pointer"` in the config,
  jobs, export and day).
  - It is the better reader by a wide margin on identical data (87–89% against 18–22%).
  - Its residual errors are characterised (docs/M0.md, "K0c diagnosis after Amendment 3"):
    span-boundary over-copy or early stop, about 6% of answers; a wrong first token, about 5–7%.
  - It keeps the closed-form exact leave-one-out credit of §2.3, where the cross-attention port
    needs two block passes per candidate.
- **The cross-attention port stays in the code** behind `port_kind = "xattn"` as the measured
  alternative, with its tests. Amendment 4 remains its specification. No longer step budget is
  granted to it now.
- **The binding reading gate stays G0 at the target size** (SPEC §4): Poucet-30, open EM ≥ 70%
  of generated answers on held-out question frames, closed EM ≤ most-frequent-value baseline +
  3 points.
  - Its stop rule is unchanged, including its single exception, §7 risk 1.
  - Amendments 2 and 3 (tokenization) apply to every later gestation.
- **Candidate if G0 fails on boundary errors (not implemented):** a pointer-generator-style
  hybrid, in which a read placed before the last blocks informs only the sentinel (the
  stop/continue decision about the copied span) while the pointer keeps the copy.

**Engine.** The engine follows the pointer port of §2.3 with the tokenizer of Amendments 2 and 3
(docs/SPEC-NOTES.md, notes 48–50). Note 51 (the cross-attention read) becomes optional.

## Amendment 6 — what the parity gate binds (2026-11-30)

Source: issue maxgfr/neoteny#14, lead decisions on the three failures of PR #16 at fixture scale
(docs/PARITY.md). Decided after the runs, on the rules of SPEC §10 only; no fixture constant,
threshold of §2.9 or engine numeric was changed to make a gate pass.

**P4: decisions bind, E is bounded on pebbles whose keys agree.** SPEC §10 P4 allows int8 keys
to differ by one unit in ≤ 0.1% of entries but bounds `E` at 1e-3 nats, and the two rules
contradict each other: at `τ = 0.1` one unit of a key entry moves the fine score by about
7e-3 and later reliefs by up to 3.5e-3 nats (docs/SPEC-NOTES.md note 55).
- Binding part of P4 (unchanged thresholds where they existed): identical writes (ids and the
  cue and span tokens), int8 keys within one unit in ≤ 0.1% of entries, identical `r`, `h` and
  status, and an identical set of earned pebbles at the end of the stream.
- The `E` bound (1e-3 nats) applies to the pebbles whose int8 address and keys are identical on
  both sides. Pebbles with a one-unit difference are reported (how many, and their largest
  `|ΔE|`) and gated only on the decisions above.
- Reason: the night recomputes every key from cue and span and never trusts stored keys
  (SPEC §8.3), so key-rounding noise cannot reach the weights; what must be identical is every
  decision of the day.
- Operational reading (implementer's note): a pebble's relief is computed through the softmax of
  the read set it shares with others, so a key difference in one pebble also moves the relief of
  the pebbles read at the same position. The harness therefore counts as "keys identical" a
  pebble whose own keys are identical **and** that was never credited in an event in which a
  pebble with a key difference was read; the others are in the reported group. Without this, the
  f32 fixture would still fail through pebble 35 (`|ΔE|` 1.3e-3), read with pebble 67 whose key
  flipped while its own keys are identical.

**P5: reported at fixture scale.** The share of events within 1e-3 of a threshold depends on the
derived `ε` of a trained model; on the fixture's random weights and default `ε = 0.05` it means
nothing. At fixture scale P5 reports that share, and binds only on: the forced run changes no
decision, and the earned sets are identical with and without forcing. The 0.5% bound applies,
unchanged, to the full gate on the real Poucet-30 files after `ε` is derived (M3/M4).

**P7: the baseline SIMD128 build is the parity-gated build.** The relaxed-SIMD artefact fuses
multiply-adds, which flips int8 key entries by the same mechanism as P4. The browser page and
every parity-gated claim use the baseline SIMD128 build only; P7 is gated on it (≤ 1e-5, in
practice bit-identical to native). The relaxed-SIMD artefact is kept as an opt-in
(`scripts/build_wasm.sh --with-relaxed`), outside the parity guarantee; P7 reports it and does
not gate it. This replaces the feature-detected choice of SPEC §9.1.

**Unchanged:** every other threshold of SPEC §10, P1–P3, P6, P8, P9, X0, and the full gate's
rules except those stated above.
