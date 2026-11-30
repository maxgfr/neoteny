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
