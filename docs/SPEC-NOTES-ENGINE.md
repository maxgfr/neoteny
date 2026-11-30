# Engine notes on the specification

Ambiguities, gaps and flaws found in `docs/SPEC.md` while writing the Rust engine (issue #2), with
the reading implemented and the reason. The PyTorch side (`neoteny/`) must make the same choices
for parity (§10); each item says where the engine implements it. SPEC.md itself is unchanged;
amendments to it are recorded in docs/AMENDMENTS.md.

## Amendment 1: llama backbone (issue #7)

The MLP of SPEC §2.2 is now llama SwiGLU, `down(silu(gate(x)) ⊙ up(x))` with no biases, instead
of `down(gelu_tanh(up(x)))`, so that the backbone is a plain `LlamaForCausalLM` checkpoint.
`feed_forward_length` is 1408 for Poucet-30, 704 for Poucet-7 and 192 for the test fixture. The
engine side:

- `silu(x) = x / (1 + exp(−x))` in f32 with the deterministic `exp` of item 5 (`exp` overflows to
  `+inf` below `x ≈ −88.7`, which gives `−0`, never NaN); the product is `silu(g_j) · u_j`, one
  rounding. `gate` and `up` are two matrix products in the fixed reduction order of item 6.
  (`poucet-core/src/ops.rs`, `silu`, `swiglu_inplace`; `poucet-engine/src/model.rs`.)
- GGUF: tensors `blk.{i}.mlp.{gate,up,down}.weight`, `poucet.activation = "swiglu"`; a base
  carrying `gelu_tanh` (or any other activation) is refused. Habit adapters may target
  `mlp.gate` as well, and the default habit adapter is `mlp.gate`, `mlp.up`, `mlp.down` of the
  habit blocks. (docs/GGUF.md §2–3.)
- Every other arithmetic rule of this file is unchanged. The fixture, the golden digests of
  `tests/golden/replay.txt` and the pinned bits of the deterministic math (now hashing `silu`
  instead of `gelu_tanh`) were regenerated; native and WebAssembly stay bit-identical.

## Amendments 2 and 3: the tokenizer (issue #14)

The pre-tokeniser isolates the 32 ASCII punctuation characters (Amendment 2) and a space is put
before a word that opens a line (Amendment 3). The engine side (`poucet-engine/src/tokenizer.rs`):

- `pretokenize`: four byte classes, space, newline, punctuation (0x21–0x2F, 0x3A–0x40,
  0x5B–0x60, 0x7B–0x7E) and word (every other byte, non-ASCII included); a space followed by a
  word or punctuation byte joins the run of that byte's class; a newline and any other space are
  pieces of their own. Exact on UTF-8 because every class boundary is ASCII.
- `prefix_lines`: a space at the start of the text and after every newline when the next byte is
  neither a space nor a newline. `Tokenizer::encode` applies it to each segment between added
  tokens, which is what the four normalisers of `tokenizer.json` do in `tokenizers` (the added
  tokens are split out first, then each segment is normalised), so P1 holds with special tokens
  in the text.
- `poucet.tokenizer.pre` must be `line-prefix-punct-v3`; the fixture writes it, trains its BPE on
  the normalised corpus, and the golden digests were regenerated.
- A base with `poucet.port.kind = "xattn"` is refused (Amendment 5, note 51 of SPEC-NOTES).

## A. Arithmetic and model

1. **Pooling window index (§2.3).** `c_t = mean(ρ_u for u in max(1, t−15) .. t)` reads as
   1-indexed positions. Implemented with 0-indexed positions as the last `min(16, t+1)` states
   including the current one: `u ∈ [max(0, t−15), t]`. (`model.rs`, `Context::pooled`.) Rows are
   summed in position order, then divided by the count.
2. **RoPE convention (§2.2).** Not specified. Implemented the half-split (GPT-NeoX / Hugging Face
   `rotate_half`) convention, `inv_freq_i = 1 / base^(2i/hd)`, positions counted from 0 in the
   current window. (`poucet-core/src/ops.rs`, docs/GGUF.md §2.4.)
3. **Attention scale** `1/sqrt(hd)`, applied after the dot product; causal; softmax with max
   subtraction. Not stated in §2.2; standard.
4. **RMSNorm rounding order.** `(x_i · inv) · g_i` with `inv = 1/sqrt(dot(x,x)/d + eps)`.
5. **Transcendentals.** `exp`, `ln`, `tanh`, `sin`, `cos` are computed in plain f32 by the engine
   (Cephes polynomials), not by the platform libm, so native and WebAssembly agree bit for bit.
   They are within 1–2 ulp of correctly rounded, far inside the 5e-4 parity bounds.
6. **Reduction order (§9.3).** "4 lanes with a fixed reduction order" is implemented as: lane `l`
   accumulates products of elements `4i + l` (multiply and add rounded separately), reduction
   `(l0 + l1) + (l2 + l3)`, then the `n mod 4` tail in index order. The native build uses the same
   order (NEON on aarch64, portable code elsewhere), which makes native and SIMD128 identical
   (P7 at 0, not 1e-5). The `scalar-reference` cargo feature switches to index order.
7. **`log` of a vanishing probability.** `log p` is computed as `ln(max(p, f32::MIN_POSITIVE))` so
   that an underflowed `p^c` gives a finite, very negative value instead of `−inf`.
8. **Leave-one-out (§2.3).** Computed by re-running the softmax over the sentinel and the remaining
   entries (as the cost line of §2.3 counts "5 softmaxes"), not by renormalising `α`; the two are
   equal mathematically but not in rounding. Entry order in every softmax: sentinel, then the read
   set in order (address score descending, id ascending), then `j` ascending. `p^o(v)` adds
   `α_0·p^c(v)` first, then the matching `α_{i,j}` in entry order.
9. **Context shift (§9.3).** "When the context reaches 256 tokens" is implemented as: before a token
   is appended to a full context, the oldest `context_length/2` tokens are dropped and the rest is
   recomputed from position 0; the new token then goes at position 128. The state that predicted
   that token was computed before the shift. The context starts with `<|bos|>` after
   `resetContext` and on load; a shift does not re-insert it.
10. **Generation (§9.4).** Temperature `T` is applied as `p^(1/T)` renormalised, on the open-book
    distribution (or `p^c` with memory off); `α` is not tempered. `T ≤ 0` is greedy with the lowest
    id on ties. `onToken` returning `false` stops (any other value continues). An EOS token is
    reported and stops, and is not appended. Stop strings are matched on the decoded text. The
    prompt is appended without reading the ledger, and `generate` never writes.
11. **Readout (§2.7).** `conf` uses the closed-book logits divided by `T_c`; `TokenTrace.sources`
    gives `Σ_j α_{i,j}` per read pebble.

## B. Port, conflicts and the day

12. **Event targets.** The targets of an event are its own tokens; the first one is predicted from
    the state of the last token before the event (or `<|bos|>`). Events run in one running context;
    keys use the states as they were computed when each position was appended.
13. **Event splitting (§2.5).** A newline ends the event that contains it (the `\n` is the event's
    last character); after `.`, `?` or `!` followed by a space the event ends after the punctuation
    and the space starts the next one (this matches the pre-tokeniser, which attaches a space to
    the following word). Empty pieces are dropped; each piece is tokenised separately, then cut
    every 32 tokens.
14. **Address cosine** (conflicts, write deduplication) is the dot product of the two dequantised
    q8 addresses, without renormalisation (consistent with `a_tᵀÂ_i`).
15. **Conflict sets.** Built as connected components (union-find) of the conflict relation among
    the ≤ 4 candidates. Winner: maximum of `(r − h ≥ R, created_unix, id)`. One shadow per set and
    position: the most recent loser by `(created_unix, id)`, read in the winner's slot. A pebble's
    direct and shadow terms over the event are summed into one `u`, credited once (flag `shadow`
    in the report), and shadow credit also needs a shadow mass above the floor.
16. **Supersession.** After crediting, for each (winner, loser) pair seen in the event: if the
    loser now beats the winner and the winner is earned (and not pinned), the winner gets the
    superseded flag and status retired, and `loser.supersedes = winner.id`. A quarantine winner is
    simply out-ranked from then on.
17. **Credit (§2.5 step 2).** `u` sums `log p^o − log p^{o,−i}` over the positions where `i` was
    read (other positions contribute 0). "Held mass > 0.05" uses the maximum over positions of
    `Σ_j α_{i,j}`. Negative relief is added to `E` unscaled (`E += u`), as written; only positive
    relief has the parent factor. "Status becomes earned" is applied on any distinct positive
    return, including a parent one (the parent restriction of §2.8 concerns eligibility via `R`,
    which is the night's business).
18. **`succ`.** Incremented when the event has at least one position with `m_t > 0.5` and the
    open-book argmax equals the gold token at all of them (a vacuous "all" would make `succ` equal
    `hits` for every weak pebble).
19. **`recur`.** Uses the address at the event's last token (the state after the event), all live
    pebbles with `a_tᵀÂ_i ≥ τ_open` (not only the top 4), the store as it was at the start of the
    event, and distinctness against the returns stored before this event.
20. **Distinctness.** Bigram sets of token ids; Jaccard is 0 when both sets are empty; the event is
    compared with the pebble's span and with each stored return's tokens (its cue excluded).
21. **Returns.** A return stores the raw `u`, the event's cue and tokens, day and origin; the 4 with
    the highest relief are kept, ties keeping the older one first.
22. **Erase (§2.5 step 4)** is checked on the pebbles credited in the event; `r` excludes
    `r_parent`.
23. **Write gate (§2.5 step 5).** `Q` is taken from the ring before the event's `g` is pushed; with
    an empty ring the gate is open. Every learning event (world, user, parent) pushes its `g`;
    `learn: false` touches neither the ring nor the ledger. `poucet.gate.write_percentile` is a
    fraction in [0, 1] (§8.1 does not say whether it is a fraction or a percent).
24. **Reinstatement (§2.5 step 6).** Only status *reserve* is searched (retired pebbles were
    harmful or superseded). The candidate is the reserve pebble with the highest address score at
    any prediction position of the event (lowest id on ties); "inclusion" adds it at the end of
    the event's recorded read sets, at the positions where its score passes `τ_open`, without
    displacing the top 4 or applying the conflict rule. It returns as earned with the flag lapsed.
    The step is skipped when any credited pebble (shadow included) had `u > ε`.
25. **Eviction (§2.5 step 7).** Quarantine pebbles are deleted; folded pebbles go to status
    reserve; for "earned and unfolded with the lowest E" the spec does not say where they go: they
    also go to status reserve (deleting earned knowledge that habit does not hold yet would lose
    it). Ties: oldest by `(created_unix, id)`. Pinned pebbles are never evicted. The reserve cap
    deletes the oldest reserve or retired pebble by `(created_unix, id)` (the record has no release
    time).
26. **Parent expiry (§2.8).** At the start of each learning event, pebbles of origin parent with
    `r = 0`, not pinned, and `day − p.day ≥ expiry_days` are deleted and reported as erased.
27. **Day.** `day = floor((clock − birth_unix) / 86400)`, never decreasing; `birth_unix` is set by
    the first `setClock` on a fresh store.
28. **`teach` (§9.4).** Bypasses the write gate; keys come from a fresh context holding `<|bos|>`,
    the cue (last 16 tokens) and the text (first 32 tokens); `g` is the open-book surprise of that
    pass against the live store. An identical live pebble (same span, address cosine ≥ `τ_same`)
    is returned instead of a duplicate. `teach` does not push into the ring.
29. **Re-keying.** When a store's base hash differs, keys are recomputed like `teach` (fresh
    context, `<|bos|>` + cue + span). The night "recomputes everything from cue and span" (§8.3)
    and should use the same recipe to match.

## C. Files

30. **Habit scale (§8.2).** `W' = W + (alpha/r)·B·A` is applied as written; `poucet.habit.scale`
    (the committed `a`) is treated as already folded into `B` by the exporter, because a cumulative
    adapter cannot be one scale times `B·A` across nights. The full-block variant is read from
    `habit.blk.{i}.{t}.weight` (name not given by the spec). Folded ids also clear the lapsed flag;
    released ids move live pebbles to status reserve. The context is recomputed after a habit is
    applied.
31. **Habit blocks are 0-indexed.** `habit.blk.{4..7}` in §8.2 are blocks 5–8 of §2.1; the engine
    accepts adapters on any block and any of the seven matrices (`attn.{q,k,v,o}`,
    `mlp.{gate,up,down}`).
32. **No `general.alignment` key** is written in Poucet files, matching `gguf.GGUFWriter`, so that
    X0 byte identity is reachable. The canonical key and tensor orders are fixed in docs/GGUF.md.
33. **Ring size.** PBS1 fixes `ring[512]`; the engine refuses a base whose
    `poucet.store.ring_size` is not 512.
34. **PBS1 fixed part (§8.3).** "The fields of §2.4 in the order listed, 72 bytes, padded" leaves the
    counts and padding unspecified; the exact offsets (with `n_cue`, `n_span`, `n_returns` in the
    fixed part) are in docs/STORE.md. A full record is 4,824 bytes, matching "about 4.8 KB".
35. **NFC (§3.4).** The engine does not carry Unicode normalisation tables (no runtime
    dependencies): the web module normalises every text with `String.prototype.normalize("NFC")`,
    and the CLI expects NFC input. P1 strings must be NFC before reaching `poucet parity dump`.
36. **Added tokens.** Tokens of type control or user-defined are matched literally in raw text
    before pre-tokenisation, as `tokenizers` does for added tokens.

## D. Numbers in the spec

37. **Fixture size (§2.2).** With the declared port width of 128, the test fixture
    (d 64, 2 + 2 blocks, SwiGLU MLP 192, vocabulary 512) has 287,744 parameters, not 0.25M; the
    port alone is 41k. With the SwiGLU sizes of amendment 1, Poucet-30 has 30,221,696 parameters
    and Poucet-7 7,081,856 (29,697,408 and 6,983,552 with the original GELU MLP).
38. **Port overhead (§9.6).** "≤ 5% of token time" is measured two ways in docs/M0-engine.md:
    against generation time per token (the port read alone) and against a batched teacher-forced
    pass over the same events (read, leave-one-out, ledger, writes, eviction). The second is the
    stricter reading and does not meet 5% on a random model.

## E. Not implemented

39. **Guard-band forcing (P5).** Each event reports `min_margin` (distance of the write-gate and
    credit statistics to their thresholds). `Engine::forcing` (issue #14) forces chosen events to
    a reference decision: the write gate, and the branch of step 2 (`u > ε`, `u < −ε`, neither)
    per credited pebble; `poucet parity dump --force FORCE.jsonl` reads them (docs/PARITY.md) and
    reports how many events were forced and how many forced decisions differed from the engine's
    own. The other thresholds (`τ_open`, the mass floor, `J_max`, `τ_same`) are not forced; the
    parity dumps compare their outcomes directly (read sets per position, `distinct`).
40. **Background re-keying.** Re-keying on restore is synchronous (single-threaded engine).
