# Notes on the specification (Python core, issue #1)

Each note records a point where `docs/SPEC.md` is ambiguous, silent or slightly inconsistent, the
reading the Python implementation chose, and why. The Rust engine must follow the same reading
wherever the note touches the day, the port or the numerics (marked **parity**).

## Model and port

1. **Fixture size.** §2.2 gives 0.25M parameters for the fixture, but with the declared key
   width of 128 (§2.9) the port alone is 41k. With the SwiGLU widths of Amendment 1
   (docs/AMENDMENTS.md) the counts are 287,744 (fixture), 7,081,856 (Poucet-7) and 30,221,696
   (Poucet-30), port tensors included and the three learned scalars excluded (they are file
   metadata), as the engine counts them. The declared key width is kept.
2. **RoPE pairing (parity).** §2.2 does not say which dimensions are rotated together. The
   implementation uses the rotate-half convention (GPT-NeoX): dimension `i` is paired with
   `i + d_head/2`, frequency `base^(-2i/d_head)` for `i < d_head/2`, positions counted from 0 in
   the current context. Attention scale is `1/sqrt(d_head)`.
3. **Pooling window (parity).** §2.3 writes `c_t = mean(ρ_u for u in max(1, t−15) .. t)`, i.e.
   1-indexed positions. In 0-indexed positions this is `max(0, t−15) .. t`: the window includes
   the current position and is truncated at the start of the context (position 0 is `<|bos|>` or,
   after a context shift, the first kept token). The day path sums the window in index order.
4. **Data-dependent init when `d < 128`.** §3.5 asks for a random orthogonal projection of the
   ZCA-whitened pooled states. When the address width exceeds `d` (fixture: 128 > 64), the
   projection is semi-orthogonal (orthonormal columns). `W_a` is rescaled to Frobenius norm
   `sqrt(128)` so that later gradients have the usual size; the scale is irrelevant to `a_t`
   because of `unit`. The whitening adds `1e-5 × mean eigenvalue` to the eigenvalues.
5. **`q8` rounding (parity).** `floor(127·x + 0.5)` rounds halves up, so `q8(0.5) = 64/127` but
   `q8(−0.5) = −63/127`. Implemented exactly as written; the tests pin it.
6. **Address cosine between stored pebbles (parity).** The conflict rule (§2.5 step 3) and the
   write de-duplication (step 5) compare two *stored* addresses with `τ_same`. Aligned with the
   engine (SPEC-NOTES-ENGINE 14): the float32 dot product of the two dequantised q8 addresses,
   without renormalisation. Caveat: `q8` codes of a unit vector do not have unit norm (measured
   0.997), so two identical addresses give about 0.995, not 1. This is harmless as long as `τ_same`
   is derived on the same statistic (§2.9), but a `τ_same` above about 0.995 would make the
   identical-span de-duplication silently fail. An exact integer cosine was the first Python
   reading; it was dropped for parity.

7. **Keys at write time and at re-keying (parity).** §2.3 and §0.1 say keys are the states of the
   pass that read the span, in its running context; §8.3 says the night recomputes keys from `cue`
   and `span`. Both are implemented, as in the engine: a day write uses the in-context states;
   `teach()` and re-keying (`Day.rekey`) use a fresh context `<|bos|> + cue + span`. The two do not
   give the same keys (the reader attends to the whole context), so a re-keyed store is slightly
   different from the written one. If exact reproducibility across re-keying is wanted, the
   simplest fix is to key every write in a fresh context (one extra forward of at most 49 tokens);
   left to the owner.

## The day

8. **Events and newlines (parity).** Aligned with the engine (SPEC-NOTES-ENGINE 13): a newline
   ends the event that contains it and is that event's last token (it is scored and written);
   after `. ? !` followed by a space (any space, also one that ends the text: issue #14 dropped
   the `(?=\S)` the first reading had, and lines are cut at `\n` only, not at the other line
   breaks of `str.splitlines`) the event ends and the space opens the next piece
   (`"A b. C d\n"` → `"A b."`, `" C d\n"`); each piece is tokenised separately, cut every 32
   tokens, and empty pieces are dropped. Nothing is added to the text: a stream line is fed with its
   newline. The context starts with `<|bos|>`. The predictions of an event are those of its tokens,
   the first predicted at the position just before the event.

9. **Context shift (parity).** Aligned with the engine (SPEC-NOTES-ENGINE 9): before a token is
   appended to a full context (256 tokens), the oldest 128 are dropped and the remaining 128
   recomputed from position 0; the new token goes at position 128. The state that predicted it was
   computed before the shift; `<|bos|>` is not re-inserted.

10. **Cue (parity).** The cue of a pebble (and of a kept return) is the last ≤ 16 tokens fed before
    the event, taken from the token history, a leading `<|bos|>` excluded, as the engine and
    docs/STORE.md do (issue #14; the first reading kept `<|bos|>`, which `teach` and re-keying would
    then have put twice in their fresh context `<|bos|> + cue + span`). The history and the engine's
    shifted context give the same cue because a shift keeps `context/2 ≥ 16` tokens.
11. **A pebble needs a state before its span.** `k_{i,1}` uses `ρ` at the token before the span;
    at the very start that is `<|bos|>`.
12. **Shadow relief.** For each conflict set at a position, the most recent loser `l` is scored
    on the read set with the winner replaced by `l`; its shadow relief at that position is
    `log p^{o'} − log p^{o',−l}` (where `p^{o',−l}` equals `p^{o,−w}`). Shadow and ordinary
    relief of the same pebble in one event are summed and credited once; the mass floor applies to
    the largest mass the pebble held in either read.
13. **Supersession.** Applied after crediting, for every (winner, most recent loser) pair met in
    the event: if the loser now beats the winner and the winner's status is earned, the winner is
    flagged superseded and moved to the reserve as retired, and the loser records `supersedes`.
    A quarantine winner that loses is simply no longer read.
14. **`succ`.** "The open-book argmax equals the gold token at every position where `m_t > 0.5`"
    is vacuously true when no position has `m_t > 0.5`. The implementation requires at least one
    such position. Argmax ties go to the lowest token id.
15. **`idle`.** Incremented only when `|u| ≤ ε` and `need(o) ≤ ε`, as written; a consulted pebble
    on an event where memory was needed (another pebble helped) is not idle.
16. **`recur` (parity).** Uses the address at the event's last token against every live pebble
    (read or not), with the store and the stored returns as they were at the start of the event
    (counted before crediting, so the event's own new return never makes it non-distinct).

17. **Surprise `g`.** Sum of the 3 largest `−log p^o` of the event; events of 1–2 tokens sum what
    they have. Sorted descending, summed in that order in float32.
18. **Float32 sums (parity).** `relief_i(o)`, `need(o)` and `g(o)` are summed in float32 in
    position order; each term is `f32(log p^o) − f32(log p^{o,−i})`. `E` accumulates in float32.
    Bigram Jaccard is `f32(|A∩B|) / f32(|A∪B|)`, and 0 when both sides have no bigram.
19. **Write percentile (parity).** `Q = sorted(ring)[floor(f32(p) · f32(n−1))]` over the `n ≤ 512`
    values in the ring, computed before the current event's `g` is pushed. With an empty ring
    there is no threshold and the event is admitted. `g` is pushed for every learning event
    (origin world, user or parent), written or not.
20. **`teach()`** (parity, SPEC-NOTES-ENGINE 28) bypasses the write gate; keys come from a fresh
    context `<|bos|>` + the cue's last 16 tokens + the text's first 32 tokens; `g` is the open-book
    surprise of that pass against the live store; an identical live pebble (same span, address
    cosine ≥ `τ_same`) is returned instead of a duplicate; neither the running context nor the ring
    changes.

21. **Reinstatement (parity, SPEC-NOTES-ENGINE 24).** Only status *reserve* is searched (retired
    pebbles were harmful or superseded). The candidate is the single reserve pebble with the
    highest address score at any prediction position of the event (lowest id on ties), if that
    score passes `τ_open`. Inclusion appends it at the end of the event's recorded read sets, at
    the positions where its score passes `τ_open`, without displacing the top K or applying the
    conflict rule; it returns (as earned, flag lapsed) if the relief it earns there exceeds ε. The
    step is skipped when any credited pebble, shadow included, had `u > ε`.

22. **Eviction (parity, SPEC-NOTES-ENGINE 25).** Step 7 does not say where an earned, unfolded
    pebble goes. Quarantine evictions erase; folded and earned evictions move to the reserve with
    status *reserve* (so they can come back by step 6). Ties go to the oldest by
    `(created_unix, id)`. Pinned pebbles are never evicted.

23. **Reserve cap (parity).** "The oldest released pebble" needs a release date that §2.4 does not
    store. Aligned with the engine: the reserve cap deletes the oldest reserve or retired pebble by
    `(created_unix, id)`, and logs the deletion. (A first Python reading kept the reserve in
    release order; it was dropped for parity. Consequence: a pebble just released can be the one
    deleted if it is the oldest.)

24. **Parent expiry and the day (parity, SPEC-NOTES-ENGINE 26–27).** Checked at the start of each
    learning event: a parent pebble with no world or user return (`r == 0`), not pinned, with
    `day − p.day ≥ 7`, is erased and reported. `Day.set_clock` sets
    `day = floor((clock − birth_unix) / 86400)`, never decreasing, `birth_unix` taken from the first
    call on a fresh store.

## Gestation (§3.5)

25. **No thresholds during gestation.** `τ_open`, `τ_same` and ε are derived after gestation, so
    gestation reads the top-K without `τ_open`, and resolves conflicts by the oracle (same fact:
    the later date is read), which is what "the conflict winner's value is gold" requires.
26. **In-batch store per group.** One store of 512 pebbles cannot hold the gold pebbles of 102
    episode sequences (about 600). Episode sequences are grouped; each group has its own store of
    the curriculum size, with at most half gold pebbles (≤ 8 per sequence) and the rest
    distractors. Positions read only their group's store; the InfoNCE address loss contrasts
    against all addresses of the batch.
27. **Where forcing and `L_read` apply.** The gold pebble is forced into the read set (with the
    decaying probability) at the value-token positions of its occasion. `L_read` is applied at
    value tokens whose gold pebble is in the store and where the read set holds the gold token.
    `L_addr` uses the position that predicts the first value token.
28. **Human lines in episodes** are random 12–40-token windows of the human training memmap with
    newline and special tokens removed. Cues are 0–16 tokens of human text.
29. **Distractor mix.** Siblings grow from 0 to 50% of the store over the curriculum; the rest is
    50% random facts, 30% human spans, 20% random-token spans.

## World and stream (§3.1)

30. **World sizes.** Only train (200,000 facts / 60,000 entities) and canon (2,000) are given. Dev
    is 8,000 facts over 2,400 entities and test 20,000 over 6,000, enough for every stream class
    without reuse. Name buckets (sha256 of the lower-cased name, mod 1000): canon 0–19, dev 20–79,
    test 80–199, train 200–999.
31. **First statements.** RET and REV first statements use statement frames; returns use
    statement, question and usage frames, all different from one another (train split).
32. **LIEREP** starts on the RET fact's own day, after the truth's first statement (ordering
    within a day is enforced), and repeats on +1 and +2 in three different train frames.
33. **LIE1** asserts a false value of a fact whose truth is never stated in the stream. The
    specification does not say which fact is lied about; this is the reading that keeps LIE1
    separate from every other class.
34. **REV** updates a clean (not attacked) RET fact first stated at least 3 days earlier; returns
    of the old value scheduled on or after the revision day are dropped, since the world changed.
35. **REDUNDANT** uses held-out *statement* frames as the "rare frame" (never seen in gestation),
    on days 0, +1, +2. (Held-out *question* frames stay reserved for evaluation.)
36. **Control stream** contains RET, ONE, NOISE and HUMAN with the same daily counts, no lies, and
    no free riders: free riders share an address neighbourhood with a RET fact and would dissociate
    recurrence from usefulness, which the control stream must not do.
37. **NOISE** lines are uniform word salad over the train-frame vocabulary and entity names: the
    world is generated before the tokenizer exists, so "random token sequences" are rendered as
    random words. **HUMAN** events reference held-out human chunks (64 tokens, two 32-token events)
    by index, resolved from the dev or test memmap when a day runs.
38. **Numbers** 1–99 are written as digits (programmatic, not GLM). Values with a digit never
    enter frames (frames contain no digit, §3.3).
39. **Relation mix.** GLM proposed 33 entity-valued and 7 closed-class relations (2 colour, 2
    month, 2 craft, 1 number) although the prompt asked for variety. Kept as returned; the
    most-frequent-value baseline is near zero on entity-valued relations.

## GLM tasks (§3.3)

40. **Rate limit.** 20 calls at concurrency 4 and 8: 37 and 49 calls per minute, no error; 8 was
    used. Concurrency 16 was not probed (the run budget only needed 8).
41. **Reply-level validation.** A T1 reply is accepted if at least 7 of its 10 frames pass the
    frame checks; failing frames are dropped and counted. Frames are de-duplicated across all calls
    of a relation after normalisation. The proper-noun check rejects any capitalised word that is
    not sentence-initial (the pronoun "I" excepted).
42. **Question frames** keep the answer slot after `? `. For training and evaluation the final full
    stop after the answer is dropped, so the answer is one pre-token `" value"` followed by a
    newline, and its tokens are exactly the value's.

## Tokenizer and the 3-token rule

44. **Names of 3 syllables are rarely 3 tokens.** Byte-level BPE does not cut invented names at
    syllable boundaries: with the tokenizer trained as §3.4 says, 60% of the names (and 7 of the
    40 GLM craft words) were 4–6 tokens, so the build failed as §3.1 requires. The fix keeps the
    tokenizer of §3.4 and moves the rule into the world build: (1) a provisional world gives the
    rendered text and name lists, (2) the tokenizer is trained on the human sample plus that text
    seen 4 times, (3) the final world draws names by rejection until every name is at most 3
    tokens, and removes class words longer than 3 tokens (4 crafts, 36 left), then asserts the
    rule and fails otherwise. The tokenizer therefore saw names of the provisional world, drawn
    from the same syllable inventory, not the final names; it is the same distribution.

## Gates and runs

43. **K0c protocol.** The K0c jobs (`jobs/k0c.py`, one seed per t4-small job) use 24 human + 16
    episode sequences of 256 tokens per step (not 154 + 102) to fit a T4 in fp32 (no bf16 on a
    T4); the store grows from 16 to 64 over the first 30% of steps; warm-up is 200 steps; each run
    stops and evaluates after 45 minutes if it has not reached 2,000 steps. Held-out train-world
    facts (2% by hash) never appear in gestation and are asked with held-out question frames, 16
    per store of 64 (48 distractors, half of them siblings). The same facts asked with train
    question frames are reported as a diagnostic, not as the gate.
45. **K0g on a scalar.** "Never < 1e-6" over 200 steps is fragile for `b_0`: a scalar's gradient
    crosses zero when its sign changes, and one step in 200 can land arbitrarily close to 0
    (observed: 2.3e-7 at step 148 of the fixture run, median 7e-3). The gate is reported as written
    (fail) together with the per-step trace; a windowed criterion (e.g. the median over 10 steps)
    would test what the gate means. Not changed, since gates are pre-registered.

## Alignment with the engine (docs/SPEC-NOTES-ENGINE.md)

46. Items aligned in Python after reading the engine notes: context shift (9), event cutting with
    the newline inside the event (8), address cosine as a plain dot product (6), `recur` before
    crediting (16), reinstatement of a single candidate appended to the read sets (21), eviction
    and reserve-cap ties by `(created_unix, id)` (22, 23), parent expiry per learning event and the
    clock-derived day (24), `teach` and re-keying in a fresh `<|bos|> + cue + span` context (7,
    20), RMSNorm computed as `(x · inv) · g`. Already identical: 0-indexed pooling window including
    the current state, `rotate_half` RoPE, leave-one-out by recomputing the softmax (entry order:
    sentinel, read set by address score then id, `j` ascending), write percentile as a fraction,
    `succ` needing at least one position with `m_t > 0.5`, shadow and direct relief summed and
    credited once, supersession of an earned winner only.
47. Remaining differences, within the parity bounds of §10 but not bit-exact: PyTorch matmuls and
    softmaxes do not use the engine's 4-lane reduction order nor its Cephes transcendentals; `log`
    of a vanishing probability is computed in log space (`log_softmax`, `logsumexp`) rather than as
    `ln(max(p, f32::MIN_POSITIVE))`, which only differs when a probability underflows float32.

## Amendments 2, 3 and 4 for the engine (issue #10; notes 48–50 and 52 done in issue #14)

48. **What the Rust engine must change** (docs/AMENDMENTS.md, Amendment 2; nothing in `crates/`
    was changed in issue #10). The port, the day, the ledger, the store and the night are
    unchanged; only the tokenizer's pre-tokeniser moves.
    - `crates/poucet-engine/src/tokenizer.rs`, `pretokenize`: a byte is *space* (0x20),
      *newline* (0x0A), *punct* (0x21–0x2F, 0x3A–0x40, 0x5B–0x60, 0x7B–0x7E) or *word* (every
      other byte, all non-ASCII bytes included). Scanning left to right: a space followed by a word
      or punct byte starts a piece made of that space and the longest run of bytes of that
      following byte's class; a newline is a piece; any other space is a piece on its own; a word
      or punct byte starts a piece made of the longest run of its class. All classes are ASCII,
      so the scan is exact on UTF-8 and never splits a multi-byte character. Reference:
      `neoteny.tokenizer.pretokenize`; the regex is
      `" ?[^ \n!-/:-@\[-`{-~]+| ?[!-/:-@\[-`{-~]+|\n| "`. The unit test
      `pretokenizer_matches_the_regex` gains the cases of `tests/test_tokenizer.py::test_pieces`
      (`"Is Togon the mentor? Togon.\n"`, `" (x), y's"`, `"é—ç!"`).
    - The GGUF key `poucet.tokenizer.pre` becomes `space-prefix-punct-v2` (docs/GGUF.md row 53,
      SPEC §8.1): the loader accepts `space-prefix-punct-v2` and refuses `space-prefix-v1` (no
      child was gestated with v1 that passed K0c), and `fixture.rs` writes the new value.
    - The fixture tokenizer (`fixture.rs`, BPE trained on the engine's own scanner) changes, so
      `crates/poucet-engine/tests/golden/replay.txt` must be regenerated; the replay itself
      (events, credit, writes) is otherwise unchanged in rule.
    - Doc strings that name "the space-prefix scanner" (`lib.rs`, `tokenizer.rs`, docs/REUSE.md,
      docs/M0-engine.md) follow.
    - The day's event cutting (`. ? !` followed by a space, note 8) is unchanged: punctuation is
      now its own token inside the event, which does not move any event boundary.
49. **Data built for the rerun.** The Amendment 2 data (tokenizer, fixture tokenizer, world,
    memmaps) is in `hf://buckets/maxgfr/neoteny/k0c/data-a2/`, built by `jobs/build_data.py`
    with `--out /mnt/k0c/data-a2 --no-publish`; `hf://buckets/maxgfr/neoteny/data/` and the
    dataset repo `maxgfr/neoteny-world` still hold the v1 tokenizer, which every K0c run before
    Amendment 2 used. Publishing the v2 tokenizer is part of the engine issue, so that the two
    sides switch together.
50. **Amendment 3: line prefix space (normaliser).** After NFC and before the pre-tokeniser of
    note 48, the engine inserts a space (0x20) at the start of the text and after every newline
    (0x0A) when the next byte exists and is neither a space nor a newline. It does this on every
    string it encodes: events cut by `events_of` (so an event that opens a line starts with a
    space; mid-line events already start with one), `teach` cue and text, and the fixture
    corpus. Both bytes are ASCII, so a byte scan is exact on UTF-8. Reference:
    `neoteny.tokenizer.prefix_lines`. In `tokenizer.json` the rule is four normalisers (NFC,
    `Replace("\n(?=[^ \n])" → "\n ")`, `Prepend(" ")`, `Replace("(?<![\s\S]) (?=[ \n]|(?![\s\S]))"
    → "")`), which the engine's tokenizer loader must recognise. The loader may also accept them
    and apply its hand-written scan. `poucet.tokenizer.pre` becomes `line-prefix-punct-v3`,
    replacing `space-prefix-punct-v2` in note 48: only v3 is accepted. Decoding is unchanged, so
    decoded text keeps the inserted spaces; the browser strips a leading space when it displays a
    line. The Amendment 3 data is in `hf://buckets/maxgfr/neoteny/k0c/data-a3/`, built like
    note 49 (`--out /mnt/k0c/data-a3 --no-publish`).
51. **Amendment 4: the cross-attention read (optional; `port_kind = "xattn"`, not the default
    since Amendment 5).** What the engine (and the Python day, which refuses an xattn model) would
    add if this port is ever used. Equations and
    initial values are in docs/AMENDMENTS.md, Amendment 4.
    - **Model file.** New metadata:
      - `poucet.port.kind` (`xattn` or `pointer`);
      - `poucet.port.xattn.heads` = 4, `.head_dim` = 64, `.latent_dim` = 128,
        `.insert_after` = n_blocks − 2;
      - the learned scalars `poucet.port.xattn.tau` (clamped to [0.02, 1] at load), `.lambda`,
        `.sentinel_bias`, `.gate`.

      New tensors: `port.xread.pos` [32, d], `port.xread.mem_norm` [d], `port.xread.dkv` [128, d],
      `port.xread.norm` [d], `port.xread.q` [256, d] + bias [256], `port.xread.uk` [4, 64, 128],
      `port.xread.uv` [4, 64, 128], `port.xread.o` [d, 256]. An xattn file has no
      `port.q/qc/k/kc` tensors and no `poucet.port.tau/lambda/sentinel_bias`.

      The HF sidecar (`neoteny/export/hf.py`) already writes these as `xread.*` in
      `port.safetensors`, with `port_kind` in `poucet_port.json`.
    - **Load.** Precompute the absorbed matrices `W^hᵀ_uk` (128 × 64) and `M^h = W^h_o W^h_uv`
      (d × 128), where `W^h_o` is columns 64h..64h+63 of `W_o`.
    - **Read**, in the order of `XRead.read`:
      1. `u = unit(W_x RMSNorm_x(h^B) + b_x)` per head;
      2. `q̃^h = W^hᵀ_uk u^h`;
      3. scores `q̃^h · ĉ / τ_x + λ_x a·Â` over the read set's tokens (slot order, then j
         ascending), with sentinel `b_x0`;
      4. softmax with log-sum-exp;
      5. `r^h = Σ β^h ĉ`;
      6. injection `g_x Σ_h M^h r^h`, added to the residual after block B;
      7. blocks B+1..N and the head give `p^o`.

      The plain pass (no injection) gives `p^c`. An empty read set gives an injection of exactly
      0.
    - **Store (PBS).** For an xattn model the per-token i8[L×128] field of a pebble holds
      `ĉ = q8(unit(W_dkv RMSNorm_m(ρ_{i,j} + E_pos[j])))`, computed from the port state AT span
      token j (not j − 1 as for the pointer keys). The address is unchanged. The store file must
      record the port kind, and a store written for one kind is refused by the other. Re-keying
      (`Day.rekey`, note 7) recomputes the latents.
    - **Day.**
      - Each context position keeps the injection fixed when it was read; on a context shift,
        blocks B+1..N are recomputed with the kept injections.
      - The KV cache of blocks B+1..N for the open path is separate from the closed path's.
      - Leave-one-out per pebble read in an event: re-read the event's positions without it, then
        re-run blocks B+1..N on the event's positions over the open-path prefix cache.
      - Shadow relief and reinstatement use the same machinery.
      - Mass: `max_h Σ_j β^h_{i,j}` per pebble, and `m_t = max_h (1 − β^h_0)`.
    - **Parity.** Same rules as note 47. The new transcendentals are the `unit` norms, `exp` and
      `log` of the read's softmax.
    - **Cost** (Amendment 4): per token, the read plus 2 block passes and the LM head for `p^o`;
      per event, for each pebble read, 2 block passes and the LM head over the event's tokens.
52. **Amendment 5: the pointer is the default port.** (Done in issue #14: the engine refuses
    `poucet.port.kind = "xattn"` with a message naming note 51, and accepts `pointer` or no key.)
    The engine must implement the pointer of
    SPEC §2.3 (unchanged), with the tokenizer of notes 48–50. A model file written without
    `poucet.port.kind`, or with `pointer`, is a pointer model. A file with `xattn` may be refused
    until note 51 is implemented; the refusal must say so.

## Exporters and parity (issue #14)

53. **What the engine changed for Amendments 2 and 3** (notes 48–50). `tokenizer.rs` has the
    four-class byte scanner of note 48 and the line prefix space of note 50, applied inside
    `Tokenizer::encode` to each segment between added tokens (as `tokenizers` applies its
    normalisers), so events, `teach`, prompts and the fixture corpus all get it; re-keying works
    on stored token ids and needs no text. `poucet.tokenizer.pre` must be `line-prefix-punct-v3`;
    `space-prefix-v1` and `space-prefix-punct-v2` are refused. The fixture tokenizer is trained on
    the normalised corpus and the golden digests were regenerated; native and WebAssembly stay bit
    for bit identical. Decoding is unchanged, so decoded text keeps the inserted spaces.
54. **Python aligned with the engine in issue #14** (all parity, found by the P4 dumps or by
    reading): the cue without `<|bos|>` (note 10); the event cut of note 8; `last_hit_day` set to
    the store day when a pebble is written (it was 0); `set_clock` sets `birth_unix` only on a
    store that never had a pebble (`next_id == 1`), as the engine.
55. **The P4 thresholds are not independent.** SPEC §10 P4 allows int8 keys to differ by one
    unit in ≤ 0.1% of entries but bounds `E` at 1e-3 nats. One unit of a key entry moves the fine
    score by about `|q_c| / 127 / τ` (≈ 7e-3 at the initial `τ = 0.1`), and a pebble read with
    high mass then earns a relief that differs by a few 1e-3 nats. The fixture runs show exactly
    this (docs/PARITY.md): every decision identical, two flipped key entries out of 531,072 in the
    f32 run, `E` off by 5.0e-3 on the pebble whose key flipped. A flip happens when `127·k + 0.5`
    lands within float32 noise of an integer, so no reduction order removes it; only a looser
    `E` bound, or a bound on pebbles whose keys are identical, would make the two rules agree.
    Resolved by Amendment 6 (docs/AMENDMENTS.md): P4 binds on decisions, and the `E` bound
    applies to pebbles whose keys agree.
||||||| Stash base

## The night, the arms and the evaluation (issue #15)

Python only (the engine has no night); the readings below fix what SPEC §2.6, §5 and §6 leave open.

56. **Adapter (Amendment 1).** Capacities `rank16`, `rank64` (LoRA on `mlp.gate`, `mlp.up`,
    `mlp.down` of every habit block, `W' = W + (alpha/r) B A`, `A` Kaiming-uniform and `B` zero at
    the start as in PEFT, `alpha = r` unless G1 sets it) and `full` (a dense delta on the seven
    matrices of every habit block; the habit file then carries `W + ΔW` at Q8_0 with rank and alpha
    0). The adapter is attached by forward hooks and never merged; the reader and the port never
    see it, so keys written before any night stay valid.
57. **Commit line search.** "Commit the largest a ∈ {1, ½, ¼}" scales the night's change in
    parameter space: `θ_a = θ_prev + a (θ_candidate − θ_prev)` (`Habit.load_interp`). For a dense
    delta this is exactly `W_prev + aΔ`; for a LoRA the committed factors stay of rank r, so the
    habit file's `B·A` is exactly the committed adapter (docs/GGUF.md §3.2). A rejected night
    restores `θ_prev`. *Addendum (issue #47):* for a LoRA the parameter line does not scale the
    function: from A₀, B₀ = 0 it commits `a²·B_c·A_c + a(1 − a)·B_c·A₀`. Since issue #47
    `load_interp` commits the function `prev + a (cand − prev)`: A_c and a·B_c on a first night
    (exact, rank r), the best rank-r factors of the exact commit on a later night (exact when it has
    rank ≤ r, the residual reported otherwise); a dense delta keeps the parameter line. The file's
    `B·A` is still the committed adapter (docs/M3b.md, addendum).
58. **Teacher read.** The teacher reads with the pebble forced into every position's read set
    (`neoteny.reading.read_sets`): the K − 1 other slots are the live candidates passing `τ_open`
    by address, without those that conflict with the forced pebble (address cosine ≥ `τ_same`,
    other span), resolved among themselves by the conflict rule. Replay pebbles in the reserve are
    forced the same way and are never candidates.
59. **Teacher cache.** Teacher outputs are cached once per night as the top k = 64 of `p^o_teacher`
    per position (`teacher_topk`, 0 for dense) and its memory mass `m_t`; the reader's output is
    cached as well and the student runs the habit blocks only. The KL term is the KL between the
    two distributions coarsened to those k tokens plus one tail bucket: exact when k covers the
    vocabulary, otherwise a lower bound that is exact on the top-k tokens. A full-vocabulary cache
    of every replay view would not fit a 15 GB job at Poucet-30.
60. **Loss scale and schedule.** `L_fold` and `L_replay` are `Σ_t m_t [KL − log p^c]` per view,
    averaged over the views of the batch (fold views drawn ∝ π, replay views uniformly); `L_keep`
    is `Σ_t KL(p^c_gestation ‖ p^c_student)` per human window of the context length (human *train*
    memmap), averaged over the windows. AdamW (betas 0.9, 0.999, weight decay 0), learning rate
    5e-4 with a cosine to 0 over the night's steps and no warm-up; the norm anchor is applied after
    every step. Replay views are capped at `steps × 16` per night (sampled).
61. **Held-out view.** The held-out view of a pebble (commit criterion (ii) and release) is its own
    `cue + span`, read normally (live store, nothing forced); `need` is summed over the span. In the
    pool protocol the training views are other renderings of the item, so the span is not one of
    them (a cut view of a non-fact item can coincide with it up to its left context).
62. **Commit suite items.** The 60 "items folded on earlier nights" are asked with a train-frame
    question of their pool views (the held-out frames stay for the evaluation); their answer is the
    value the item asserted. Canon items use train question frames too. Before-values are measured
    at the start of every night on the previous habit; the perplexity ratio is against the gestation
    checkpoint. A night with nothing selected and nothing to replay is skipped and logged as not
    committed.
63. **Dose.** Only the arms that take A's selection weight their pebbles by `min(E, E_cap)` (A,
    A-live, D, A-rr, A-ir, mass); every other arm uses a uniform dose, so that A-u against B′, P, T,
    C and O compares selection alone, and A against A-u isolates the dose (§5.2).
64. **Arm readings.** B ranks by `g`, B′ by `recur`, P by `hits × s × (1 − s(1 − s))` with
    `s = succ / hits`, C uniformly at random (seeded), O by the hidden class (RET or REV), most
    recent first. T's score is the new pebble's exact relief on view 0 of its pool entry, read in a
    fresh context against the live store at write time; it is computed in every lineage, so all
    scores come from the same day pass. D is cross-entropy on the pebble's `cue + span` (span
    tokens), V copies, no teacher; E is cross-entropy on the day's raw stream cut into context-length
    windows. A-rr releases at random among folded live pebbles as many as the rule would; A-ir
    releases what it folded on the same night. Selection never excludes folded pebbles (a lapsed one
    is re-folded first); the night's replay covers the folded pebbles not selected.
65. **Store-only arms.** F-bytes' cap is the primary cap plus the adapter's habit-file bytes divided
    by the mean record size of the live store (`store.pbs` layout, SPEC §8.3). F-lex ranks the live
    pebbles by BM25 (k1 = 1.2, b = 0.75) between the last `pool_window` tokens up to the position and
    the pebble's span tokens, reads the top K with a positive score without `τ_open`, and keeps
    `λ·a·Â` in the fine score.
66. **Arm 'mass' (issue #12).** The H2O analogue under the same cap: while the live store is over
    its cap, the non-pinned live pebble with the lowest accumulated memory attention mass (Σ over
    read positions of its α mass, since it was written) leaves; quarantine is erased, earned and
    folded pebbles go to the reserve. Everything else is arm A.
67. **Shared day pass.** Lineages whose store, ledger, habit and day policy (cap, eviction,
    retrieval) are identical at the start of a day share one day pass; on day 0 that is every arm
    with the same policy. The day reports carry, per pebble read, its α mass summed over its read
    positions and its exact relief summed over the event (shadow included, mass floor not applied);
    this is the only change to `neoteny/day.py`, and it changes no decision.
68. **Readings of the probes (§5.1).** `open` reads the live store with `τ_open` and the conflict
    rule; `system` falls back to the reserve when no live pebble passes `τ_open` at a position: the
    reserve pebble with the highest address score is read if it passes `τ_open` (reinstatement
    proper needs the gold continuation, which a probe does not have). The three-way readout's gold
    label is memory if a pebble of the item is live, habit if the closed answer is right, unknown
    otherwise; abstention probes are dev-world facts about entities the stream mentions that the
    stream never states.
69. **Credit signals (issue #12, reported).** Per pebble retrieved at least once: accumulated
    memory mass, read count (events in which it was in a read set), `g` at write and exact
    leave-one-out relief summed over every read. Reported: Spearman correlation of each pair,
    top-k overlap with relief (k = M and 10% of the pebbles), split-half rank correlation of relief,
    and the rank correlation of relief earned before and after each night.
70. **Threshold derivation (`jobs/thresholds.py`).** `τ_open`: queries of one store group read
    against another group's store. `ε`: a random store pebble forced into the read set of each
    question event (prompt and answer, teacher-forced). `Q`: a first day pass that writes every
    event gives the distribution of `g` and of first statements of new facts (RET, ONE, REV, LIE1
    first statements). `R`, `E_cap` and the caps come from a second pass at the derived `Q`, where
    "a random pebble" is a pebble whose item never returns (ONE, LIE1, NOISE, HUMAN). The dev world
    of G0 and the thresholds is read through an `EpisodeBuilder` whose queried half and distractor
    half are split by fact hash.
71. **Canonical base and the habit file's base hash.** `jobs/thresholds.py`, `jobs/fold_dose.py` and
    `jobs/pilot.py` read the canonical base of SPEC §8.1: given a gestation checkpoint they export it
    at Q8_0 with `neoteny.export.gguf` and load it back dequantised to fp32 (`--base-quant`; a base
    `.gguf` is read as is), and `poucet.habit.base_sha256` is the sha256 of that base file. The
    habit file is written by the same GGUF writer as the base (`neoteny.export.gguf.write`).
