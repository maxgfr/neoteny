# Notes on the specification (Python core, issue #1)

Each note records a point where `docs/SPEC.md` is ambiguous, silent or slightly inconsistent, the
reading the Python implementation chose, and why. The Rust engine must follow the same reading
wherever the note touches the day, the port or the numerics (marked **parity**).

## Model and port

1. **Fixture size.** §2.2 gives 0.25M parameters for the fixture, but with the declared key
   width of 128 (§2.9) the fixture has 271,363 parameters (port 5 × 128 × 64). 0.25M would need a
   port width of 64. The declared constant wins: the fixture uses 128. Poucet-30 (29,697,411) and
   Poucet-7 (6,983,555) match §2.2.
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
   write de-duplication (step 5) compare two *stored* addresses with `τ_same`. `q8` codes of a
   unit vector do not have unit norm (measured: 0.997), so the plain dot product of two identical
   addresses is about 0.995 and a `τ_same` near 1 would never fire. The implementation uses the
   true cosine computed exactly: integer dot products of the int8 codes, then
   `f32(dot) / sqrt(f32(|a|²) · f32(|b|²))` in float32. Identical codes give exactly 1. The read
   score `a_tᵀÂ_i` (query against a stored address, compared with `τ_open`) stays the plain dot
   product of §2.3.
7. **Keys come from the in-context pass, re-keying from text does not reproduce them.** §2.3 and
   §0.1 say keys are the states of the pass that read the span (in its context); §8.3 says the
   night recomputes keys from `cue` and `span` alone. Because the reader attends to the whole
   context, keys recomputed from `[cue, span]` differ from the written ones. The day writes the
   in-context keys, as §2.3 says. A re-key or the night must therefore be treated as producing a
   slightly different store; if exact reproducibility is wanted, the simplest fix is to define
   keys as those of a pass over `<|bos|> + cue + span` everywhere (one extra forward of at most 49
   tokens per write). Left for the owner to decide; not changed here.

## The day

8. **Events and newlines (parity).** §2.5 splits at newlines and after `. ? !` followed by a
   space. The implementation: every input line is followed by one newline token that belongs to
   no event (it is read as context but never scored or written); within a line the cut keeps the
   space with the next piece (`"A b. C d."` → `"A b."`, `" C d."`), so every piece tokenises as in
   running text; pieces longer than 32 tokens are cut every 32 tokens. The context starts with
   `<|bos|>`. The predictions of an event are those of its tokens, the first one predicted at the
   position just before the event.
9. **Context shift (parity).** §9.3: when appending a token makes the context 256 tokens long,
   the oldest 128 are dropped and the remaining 128 (which include the new token) are recomputed
   from position 0. Outputs of tokens appended before the shift are the ones computed before it.
   The model therefore never predicts from more than 255 tokens.
10. **Cue.** The cue of a pebble (and of a kept return) is the last ≤ 16 tokens fed before the
    event, taken from the token history (not from the shifted context), `<|bos|>` included.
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
16. **`recur`.** Uses the address query at the position of the event's last token, against every
    live pebble (read or not), with the same distinctness test as returns.
17. **Surprise `g`.** Sum of the 3 largest `−log p^o` of the event; events of 1–2 tokens sum what
    they have. Sorted descending, summed in that order in float32.
18. **Float32 sums (parity).** `relief_i(o)`, `need(o)` and `g(o)` are summed in float32 in
    position order; each term is `f32(log p^o) − f32(log p^{o,−i})`. `E` accumulates in float32.
    Bigram Jaccard is `f32(|A∩B|) / f32(|A∪B|)`, and 0 when both sides have no bigram.
19. **Write percentile (parity).** `Q = sorted(ring)[floor(f32(p) · f32(n−1))]` over the `n ≤ 512`
    values in the ring, computed before the current event's `g` is pushed. With an empty ring
    there is no threshold and the event is admitted. `g` is pushed for every learning event
    (origin world, user or parent), written or not.
20. **`teach()`** bypasses the surprise gate, not the identical-span de-duplication; it returns
    `None` for a duplicate.
21. **Reinstatement.** Only pebbles with status *reserve* (released by a night or evicted while
    earned) can be reinstated; *retired* pebbles (superseded or harmful) cannot. Candidates are
    reserve pebbles whose best `a_tᵀÂ` over the event passes `τ_open`, tried in order (score
    descending, id ascending), at most `K`; the first whose inclusion yields relief > ε is
    reinstated (one per event), as earned with the flag lapsed.
22. **Eviction.** Step 7 does not say where an earned, unfolded pebble goes. Quarantine evictions
    erase; folded and earned evictions move to the reserve with status *reserve* (so they can come
    back by step 6). Ties: lowest id first. Pinned pebbles are never evicted.
23. **Reserve order (parity).** "The oldest released pebble" needs a release date that §2.4 does
    not store. The reserve is kept in release order (oldest first), and the store file must keep
    reserve records in that order; the reserve cap deletes the first one, whatever its status.
24. **Parent expiry.** Checked when the day changes (`set_day`): a parent pebble with no world or
    user return (`r == 0`), not pinned, created 7 or more days earlier, is erased and logged.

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

## Gates

45. **K0g on a scalar.** "Never < 1e-6" over 200 steps is fragile for `b_0`: a scalar's
    gradient crosses zero when its sign changes, and one step in 200 can land arbitrarily close to
    0 (observed: 2.3e-7 at step 148 of the fixture run, median 7e-3). The gate is reported as
    written (fail) together with the per-step trace; a windowed criterion (e.g. the median over
    10 steps) would test what the gate means. Not changed, since gates are pre-registered.

## Local runs

43. **K0c batch.** The K0c jobs (`jobs/k0c.py`, one seed per t4-small job) use 24 human + 16
    episode sequences of 256 tokens per step (not 154 + 102) to fit a T4 in fp32 (no bf16 on a
    T4); the store grows from 16 to 64 over the first 30% of steps; warm-up is 200 steps; each run
    stops and evaluates after 45 minutes if it has not reached 2,000 steps. Held-out train-world
    facts (2% by hash) never appear in gestation and are asked with held-out question frames, 16
    per store of 64 (48 distractors, half of them siblings).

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

## Gates

45. **K0g on a scalar.** "Never < 1e-6" over 200 steps is fragile for `b_0`: a scalar's
    gradient crosses zero when its sign changes, and one step in 200 can land arbitrarily close to
    0 (observed: 2.3e-7 at step 148 of the fixture run, median 7e-3). The gate is reported as
    written (fail) together with the per-step trace; a windowed criterion (e.g. the median over
    10 steps) would test what the gate means. Not changed, since gates are pre-registered.

## Local runs

43. **K0c batch.** The local K0c runs use 12 human + 8 episode sequences of 256 tokens per step
    (not 154 + 102) to fit the Mac; the store grows from 16 to 64 over the first 30% of steps;
    warm-up is 200 steps. Held-out train-world facts (2% by hash) never appear in gestation and are
    asked with held-out question frames, 16 per store of 64 (48 distractors, half of them siblings).
