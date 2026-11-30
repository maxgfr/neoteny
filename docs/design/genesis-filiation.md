# Neoteny — genesis round: development, filiation, individuation

Status: ungrounded by design. No literature or web was consulted, so every novelty claim is unchecked, and throughput, corpus sizes and LFM3 internals (hidden size) are estimates to verify. Prices are the ones given in the brief.

## 1. Principles

1. **Learning is the internalisation of help (Vygotsky).** The signal is not error. It is the difference between what I do alone and what I do with a support that will be gone tomorrow. *Engineering:* one scalar, the help gap `G = CE_alone − CE_helped`, drives every write. Parent, context and memory are all "supports", each a scaffold for the slower store beneath it.
2. **Worth learning means proximal.** Known (alone is already fine): do nothing. Proximal (a small help suffices): learn. Beyond (help does not help): leave it and count it. *Engineering:* a write happens only if a bounded help, one vector and three gradient steps, removes most of the surprise.
3. **Assimilate by day, accommodate by night (Piaget).** New experience is first absorbed without touching structure. Structure changes offline, and only if the new equilibrium is better. *Engineering:* one-shot memory writes by day, gradients only at night, each night gated by an equilibration test and discarded if it fails.
4. **The good-enough parent fails on purpose (Winnicott).** Perfect adaptation breeds dependence. *Engineering:* the parent's help is withheld at a rate tied to the child's measured competence, ending in total absence. The parent's success metric is its own uselessness.
5. **The transitional object.** Between "mother present" and "alone" stands a thing made by the mother but owned and summoned by the child. *Engineering:* memory stores the help itself (the vector that was whispered), keyed by the child's own state, not the event.
6. **Forgetting is weaning.** A memory is a scaffold. It comes down when the building stands (graduated), when it holds up nothing (idle), or when it props the wrong wall (contradicted). *Engineering:* a memory is deleted when its help gap is ≤ 0, the same criterion that retires the parent.
7. **Maturity is local, never global (Bolk, Gould; Simondon's pre-individual reserve).** *Engineering:* weights are either bone (ossified, never receives a gradient) or cartilage (plastic). Ossification is slow, and a fontanelle, a minimum plastic rank, never closes.
8. **Nobody writes the child's weights but the child (Simondon against imposed form).** *Engineering:* the parent may speak (activations) and leave objects (memory). Both become weights only through the child's own night and its gate.

## 2. Architecture

**Components**

- **Bone** `W_B`: the decoder's weights, frozen after childhood.
- **Cartilage** `C = A·B`: low-rank plastic deltas (rank 16) on layers 4–8 only. Layers 1–3 are bone-only, so memory keys stay stable.
- **Port**: one additive input at layer `l_p = 3`: `h_t ← h_t + g ⊙ u_t`, where `u_t` is a **whisper** (a vector of width d) and `g` a learned gate.
- **Pebbles**: a key–value store of whispers (the transitional object). Key = normalised layer-3 state at the cue; value = whisper; plus strength, harm count, birth date and the source sentence.
- **Mentor**: the parent, whose hidden states are projected into the port by a linear map `P` during childhood only.

Three ways of running the same child: **alone** (`u = 0`), **held** (`u` retrieved from pebbles), **helped** (`u = P z_t` from the Mentor).

**Timescales**

| Scale | What changes | Who decides |
|---|---|---|
| Token | activations; pebble retrieval into the port | similarity threshold |
| Event (sentence) | a pebble is written, one shot, no weight change | proximal test |
| Night | cartilage gradient steps; pebbles released | equilibration gate |
| Life stage | cartilage ossifies into bone and regrows; Mentor's presence | saturation, frontier, competence |

**Retrieval (per token)**

```
q_t = norm(h^3_t)                                   # bone-only layers
a   = softmax(top4(K q_t) / tau)
u_t = sum_i a_i V_i   if max cos > theta else 0
```

**Day: the proximal test (per sentence S, cue a = token before its most surprising token)**

```
s = CE_alone(S);  if s < eps_known: mark S calm; continue        # already mine
if CE_held(S) < eps_known: strengthen the pebbles hit; continue    # memory covers it
if CE_held(S) > s + eps: harm += 1 on the pebbles hit              # contradicted
v = 0;  repeat 3x:  v -= alpha * grad_v CE(S | port(a) = v)        # solve the whisper
G = s - CE(S | v)
if G / s >= 0.5: write pebble(key=q_a, value=v, strength=G, text=S, born=today)
else:            frontier += 1                                     # beyond the zone
```

The solved whisper answers "what would someone have had to murmur to me for this to be unsurprising?". Unlearnable noise fails the test because one vector and three steps cannot explain it.

**Night: internalise where help mattered, conserve where it did not**

```
retell:  for each pebble i (new, or hit today) sample 4 continuations of its cue in held mode
L_night = sum_i strength_i * KL( sg p_held(S_i ∪ retellings_i) || p_alone )
        + lambda * KL( sg p_yesterday(calm ∪ dreams) || p_alone )
gradient on cartilage only, 200–400 steps  ->  candidate C'
gate: take the largest rho in {1, 1/2, 1/4, 0} with C <- C + rho (C' - C) such that
      CE_alone(calm hold-out) rises by <= 0.02 nats  and  mean need of tonight's pebbles fell
```

`calm` is today's text that needed no help; `dreams` are the child's own samples. The night does not replay events as labels. It makes the alone-self imitate the held-self. A night with `rho = 0` is logged as a failed night, not hidden.

**Forgetting (after each night)**

```
need_i = CE_alone(S_i) - CE_held(S_i)
graduated:    need_i < eps_g on two consecutive nights            -> delete
contradicted: harm_i >= 2                                         -> delete
idle:         strength_i * gamma^(nights since last hit) < s_min  -> delete
```

A corrected fact needs no special path: its new statement has a large help gap, so cartilage learns the correction on top of bone.

**Life stage: ossification**

```
trigger: ||C|| / ||W_B|| > tau_sat,  or gate rejects > 30% of 7 nights,  or frontier rises 7 nights
ossify:  per matrix, SVD(C); W_B += top half of singular directions; the rest stays cartilage
regrow:  fresh rank back to 16 (+4 if the trigger was the frontier: accommodation by growth)
fontanelle: at least rank 8 per matrix is never ossified
```

## 3. The child: **Poucet**

*Named after Le Petit Poucet, the smallest child of the tale, who survives his parents' withdrawal because he lays down pebbles; the breadcrumbs, rightly, get eaten.*

- **Size:** 8 layers, d = 384, 6 heads, 4× MLP, context 512, tied embeddings: about 20.5M parameters of bone, plus about 0.6M cartilage and under 1M for the port projection (discarded at weaning).
- **Tokenizer:** its own 16K BPE, trained on its corpus. The child does not inherit the Mentor's 128K vocabulary, which would cost more parameters than the whole body. The Mentor's speech arrives as vectors, aligned by character offset: at child position t, the Mentor state of the last Mentor token ending at or before t, so nothing leaks from the future.
- **Backbone:** plain pre-norm decoder transformer with rotary positions, in PyTorch (CUDA on Jobs, MPS on the Mac). All the novelty is in the port, the two tissues and the rules.

## 4. The parent: **Mentor** (LFM3-1.7B)

- **Gestation (offline, once).** The Mentor reads about 8M tokens of the child's corpus. Its last-layer states are reduced by a fixed random projection and cached in a bucket. It never runs again during training.
- **Holding.** The whole skeleton is still cartilage. Each sequence has the mother present with probability `1 − p_fail`:

```
G_t = CE_alone(t) - CE_helped(t)
w_t = (G_t+/G_z) * exp(1 - G_t+/G_z)         # proximal weight: 0 at no gap, peak at the median gap G_z, fading beyond
L   = CE_alone + m * [ CE_helped + beta * mean_t w_t * KL(sg p_helped || p_alone) ]
```

- **Graduated failure.** Her absence follows the child, not the clock:

```
c      = 1 - G_bar / max_so_far(G_bar)       # share of her help already internalised
p_fail = clip(c / 0.5 + 0.1, 0.1, 1)         # always slightly more absence than the child has shown it can bear
```

  Whispers with `w_t > 0.5` are kept as pebbles. On mother-absent sequences the port is filled from pebbles half the time, so the child practises holding the object before it needs it.
- **Cord cut.** When `p_fail = 1` for 2k steps (or at 85% of the step budget), `P` and the cache are deleted, everything ossifies into bone, and the first cartilage is grown.
- **Adult life (optional "return").** On the Mac, when the frontier grows, the child may ask the 4-bit Mentor to re-explain a frontier item in simpler words. That text enters the stream as ordinary experience and faces the same proximal test.

**Weight editing.** The Mentor never edits weights. Its only write access is whispers (activations) and, through the child's own selection, pebbles. This is a design position and a safety property: an implanted edit would bypass the equilibration gate.

## 5. Novel claims

**Claim 1: filiation transmits the capacity to internalise, not only knowledge.** A child whose port was trained under a withdrawing Mentor later learns better from self-solved whispers, with no parent present, than an orphan of identical architecture brought to the same base perplexity. *Refutation:* the matched-competence orphan retains as much in weights at a 7-night lag.

**Claim 2: the help gap is the right currency.** Gating writes by the proximal test, and consolidating by "alone imitates held", beats surprise-gated writing with hard-label replay at equal gradient steps: higher weight-only retention, lower drift, fewer noise items stored. *Refutation:* the classical arm matches it on retention and drift, or swapping only the night target (held-self versus hard labels) changes nothing.

**Claim 3: forgetting as graduation is free, and a fontanelle is necessary.** Deleting pebbles once the weights carry them costs no retention and improves corrected facts, since no stale retrievals remain. Across ossification rates, lifetime retention × late-life learnability peaks at a slow rate and collapses at both ends. *Refutation:* a keep-everything store is at least as good on updates; or the curve over ossification rate is flat or monotone.

## 6. First experiment (fits $10)

**Data**

- *Base (human):* child-directed speech (CHILDES), Simple English Wikipedia and public-domain children's books, roughly 60M tokens. Licences to confirm per source.
- *Life stream (GLM 5.3 flash, JSON):* two invented worlds with made-up names, so no model knows them. World-dev has 120 entities, World-test 360, each with 4 attributes. Per fact: one statement, two paraphrases for later re-mentions, two probes in held-out phrasing. About 500 calls, roughly 1.5 h.
- *A day:* 60 new facts, 15 corrections of earlier facts (from day 4), 20 noise items (20-token random strings after a fixed cue, unlearnable by construction) and 300 calm base sentences. 24 days.
- *Probes:* 4-way choice by log-probability; distractors are other entities' values for the same attribute. Chance is 25%.

**Jobs (A10G, about $1/h)**

| Job | Content | Time | Cost |
|---|---|---|---|
| A | Gestation: Mentor over 8M tokens | ≤ 1 h | $1.0 |
| B | Two childhoods of about 150M tokens: weaned, and orphan (run longer, checkpointed to match base perplexity) | ≈ 2.3 h | $2.3 |
| C | Lives: 5 arms × 3 seeds × 24 days | ≈ 1.5 h | $1.5 |
| | Reserve for a crashed job and the single sealed run | | ≈ $5 |

**Arms:** (a) full; (b) pebbles only, no night; (c) classical: surprise-gated writes, hard-label replay; (d) proximal writes, hard-label replay; (e) matched-competence orphan with the full rule.

**Metrics**

- **R7 (primary):** probe accuracy on facts first seen at least 7 nights earlier, in alone mode with the pebble store detached. Only weights can answer.
- **Drift:** relative perplexity change on a sealed 200K-token base anchor, day 0 to day 24.
- **U:** share of corrected facts where the new value outscores the old.
- **N:** share of noise items written. **M:** store size at day 24.

**Pre-registered gates.** Thresholds are tuned on World-dev only; World-test is run once.

- **G0 (memory usable):** same-day held-mode probe accuracy ≥ 70%.
- **G1 (the night helps; the gate the previous project failed):** R7(a) ≥ 50%, R7(a) ≥ R7(b) + 20 points, and drift ≤ +5%.
- **G2 (currency):** R7(a) − max(R7(c), R7(d)) ≥ 5 points in all three seeds, and N(a) ≤ 0.2.
- **G3 (filiation, declared exploratory):** R7(a) − R7(e) ≥ 5 points in all three seeds. With one childhood per arm it is confounded with initialisation; confirming it needs three childhoods per arm, about $5 more.

Any failed gate is published as the result.

## 7. Risks

- **The night may fail again.** Imitating the held-self on a statement may not transfer to a question in other words; retelling may not close that gap, and R7 stays at chance. This is the most likely failure and exactly what G1 measures.
- **The whisper may be a poor ruler.** A 384-dimensional vector under gradient may fit noise or fail to fit real facts in three steps, making the proximal test no better than surprise.
- **Keys may not generalise.** A probe phrased differently may not land near the stored key, so G0 fails before anything else is tested.
- **The Mentor may be too big to learn from.** A 20M child can internalise little of a 1.7B model's help; the gap may plateau early, the weaning law may degenerate into a clock, and the port may only teach "copy the parent".
- **Stability freeze.** The gate can reject every night, or over-fit to the calm set: a child that never collapses because it never learns.
- **Bone cannot unlearn.** After ossification a fact can only be overridden by cartilage, never removed. That is a real limit for "forget what should be forgotten" and for deleting personal data. Source sentences also live in pebbles until release.
- **Cost of the lens.** Alone, held and whisper passes multiply compute per token by 3–5. Fine at 20M on a Mac, doubtful much larger.
- **Scope.** Invented-entity facts are the easy case, three seeds is thin, and novelty has not been checked against the literature.
- **Licence.** A child co-trained on LFM3 states may count as a derivative under the LFM Open License; check before publishing weights.
