# Neoteny: a living model that pays for its memories

*Genesis round "vivant" (lens: life, forgetting, self-maintenance). Ungrounded by design: nothing here was checked against the literature, and every speed or cost figure is an estimate, not a measurement.*

## 0. Thesis

**Nothing is stored; everything is maintained.** Every learned structure decays each night. A memory persists only while it keeps *making a difference* to what the model says in contexts it actually meets. Forgetting is the default state; remembering is the paid act.

One quantity is used everywhere, the difference a memory `m` makes on a context `x`:

```
δ_m(x) = KL( p(· | x, with m) ‖ p(· | x, without m) )
```

It gates writing (does the trace change another view of the event?), feeds survival (did the trace change what was said today?), and selects what the night regenerates.

## 1. Principles

1. **Conatus: identity is a function, not a weight vector** (Spinoza). What strives to persevere is the model's behaviour on a self-set `S`, its "body". Rule: no night may move the model more than `ε` on `S`. All weights may change; the self may not jump.
2. **The river: decay is unconditional** (Heraclitus, autopoiesis). Every learned component loses a fixed fraction nightly and exists only if the system re-produces it.
3. **The doorkeeper: write on transfer, not on surprise** (Nietzsche, Bateson). Surprise is a difference. Only a difference that makes a difference on *another view* of the same event is information. Noise is surprising and transfers nowhere.
4. **Active forgetting, and the vow** (Genealogy II §1). Contradiction triggers erasure of the old trace, as an act. The counter-faculty, the promise, exists as a scarce resource: a few pinned traces are exempt from decay.
5. **Funes: consolidation must be lossy** (Borges). Sleep never replays an episode verbatim. It consolidates what is invariant across views of the episode; keys are centroids, so differences between views are literally forgotten.
6. **Affects are the learning signal for learning** (Spinoza, Bateson II). Joy is an increase in power to act (new probes answered); sadness is a decrease (self damaged). Their signed difference tunes where and how strongly the model is plastic.
7. **Markov blanket: only the child digests** (Friston, Maturana and Varela). Stream, parent and owner can perturb the child's fast memory only. Slow weights are changed solely by the child's own night. The parent can feed, not digest.
8. **Neoteny: maturity is a slowing, never a closing.** Plasticity declines across life stages to a floor above zero.

## 2. Architecture

| Component | What it is | Changes | Bateson level |
|---|---|---|---|
| Stream | activations, context | per token | 0 |
| Palimpsest | key-value fast memory, `N` slots, read at one middle layer `ℓ` | per event | I |
| Tissue | low-rank adapter `A` on the MLPs of the upper layers | per night | I |
| Meta `φ` | doorkeeper threshold `θ_d`, write strength `η`, per-layer plasticity `π_ℓ` | per night, by affect | II |
| Soma | backbone weights `θ` | per molt (life stage) | III |

A memory's life: palimpsest (days) → tissue (weeks, use-or-lose) → soma (permanent character).

**Read (per token).**

```
q = normalize(h_ℓ);  a = top-k softmax(K q / τ);  h_ℓ ← h_ℓ + Σ_i a_i v_i
```

**Write (per event).** An event `x` is a sentence or turn. Its views `V(x)` are a gist, paraphrases and cloze probes, supplied by the parent early and self-generated later. One view is held out.

```
s = z-scored NLL(x)                               # prefilter: skip if s < θ_s
for each cue position j in the views (token before the answer span):
    k_j = normalize(h_ℓ[j]);   g_j = −∇_{h_ℓ[j]} NLL(answer)
k = normalize(mean_j k_j)                         # centroid over views (Funes rule)
v = η · mean_j g_j                                # activation-space delta, 1–3 steps
d = NLL(held-out view) − NLL(held-out view | slot (k, v))     # transfer
c = max probability of a wrong answer at the cue, before the write
if d < θ_d:   discard                             # the doorkeeper
elif c > θ_c: e_i ← 0 for every slot with cos(k_i, k) > κ     # active forgetting
              (ask for confirmation when a speaker is present)
write (k, v, e = e_0, origin);  if full, scrape argmin_i e_i
```

No weight gradient is needed, only a backward pass truncated at layer `ℓ`, so writing runs on the Mac. Novelty (low `c`) appends; contradiction (high `c`) overwrites.

**Vitality (per day).**

```
e_i ← γ_e · e_i + Σ_{x met today} a_i(x) · δ_i(x)          γ_e = 0.8
e_i < e_min              → the slot dies
e_i > e_c and age ≥ 1    → candidate for consolidation
vowed slots: e_i frozen (at most 64 vows, set by the owner)
```

Use needs no ground truth: a memory is alive if it changes what is said.

**Night (cron job, or local).**

```
A ← γ_A · A                                        # the river; γ_A = 0.9
D_new  = views of the candidates (never the verbatim episode)
D_keep = today's contexts with the largest δ_A(x)  # tissue that mattered today
minimise over A:
    F = E_{D_new}  KL( p_{θ + A_prev + palimpsest} ‖ p_{θ + A} )
      + E_{D_keep} KL( p_{θ + A_prev}              ‖ p_{θ + A} )
      + λ_c ‖A − γ_A A_prev‖²                      # complexity
    subject to  E_S KL( p_self ‖ p_{θ + A} ) ≤ ε   # conatus
```

The teacher is the wake self (memory on); the student is the sleep self (memory off). The constraint is enforced twice: by projecting the gradient off the self-gradient whenever they conflict, then by a backtracking line search on the night's total step until the bound holds. A night can never cost more than `ε` of self. Slots whose probes are now answered without the palimpsest are released, which makes room. Unused tissue has a half-life of about 6.6 nights; used tissue is regenerated through `D_keep`. Layer `ℓ` learns at rate `π_ℓ · lr`.

**Affect (Learning II).**

```
J_ℓ = ⟨ΔA_ℓ, −∇_{A_ℓ} L_probes⟩        # joy: gain on held-out probes
S_ℓ = ⟨ΔA_ℓ,  ∇_{A_ℓ} KL_self⟩         # sadness: damage to self
π_ℓ ← clip( π_ℓ · exp(κ (J_ℓ − λ S_ℓ)), π_min, 1 )
θ_d, η: (1+1)-ES. Perturb nightly; keep the perturbation if a = J − λS improved.
```

Critical periods are therefore discovered, not scheduled: layers where writing hurts close themselves.

**Molt (Learning III).** Roughly every 30 nights, or when `‖A‖` saturates, and only if the gates pass: `θ ← θ + A`, `A ← 0`, `S` is re-sampled from the child's own generations and `p_self` re-cached (identity re-anchored, drift logged), `ε` and `π_min` shrink by a pre-registered factor, the parent's share is reviewed, and rank may grow. The owner reads the molt report. Learning III is deliberately human-audited.

## 3. The child

**Name: Axo.** The axolotl stays juvenile for life and regrows what it loses: neoteny and self-regeneration in one body.

- **Size:** about 29M parameters. 8 layers, d = 512, 8 heads, MLP ×4, rotary positions, pre-norm RMSNorm, tied embeddings, context 1,024.
- **Tokenizer:** its own BPE, 8,192 tokens with byte fallback, trained on its own corpus. The parent's 128K vocabulary would cost about 65M embedding parameters at d = 512, more than twice the child. Consequence: parent and child can only meet in text, which is exactly structural coupling.
- **Living parts:** palimpsest read at layer 4, `N` = 1,024 slots (a buffer, not trained parameters); tissue of rank 8 on the MLPs of layers 5–8, about 0.16M numbers.
- **Gestation corpus:** human-only, child-directed text in the BabyLM style (CHILDES transcripts, Project Gutenberg children's books, Simple English Wikipedia), about 100M words. Availability and licences on the Hub are to be verified.

## 4. The parent

LFM3-1.7B, 4-bit, on the Mac. It never emits weights and never sees the child's activations.

| Stage | What the parent does |
|---|---|
| Gestation (pretraining) | Nothing. The child's language is its own. |
| Infancy (`p = 1`) | For each event passing the prefilter, writes the views: one gist, two paraphrases, two cloze probes. Answers the child's asks. May **edit the child's memory live**: it supplies `(cue, target)` as text, and the child's own write rule computes the slot in the child's activation space (up to 5 steps, until `p(target | cue) > 0.5`). |
| Weaning | Each candidate gets parent views with probability `p`, child-generated views otherwise. Nightly, `ρ` = mean probe gain with child views ÷ with parent views. |
| Adulthood | Answers explicit asks only, `K` per day, `K` halved at each molt, silent after the second. |

```
p ← 0.8 · p        if ρ ≥ 0.8
p ← min(1, 1.1 p)  otherwise
parent mode ends when p < 0.05 for 5 consecutive nights
regression clause: 3 nights of negative affect → p ← min(1, 2p)
```

Limits on the edit: parent traces carry `origin = parent`, start at `e_0 / 2`, and must earn survival by use like any other. The parent writes to the palimpsest only, never to tissue or soma. A wrong parent edit is therefore forgettable by construction: it dies in days unless the child's own life confirms it.

## 5. Novel claims

Novelty is believed, not verified; the grounded round must check each claim.

**C1. Metabolic claim (primary).** Once the stream exceeds memory capacity, a model that decays everything and regenerates only what made a difference beats an otherwise identical model that never forgets ("Funes"), on currently-true and used knowledge, at equal parameters and compute, without collapse of base skills. Corollary: retention is ordered by use, not by age. A crossover is predicted: below capacity, Funes wins or ties.
*Refuted if* Funes matches Axo above capacity, or retention is uncorrelated with use, or no crossover appears.

**C2. Funes claim.** Consolidating views with centroid keys, by distillation from the wake self under the conatus bound, transfers to unseen question forms; verbatim replay at equal steps does not, and damages the self more. This would also explain the earlier failed sleep.
*Refuted if* verbatim replay matches Axo on held-out forms with no greater perplexity drift.

**C3. Doorkeeper and weaning claim.** A transfer gate (`d`) rejects unlearnable noise that a surprise gate admits, and after weaning the child's own views yield at least 80% of the consolidation gain of the parent's views.
*Refuted if* a surprise gate does as well on a noise-polluted stream, or `ρ` stays below 0.5 after 30 nights.

## 6. First experiment: the Funes test (C1, plus C2 as one arm)

No parent in this round: the paraphrases stand in for it, so the metabolism is tested in isolation. Weaning is experiment 2.

**Data.**
- *Gestation:* the human corpus above, about 300M tokens seen.
- *Life stream:* GLM 5.3 flash generates two fictional worlds as JSON, a dev world of 200 facts and a test world of 600. Each fact is about an invented entity and carries a statement, two paraphrases, two training cloze probes and one held-out cloze probe in a different syntactic form. Answers come from a closed set of 64 common words (chance 1.6%). A quarter of facts get a later contradicting update. About 80 calls of 10 facts, roughly 15 minutes.
- *Noise:* 600 one-off random lines generated by code.
- *A life:* 30 simulated days of 20 new facts, 5 updates and 20 noise lines. 30% of facts are "used": their cue reappears without the answer every 3 days.
- *Capacity pressure:* `N` = 256 slots and rank 8, so the stream is several times capacity.

**Arms** (one factor each, 3 seeds each):
- A: Axo, full.
- B: Funes. `γ_e = γ_A = 1`, nothing scraped; writes are refused when full.
- C: Verbatim sleep. The night trains on raw episodes with next-token loss, no views, no conatus bound.
- D: Clock forgetting. Decay without use credit (`D_keep` empty), so forgetting is ordered by age.

**Metrics at day 30, on held-out forms only:** U-acc (used, currently-true facts, rank-1 in the closed set), N-acc (never-used facts, expected to fall), Upd (new answer outranks old), and the perplexity ratio on held-out gestation text versus day 0.

**Hardware and cost (estimates).**

| Item | Hardware | Time cap | Cost |
|---|---|---|---|
| Gestation of the 29M child | A100 | 45 min | $1.90 |
| Tuning on the dev world | A10G | 1 h | $1.00 |
| 12 lives on the test world | A10G | 3 h | $3.00 |
| Reserve for failed starts | | | $4.10 |

**Pre-registered gates.** Configuration is frozen on the dev world; the test world is read once.
- *G0, sanity, checked on dev before spending the rest:* after day 1, memory-on accuracy on held-out forms ≥ 40%. Otherwise keys do not generalise in a 29M model: stop and publish.
- *H1:* living score `L = mean(U-acc, Upd)`. `L(A) − L(B) ≥ 10` points in 3/3 seeds, with perplexity ratio of A ≤ 1.05.
- *H2:* `L(A) − L(C) ≥ 10` points, and the perplexity ratio of C exceeds that of A.
- *H3:* `U-acc − N-acc ≥ 30` points for A and ≤ 10 for D.
- *Kill rule:* if B is within 2 points of A or better, C1 is refuted at this scale and published as such.
- *If money remains:* the under-capacity condition (rank 64, `N` = 2,048), where the pre-registered prediction is that Funes wins or ties.

## 7. Risks

1. **Keys may not generalise.** In a 29M model, mid-layer states may be too lexical for a centroid key to match a rephrased cue. The doorkeeper then rejects everything and nothing is learned. G0 exists to catch this cheaply.
2. **Confabulation loop.** Use credit rewards a memory for changing the output, not for being right. A false memory that is often evoked feeds itself. Only contradiction and owner correction oppose it.
3. **The self-set may be the wrong body.** `S` is sampled from the child, so it can be degenerate: identity preserved on `S` while skills collapse elsewhere, which is the earlier project's failure in a new costume. The perplexity ratio on held-out human text is the independent check.
4. **Legitimised drift.** `ε` per night is small, but re-anchoring at each molt can accumulate into a different model with a clean logbook.
5. **Forgetting what the owner wanted kept.** A 6.6-night half-life is harsh. Vows are a patch, and a patch the owner has to remember to apply.
6. **The test flatters the design.** Clean synthetic facts, closed-set cloze scoring, and a capacity chosen so that forgetting matters. C1 is conditional on over-capacity; the crossover arm is what keeps it honest, and it is the first thing cut if money runs short.
7. **Three seeds is thin**, and the timing figures are unmeasured. Twelve lives may not fit in three hours.
8. **Novelty is unverified.** Neighbours I know of: complementary learning systems, pseudo-rehearsal, function-space distillation against forgetting, rank-one model editing, nearest-neighbour memories, palimpsest associative memories, utility-based unit turnover. The specific bet, one difference measure governing write, survival and regeneration under unconditional decay, may already exist.
9. **Licence of parent-derived signal.** The owner's rule forbids data from proprietary models. LFM3 is open-weights but under its own licence, and its views would shape the child's weights. Experiment 1 avoids the question by using GLM only; the owner must rule on it before weaning is tested.
10. **Affect may be too noisy** to tune `π_ℓ` in 30 nights; the meta-level could then be dead weight, or oscillate.
