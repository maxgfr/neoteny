# neoteny, grounded round: Poucet and the fold

*Lead-architect grounding of the three genesis proposals (Pli, Poucet, Axo) against the six source files and ten targeted web lookups run on 2026-11-30. Items marked † were found by web search in this round and checked at abstract or snippet level only. All thresholds, throughput and costs below are provisional until a smoke run measures them.*

## 0. Verdict in five lines

1. The three proposals share one idea under three names (relief, help gap, δ): **a memory is a help, and its worth is the loss it removes when switched on.** That measurement is known in agent memory (MemCredit†, HiMPO†). It cannot be the novelty.
2. The nightly "closed-book self imitates open-book self" is **done** (Behrouz et al. 2606.03979; SDFT 2601.19897; ResMem†). It must be cited, and it is the engine, not the claim.
3. Everything that writes weights by day (Pli's P, a parent that edits weights) is **contradicted** by evidence and by skycmd. It is cut.
4. What survives as apparently new is narrow and testable: **what gets into the weights is decided by relief earned on later, different contexts, and what leaves the episodic store is decided by the same relief reaching zero.**
5. The parent fits that law without a second mechanism: it is a **source of early returns** and of a **criterion**, never of weights.

## 1. Classification of every mechanism

K = known, P = partially known, N = apparently novel, X = contradicted by evidence. P1 = Pli, P2 = Poucet, P3 = Axo.

| # | Mechanism (origin) | Class | Evidence and precise difference | v1 |
|---|---|---|---|---|
| 1 | Weights plus a verbatim, dated episodic store (P1) | K | CLS (McClelland 1995), Memorizing Transformers, MemGPT. Supported: unknown facts belong in episodic memory first (Gekhman 2405.05904); non-parametric beats parametric (LIFESTATE-BENCH 2503.23514); keep raw episodes as evidence (2605.12978†) | keep |
| 2 | Key = preceding hidden state, top-k read through cross-attention or an additive port (all) | K | Memorizing Transformers, Memory Layers 2412.09764, FwPKM 2601.00671 | keep, text read |
| 3 | Memories as gradient-solved activation vectors: whispers (P2), palimpsest slots with centroid keys (P3) | K | GRACE codebook, ROME (value solved by gradient, key averaged over prefixes), Larimar. Edits generalise poorly to reversed and multi-hop questions; weight-style writes store the prompt format (Saka 2610.33025: 30% vs 80% in context) | drop as substrate; keep multi-key |
| 4 | Memory-on minus memory-off as per-memory credit: relief (P1), help gap (P2), δ (P3) | K | MemCredit 2611.15600† (counterfactual credit distilled into a utility predictor), HiMPO 2606.16285† (log-likelihood gap per write), Auto-Dreamer 2605.20616†; Gain in Mattar and Daw 2018. In all of these the credit selects context, never weight consolidation | keep, loss-grounded form |
| 5 | Label-free credit: KL between outputs with and without the memory (P3) | X (risk) | Rewards changing the output, not being right; MemCredit† reports relevance uncorrelated with utility. Same objection to P1's attention-share split | replace by leave-one-out relief |
| 6 | Own-surprise z-score as write gate (P1, P3 prefilter) | K; X as sole gate | Titans 2501.00663, BCM threshold, TLM 2505.20633. Noisy TV (1808.04355); a surprise learner absorbs nearly every planted lie (2610.39840) | keep only as admission to quarantine |
| 7 | Proximal test: write if a bounded vector fit removes half the loss on the same sentence (P2) | P; X as noise filter | Near RHO-LOSS 2206.07137 ("learnable"), PonderTTT 2601.00894. A single vector can memorise arbitrary text, capacity bounded only by cross-entropy removed (Kuratov 2502.13063†); loss falls while recall stays zero (2607.00368); poison is learned faster (2110.11571) | drop |
| 8 | Transfer gate: a tentative write is judged on a held-out view (P3) | P | Design D2 of survey 02 (proposed, never run); LPM 2509.25438 (RL only); SEAL reward (slow weights, 30–45 s each). Novelty check A: not found for LM memory writes | keep, generalised into K1 |
| 9 | Return with difference: consolidate only after helping in R distinct contexts (P1) | P | RecMem 2605.16045† (a recurrence count of *similar* content triggers *textual* consolidation); MemoryBank 2305.10250† (strength +1 per recall); synaptic tagging and capture; survey 03 gap 2 lists reuse-tagged nights as open. Difference: the count is of counterfactual relief, contexts must differ, the target is weights | **kernel K1** |
| 10 | Erasure by lost competition, harm counts, idle decay (all) | P | MemoryBank†, FwPKM (only rows read are updated), utility turnover (Dohare 2024), Richards and Frankland 2017 | keep |
| 11 | The fold: closed-book student distils its open-book self (all) | K | Behrouz 2606.03979, SDFT 2601.19897, Deep Context Distillation 2503.08727, Cartridges 2506.06266, ResMem 2611.00450†, Route to Remember 2611.05636†. Warning: SDFT fails at 3B because the in-context teacher is too weak | keep, cited; gate G0 guards it |
| 12 | Consolidate views or return contexts, never the verbatim episode (P3, P2 retellings, P1 cue set) | K | O'Neill 2607.11020 (1% vs 46% after 20 cycles), Allen-Zhu and Li 2309.14316, EntiGraph, Active Reading. Verbatim replay is the contradicted variant (also skycmd H1) | keep |
| 13 | Preservation by KL to yesterday's self on old text and own samples (P1 reverie, P2 dreams, P3 self-set) | K; X for own samples | KL anchors, RL's Razor 2509.04259, On-Policy Replay 2605.29495. Self-data loops collapse (Shumailov 2024; 2607.01763); a snapshot teacher accumulates errors (2611.05636†) | keep with human text and a fixed gestation anchor |
| 14 | Diagonal-Fisher hardening with a cap (P1) | K | EWC, SI, Benna–Fusi. Regularisers shrink later plasticity (2605.13162) | defer; measure plasticity first |
| 15 | Transactional night with line search and logged rejections (P1, P2, P3) | K | STABLE 2510.16089; sleepmem† gates each adapter on three checks; SFA 2501.05559. Perplexity-only probes (all three proposals) violate skycmd lesson 7 and 2607.00368 | keep with behavioural probes |
| 16 | Gradient projection off the self-gradient (P3) | K | GEM 1706.08840, AlphaEdit | drop, line search suffices |
| 17 | Release on graduation: delete when need is zero for two nights (P2); reserve and reawakening (P1) | P; deletion X | Behrouz and Mouchon 2606.31495 empty the fast store wholesale; "when does an episodic record graduate" is posed as open (2603.07670†, 2502.06975†). Deleting is contradicted by O'Neill (later writes erase earlier facts). Difference: per item, verified memory-off, reversible | **kernel K2**, reserve form |
| 18 | Contradiction erases the old trace (P3), harm ≥ 2 deletes (P2), later date wins (P1) | P; immediate erasure X | Gated DeltaNet erase, Bayes-factor surprise 1907.02936. A prior cannot tell lies from legitimate updates (AUC 0.53, 2610.39840), so one lie could delete a truth | date wins; old trace retired only after the new one earns a return |
| 19 | Commanded forgetting through a "withdrawn" teacher (P1) | P | Larimar selective forgetting. "Forgotten" facts stay visible in log-probs (O'Neill) | defer; promise store-level deletion only |
| 20 | Unconditional nightly decay of the adapter, regenerated by use (P3) | P | Titans weight decay, synaptic homeostasis, shrink-and-perturb, decaying ranks with an Unknown label (2611.25235†) | defer to a plasticity arm |
| 21 | "Forgetting beats Funes above capacity" (P3 C1) | K, strawman | Any eviction beats refuse-when-full | reframed as night vs no night under a store cap |
| 22 | Daytime low-rank fast weights and a parent gradient step on them (P1 stage 2) | X | Saka: under 1% from gradient writes; 2607.00368; FwPKM gains do not survive; TTT with LoRA breaks guardrails (2605.22984); skycmd v3–v4 | drop |
| 23 | Ossification or molt: merge low-rank into base, regrow, fontanelle (P2, P3, P1 fresh subspace) | P | Progress and Compress, Behrouz (new expert per sleep). Risks: intruder dimensions 2410.21228, norm-growth collapse (2502.01636, 2602.02543) | defer; no merge in experiment 1 |
| 24 | Frozen lower layers for stable keys (P2); re-keying a verbatim store (P1) | K | Engineering. Not skycmd lesson 6: the upper block still learns | keep both |
| 25 | Affect-driven per-layer plasticity and evolution of thresholds (P3) | P | IDBD, Backpropamine 2002.10585, SCoL 2605.07076. Thirty nights cannot tune it | drop |
| 26 | Learned sigmoid gates on raw states: P1 `g_t`, P2 port gate | X | skycmd lesson 1 (gate collapsed in 28 steps) | replaced by a normalised need head with a fixed start |
| 27 | Parent's ignorance/event plane from two z-scores (P1) | P | RHO-LOSS, Rho-1 2404.07965 (training time only); bits per byte contested (2611.04215). P1 uses it to route, which avoids the novelty-check risk | experiment 2 |
| 28 | Parent writes paraphrases, questions, views (P1, P3) | K | EntiGraph 2409.07431, SEAL 2506.10943, Active Reading 2508.09494 | experiment 2, as synthetic returns |
| 29 | Parent hidden states whispered through a port, competence-tied withdrawal (P2) | P | AutoScaffold 2611.14515; small-student learnability gap (2610.13455†). Claim confounded and costly | drop |
| 30 | Parent edits memory, never weights; edits tagged, half-credited, perishable (P3, P1) | P to N | Inter-Cascade 2509.22984 (repository, nothing perishes); provenance at write (2606.12703, 2606.24322). Direct weight edits: X (single-edit collapse 2402.09656; 2401.07453) | keep |
| 31 | Weaning the criterion: a head imitates the parent's verdict, consultation falls with agreement (P1) | P | Cache and Distil, Online Cascade Learning 2402.04513; write-policy distillation (Hy-Memory 2610.22196†, 2611.30230†). No withdrawal schedule found | experiment 2 |
| 32 | Weaning by the yield of self-made views relative to parent views (P3) | N | Not found. Risk: self-teaching fails below 3B (SDFT) | experiment 2 |
| 33 | Ledger with provenance per night (P1), molt report (P3) | P | SMSR 2606.12703. Untested on a model updating its own slow weights | keep |
| 34 | Ravaisson curve: gate-open rate falls while accuracy holds (P1) | P | Falling deferral rate in Cache and Distil; as a per-night curve it answers survey 03 gap 1 | keep as signature |

## 2. Gaps the sources leave open, and who attacks them

| Gap (source) | Attacked by | v1 stance |
|---|---|---|
| A night that consolidates only tagged items, with ablations (03 gap 2) | P1 return criterion, P3 transfer gate | The primary claim, K1 |
| Consolidation and retention curves over many cycles (03 gap 1; ForgetBench 2607.26455) | P2 (24 days), P3 (30), P1 Ravaisson curve | 30 nights, retention against age counted in later writes |
| Fast-to-slow consolidation: one unreplicated proof of concept, no code, forgetting not quantified (04 gap 2) | All three | Open, small, independent test with forgetting measured |
| Weight memory must beat retrieval at equal cost (03 gap 6) | P1 arm F, P3 capacity pressure | K2: the same store without nights, under the same cap |
| Calibration of what is stored (04 gap 4). Partly opened since: answerability is probe-able, correctness is not (2611.05636†); "LoRA wins style, RAG wins absence-calibration" | Only implicitly (P1's gate) | Need head with a three-way readout {habit, memory, unknown}; ECE reported |
| Plasticity at cycle k against cycle 1 (03 gap 3; 2606.24752) | P2 fontanelle, P1 fresh subspace, P3 decay | Measured, not treated: remedies need a measured disease |
| Poisoning a self-updating model (03 gap 5; 04 gap 3) | P1 ledger and transactions, P3 origin tags | Quarantine by delayed consolidation, provenance, one-shot falsehoods as a stream class. Honest limit: an attacker who returns in varied contexts passes the gate (250 documents suffice, 2510.07192) |
| Spurious against true forgetting (03 gap 7) | P1 reserve | Reawakening rate, and exact-match against log-prob gap |
| Weaning a child from a parent (novelty check C) | P1 criterion, P3 view yield | Experiment 2, same law |
| Cross-session persistence of fast-weight sequence layers (04 gap 1) | Nobody: all three persist a store, not a TTT state | **Not attacked.** Stated plainly |
| Retrofitting a frozen base (04 gap 6) | Nobody | Avoided: the reader is co-trained in gestation |

## 3. Architecture v1

### 3.1 The spine

**A memory is a help. Help is measured. Help that keeps proving itself when the world returns is folded into habit until it is no longer needed; help that never proves itself perishes.**

One scalar carries this, in the child's own nats per token (no cross-tokenizer comparison):

```
relief(i, x) = NLL(x | c, store open without pebble i) − NLL(x | c, store open)
```

It is always measured on text the pebble was *not* written from. Bergson's filter, Vygotsky's help gap and Bateson's "difference that makes a difference" meet here: a trace is information only if it helps elsewhere. Ravaisson supplies the direction (effort tends to zero), Le Petit Poucet the image: pebbles bring you home, breadcrumbs get eaten.

### 3.2 Novel kernel

- **K1, earned transfer selects and doses.** A pebble enters weight consolidation only after its counterfactual relief was positive on R later contexts distinct from its origin, and its dose is the relief it earned. *Test:* at equal fold loss and step budget, closed-book recall of later-queried facts is higher, and absorption of one-shot noise and one-shot falsehoods lower, than under surprise-selected or uniform consolidation.
- **K2, relief closes the loop.** The same scalar is the fold's stopping rule: a pebble leaves the live store only when its measured relief stays under ε, and comes back when relief reappears. *Test:* over 30 nights with a capped store, live-store size and gate-open rate fall on recurring material while accuracy holds, and the system answers more than the same store without nights.

Not claimed: the fold loss, the transaction, the store, the credit signal.

### 3.3 Parts

| Part | Substrate | Written by | Lifetime |
|---|---|---|---|
| Reader | layers 1–4, frozen after gestation; encodes spans, makes keys | gestation | life |
| Habit | rank-16 adapters on the MLPs of layers 5–8 (about 0.33M numbers), norm-anchored | committed nights only | life |
| Pebbles | verbatim span, unit keys, date, origin {world, parent, self}, earned relief `E`, distinct returns `r`, strength `s`, return contexts; on disk or bucket | any surprising occasion | live, then reserve, or erased |
| Need head | small head on normalised features, predicts relief | local loss | life |
| Ledger | one delta file per night with pebble ids, origins, probe and canary results | the night | permanent, reversible |

**Day (no gradient, runs on the Mac).**

```
q = unit(whiten(mean of layer-4 states over the last 16 tokens))
hits = top-4 live pebbles by cosine, if max cos ≥ τ_open        # fixed threshold at first
l_closed, l_open = losses on occasion o after context c
for the top-2 hits i:  u_i = leave-one-out relief
    u_i >  ε : E_i += u_i ; if c is far from every stored return of i: r_i += 1, keep c
    u_i ≤  0 : s_i −= κ                                          # lost a competition
z = (l_open − μ) / σ                                             # running statistics
if z > τ_w: append pebble(o, key(c), today, origin)              # cheap, promiscuous, quarantined
```

Two properties follow. A paraphrase of a stored fact is unsurprising when the store is open, so the store deduplicates itself. Noise is written but never earns a return, so it never reaches the weights and is erased first under the cap. A newcomer that contradicts a pebble wins at read time by date, but the older pebble is retired only after the newcomer has earned its own return.

**Night (scheduled HF Job, fixed step budget).**

```
S = live pebbles with r_i ≥ R and E_i > 0, plus pins ;  π_i ∝ min(E_i · r_i, cap)
teacher = day checkpoint, store open        student = same weights, store closed
L = Σ_S π_i Σ_{c in returns of i} [ KL(teacher(.|c) ‖ student(.|c)) + CE(world's continuation | c) ]
  + β · KL( gestation checkpoint ‖ student )  on held-out human text
train adapters only; candidate Δ ; commit the largest a in {1, ½, ¼} that passes the behavioural suite
    and lowers mean held-out relief of S ; otherwise reject and log
release i to reserve when held-out relief_i < ε on two consecutive nights
erase when s_i < 0, or lowest-s among r_i = 0 when the store exceeds its cap
```

The fold trains on return contexts, which are other views by construction, never on the verbatim pebble. The preservation anchor is the fixed gestation checkpoint on human text, so drift cannot be legitimised night by night. Reserve pebbles are searched only when no live key resonates; a reserve pebble that gives relief again returns to the live store, and the event is logged as a lapse.

**Need head.** It predicts relief from normalised inputs (state, top cosines, margin). Its readout is three-way: *habit* (predicted relief near zero, closed-book confident), *memory* (predicted relief above ε), *unknown* (nothing resonates, closed-book entropy high: abstain, or ask the parent in stage 2). It replaces the fixed threshold only after its calibration passes on dev.

### 3.4 The parent (LFM3-1.7B, experiment 2, zero cloud cost)

The owner's "edits the child's weights live" is kept in spirit and refused in letter: direct edits collapse models (2402.09656), and no frozen large LM has been shown to edit another model's weights. The parent has three roles, all through the same law:

1. **A source of early returns.** For a fresh event pebble it writes two paraphrases and two questions. They count half, so a fact can be folded the first night instead of waiting for the world.
2. **A live editor of memory.** It supplies `(cue, target)` text; the child's own write rule makes a pebble with `origin = parent`, half credit, perishable unless the world confirms it.
3. **A criterion.** Its verdict {nothing, ignorance, event} trains the need head; consultation probability falls with agreement.

Weaning has two meters: consultation under 2%, and the yield of the child's self-made views at 80% of the parent's. The owner must rule whether LFM3 text may shape the child's weights (open weights, LFM Open License, no clause against training on outputs).

### 3.5 How each skycmd lesson is met

| Lesson | Answer in v1 |
|---|---|
| 1. Gates, normalisation | No learned sigmoid on raw states. Fixed `τ_open` first; keys, queries and the read are L2- or RMS-normalised; no boosted learning rate |
| 2. Local memory loss | Three local losses in gestation: contrastive key loss (a paraphrased cue retrieves its pebble), read-back loss (decode the answer span from the read alone), need-head regression on measured relief |
| 3. Dead first gradients | Query and key share one projection; read gain starts small and non-zero |
| 4. Key collinearity | Whitened unit keys; CPU check K0: mean squared cosine between keys of distinct facts under 0.1 (skycmd had 0.73) |
| 5. Size, steps, seeds | G0 is run at the target size; nights are budgeted in steps; 3 seeds per arm; a return-delay curriculum in gestation |
| 6. Frozen small base | The reader is trained with its store from the start; only then frozen; the upper block keeps learning |
| 7. Behavioural preservation | The commit test is exact-match generation on old open-book and closed-book items; perplexity is secondary |
| 8. Trivial baselines | Most-frequent value per relation, and the gestation checkpoint closed-book, on every gate |
| 9. Biased probes | Scores come from generated answers; log-prob choice is a diagnostic only |
| 10. Code follows the pre-registration | Gates live in one config file hashed into the pre-registration |
| Memory-off reading | Every metric is reported with the store attached and detached, on the same weights |

### 3.6 Experiment 1 in outline (no parent)

Stream per day: returning facts (varied paraphrases on later days), passing facts (once), noise, one-shot falsehoods, ordinary human text. Thirty nights. Data: human corpus for gestation; GLM 5.3 flash for fictional facts; test world hashed and read once.

- **A** full. **B** surprise-selected fold (isolates K1). **C** uniform fold. **D** return-selected, verbatim cross-entropy replay (expected to reproduce the skycmd failure). **F** store only, same cap, no night (K2's null).
- **K0** (CPU): key overlap and live memory gradient. **G0** (dev, target size): open-book exact match on held-out question forms at least 70%, memory-off at the trivial baseline. If G0 fails, stop and publish.
- **H1 (K1):** closed-book recall on returning facts, A − B at least 10 points in 3 of 3 seeds, and A's recall of noise and falsehoods at most a third of B's.
- **H2 (K2):** at night 30 under the cap, A answers at least 10 points more than F with a smaller live store, and gate-open rate on recurring material falls while accuracy stays within 3 points.
- **H3 (preservation):** behavioural suite within 3 points of the gestation checkpoint, perplexity ratio at most 1.05, fewer than 30% of nights rejected.
- **Declared cost:** on passing facts, A's closed-book recall is expected *below* B's. Reported, not hidden.
- **Reported, not gated:** retention against age, lapses and reawakenings, plasticity at night k against night 1, adapter norm, need-head ECE, reversal probes.

### 3.7 Cut from v1, and why

Daytime fast weights; activation-vector memories; parent activation whispers; affect meta-learning; ossification and molts; adapter decay; Fisher hardening; commanded unlearning in weights. Each is either contradicted, known and costly, or untestable in thirty nights. The plasticity measurements of experiment 1 decide which of the last four returns in v2.

### 3.8 Main risks

- **A weak teacher.** A 30M child may read its store too poorly to teach itself; G0 makes that failure cheap.
- **Return starves the unique.** A fact met once never becomes habit. It stays in the store; pins and parental returns are the only remedies.
- **The benchmark flatters K1**, since returning facts are the queried ones. The declared cost on passing facts and the equal step budget keep it honest.
- **Stability freeze.** Most nights rejected is a result, and H3 names it.
- **K1 is one search away from prior art.** RecMem† and MemCredit† each hold half of it. The claim is the conjunction, on weights, with ablations.

## 4. Names

- **Project: neoteny.** Kept. It names the one property no ablation removes: the model never finishes growing up.
- **Child: Poucet** (first size **Poucet-30**: 8 layers, d = 512, 8 heads, own 8,192-token BPE, about 31.5M parameters). Le Petit Poucet survives his parents' withdrawal because he lays down pebbles and comes back by them; the breadcrumbs, rightly, get eaten. Pebbles are the episodic entries, breadcrumbs the traces that never earn a return.
- **The night: the fold** (*prendre le pli*, to acquire a habit), kept from Pli as the name of the nightly consolidation. Axo's regeneration image is kept for the reserve: what was lost can grow back.

## 5. Sources added by web search in this round (abstract level)

- [MemCredit 2611.15600](https://arxiv.org/abs/2611.15600) · [HiMPO 2606.16285](https://arxiv.org/pdf/2606.16285) · [Auto-Dreamer 2605.20616](https://arxiv.org/pdf/2605.20616)
- [RecMem 2605.16045](https://arxiv.org/abs/2605.16045) · [MemoryBank 2305.10250](https://arxiv.org/abs/2305.10250) · [Memory-Centric Continual Learning 2610.29357](https://arxiv.org/html/2610.29357)
- [Route to Remember 2611.05636](https://arxiv.org/pdf/2611.05636) · [ResMem 2611.00450](https://arxiv.org/pdf/2611.00450) · [Some Memories Must Fade 2611.25235](https://arxiv.org/html/2611.25235)
- [Useful Memories Become Faulty 2605.12978](https://arxiv.org/abs/2605.12978) · [Memory for Autonomous LLM Agents 2603.07670](https://arxiv.org/html/2603.07670v1) · [Episodic Memory position paper 2502.06975](https://arxiv.org/pdf/2502.06975)
- [Cramming 1568 Tokens 2502.13063](https://arxiv.org/abs/2502.13063) · [Hy-Memory 2610.22196](https://arxiv.org/pdf/2610.22196) · [Composing Distilled Memory Policies 2611.30230](https://arxiv.org/pdf/2611.30230) · [Agentic LLMs survey 2610.13455](https://arxiv.org/pdf/2610.13455) · [sleepmem](https://github.com/alexandreos/sleepmem)
