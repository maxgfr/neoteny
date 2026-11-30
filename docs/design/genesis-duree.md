# Pli: a child that takes the fold

*neoteny, genesis round. Lens: time, habit and memory. Deliberately ungrounded: nothing below was checked against the literature. Resemblances to known work are listed in section 7 and must be checked in the grounded round. All throughput and cost figures are estimates to be measured in a smoke run.*

In French, *prendre le pli* ("to take the fold") means to acquire a habit. The design is built on that image: the day leaves dated traces outside the weights, and the night folds into the weights only the traces that have earned it.

## 1. Principles

1. **Two memories that differ in kind (Bergson).** Habit is enacted; recollection is dated and re-read. So there are two stores that never share a substrate: weights θ (habit, **H**) and an append-only store of verbatim, dated spans (pure memory, **M**). Weights do not hold episodes; they hold what episodes have become. This also answers the earlier failure, where fast weights were asked to be both.
2. **The brain is a filter, not a warehouse (Bergson).** A recollection is admitted only if it serves present action. So retrieval is gated, and the gate is trained and audited by one measured quantity: **relief**, the loss a recollection actually removed (gate closed versus gate open).
3. **Effort becomes nature (Ravaisson).** Effort is the relief a piece of knowledge still needs. Consolidation drives that number to zero: the closed-book model is trained to equal its own open-book self. When the gap closes, the memory has become nature and is no longer consulted.
4. **Only what returns differently is contracted (Deleuze).** Bare repetition teaches nothing; habit contracts repetitions that differ. So a memory earns consolidation only after helping in R distinct contexts. Writing is cheap, contraction is earned. This is the model's answer to "what is worth learning".
5. **Perpetual perishing (Whitehead).** An occasion survives only as what its successors inherit. So all fast state decays by construction, and nobody writes to habit during the day, neither the world nor the parent. The clock of forgetting is not wall time but occasions of competition: a trace weakens when it was recalled and did not help (negative prehension).
6. **Forgetting is three things (Ricoeur).** Reserve (latent but available), erasure (trace destroyed), commanded (amnesty). So there are three separate operations and a ledger: every change of habit is traceable to the episodes that caused it, and every night is a reversible transaction.
7. **Involuntary memory (Proust).** The madeleine is the cue, not a description of Combray. So a memory is keyed by the state that *preceded* it, and it resonates without any query being issued.
8. **Growing up is hardening; neoteny is refusing to finish.** Used habits lose plasticity, but a floor of juvenile plasticity is never removed.

## 2. Architecture

| Part | Substrate | Written by | Lifetime |
|---|---|---|---|
| **H**, habit | weights θ | the night only | whole life; hardens |
| **M**, pure memory | verbatim span, key, date, counters; on disk | any surprising occasion | until folded (reserve) or erased |
| **F**, filter | top-k resonance and a scalar gate | trained with H | whole life |
| **P**, present (stage 2, optional) | rank-8 delta on the MLPs of the top third of layers | one live local step | decays per occasion, zeroed each night |
| Ledger | one delta file per night, with provenance | the night | permanent |

P is the only part that repeats the earlier failed idea (fast weights), so it is switched on last and is absent from the first experiment.

**Per token.** Nothing is written. The query is `q_t`, the mean of layer-4 hidden states over the last 16 tokens. The top k=4 live memories by `cos(q_t, k_i)` are read through a cross-attention block at layers 4 and 6 (retrieved spans are encoded by the child's own layers 1 to 4). The block's output is multiplied by a gate `g_t = sigmoid(w · [h_t ; max_i cos])`. Between contradictory memories, the later date wins.

**Per occasion.** An occasion `o` is a span of text supplied by the world (a user turn, a passage read, a correction) after context `c`. Losses are in bits per byte so that they can be compared across tokenizers.

```
l_closed = loss(o | c, gate forced to 0)
l_open   = loss(o | c, M readable)
relief   = l_closed - l_open
for each retrieved memory i, with cross-attention share a_i:
    u_i = a_i * relief
    if u_i > eps:                                   # positive prehension
        s_i += u_i ;  E_i += u_i
        if max over c' in C_i of cos(key(c), key(c')) < tau_same:
            r_i += 1 ;  C_i.add(c)                  # a return with difference
    else:
        s_i -= kappa                                # negative prehension
z = (l_open - mu) / sigma                           # running statistics of own surprise
if z > tau_w:
    M.append(key=key(c), value=o, date=now, s=s0, E=0, r=0, C={c})
```

`s_i` is strength, `E_i` accumulated effort, `r_i` the count of distinct useful returns, `C_i` the cue contexts. A verbatim repeat does not raise `r_i`. The second forward pass runs only when the gate opened.

**Per conversation (stage 2).** After each occasion `P <- rho * P`; if `z > tau_w`, `P <- P - eta * grad_P l_open(o)`. Whatever P holds perishes unless a night confirms it.

**Per night** (a scheduled HF Job; M and the ledger live in a bucket).

```
S    = { i live : r_i >= R_stage and E_i > 0 }  plus memories pinned by the owner
pi_i ∝ E_i * r_i
teacher = f(theta_day, M readable)        student = f(theta, gate forced to 0)

L =  sum_{i in S} pi_i * sum_{c in C_i} [ KL(teacher(.|c) || student(.|c)) + CE(v_i | c) ]   # the fold
   + beta * KL( f(theta_day, closed)(.|u) || student(.|u) )      on reverie u               # debt to the past
   + 1/2 * sum_j Omega_j * (theta_j - theta_day_j)^2                                         # hardened habit

Delta = theta - theta_day
for a in (1, 1/2, 1/4):
    if probe_ppl(theta_day + a*Delta) <= (1 + delta) * probe_ppl(theta_day): commit; break
else: reject the night (M untouched; tried again tomorrow)

for i in S: if relief_i on a held-out cue < eps: move i to reserve
Omega <- min(Omega + alpha * diagFisher(fold loss), Omega_max(stage))
erase i if s_i < 0;  if live index > B, erase lowest s_i among r_i = 0
re-key every live memory with the new theta;  P <- 0
ledger.append(night, Delta file, S, probe results)
```

Reverie `u` is half held-out old text and half the child's own free samples drawn before the night. Three properties matter:

- The KL term is zero wherever recollection did not change the prediction, so the gradient concentrates on the tokens where memory mattered. The loss itself is the filter.
- A night is a transaction. It commits only if a frozen probe of old skills did not regress by more than δ, with a free line search on the step. A bad night is forgotten, not suffered.
- Keys are hidden states and drift when θ changes; because M is verbatim, it can always be re-keyed.

**Forgetting.** *Reserve*: folded memories leave the live index but stay in the archive. The archive is searched only when no live memory resonates and a reserve key resonates above a higher threshold. This is the Proustian channel; if a reawakened memory gives relief again, the habit has faded and the memory returns to the live index to be re-folded. *Erasure*: by lost competitions and capacity, never by the calendar. *Commanded*: the owner says "forget this"; the memory gets a tombstone, and the next fold uses a teacher whose memory reads "withdrawn" on all of that memory's cues. Since closed-book is always trained toward open-book, unlearning travels the same road as learning. Then the trace is erased.

**Per life stage.**

| Stage | Parent | R (returns required) | Omega_max | Change |
|---|---|---|---|---|
| Gestation | orders the corpus, optional | n/a | 0 | pretraining, learns to read M |
| Infancy | in the loop | 1, parental cues count half | low | high plasticity |
| Childhood | weaning | 2 | medium | salience head takes over |
| Adulthood | unloaded | 3 | high, finite | at each stage boundary a fresh rank-16 subspace with Omega = 0 is added to every MLP |

The finite cap on Omega and the fresh subspace are the neoteny: the adult always keeps a juvenile part.

## 3. The child

**Name: Pli.** *Prendre le pli* is French for acquiring a habit: each night folds the day into the child.

- **Pli-32**, about 31.5M parameters: decoder-only transformer, 8 layers, d=512, 8 heads, MLP ×4 (25.2M), tied embeddings (4.2M), two recollection cross-attention blocks (2.1M), a small gate and salience head. Pre-norm, rotary positions, context 512.
- **Tokenizer**: its own 8,192-token BPE with byte fallback, trained on its own corpus. The parent's 128K vocabulary would cost 65M parameters in embeddings alone, and the parent never needs to share logits with the child (section 4).
- **Corpus**: human text only, of a developmental kind (child-directed speech, children's books from the public domain, simple encyclopedic prose, transcribed dialogue), about 100M words. Exact sources and licences are to be fixed in the grounded round.
- Larger siblings (Pli-90, Pli-150) only after Pli-32 passes its gate.

## 4. The parent (LFM3-1.7B)

The parent runs on the Mac at 4-bit beside the child, so it costs no cloud budget. It speaks to the child only in text and in surprise scores; there is no logit distillation. A child that is a compressed parent would not be a child.

- **Gestation.** No access to weights. Optionally it orders the human corpus by its own bits per byte, easy first.
- **Infancy: it lends its filter.** For each occasion, compute `z_child` and `z_parent`, each against that model's own running statistics. Child surprised, parent not: **ignorance** (common knowledge the child lacks); the parent writes three restatements for the night's ordinary training queue. Both surprised: **event**; written to M. Otherwise nothing. This plane replaces the single threshold `tau_w`.
- **Infancy: it says it again otherwise.** For each event the parent writes three paraphrases and two questions. They join `C_i` as parental cues and count half in `r_i`. The world's own returns count fully.
- **Infancy, stage 2: it corrects live.** If the child's answer has parent surprise above `tau_c`, the parent gives its answer `y_p`, and the child takes one step on P only: `P <- P - eta_p * tanh(z_parent) * grad_P CE(y_p | c)`. The correction is also appended to M with provenance "parent". The parent never writes H and never edits or deletes anything in M. Its edits perish like everything else unless a night confirms them.
- **Weaning.** A two-layer salience head on the child's hidden state predicts the parent's verdict (ignorance, event, nothing) and whether the parent would correct. The parent is consulted with probability `p = clip(1 - agreement, p_min, 1)`, where agreement is the head's running balanced accuracy on consulted occasions, and always when the head's entropy is high. Parental cues are replaced by the child's own open-book self-paraphrases. The child is weaned when consultation stays below 2% for seven simulated days with no drop in retention; the parent is then unloaded.
- **Adulthood.** None. The ledger reports what share of habit has parental provenance.

What the parent leaves in the child is not its knowledge but its criterion.

## 5. Novel claims

Arms used below, all from the same base checkpoint, same stream, same nightly step budget:

- **A**: Pli (return selection, fold loss, reverie anchor, hardening, transactional commit).
- **B**: uniform replay of the day's text with cross-entropy (ordinary "sleep").
- **C**: surprise-prioritised replay with cross-entropy.
- **D**: return selection, cross-entropy on raw text, no teacher, no anchor (isolates the target).
- **E**: surprise selection with the fold loss (isolates the selection).
- **F**: no night at all, memory only.

**C1. Return selects.** Consolidating only memories that have helped in at least R distinct contexts gives higher closed-book recall of later-useful facts and lower memorisation of noise than selection by surprise, under the same loss and budget. *Refuted if* A does not beat E on both counts.

**C2. The fold does not collapse.** Training the closed-book model against its own open-book self, committed as a transaction, preserves old skills where raw replay destroys them, at comparable recall. *Refuted if* A's regression on old skills is not clearly smaller than B's and D's.

**C3. A parent leaves a criterion.** After the parent is removed, a child with an internalised parental salience head retains more later-useful facts under distractor load than a child gated by its own surprise, at equal memory budget. *Refuted if* the two are indistinguishable after weaning. This needs a second experiment and more budget.

Secondary signature, the **Ravaisson curve**: on recurring material the gate-open rate falls night after night while accuracy holds.

## 6. First experiment within $10

It tests C1 and C2 with no parent and no P.

**Data.** Human corpus for the base. GLM 5.3 flash generates fictional facts as JSON: invented entity, relation, value, six statement paraphrases, four question paraphrases. 1,500 facts teach the child to read M during pretraining; 300 make a dev life; 1,200 make the test life. At 20 facts per call this is about 150 calls, roughly 25 minutes. Two question paraphrases per fact are held out and never appear in any stream.

**Step 0, gestation.** Pretrain Pli-32 on an A10G for 3.5 hours (estimated 600M tokens, about $3.50). Half of the sequences come with retrieved spans: the true preceding passage or the matching fact, plus distractors, so the child learns to recollect. **Gate G0**: open-book recall on dev facts at least 80%, and closed-book recall on test entities at most 2%. If G0 fails, stop and publish that.

**Step 1, a life of six days.** Each day brings 100 *returning* facts (three different paraphrases spread over this and later days, later queried in the stream), 100 *passing* facts (seen once), 100 *noise* spans (arbitrary strings in sentences, surprising, never returning) and 20K tokens of ordinary text. Each night: 300 steps of 8K tokens. Arms A to F, three seeds each. Estimated 2 hours of A10G with evaluation, about $2.50.

**Budget.** $3.50 base, $2.50 life, $1 smoke runs, $3 reserve for one rerun.

**Metrics, measured after night 6.**

- *CBR*: exact-match closed-book recall on the held-out question paraphrases of returning facts.
- *Regression*: relative rise of closed-book perplexity on a frozen slice of the base corpus, and loss of open-book accuracy on pretraining facts.
- *Noise recall*: closed-book completion of noise spans.
- Reported but not gated: open-book recall of passing facts, the Ravaisson curve, and the number of rejected nights.

**Pre-registered gate.** Thresholds are frozen on the dev life. The test life is generated once, its hash is committed, and it is read once.

- **H1 (no collapse)**: A's perplexity rise is at most 5% and at most half of B's.
- **H2 (durable learning)**: A's CBR is at least 40% and no more than 5 points below the best cross-entropy arm.
- **H3 (selectivity, secondary)**: A's noise recall is at most one third of C's.

The experiment passes if H1 and H2 hold with the same sign in all three seeds. Arm F is the pre-registered null. If A buys closed-book recall only by paying regression, the published result is "keep memory outside the weights and do not sleep".

## 7. Risks

- **A weak teacher.** A 32M child may read its memory badly, and the fold would then consolidate its own errors. The `CE(v_i | c)` term and gate G0 limit this but do not remove it.
- **Noisy relief.** Counterfactual relief per occasion is a noisy scalar, and attention share is a crude way to split credit. The gate may settle on always open or always closed.
- **Return starves the unique.** A fact met once and important never becomes habit. It stays recallable in M and the owner can pin it, but that is a patch, not a principle.
- **The dilemma is managed, not dissolved.** Hardening will ossify a 32M model after enough nights; the neoteny floor reopens forgetting. Capacity for closed-book facts at this size may simply be too small for the effect to show.
- **Sleep may again not help.** This is the previous project's finding and the most likely failure. Transactional nights may degenerate into most nights being rejected, which would itself be the result.
- **Fictional facts are not a life.** Success on entity-attribute facts may not transfer to skills, style or reasoning.
- **Parent artefacts.** Surprise is hard to compare between a 1.7B and a 32M model even with per-model z-scores. The salience head may learn a shortcut such as length or rarity. The LFM Open License terms for using parent outputs as a training signal must be read before stage 2.
- **Novelty.** From memory, the parts resemble retrieval-augmented language models, nearest-neighbour memories keyed by context states, distilling context into weights, regularisation-based continual learning and self-distillation anchors. What is claimed as new is narrower: the return-with-difference criterion, effort as the quantity that opens and closes consolidation, nights as audited transactions, and weaning of the criterion rather than of the knowledge. If the grounded round finds C2 already established, the project keeps C1 and C3.
- **Budget.** A base model too weak after $3.50 makes the life experiment meaningless. G0 exists to make that failure cheap and visible.
