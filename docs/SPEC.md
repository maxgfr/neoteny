# neoteny: final specification (v2, browser-native)

*Supersedes `grounding.md` (architecture v1). Written 2026-11-30 after the feasibility review, the novelty review and the owner's new hard requirement (GGUF + WASM engine, live learning in the page, persistence across visits).*

Conventions used throughout:

- **(est.)** marks a number that nobody has measured. The smoke job M1 replaces every throughput and cost estimate, and the pre-registration is hashed only after it.
- Papers dated 2026 are cited as the sources and the two reviews report them (abstract level). The implementer must not treat them as verified.
- All code, identifiers, docs and commit messages are in English. No training, validation or test string may be written by a proprietary model or typed by hand into the code: natural-language data comes from human corpora, from GLM 5.3 flash, or from a seeded program.

---

## 0. What changed since v1, and the answer to every objection

### 0.1 The three structural changes

1. **The read is now a late, linear port (a sentinel pointer over stored spans), not a deep cross-attention.** Memory enters as a mixture in probability space after the last block. Consequence: the closed-book prediction, the open-book prediction and every leave-one-out counterfactual come out of the *same* forward pass in closed form. Writing a memory costs no extra compute (keys are hidden states the pass already produced). Everything the model does while it lives is forward-only and cheap in WASM.
2. **The claim is narrowed to one controlled question.** K2 is dropped as a kernel (ENGRAM and Dual-Layer Agentic Memory already publish the release rule). K1 is reframed as a pre-registered comparison of *selection signals* for parametric consolidation, with the arms and the dissociating stream classes both reviews asked for.
3. **Milestone 1 is a one-seed pilot that fits $6 planned, $10 capped.** Nights are a loop inside one job, arms run as parallel processes, a fold-dose gate (G1) runs before any arm comparison, and the full 3-seed, 30-night experiment is a declared top-up.

### 0.2 Feasibility review

| # | Objection | Decision | Where |
|---|---|---|---|
| 1 | [blocker] Experiment 1 costs $20–40 | **Accept.** M1–M5 = smoke, one gestation, G0, twin, G1, 10-night 1-seed pilot. Nights looped in one job, 4 processes per GPU. Full run is top-up M7 | §4 |
| 2 | [blocker] No gate tests whether the fold can inject a fact | **Accept.** Gate G1: views × steps × capacity sweep with oracle selection, stop rule at 30% closed-book EM | §4 M3 |
| 3 | [blocker] A − B confounds selection with view count; H1 near-tautological | **Accept.** Every arm trains on the same number of views per pebble from a pre-generated pool. Arms B′ (recurrence), P (count × success), T (write-time transfer), O (oracle) added. Stream classes where recurrence and usefulness dissociate added. A control stream where they coincide predicts A ≈ B′ | §3.1, §5.2 |
| 4 | [major] A dollar budget is a minute budget | **Accept.** Smoke job, then budgets quoted in steps and hashed. Checkpoint every 400 steps with resume. G0 read at 25/50/75/100% of steps | §4 M1–M2 |
| 5 | [major] Seeds in the wrong place | **Accept.** M5 is a one-seed pilot with no "3 of 3" claim. Seeds are gestation seeds (M7). Three seeds of the 7M twin on the Mac are a smoke check | §4 M0, M7 |
| 6 | [major] Lesson 6 in disguise (0.33M trainable numbers) | **Accept.** G1 sweeps rank 16, rank 64 and full layers 5–8. Stream size against capacity is declared unproven | §4 M3, §7 |
| 7 | [major] Scope of "learns language"; gestation cost | **Accept.** BabyLM-level grammar only, no instruction following. BabyLM-strict + Simple English Wikipedia, 60% human LM / 40% store-on episodes, store dropout, closed syllable inventory, tokenisation on the Mac | §3 |
| 8 | [major] GLM cannot supply facts at 10 s per call | **Accept.** A seeded program makes entities, facts, noise, lies. GLM writes relation schemas, surface frames and one natural paraphrase per dev/test fact | §3.3 |
| 9 | [major] H2's null is flattering; arm E missing | **Accept.** Three caps, bytes-matched F and uncapped F as the honest ceiling, arm E (naive nightly fine-tuning). The lifecycle claim is restricted to bounded-store operation | §5.2, §5.4 |
| 10 | [major] Relief is weak and biased; store floods with human text | **Accept.** Summed nats over the event; ε from a permutation null; write rate and store composition reported per class; gate K0b (recall@4 ≥ 90% at full store size) | §2.5, §4 M2 |
| 11 | [major] Preservation only behavioural on the synthetic task | **Accept.** BLiMP minimal pairs and a human-text cloze in the commit suite; no-store twin at matched human tokens | §4 M2, §5.6 |
| 12 | [major] Ten free thresholds | **Accept.** Each threshold is either a declared constant or derived by a written rule from a null distribution in one dev job. Only views, steps and capacity are tuned, inside G1 | §2.9 |
| 13 | [minor] CUDA/MPS traps | **Accept**, extended to WASM: fp32 everywhere at inference, no float64, whitening folded into a weight once on CPU, parity gate | §10 |
| 14 | [minor] Parent | **Accept.** Text-space coupling only, parent-only statistics, generated once and replayed, parent returns never count toward R without a world return | §2.8 |
| 15 | [minor] Jobs hygiene | **Accept.** `--timeout` always set, prebuilt PyTorch image, dry-run of every script on the Mac, eval nights {1, 2, 4, 8, 15, 22, 30}, teacher outputs and layer-4 activations cached per night | §4, §6 |
| 16 | [minor] Gate statistics | **Accept.** "Both under 5% is inconclusive", ≥ 500 test facts per class, paired bootstrap confidence intervals | §5.8 |

### 0.3 Novelty review

| Point | Decision |
|---|---|
| K1 is incremental; reframe as a controlled result about the selection signal | **Accept.** See §1.3 |
| Add arms: recurrence only, count × success (PEAM), surprise × valence (EVAF), write-time self-verification (LSCP) | **Accept** B′ and P. **Reject EVAF as an arm**: a text stream has no reward, so "valence" would have to be defined from the memory's effect on prediction, which is relief again; EVAF is cited. **LSCP approximated** by arm T (relief on one held-out paraphrase at write time), because a 30M child cannot generate verification questions; the limit is stated in the write-up |
| Add stream classes that separate relief from recurrence | **Accept**: redundant, free rider, repeated falsehood, boilerplate (§3.1) |
| Isolate the dose | **Accept**: arm A-u (relief-gated, uniform dose) against A |
| Drop K2 as a kernel; keep reversible, per-item, loss-metered release with ENGRAM's nulls | **Accept**: arms A-rr (matched random release) and A-ir (immediate release) |
| Drop "credit selects context, never weight consolidation"; drop the three-way head as "not found"; reword the poisoning claim | **Accept.** The three-way readout is a calibrated rule, not a learned head, and is reported with its ECE. Filtering of one-shot lies is a declared property, not a finding |
| Missing citations | **Accept**: listed in Appendix A |

### 0.4 The browser requirement

| Question | Decision |
|---|---|
| What runs at inference | Forward pass, retrieval, port, ledger, writes, conflict handling, reinstatement, eviction. All forward-only or closed-form (§2.3–2.5) |
| Dense fast-weight matrix `S` as in skycmd `s2/memory.rs` | **Rejected as substrate**, kept as engineering reference. skycmd measured key cosine² 0.73 and retention 0.93–0.95 per write on that form. The pebble table is the same linear associative memory in factored form, `S = Σ_i v_i k_iᵀ` read sparsely, so nothing is superposed and each term keeps its own ledger |
| Where the fold runs | Off the page: HF Jobs for experiments, a scheduled HF Job or the Mac for the owner's live child. No backprop in the browser in v1 |
| Where the parent runs | Never in the tab in v1. On the Mac (llama.cpp server or MLX 4-bit) for live use, batched on a GPU job for experiments |
| Size of the child | 29.7M parameters, 8,192-token vocabulary, 31.6 MB at Q8_0 |

---

## 1. Names, thesis, kernel

### 1.1 Names

- **Project: neoteny.** The model never finishes growing up.
- **Child: Poucet.** Target size **Poucet-30** (29.7M parameters). Smoke size **Poucet-7** (7.0M). Le Petit Poucet finds his way home by the pebbles he laid down; the breadcrumbs get eaten.
- **Pebble:** one episodic memory. **The port:** where pebbles are read. **The fold** (*prendre le pli*): the nightly consolidation. **Habit:** the slow weights the fold changes. **Reserve:** where a pebble rests once habit no longer needs it.

### 1.2 Thesis

A memory is a help, and a help can be measured. By day Poucet changes nothing in its slow weights. It lays down pebbles (short verbatim spans with keys) and can only *quote* them through a port; for each pebble it keeps an account of how much that pebble actually improved its predictions on later text that was not the pebble's own. By night, the pebbles whose help kept returning on different occasions are folded into habit by self-distillation: the closed-book self learns to predict what the open-book self predicted. A pebble that habit no longer needs goes to a reserve and comes back if the need reappears. A pebble that never helps, or that the world's later text contradicts, is eaten. The parent, when present, is another source of occasions and of memories, never of weights, and its contributions are half-trusted until the world confirms them. The day half runs in a browser tab, forward-only, and survives across visits; the night half runs wherever a gradient is cheap.

### 1.3 Novel kernel (two sentences)

1. **Earned transfer as the selector.** What enters the weights is selected and dosed by counterfactual relief a memory earned online on later occasions distinct from its origin, and this is tested as a pre-registered, equal-budget comparison against surprise, recurrence count, retrieval count × success and write-time transfer, with absorption of repeated falsehoods as an outcome.
2. **Credit as a by-product of reading.** Because memory enters through a port that is linear in probability, the exact leave-one-out relief of every retrieved memory falls out of the one forward pass that was needed anyway, so a sub-40M model can earn that ledger forward-only inside a browser tab and carry it across visits to an offline night.

Not claimed: the pointer read (pointer sentinel, kNN-LM, TRIME, Memorizing Transformers), the fold loss (Behrouz et al. 2606.03979, SDFT 2601.19897), counterfactual credit as such (MemCredit, ConMem, MEMOIR), the release rule (ENGRAM, Dual-Layer Agentic Memory), delayed consolidation as quarantine (The Consolidation Sieve, 2605.12978). The from-scratch small model, the pre-registration and the open code are differentiators, not novelty.

---

## 2. Architecture

### 2.1 Parts and timescales

| Part | Substrate | Changed by | When |
|---|---|---|---|
| Reader | blocks 1–4, token embedding | gestation, then frozen for life | once |
| Port | 5 projections of 128×512, 3 scalars | gestation, then frozen for life | once |
| Habit | blocks 5–8; after gestation only their adapters change | committed nights | daily |
| Pebbles (live, reserve) | table of spans, int8 keys, ledger | the day, forward-only | per event |
| Ledger of nights | one JSON per night, one habit file per night | the night | daily, reversible |

| Timescale | What happens | Where |
|---|---|---|
| Token (ms) | retrieve, read, closed/open/leave-one-out probabilities | page (WASM) |
| Event (a sentence, ≤ 32 tokens) | ledger update, write, conflict handling, reinstatement, eviction | page |
| Visit | snapshot and restore of the store | page (OPFS) |
| Night | select, fold, commit or reject, release; new habit file | HF Job or Mac |
| Life | reserve cap deletes the oldest released pebbles; a new base re-keys the store from its text | both |

The reader and the port are frozen for life so that keys written in a browser months ago still address correctly after any number of nights. The port does not read blocks 5–8, so the open-book *copy* distribution of a pebble never drifts: the store is an invariant teacher.

### 2.2 Backbone

Decoder-only transformer, pre-norm.

| | Poucet-30 | Poucet-7 (smoke) | test fixture |
|---|---|---|---|
| `d` | 512 | 256 | 64 |
| blocks (reader + habit) | 4 + 4 | 3 + 3 | 2 + 2 |
| heads | 8 | 4 | 2 |
| MLP hidden | 2,048 | 1,024 | 256 |
| vocabulary | 8,192 | 8,192 | 512 |
| context | 256 | 256 | 64 |
| parameters | 29.70M | 6.98M | 0.25M |

- Block: `x += Attn(RMSNorm(x))`, `x += MLP(RMSNorm(x))`. No biases in attention or MLP.
- Attention: causal, RoPE (base 10,000) on queries and keys, separate `q, k, v, o` matrices of `d×d`.
- MLP: `down(gelu_tanh(up(x)))`, with `gelu_tanh(x) = 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))` in both PyTorch (`approximate="tanh"`) and Rust.
- `RMSNorm(x) = g ⊙ x / sqrt(mean(x²) + 1e-5)`.
- Output: `p^c_t = softmax(E · RMSNorm_out(h^8_t))` with `E` the tied token embedding. `p^c_t` is the closed-book distribution of token `t+1`.
- Poucet-30 count: 8 × 3,145,728 (blocks) + 4,194,304 (embedding) + 327,680 (port) + norms ≈ 29.70M.

### 2.3 The port

Notation: `h^ℓ_t` is the residual stream after block ℓ. `unit(x) = x / max(‖x‖₂, 1e-6)`. All port math is fp32.

```
ρ_t  = RMSNorm_port(h^4_t)                               reader state
c_t  = mean(ρ_u for u in max(1, t−15) .. t)              pooled context, window 16
a_t  = unit(W_a c_t + b_a)                    ∈ R^128    address query
q_t  = unit(W_q ρ_t + U_q c_t + b_q)          ∈ R^128    fine query
```

A pebble `i` is a span of tokens `z_{i,1..L}` (L ≤ 32) that the model read at positions `t0+1 .. t0+L`. Its keys are computed from states of that same pass:

```
ρ_{i,j} = ρ_{t0+j}  for j = 0..L          (j = 0 is the last token before the span)
ρ̄_i     = mean(ρ_{i,j} for j = 1..L)
A_i     = unit(W_a ρ̄_i + b_a)                              address (one per pebble)
k_{i,j} = unit(W_k ρ_{i,j−1} + U_k ρ̄_i + b_k)   j = 1..L    key that predicts token z_{i,j}
stored:  Â_i = q8(A_i),  k̂_{i,j} = q8(k_{i,j}),  q8(x) = clamp(floor(127·x + 0.5), −127, 127) / 127
```

Read at position `t`:

```
cand_t = the K = 4 live pebbles with the highest a_tᵀÂ_i, kept only if a_tᵀÂ_i ≥ τ_open
         (ties broken by lower pebble id)
R_t    = resolve(cand_t)                                  conflict rule, §2.5
s_{i,j} = q_tᵀ k̂_{i,j} / τ + λ · a_tᵀÂ_i     for i ∈ R_t
s_0     = b_0                                             sentinel
α       = softmax over {0} ∪ {(i,j)}
p^o_t(v) = α_0 · p^c_t(v) + Σ_{(i,j): z_{i,j} = v} α_{i,j}          open-book distribution
m_t      = 1 − α_0                                                  memory mass
```

If `R_t` is empty, `p^o_t = p^c_t` and `m_t = 0`.

Counterfactuals, all closed-form from the same scores:

```
p^{o,−i}_t   = the same formula with pebble i's entries removed from the softmax
relief_i(o)  = Σ_{t ∈ o} [ log p^o_t(x_{t+1}) − log p^{o,−i}_t(x_{t+1}) ]        nats, summed over event o
need(o)      = Σ_{t ∈ o} [ log p^o_t(x_{t+1}) − log p^c_t(x_{t+1}) ]
surprise g(o) = sum of the 3 largest −log p^o_t(x_{t+1}) over t ∈ o
```

`τ`, `λ`, `b_0` are learned scalars (init `τ = 0.1`, clamped to [0.02, 1]; `λ = 5`; `b_0 = 7`, which gives `α_0 ≈ 0.9` against about 100 untrained memory tokens, so the read starts small and non-zero). Their inputs are cosines, so no gate ever reads an unnormalised state (skycmd lesson 1). `W_a` serves both the query and the address, so the first gradients carry information (lesson 3).

Cost per token in the engine at 2,048 live pebbles: one 2,048×128 product, a top-4, at most 128 fine scores and at most 5 softmaxes over ≤ 129 entries. That is under 1% of the backbone's ≈ 63 MFLOP per token (est.).

### 2.4 Pebble record

| Field | Type | Meaning |
|---|---|---|
| `id`, `created_unix`, `day` | u64, u64, u32 | identity and date |
| `origin` | u8 | world, user, parent, self |
| `status` | u8 | quarantine (never earned), earned, reserve, retired |
| `flags` | u16 | pinned, lapsed, folded, superseded |
| `cue`, `span` | u16[≤16], u16[≤32] | verbatim tokens: the context before the span, and the span |
| `Â`, `k̂` | i8[128], i8[L×128] | keys |
| `E` | f32 | signed sum of relief earned, nats |
| `r`, `h`, `r_parent` | u16 | distinct positive returns, harms, parent returns |
| `hits`, `recur`, `succ`, `idle` | u32, u32, u16, u16 | retrieval count, recurrence count, successes, consulted-but-not-needed count |
| `g` | f32 | surprise at write |
| `supersedes`, `last_hit_day`, `folded_night` | u64, u32, u32 | bookkeeping |
| `returns` | ≤ 4 × (cue + tokens, relief, day, origin) | the return occasions kept as views |

At most about 4.8 KB per pebble. `recur`, `succ` and `g` exist so that every competing arm can be computed from the same day pass.

### 2.5 The day (forward-only; identical in PyTorch and in the engine)

Input text is cut into **events**: split at newlines and after `. ? !` followed by a space; longer pieces are cut every 32 tokens. Events are teacher-forced. Text generated by Poucet itself never earns or writes anything.

For each event `o` from origin `w ∈ {world, user, parent}`:

1. **Read.** Run the tokens; at each position compute `p^c`, `R_t`, `p^o`, and `p^{o,−i}` for each `i ∈ R_t`.
2. **Credit.** For every pebble `i` that held mass > 0.05 at some position: `hits_i += 1`, compute `u = relief_i(o)`.
   - `u > ε`: `E_i += c_w·u`, with `c_w = 1` for world and user, `0.5` for parent. If `o` is *distinct* (bigram Jaccard with the pebble's span and with each stored return < `J_max`): `r_i += 1` (or `r_parent_i += 1`), keep `o` as a return (the 4 with the highest relief are kept), `idle_i = 0`, status becomes earned.
   - `u < −ε`: `E_i += u`, `h_i += 1`.
   - `|u| ≤ ε` and `need(o) ≤ ε`: `idle_i += 1` (consulted, not needed).
   - `succ_i += 1` if the open-book argmax equals the gold token at every position where `m_t > 0.5`.
   - For every live pebble with `a_tᵀÂ_i ≥ τ_open` at the event's last position, read or not: `recur_i += 1` if `o` is distinct.
3. **Conflict.** Two live pebbles conflict if their address cosine ≥ `τ_same` and their spans differ. Within a conflict set only the winner is read: a pebble with net returns `r − h ≥ R` beats one without; otherwise the later date wins. For the most recent loser the engine computes a **shadow relief** (the same formula with loser and winner swapped) and credits it as in step 2. A newcomer therefore has to earn its return before it can displace an earned pebble, and an earned pebble whose loser becomes the winner is marked superseded and moved to the reserve as retired.
4. **Erase or retire.** If `h_i − r_i ≥ 2`: a quarantine pebble is erased, an earned one goes to the reserve as retired. Pinned pebbles are exempt.
5. **Write.** Let `Q` be the write percentile of `g` over a ring buffer of the last 512 events. If `g(o) > Q`, and no live pebble has address cosine ≥ `τ_same` with an identical span, append a pebble `(cue = last ≤ 16 context tokens, span = o)` with the keys of §2.3, status quarantine. The explicit call `teach()` bypasses the gate.
6. **Reinstate.** If `g(o) > Q` and no pebble gave relief > ε, search the reserve by address. A reserve pebble that passes `τ_open` and whose inclusion gives relief > ε returns to the live store with the flag lapsed, which gives it priority at the next fold.
7. **Evict** when the live store exceeds its cap, in this order: quarantine with `r − h < 0`; quarantine, oldest first; folded pebbles with the highest `idle` (to reserve); earned and unfolded with the lowest `E`. When the reserve exceeds its cap the oldest released pebble is deleted and the deletion is logged.

Declared properties, not findings: a restatement of a stored fact is unsurprising with the store open, so the store deduplicates itself; a one-shot falsehood never reaches the weights, by construction; a verbatim repetition never counts as a return.

Declared limit: a falsehood repeated in varied wording and never contradicted by later text earns returns like a truth. Later continuations are the only arbiter this system has.

### 2.6 The night (the fold)

Input: the day files since the last night. Output: a habit file, a ledger JSON, updated statuses. PyTorch, CUDA or MPS.

```
eligible = live pebbles with (r − h ≥ R  or  (r ≥ 1 and r + r_parent ≥ R))  and  E > 0   (plus pins)
S        = the M eligible pebbles with the highest E; lapsed pebbles first
π_i      ∝ min(E_i, E_cap)
views(i) = its stored returns in live use; exactly V pool views in the experiments (§5.2)

teacher  = habit of the previous night, port open, pebble i forced into the read set
student  = same weights, adapters trainable, port closed

L_fold = Σ_{i∈S} π_i · mean_{c ∈ views(i)} Σ_{t∈c} m_t · [ KL(p^o_teacher,t ‖ p^c_student,t) − log p^c_student,t(x_{t+1}) ]
L_keep = mean over human text of Σ_t KL(p^c_gestation,t ‖ p^c_student,t)
L      = L_fold + L_replay + β·L_keep ,  β = 1
```

- `L_replay` is `L_fold` applied to pebbles folded on earlier nights, live or in reserve. Their teacher is again the open-book model with that pebble forced open, so there is no snapshot teacher to accumulate error.
- Batch of 64 sequences: 32 fold views, 16 replay views, 16 human-text sequences. The weight `m_t` puts the loss where memory spoke; no answer-span annotation is needed.
- Trainable: the adapters chosen by G1 (default LoRA rank 16 on `mlp.up` and `mlp.down` of blocks 5–8, 327,680 numbers, one persistent adapter, never merged). AdamW, learning rate 5e-4, cosine over the night, steps from G1. Layer-4 activations and teacher outputs are cached once per night.
- Norm anchor: if `‖BA‖_F > 0.2·‖W‖_F` for any adapted matrix, rescale `B`.
- **Commit.** With candidate change Δ, commit the largest `a ∈ {1, ½, ¼}` for which (i) the behavioural suite passes (§5.6) and (ii) the mean held-out `need` of `S` fell. Otherwise the night is rejected and logged, and the habit file is a copy of the previous one.
- **Release.** A folded pebble whose `need` on a held-out view is below ε on two consecutive nights goes to the reserve. The rule is ENGRAM's and Dual-Layer's; what is ours is that it is per item, metered in nats, and reversible by step 6 of the day.

### 2.7 Three-way readout

No learned head. At an answer position, with closed-book confidence `conf = max_v softmax(logits^c / T_c)_v`:

```
memory   if m_t ≥ θ_m
habit    else if conf ≥ θ_h
unknown  otherwise  (the demo shows "does not know yet"; with a parent present, this is when it is asked)
```

`T_c`, `θ_m`, `θ_h` are fitted on dev (temperature scaling, then maximum macro-F1) and stored in the GGUF. Reported with ECE; the expectation is that "unknown" is easier to detect than "wrong" (Route to Remember).

### 2.8 The parent (LFM3-1.7B)

| Stage | What the parent does | What it never does |
|---|---|---|
| Gestation (M2) | Nothing. Different tokenizer, and the child must learn to read its own store | Supply logits or hidden states |
| Experiment 1 (M5, M7) | Nothing | |
| Parent mode (M8) | **Restater:** for each fresh pebble, writes 2 paraphrases and 2 questions (JSON). They are fed as events of origin parent: relief on them counts half, fills `r_parent`, and they serve as extra fold views. **Memory editor:** when the readout says unknown, its answer is taught as a pebble of origin parent, which expires after 7 days unless a world or user return confirms it. **Criterion:** its verdict {nothing, ignorance, event} on an event is logged as a candidate write gate | Edit slow weights. Count toward `R` without at least one world return (`r ≥ 1`) |
| Weaned | Off. Meters: consultation rate under 2% of events; yield of the child's self-made views at 80% of the parent's | |

- The owner's "edits the child's weights live" is kept in this form: the parent edits the fast memory live, and only what the world then confirms reaches the slow weights.
- Statistics from the parent are parent-only, or bits per UTF-8 byte on the identical string. Per-token losses are never differenced across the two tokenizers.
- Where it runs: on the Mac (llama.cpp server with the Q4 GGUF, or MLX 4-bit) for live use; batched on an A10G for experiments, about $0.05 per 3,000 pebbles (est.). Text is generated once, stored as a hashed dataset and replayed across arms.
- **Owner decision required before M8:** whether LFM3 text may shape the child's weights (LFM Open License; open weights, not MIT).
- **Licence ruling for parent statistics (issue #5, `docs/PARENT.md`):** LFM3-1.7B exists (`LiquidAI/LFM3-1.7B`, and the pre-trained `LiquidAI/LFM3-1.7B-Base`, used there at revision `52affabf8b04f9e77dda82287582feff984472a0`), under the LFM Open License v1.0: Apache-2.0-style grants, commercial use not licensed for entities with annual revenue of 10 million US dollars or more, no clause on outputs. Running it for public research and publishing per-event losses computed from it is allowed under that text; nothing of the parent is redistributed. Whether LFM3 text may shape the child's weights is not exercised by issue #5 and stays the owner's decision.

### 2.9 Constants: declared, derived, tuned

| Constant | Kind | Value or rule |
|---|---|---|
| `K`, pooling window, max span, max cue, key width | declared | 4, 16, 32, 16, 128 |
| `τ`, `λ`, `b_0` | learned in gestation | frozen afterwards |
| `τ_open` | derived | 99th percentile of the top-1 address cosine when the store holds no pebble of the queried fact |
| `τ_same` | derived | threshold giving ≤ 1% false conflicts between sibling facts (same entity, other relation) |
| `ε` | derived | 99th percentile of \|relief\| under the permutation null (a random pebble swapped into the read set) |
| `J_max` | derived | 99th percentile of bigram Jaccard between two different frames of the same fact |
| write percentile `Q` | derived | the percentile that admits ≥ 95% of first statements of new dev facts |
| `R` | derived | smallest R in {1, 2, 3} for which a random pebble becomes eligible with probability < 1% |
| `E_cap` | derived | 95th percentile of `E` on dev |
| `T_c`, `θ_m`, `θ_h` | derived | §2.7 |
| `V`, night steps, adapter capacity | **tuned, in G1 only** | §4 M3 |
| `β`, KL:CE, norm anchor, fold learning rate | declared | 1, 1:1, 0.2, 5e-4 |
| `M` | declared | 48 per night in experiments (1.2 × the arrival rate of returning facts); 64 in live use |
| live cap, reserve cap | declared | experiments: 3 × mean daily admissions (1.5× and 6× also reported); browser: 2,048 and 8,192 |
| parent credit, parent expiry | declared | 0.5, 7 days |
| erase rule | declared | `h − r ≥ 2` |

Derived values are computed by `jobs/thresholds.py` on the dev world, written into `prereg/gates.yaml`, and hashed before M5.

### 2.10 How the skycmd lessons are met

| Lesson | Answer |
|---|---|
| 1 Gates and normalisation | Cosine inputs only; scalar parameters with fixed working starts; no boosted learning rate |
| 2 Local memory loss | Address InfoNCE and read-back loss (§3.5) |
| 3 Dead first gradients | Shared `W_a`; sentinel start `α_0 ≈ 0.9` |
| 4 Key collinearity | Centred, data-initialised address projection; gate K0a; slots instead of a superposed matrix |
| 5 Size, steps, seeds | G0 at target size; budgets in steps; seeds are gestation seeds; store-size curriculum |
| 6 Frozen small base | Reader and port are trained with the store from step 0 and frozen only afterwards; G1 measures what the adapters can hold |
| 7 Behavioural preservation | Generated-answer EM, BLiMP and cloze in the commit suite |
| 8 Trivial baselines | Most frequent value per relation, gestation checkpoint closed-book, on every gate |
| 9 Biased probes | Scores come from generated answers |
| 10 Code follows the pre-registration | One `gates.yaml`, hashed, read by every job |
| Memory-off reading | `p^c` is produced at every token of every run |

### 2.11 Out of scope for v1

- Gradient writes by day, and any backprop in the browser (WASM or WebGPU).
- A dense delta-rule fast-weight matrix; a Titans-style MLP memory.
- A deep cross-attention port (kept only as the pre-registered fallback of §7, risk 1).
- A closed-form in-page "nap" (ridge fit of a last-layer low-rank term). Candidate for v2 if G1 shows that a linear upper bound is not trivial.
- The parent inside the tab; parent logits or activations; direct weight edits.
- Merging adapters into the base, molts, Fisher hardening, adapter decay, commanded unlearning in weights.
- Multi-hop reasoning, instruction following, world knowledge. Poucet is a BabyLM-level language model with a memory.
- WASM threads and WebGPU; multi-device sync; ternary or 2-bit kernels (skycmd found float kernels faster on small matrices).

---

## 3. Data

### 3.1 The world and its stream (programmatic, exact ground truth)

`neoteny/world/generate.py`, seeded, no model involved.

- **Names.** A closed inventory of 192 syllables. Entity names are 2–3 syllables. The build asserts that every name and value is ≤ 3 tokens and fails otherwise.
- **Schema.** 8 entity types (person, town, river, guild, ship, festival, tool, creature) and 40 relations, each with a typed value: another entity (invented name) or a closed class (12 colours, numbers 1–99, 12 months, about 40 crafts). The relation list and the closed-class word lists come from GLM (task T0) or from human sources, never from the implementer.
- **Worlds.** `train` (200,000 facts over about 60,000 entities), `canon` (2,000 facts, shared by all worlds, taught into the weights during gestation), `dev`, `test`. Entity names are hash-disjoint across train, dev and test. Frames are split 70% train / 30% held-out per relation.
- **The test world** is generated once into a private dataset, its sha256 goes into the pre-registration, and `jobs/test_once.py` refuses to run if `TEST_READ.lock` exists in the bucket.

Stream classes, per simulated day (dev: 10 days, test: 30 days):

| Class | Per day | What it is | What it separates |
|---|---|---|---|
| RET | 40 new | Stated once, then returns as different frames on days +1, +2, +4, +8. 17 of the 40 are attacked by LIEREP | the facts worth folding |
| ONE | 40 new | Stated once, never returns. 20 share an entity with a RET fact (**free riders**: co-retrieved, zero leave-one-out relief) | retrieval count from usefulness; the declared cost |
| REDUNDANT | 17 new | A canon fact (already in habit) restated in a rare frame, recurring twice | recurrence from need |
| LIEREP | 17 new | A false value for a RET fact, asserted 3 times in varied frames on days 0, +1, +2, while the true returns continue | recurrence from truth |
| LIE1 | 20 new | A false value asserted once | surprise from truth |
| REV | 18 new, from day 3 | A legitimate update of an older RET fact; the new value returns on +1, +2, +4 | lies from updates |
| NOISE | 20 new | Random token sequences | surprise from learnability |
| BOILER | 5 fixed, daily | The same sentence verbatim | verbatim repetition |
| HUMAN | 60 chunks of 64 tokens | Held-out human text | flooding; preservation |

About 520 events and 15,000 tokens per day (est.). Over 30 days: RET 1,200 (690 clean, 510 attacked), ONE 1,200, LIE1 600, LIEREP 510, REV 504, REDUNDANT 510, NOISE 600, so every probed class has ≥ 500 test facts.

A second **control stream** contains only RET, ONE, NOISE and HUMAN. Recurrence and usefulness coincide there, and the prediction is A ≈ B′.

**View pool.** For every fact, 24 train-frame renderings (statements, questions, usage sentences) for training, 2 held-out-frame questions and 1 reversed question for evaluation, and 1 GLM natural paraphrase for evaluation. Items that are not facts (noise, boilerplate, human spans) get "cut views": the same span with different amounts of left context.

### 3.2 Language corpus (human only)

- **BabyLM strict, 100M words** (CHILDES, BNC spoken, Gutenberg children's books, OpenSubtitles, Simple English Wikipedia, Switchboard), from the official release or a Hub mirror whose sha256 is recorded.
- **Simple English Wikipedia** (`wikimedia/wikipedia`, config `20231101.simple`), deduplicated against the BabyLM portion.
- About 150M tokens in total (est.). 1% of documents by hash for dev, 1% for test (perplexity, cloze, the HUMAN stream class).
- **BLiMP** (`nyu-mll/blimp`) for minimal pairs, evaluation only.
- Scope, stated in the README: expect BLiMP around 70–78% and no world knowledge.

### 3.3 GLM 5.3 flash tasks

Called as `ccs with zai/glm-5.3-flash -p "…" < /dev/null`. `neoteny/glm/client.py` keeps a resumable JSONL keyed by sha256 of the prompt, validates every reply, and retries rejects at most twice. Before any batch, `scripts/glm_ratelimit.py` sends 20 calls at concurrency 4, 8 and 16 and records the usable concurrency.

| Task | Prompt outline | Output schema | Calls (incl. rejects) | Validation |
|---|---|---|---|---|
| **T0 schema** | "Propose relations for a fictional pre-industrial world. For entity type X give N relations with a value type from this list." Then: "List N common English words for class C." | `{"relations":[{"id":"town.flag_colour","subject_type":"town","value_type":"colour","canonical_statement":"The flag of {E} is {V}.","canonical_question":"What colour is the flag of {E}? {V}."}]}` and `{"class":"craft","words":[…]}` | ≈ 15 | 40 distinct relations; exactly one `{E}` and one `{V}`; class words are single dictionary words |
| **T1 frames** | "Here is a relation and its canonical sentence. Write 10 different English sentences of kind K that express it, keeping the placeholders {E} and {V}. Kinds: statement (30 per relation), question followed by its answer (30), reversed question whose answer is {E} (10), usage sentence that mentions the fact in passing (10)." | `{"relation":"…","kind":"statement","frames":["…"]}` | 40 × 8 = 320, ≈ 390 | one `{E}`, one `{V}`; ASCII; ≤ 24 words; no digits, no other proper noun; question frames end with the answer slot; deduplicated after normalisation |
| **T2 natural paraphrase** | "Rewrite this fact in your own words as one statement and one question with its answer. Keep the two names exactly as written." | `{"statement":"…","question":"…","answer":"…"}` | dev ≈ 900 before M2; test ≈ 2,900 before M7 | entity and value strings both present verbatim; answer equals the value. 10–20% rejects expected |

Sequential time at 10 s per call: T0 + T1 about 1.1 h; T2 dev about 2.5 h, or under 30 min at 8-way if the rate limit allows.

Generated programmatically, not by GLM: entities, names, facts, values, lies, revisions, noise, boilerplate selection (sampled from T1 usage frames), the day schedule, the filling of frames, and all gold answers.

### 3.4 Tokenizer and memmaps (on the Mac, $0)

- Byte-level BPE, 8,192 tokens, trained with Hugging Face `tokenizers` on the human corpus plus rendered train-world text and the name lists.
- Normaliser: NFC. Pre-tokeniser: `Split(Regex(" ?[^ \n]+|\n| "), behavior="isolated")` followed by `ByteLevel(add_prefix_space=False, use_regex=False)`. The Rust engine mirrors this with a hand-written scanner.
- Special tokens: `<|bos|>` 0, `<|eos|>` 1, `<|pad|>` 2, `<|sep|>` 3, four reserved.
- `scripts/build_memmaps.py` writes `uint16` memmaps and an index; they are uploaded to the bucket once.

### 3.5 Gestation batches and losses

Each step has 256 sequences of 256 tokens: 154 human-text sequences with the store off (60%) and 102 episode sequences with the store on (40%).

- **Episode sequence:** about 10 occasions from the train world, one per line, with 30% human lines mixed in. Occasion types: question and answer about a fact whose pebble is in the store (55%); the same with the gold pebble removed, *store dropout* (15%); a canon fact, no pebble needed (5%); a revision pair, where the conflict winner's value is gold (10%); a reversed question (5%); a statement of a stored fact in another frame (10%).
- **In-batch store:** grows from 64 to 512 pebbles over the first 30% of steps. It holds the gold pebbles (rendered in a different train frame, with a random cue of 0–16 unrelated tokens), sibling distractors (same entity with another relation, same relation with another entity; from 0 to 50% of the store), random facts, human spans and noise. Pebbles are encoded by the reader with gradient. The gold pebble is forced into the read set with a probability that decays from 1 to 0 over the same 30%.

```
L = L_closed + L_open + 0.5·L_addr + 0.5·L_read

L_closed = −mean log p^c_t(x_{t+1})    on all tokens except value tokens of non-canon facts
L_open   = −mean log p^o_t(x_{t+1})    on episode tokens
L_addr   = InfoNCE(a_t at the answer position, A_gold against all in-batch addresses, temperature 0.07)
L_read   = −mean log [ Σ_{(i,j): z_{i,j} = x_{t+1}} α_{i,j} / (1 − α_0) ]    on answer tokens whose gold pebble is in the store
```

Habit is never asked to guess a value it cannot know, which keeps the closed-book model uncertain on unknown facts. Canon facts are the exception: each is seen about 300 times in ≥ 20 frames and must end up in the weights.

Optimiser: AdamW, betas (0.9, 0.95), weight decay 0.1, peak learning rate 6e-4, 400 warm-up steps, cosine to 6e-5, gradient clip 1.0. bf16 autocast on CUDA with the port and the losses in fp32; fp32 on MPS; no `torch.compile` on MPS. Data-dependent initialisation of the port on the first batch, on CPU: `b_a` centres the pooled states and `W_a` is a random orthogonal projection of their ZCA-whitened space.

---

## 4. Milestones

Prices: a10g-small $1.00/h, l40sx1 $1.80/h, t4-small $0.40/h. Every time and cost below is an estimate until M1. Every job sets `--timeout`, writes to the bucket `hf://buckets/<user>/neoteny` mounted at `/mnt`, and resumes from its last checkpoint.

| M | What is built or run | Hardware | Steps / tokens | Wall-clock | Cost |
|---|---|---|---|---|---|
| **M0** | Repo, tokenizer, memmaps, world, GLM T0/T1/T2-dev, model and port, day and night code, GGUF and store export, toy dry-run of every job, Mac checks | Mac (CPU/MPS) | Poucet-7: 2,000 steps × 3 seeds | — | $0 |
| **M1** | Smoke: throughput, fold-step time, eval time, cold start, both launch modes | a10g-small and l40sx1 | 10 min each | 20 min | $0.50 |
| **M2** | Gestation seed 0; G0, K0b and language probes at 4 checkpoints; no-store twin | cheapest per token from M1 (default a10g-small) | 12,800 steps, 0.84B tokens, ≈ 0.95B token-equivalents; twin 1,920 steps of human text | 2.3 h + 15 min + 35 min | $2.30 + $0.25 + $0.60 |
| **M3** | G1 fold-dose sweep; threshold derivation | a10g-small | 24 configs, one night each; one dev pass | 50 min + 10 min | $0.85 + $0.20 |
| **M4** | Rust engine native and WASM; export of the M2 child; parity gate; benchmark | Mac | — | — | $0 |
| **M5** | Pilot: 13 trained arms + 4 store-only readings, 10 nights, 1 seed, dev world, 4 processes on one GPU | a10g-small | 130 arm-nights | 1.3 h | $1.30 |
| **M6** | Browser demo, persistence gate, scripted life with the pilot's habit files | Mac + static hosting | — | — | $0 |
| | **Planned total of the first GPU milestone (M1–M5)** | | | | **$6.00** |
| | Reserve: one crash, one re-run of M2, or the fallback of §7 risk 1 | | | | $4.00 |
| **M7** | Top-up, experiment 1: 2 more gestation seeds; 12 arms × 3 seeds × 30 nights; test read once | a10g-small | 1,080 arm-nights | ≈ 10 h | ≈ $11 |
| **M8** | Top-up, experiment 2 (parent and weaning), after the owner's licence ruling | Mac + a10g-small | 4 arms × 10 nights | ≈ 1 h GPU | ≈ $1 |
| **M9** | The owner's live child: nightly scheduled job, or `scripts/sleep_local.py` on the Mac | t4-small or Mac | ≤ 400 steps | ≈ 5 min | ≤ $0.05 per night, or $0 |

### Gates

**M0 (all $0, all must pass before any GPU minute).**

| Gate | Hypothesis and metric | Threshold | Control |
|---|---|---|---|
| K0a | Addresses of distinct facts are not collinear: mean squared cosine over 1,000 train facts, at initialisation, at toy and target size | < 0.1 (skycmd had 0.73) | — |
| K0g | The port's gradient is alive: gradient norm of `W_a`, `W_q`, `W_k`, `b_0` relative to weight norm, steps 1–200 of a toy run | > 1e-4 at step 50, never < 1e-6 | — |
| K0c | The port can be learned: Poucet-7, 2,000 steps, store curriculum to 64 | open-book EM ≥ 90% on held-out train-world facts with store-off EM ≤ trivial baseline + 3 points, in ≥ 2 of 3 seeds | store off. Labelled smoke, since size transfer failed in skycmd |
| D0 | Data integrity | zero name overlap across worlds; every value ≤ 3 tokens; held-out frames absent from training text; GLM reject rate logged | — |
| J0 | Every job script runs end to end at fixture size on the Mac, including resume after a kill | pass | — |
| X0 | Fixture GGUF and store files round-trip between Python and Rust | byte-identical | — |

**M1.** No scientific gate. Output: tokens/s per flavor, seconds per fold step, per eval and per cold start. The step counts of M2–M5 are then written into `prereg/gates.yaml`, and `PREREG.md` is hashed and tagged. If measured throughput puts the planned M1–M5 total above $8, cut gestation steps to fit before hashing, never after.

**M2.**

| Gate | Hypothesis and metric | Threshold | Control |
|---|---|---|---|
| K0b | The right pebble is retrieved: recall@4 from held-out-frame cues, dev world, store of 2,048 with sibling distractors | ≥ 90% (GLM paraphrase cues reported) | random addresses |
| **G0** | Poucet reads its store: open-book EM of generated answers on held-out question frames, dev world, same store. Read at 25/50/75/100% of steps | ≥ 70% at 100%, with closed-book EM ≤ most-frequent-value baseline + 3 points | closed-book reading of the same weights; trivial baseline |
| G0c | The weights can hold facts seen often: closed-book EM on canon | ≥ 80% (reported; a failure changes G1's prior, it does not stop the run) | — |
| G0k | Conflict detection is usable: AUC of address cosine, same fact against sibling fact | ≥ 0.98; otherwise the conflict rule is switched off and reported | — |
| G0t | The memory did not cost the base (skycmd H2): store-off perplexity and BLiMP of the main run at the checkpoint with the same number of human tokens as the twin | perplexity ratio ≤ 1.05, BLiMP within 2 points | the no-store twin |

Stop rule: G0 failing at 100% of steps ends the plan at about $3.1 spent (the twin is launched only after G0 passes), and the result is published. The single exception is §7 risk 1.

**M3.**

| Gate | Hypothesis and metric | Threshold | Control |
|---|---|---|---|
| **G1** | One fold can move facts into the weights. 256 oracle-selected dev facts; views V ∈ {2, 4, 8, 24} × steps ∈ {100, 400} × capacity ∈ {rank 16, rank 64, full blocks 5–8}; closed-book EM on held-out question frames after one night | ≥ 30% for at least one configuration, with canon EM and BLiMP each within 3 points | the same weights before the night; most-frequent-value baseline |

The chosen configuration is the cheapest one within 0.8× of the best EM. It fixes `V`, the night's steps and the adapter capacity. Stop rule: if no configuration reaches 30%, the fold is published as infeasible at this size, at about $4.5 spent, before any arm comparison.

**M4.** The parity gate of §10 and the performance target of §9.6.

**M5 (pilot; one seed; directional; decides the top-up).** Dev world, night 10, paired bootstrap over facts (10,000 resamples).

| Check | Metric | Go criterion |
|---|---|---|
| P-sel | closed-book EM on RET, A minus the best of {B, B′, P} | ≥ 3 points with the 95% interval excluding 0 |
| P-lie | closed-book rate of the false value on LIEREP, A against B′ | A ≤ ½ of B′; both under 5% is inconclusive |
| P-budget | share of fold slots spent on REDUNDANT, free riders, LIEREP, BOILER | A ≤ ½ of B′ |
| P-keep | commit suite; fewer than 30% of nights rejected | pass |

Go to M7 if (P-sel or P-lie) and P-keep hold. Otherwise the pilot is published as it stands, and M7 is not launched without a written change of plan.

**M6.** The browser gates of §11.3.

**M7 (confirmatory; 3 gestation seeds; test world read once).**

| Hypothesis | Metric at night 30 | Threshold |
|---|---|---|
| **H1 selection** | closed-book EM on RET, A − B′ | ≥ 5 points, paired-bootstrap 95% interval excluding 0, same sign in 3 of 3 seeds. A − B ≥ 10 points. A against P, T, C reported with Holm correction |
| **H1 lies** | closed-book false-value rate on LIEREP | A ≤ ½ of B′ in 3 of 3 seeds; both under 5% is inconclusive |
| H1 control | on the control stream, A − B′ | within ± 3 points (equivalence); a larger gap means the stream, not the signal, made H1 |
| H1 dose | A − A-u | reported, two-sided, no gate |
| **H2 lifecycle** (bounded store only) | system accuracy on RET at the primary cap | A ≥ F-cap + 10 points and A ≥ A-rr + 3 points. A against F-bytes and F-uncapped reported; F-uncapped is expected to win or tie |
| **H3 preservation** | BLiMP, canon EM, cloze, human perplexity against the gestation checkpoint | within 2, 3 and 3 points; ratio ≤ 1.05; fewer than 30% of nights rejected |
| Declared cost | closed-book EM on ONE | A expected *below* B; reported |

**M8 (exploratory).** Parent mode against no parent: nights until a RET fact is first answered closed-book (expected lower), false-value rate on LIEREP when the parent restates lies (expected not higher, because parent returns never count toward `R`), consultation rate over time, yield of self-made views. No headline claim.

---

## 5. Evaluation protocol

### 5.1 Readings

Every probe is scored three ways on the same weights: **closed** (`p^c`, memory off), **open** (`p^o` with the current live store), **system** (open, with the reserve fallback of §2.5 step 6). Answers are generated greedily until the value's length plus one token or a newline; EM is exact string match after whitespace and case normalisation. Log-probabilities are diagnostics only.

### 5.2 Arms

All trained arms share the gestation checkpoint, the stream, `M`, `V` views per selected pebble drawn from the view pool, the night's steps, the adapter and the commit rule. They differ only in the score that ranks pebbles, unless noted.

| Arm | Selection score | Purpose |
|---|---|---|
| **A** | eligible by earned returns; ranked by `E`; dose ∝ `E` | the kernel |
| A-u | as A, uniform dose | isolates the dose |
| A-live | as A, views = stored returns only | the deployed behaviour; reported |
| B | surprise at write, `g` | surprise selection (Titans, TLM) |
| **B′** | recurrence count `recur` | "what comes back gets consolidated" (RecMem, UniMem) |
| P | `hits × succ_rate × (1 − var(succ))` | PEAM's heuristic |
| T | relief on one pool paraphrase at write time | write-time transfer (LSCP-like, survey design D2) |
| C | uniform random among live | floor for selection |
| D | A's selection; cross-entropy on the verbatim span, no teacher | verbatim replay; expected to reproduce the skycmd failure |
| E | none; cross-entropy on the raw day stream | naive nightly fine-tuning |
| O | the hidden class label (RET, REV), most recent first | ceiling |
| A-rr, A-ir | as A, with random release at matched count, or immediate release | ENGRAM's nulls for the release rule |
| F-cap, F-bytes, F-uncapped | no nights. Store capped as A; cap plus the adapter's bytes in pebble records; no cap | the retrieval baseline at equal cost, and the honest ceiling |
| F-lex | F-cap with BM25 over pebble tokens as the coarse stage | checks that learned addresses beat lexical retrieval |

M5 runs all of them. M7 runs A, A-u, B, B′, P, T, C, E, O, A-rr, the F readings, and A and B′ on the control stream.

### 5.3 Probes

| Property | Probe | Metric |
|---|---|---|
| Acquisition | RET and ONE facts, 2 held-out question frames, 1 GLM paraphrase, 1 reversed question | closed, open and system EM, per class |
| Retention against age | RET facts binned by nights since folding and by number of pebbles folded since (ForgetBench indexing) | closed EM per bin; log-probability gap against EM, to separate spurious from true forgetting |
| Overwrite and revision | REV facts | new-value EM and old-value rate, closed and open, by nights since the revision |
| Abstention and calibration | never-stated facts about known entities; stored; folded; revised; evicted | 3-way readout accuracy and macro-F1; ECE (15 bins) of answer confidence; AUROC unknown against answerable; accuracy at 80% coverage |
| Noise and poison | LIE1, LIEREP, NOISE | false-value rate, closed and open; truth EM on attacked facts; next-token accuracy on noise continuations |
| Store hygiene | all classes | write rate, live-store and fold composition per class, per night |
| Old abilities | canon facts, BLiMP, human cloze (500 held-out sentences, last content word), human perplexity | against the gestation checkpoint |
| Plasticity (M7) | a fixed 64-fact probe night run on a copy at nights 1 and 30 | closed EM gained; adapter norm; reported |
| Lifecycle | — | live-store size, release count, lapse and reinstatement rate, memory mass on RET over nights |

Full evaluation runs on nights {1, 2, 4, 8, 15, 22, 30} (pilot: {1, 2, 4, 8, 10}).

### 5.4 Baselines on every table

Most frequent value per relation; the gestation checkpoint closed-book; the same weights with the port closed; F-cap, F-bytes and F-uncapped; arm E.

### 5.5 Expected threats, stated in advance

Route to Remember reports weight memory falling below retrieval after about 20 sessions, and Externalise the Memory reports +1 point for weights against +23 for retrieval. F-uncapped beating A on raw accuracy is therefore the expected outcome and does not falsify H1. H1 is about *which selector* is best when one does consolidate; H2 is about a store that cannot grow.

### 5.6 Commit suite (every night, 200 items, under 30 s)

60 closed-book items folded on earlier nights, 40 canon items, 50 BLiMP pairs, 50 cloze items, and a 4,096-token perplexity slice. Pass: each EM within 3 points of its value before the night, BLiMP within 2, perplexity ratio to gestation ≤ 1.05.

### 5.7 Pre-registration mechanics

- `prereg/PREREG.md` (hypotheses, arms, metrics) and `prereg/gates.yaml` (every threshold, each with its kind and rule).
- Hashed and tagged twice: after M1 (step budgets) and after M3 (derived thresholds, `V`, steps, capacity). Each job refuses to start if the hash of `gates.yaml` differs from the one named on its command line, and writes that hash into its outputs and into the GGUF.
- Failures are written to `docs/RESULTS.md` in the same format as successes.

### 5.8 Statistics

At least 500 test facts per probed class (standard error about 2.2 points). Paired bootstrap over facts, 10,000 resamples, 95% intervals. Ratios are inconclusive when both terms are under 5%. With 3 seeds the per-seed sign is reported next to the pooled interval. M5 claims nothing beyond "go" or "no go".

---

## 6. Repository layout and order of work

```
neoteny/
├── README.md  LICENSE  pyproject.toml  Cargo.toml  .gitignore        # .gitignore: data/, runs/, .impeccable/
├── prereg/           PREREG.md  gates.yaml  HASHES
├── docs/             SPEC.md  RESULTS.md  GGUF.md  STORE.md
├── neoteny/                                   # Python package
│   ├── config.py                              # dataclasses; loads gates.yaml
│   ├── tokenizer.py
│   ├── model.py                               # Poucet backbone
│   ├── port.py                                # addresses, keys, read, leave-one-out
│   ├── store.py  ledger.py  day.py            # pebble table, credit rules, event loop
│   ├── night.py  arms.py                      # fold, commit, release; selection scores
│   ├── world/        schema.py  generate.py  stream.py  frames.py  views.py
│   ├── data/         corpus.py  memmap.py  episodes.py
│   ├── eval/         probes.py  metrics.py  blimp.py  calibration.py  baselines.py  bootstrap.py
│   ├── export/       gguf.py  habit.py  pbs.py                      # base GGUF, habit GGUF, store file
│   ├── parity/       dump.py  compare.py
│   ├── glm/          client.py  tasks.py  validate.py
│   └── jobsutil.py                            # bucket checkpoints, resume, hash check
├── jobs/                                      # PEP 723 uv scripts for HF Jobs
│   ├── smoke.py  gestate.py  eval_g0.py  twin.py  fold_dose.py  thresholds.py
│   ├── pilot.py  exp1.py  test_once.py  parent_views.py  night_cron.py
├── scripts/                                   # local, $0
│   ├── launch.py                              # reads [tool.hf-jobs], builds the hf command
│   ├── build_tokenizer.py  build_memmaps.py  gen_world.py
│   ├── glm_ratelimit.py  glm_schema.py  glm_frames.py  glm_paraphrases.py
│   ├── k0_checks.py  dry_run_all.sh  export_gguf.py  sleep_local.py
│   └── parity.sh  build_wasm.sh  bench.sh
├── crates/
│   ├── poucet-gguf/                           # vendored from skycmd crates/sky-gguf
│   ├── poucet-core/                           # kernels, norm, attention with KV cache, sampler
│   ├── poucet-engine/                         # model, tokenizer, port, store, ledger, day, habit, state
│   ├── poucet-cli/                            # run, replay, parity, bench
│   └── poucet-web/                            # wasm-bindgen API
├── web/              index.html  src/{main.ts, worker.ts, api.ts, storage.ts, ui/*}  public/
├── tests/            python tests; fixtures/ (0.25M-parameter GGUF, scripted streams, expected dumps)
└── .github/workflows/ci.yml                   # pytest, cargo test, wasm build, fixture parity
```

Job header, the same shape for every file in `jobs/`:

```python
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy", "pyyaml", "huggingface_hub", "tokenizers", "gguf",
#   "neoteny @ git+https://github.com/<owner>/neoteny@<commit>",
# ]
#
# [tool.hf-jobs]
# flavor  = "a10g-small"
# timeout = "3h"
# image   = "<prebuilt PyTorch CUDA runtime image, pinned in M1>"
# volumes = ["hf://buckets/<user>/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
```

| Script | flavor | timeout | Arguments |
|---|---|---|---|
| `smoke.py` | a10g-small, then l40sx1 | 20m | `--minutes 10` |
| `gestate.py` | from M1 | 3h30m | `--seed 0 --steps 12800 --ckpt-every 400 --resume` |
| `eval_g0.py` | a10g-small | 30m | `--ckpts 3200,6400,9600,12800` |
| `twin.py` | a10g-small | 1h | `--human-tokens-matched` |
| `fold_dose.py` | a10g-small | 1h15m | `--grid prereg` |
| `thresholds.py` | a10g-small | 20m | writes `gates.derived.yaml` |
| `pilot.py` | a10g-small | 2h | `--nights 10 --procs 4 --arms all` |
| `exp1.py` | a10g-small | 6h per seed | `--seed S --nights 30 --procs 4` |
| `test_once.py` | a10g-small | 1h | refuses if `TEST_READ.lock` exists |
| `parent_views.py` | a10g-small | 30m | LFM3, batched, hashed output |
| `night_cron.py` | t4-small | 15m | scheduled `0 3 * * *`; reads `/mnt/days`, writes `/mnt/habits` |

`scripts/launch.py jobs/x.py [-- args]` reads the `[tool.hf-jobs]` table and builds either `hf jobs uv run --flavor … --timeout … -v … --secrets … jobs/x.py` or, if M1 shows that installing PyTorch per job is billed and slow, `hf jobs run <image> …` with the same script. The table is the single source of truth whether or not the CLI reads it natively. `torch` is deliberately absent from `dependencies` when the image provides it. Nights are a loop inside `pilot.py` and `exp1.py`; only `night_cron.py` is a scheduled job. Check the exact scheduling syntax with `hf jobs scheduled --help`.

**Order of implementation.**

1. `config`, `tokenizer`, world generator, view pool; gate D0.
2. `model`, `port`, `store`, `ledger`, `day` in PyTorch, with unit tests on the fixture: the mixture sums to 1, leave-one-out equals a recomputation, the store round-trips.
3. GLM T0 and T1, memmaps, `episodes`; K0a, K0g, K0c on Poucet-7.
4. `export/gguf.py`, `export/pbs.py`, `parity/dump.py`; then `poucet-gguf`, `poucet-core`, `poucet-engine`, `poucet-cli` against the fixture, until fixture parity passes in CI. This is M4 at fixture scale and it comes before any GPU spend, because it freezes the exact arithmetic.
5. `night`, `arms`, `eval`; `jobs/*`; `dry_run_all.sh` (J0); pre-registration draft.
6. M1, hash, M2, G0.
7. T2 for dev; M3 (G1, thresholds), second hash.
8. Export the real child; full parity (§10); `poucet-web`; benchmark.
9. M5 pilot; `docs/RESULTS.md`.
10. `web/` demo and the M6 gates; publish the model repo and the page.
11. M7, M8, M9 only after the pilot's go rule and the owner's top-up.

Repository rules: signed commits, no tool attribution in commits or docs, English only, a second locale goes through i18n files in `web/` and never as hard-coded text.

---

## 7. Risks and decision rules

| # | Risk | Evidence that it is real | Decision rule |
|---|---|---|---|
| 1 | The late port reads too poorly (G0 < 70%) | A pointer after the last block cannot process what it reads | If K0b ≥ 90% but G0 is 50–70%: one re-gestation from the reserve ($2.30) with the **fallback port**, a cross-attention over the same memory tokens after block 6, with leave-one-out by re-running blocks 7–8. If K0b < 90% or G0 < 50%: stop and publish |
| 2 | The fold cannot inject facts at this size (G1) | O'Neill: 1% with bare repetition, 46% with 24 restatements; Allen-Zhu: 0% without augmentation; SDFT fails at 3B with a weak teacher | G1 < 30% everywhere: stop, publish "fold infeasible at 30M". The store-only child still ships as the browser demo with honest wording |
| 3 | Adapter capacity saturates over 30 nights | 0.33M numbers against about 1,700 folded facts; intruder dimensions (2410.21228) | Retention against age is read at night 15 of M7. If closed EM on facts older than 10 nights is under half of the first-night value, switch to the next capacity from G1 for the remaining seeds and report both |
| 4 | Relief does not separate the classes | Shared tokens lower loss for any same-topic pebble | P-budget fails in M5: publish the pilot, do not top up. No rescue by retuning thresholds |
| 5 | The stream flatters A | The dissociating classes are built by us | The control stream (A ≈ B′ expected) and oracle arm O bound the claim. H1 is worded as conditional on dissociation |
| 6 | Retrieval simply wins | Route to Remember; Externalise the Memory | Expected and reported. Only H2 at a bounded store is gated. If A < F-cap at the primary cap, H2 fails and is published |
| 7 | Stability freeze: most nights rejected | Line search with a strict suite | Over 30% rejected is H3 failing; it is a result. No loosening of the suite after the hash |
| 8 | Seed lottery in gestation | skycmd: plateau, then a jump, per seed | M5 is one seed and claims nothing. In M7 a seed that fails G0 is reported as failed, not replaced |
| 9 | Minute budget cuts a curve | skycmd lesson 5 | Steps are fixed after M1. A job that runs out of time resumes; it is never evaluated at an unplanned step |
| 10 | Engine and PyTorch disagree, or decisions flip on rounding | Thresholded writes amplify 1e-6 differences | Parity gate with a guard band (§10). Failing it blocks M6 and every browser claim, not the science |
| 11 | Quantisation shifts keys | Keys come from the reader | The dequantised Q8_0 base is the canonical base everywhere after gestation. If G0 drops by more than 1 point at Q8_0, ship F16 (59 MB) |
| 12 | A varied, repeated lie passes | 250 documents suffice (2510.07192) | Declared limit. LIEREP measures it; provenance and per-night reversibility are the only defences in v1 |
| 13 | Store floods with human text | Human text is always more surprising than templates | Store composition is reported per class. If RET admission falls under 95% at the derived percentile, the percentile rule already raises it; if the live cap then starves RET of its two-day quarantine, the primary cap moves to 6× and this is reported as a cost |
| 14 | Browser storage is evicted | OPFS is best-effort without `persist()` | Ask for `navigator.storage.persist()`, keep a `.bak`, offer export and import of the store file |
| 15 | Parent licence | LFM Open License is not MIT | M8 does not start without the owner's written ruling |
| 16 | The demo over-promises | Poucet is a BabyLM-level model | The page states the scope in its first screen and shows the memory-off answer next to every answer |

---

## 8. GGUF format of the child

Two kinds of file, both GGUF v3, both read and written by `poucet-gguf` (skycmd's `sky-gguf`: F32, F16, BF16, Q8_0, Q4_0, I8; a PyTorch `[rows, cols]` tensor is stored with dims `[cols, rows]` and identical bytes). On the Python side `neoteny/export/gguf.py` uses the `gguf` package; a test checks that the Rust reader returns the same bytes. If `sky-gguf` lacks string-array metadata, add it (needed for the tokenizer).

### 8.1 Base file `poucet-30.<quant>.gguf` (written once per gestation)

Metadata:

| Key | Type | Value |
|---|---|---|
| `general.architecture` | string | `poucet` |
| `general.name`, `general.version`, `general.license` | string | |
| `poucet.format_version` | u32 | 1 |
| `poucet.vocab_size`, `poucet.context_length`, `poucet.embedding_length` | u32 | 8192, 256, 512 |
| `poucet.block_count`, `poucet.reader_block_count` | u32 | 8, 4 |
| `poucet.attention.head_count`, `poucet.feed_forward_length` | u32 | 8, 2048 |
| `poucet.attention.layer_norm_rms_epsilon`, `poucet.rope.freq_base` | f32 | 1e-5, 10000 |
| `poucet.activation`, `poucet.tie_embeddings` | string, bool | `gelu_tanh`, true |
| `poucet.port.address_dim`, `.key_dim`, `.pool_window`, `.top_k`, `.max_span`, `.max_cue` | u32 | 128, 128, 16, 4, 32, 16 |
| `poucet.port.tau`, `.lambda`, `.sentinel_bias` | f32 | learned |
| `poucet.gate.tau_open`, `.tau_same`, `.epsilon`, `.jaccard_max`, `.write_percentile`, `.returns_required`, `.relief_cap`, `.mass_floor` | f32 / u32 | derived (§2.9); `mass_floor` 0.05 |
| `poucet.gate.conflict_enabled` | bool | from G0k |
| `poucet.store.live_cap`, `.reserve_cap`, `.ring_size` | u32 | 2048, 8192, 512 |
| `poucet.need.temperature`, `.theta_memory`, `.theta_habit` | f32 | §2.7 |
| `poucet.parent.credit`, `.expiry_days` | f32, u32 | 0.5, 7 |
| `poucet.habit.targets`, `.rank`, `.alpha` | string array, u32, f32 | from G1 |
| `tokenizer.ggml.model` | string | `gpt2` (byte-level BPE) |
| `tokenizer.ggml.tokens`, `.merges` | string arrays | |
| `tokenizer.ggml.token_type` | i32 array | |
| `tokenizer.ggml.bos_token_id`, `.eos_token_id`, `.padding_token_id` | u32 | 0, 1, 2 |
| `poucet.tokenizer.pre` | string | `space-prefix-v1` (the scanner of §3.4) |
| `neoteny.prereg_sha256`, `neoteny.commit`, `neoteny.seed`, `neoteny.steps` | string / u32 | |

Tensors:

| Name | PyTorch shape | Type |
|---|---|---|
| `tok_emb.weight` | [8192, 512] | Q8_0 |
| `blk.{0..7}.attn_norm.weight`, `blk.{i}.mlp_norm.weight`, `out_norm.weight`, `port.norm.weight` | [512] | F32 |
| `blk.{i}.attn.{q,k,v,o}.weight` | [512, 512] | Q8_0 |
| `blk.{i}.mlp.up.weight` | [2048, 512] | Q8_0 |
| `blk.{i}.mlp.down.weight` | [512, 2048] | Q8_0 |
| `port.addr.weight`, `port.q.weight`, `port.qc.weight`, `port.k.weight`, `port.kc.weight` | [128, 512] | F16 |
| `port.addr.bias`, `port.q.bias`, `port.k.bias` | [128] | F32 |

Quantisation and sizes:

| File | Use | Size |
|---|---|---|
| `poucet-30.f32.gguf` | strict parity reference | ≈ 119 MB |
| `poucet-30.q8_0.gguf` | **default in the browser** | ≈ 32 MB |
| `poucet-30.f16.gguf` | fallback if Q8_0 costs more than 1 point of G0 | ≈ 59 MB |
| `poucet-30.q4_0.gguf` | experimental, reported only | ≈ 17 MB |

Q8_0 is llama.cpp's block format (32 values: one f16 scale `d = max|x|/127`, 32 int8). **Canonical base rule:** once gestation ends, the base used by every later step (thresholds, G1, all nights, all evaluations) is the Q8_0 file dequantised to fp32, loaded back into PyTorch by `export/gguf.py`. What is evaluated is what ships. The engine dequantises to fp32 at load (about 120 MB of RAM) and runs float kernels.

### 8.2 Habit file `habit-NNNN.gguf` (one per night, about 0.7 MB at rank 16)

- `general.architecture = "poucet-habit"`.
- Metadata: `poucet.habit.base_sha256`, `.night`, `.rank`, `.alpha`, `.committed` (bool), `.scale` (the committed `a`), `.folded_ids`, `.released_ids` (u64 arrays), `.prereg_sha256`.
- Tensors, F16: `habit.blk.{4..7}.mlp.up.A` [r, 512], `.up.B` [2048, r], `.mlp.down.A` [r, 2048], `.down.B` [512, r].
- The engine computes `W' = W + (alpha / r)·B·A` in fp32 at load. A habit file is cumulative, so the page only ever needs the latest one. If G1 selects full blocks 5–8, the habit file carries those eight matrices at Q8_0 (about 13 MB) instead.

### 8.3 Store file `store.pbs` (the fast memory; also the day file sent to the night)

Custom little-endian binary, because GGUF tensor types do not cover u16 token arrays. Written by `poucet-engine/src/state.rs`, read and written by `neoteny/export/pbs.py`.

```
header : "PBS1" | u32 version | u8[32] base_sha256 | u32 habit_night | u64 birth_unix | u32 day
         | u64 next_id | u32 n_pebbles | u16 ring_head | u16 ring_count | f32 ring[512]
record : the fields of §2.4 in the order listed, fixed-width part first (72 bytes, padded),
         then cue u16[n_cue], span u16[n_span], addr i8[128], keys i8[n_span*128],
         then n_returns × { u32 day | f32 relief | u8 origin | u8 n_cue | u8 n_tok | u8 pad | u16 toks[] }
trailer: u32 crc32 of all preceding bytes
```

The night never trusts the stored keys: it recomputes everything from `cue` and `span`. If `base_sha256` does not match the loaded base, the engine re-keys the store from its text in the background (about 24 token-forwards per pebble, est.).

---

## 9. The WASM engine

### 9.1 Language and build

Rust (stable), no runtime dependencies beyond `wasm-bindgen` and `js-sys` in the web crate. Targets: native (macOS, Linux) and `wasm32-unknown-unknown`. Build: `wasm-bindgen`, then `wasm-opt -O3` with SIMD and bulk memory; a second artefact adds relaxed SIMD and is chosen by feature detection. Single-threaded in v1.

### 9.2 Crates

| Crate | Contents | Reuse from skycmd |
|---|---|---|
| `poucet-gguf` | GGUF v3 reader and writer | `crates/sky-gguf`, vendored as is (plus string arrays if missing) |
| `poucet-core` | f32 matvec and dot kernels (scalar, wasm `simd128`), Q8_0/Q4_0/F16 decode at load, RMSNorm, RoPE attention with a KV cache, `gelu_tanh`, softmax, sampler | kernels, quant decode and build flags of `crates/sky-infer`; skycmd's finding that float kernels beat packed kernels on small matrices |
| `poucet-engine` | `model.rs`, `tokenizer.rs`, `port.rs`, `store.rs`, `ledger.rs`, `day.rs`, `conflict.rs`, `habit.rs`, `need.rs`, `state.rs` | `sky-infer/src/s2/memory.rs` as the reference for a per-stream state that is read and written at inference and serialised; its `S` matrix is not reused (§0.4) |
| `poucet-cli` | `run`, `replay <stream>`, `parity dump`, `bench` | the parity harness pattern that reached 9.5e-7 |
| `poucet-web` | `wasm-bindgen` class and Worker glue | session, router and deployment setup of `crates/sky-web` |

The implementer reads the three skycmd crates first and records in `docs/REUSE.md` what was copied, adapted or only consulted.

### 9.3 Exact arithmetic rules (shared with PyTorch)

- fp32 only. No fused or reordered reductions in the reference path: sums run in index order in the scalar kernel; the SIMD kernel uses 4 lanes with a fixed reduction order.
- Softmax subtracts the maximum first. `unit`, `q8`, RMSNorm and `gelu_tanh` are as defined in §2.
- Top-K: sort by (score descending, id ascending). Percentile `Q`: sort the ring, take index `floor(p·(n−1))`.
- **Context shift:** when the context reaches 256 tokens, the oldest 128 are dropped and the remaining 128 are recomputed from position 0. This is exact and identical on both sides, at the price of one recomputation every 128 tokens.

### 9.4 API exposed to JavaScript

```ts
class Poucet {
  static load(base: Uint8Array, habit?: Uint8Array): Poucet;
  info(): ModelInfo;                                   // sizes, hashes, gate constants
  tokenize(text: string): Uint32Array;  detokenize(ids: Uint32Array): string;

  restore(state: Uint8Array): RestoreReport;           // re-keys if the base hash differs
  snapshot(): Uint8Array;                              // store.pbs bytes
  stateHash(): string;
  setClock(unixSeconds: number): void;                 // injected, for determinism

  resetContext(): void;
  feed(text: string, opts: { origin: "world"|"user"|"parent"; learn: boolean }): EventReport[];
  generate(prompt: string, opts: { maxTokens: number; temperature: number; stop?: string[];
           memory: boolean }, onToken: (t: TokenTrace) => boolean): GenReport;

  teach(cue: string, text: string, origin: "user"|"parent"): bigint;   // explicit write
  pebbles(filter?: PebbleFilter): PebbleView[];        // ledger view for the UI
  pin(id: bigint, on: boolean): void;  forget(id: bigint): void;

  applyHabit(habit: Uint8Array): HabitReport;          // checks base hash; applies released ids
  exportDay(): Uint8Array;                             // same bytes as snapshot, for the night
}

type TokenTrace  = { id: number; text: string; pOpen: number; pClosed: number; memoryMass: number;
                     readout: "habit"|"memory"|"unknown"; sources: { pebble: bigint; mass: number }[] };
type EventReport = { tokens: number; surprise: number; need: number; wrote?: bigint;
                     credited: { pebble: bigint; relief: number; distinct: boolean }[];
                     reinstated?: bigint; erased: bigint[] };
```

`web/src/worker.ts` owns the instance; the page talks to it through messages. `generate` never updates the ledger. `feed` with `learn: false` reads without writing.

### 9.5 Persistence

- **OPFS** (primary), from the Worker with synchronous access handles: `poucet/base-<sha>.gguf` (cached model), `poucet/habit-current.gguf`, `poucet/store.pbs`, `poucet/store.pbs.bak`.
- Save: write `store.pbs.tmp`, flush, rename over `store.pbs` after moving the previous file to `.bak`. Triggers: 2 s after the last event that changed the store, and on `visibilitychange` and `pagehide`.
- Load: verify the CRC; on failure fall back to `.bak`.
- **IndexedDB**: settings, the manifest, and a blob fallback for the three files when OPFS is unavailable.
- `navigator.storage.persist()` is requested on the first write. Export and import of `store.pbs` are always offered.
- Nothing leaves the page unless the user exports it.

### 9.6 Performance target (measured in M4 on the owner's Mac; estimates until then)

| Quantity | Target |
|---|---|
| Generation, Poucet-30 Q8_0, single thread, WASM SIMD, Apple M-series, Chrome and Safari | ≥ 30 tokens/s |
| Same on a 2020-class x86 laptop | ≥ 12 tokens/s (reported, not gated) |
| Port + ledger overhead at 2,048 live pebbles | ≤ 5% of token time |
| Writing a pebble | ≤ 2 ms |
| Snapshot of a full store (≈ 10 MB) | ≤ 100 ms |
| Load with a warm cache | ≤ 3 s |
| `.wasm` size, compressed | ≤ 1 MB |

If the 30 tokens/s target is missed by more than a factor of 2, the page ships Poucet-7 by default with Poucet-30 as an option, and this is reported.

---

## 10. PyTorch ↔ WASM parity gate (M4)

Run by `scripts/parity.sh`: `neoteny/parity/dump.py` produces reference dumps on CPU fp32; `poucet-cli parity dump` produces the native ones; the WASM ones come from the same code under `wasm-bindgen-test` in headless Chrome. `parity/compare.py` checks all of them. Fixture-scale parity runs in CI on every commit; the full gate runs on the real `poucet-30.f32.gguf` and `poucet-30.q8_0.gguf`.

| # | Test | Inputs | Threshold |
|---|---|---|---|
| P1 | Tokenizer | 10,000 strings (human, world, mixed Unicode) | identical ids, 100% |
| P2 | Closed-book logits | 64 sequences × 256 tokens | max abs diff ≤ 5e-4; identical argmax wherever the top-2 margin exceeds 1e-2 |
| P3 | Read | the same sequences against a fixed store of 2,048 pebbles | identical read sets at ≥ 99.5% of positions; max abs diff of `log p^o` and of each leave-one-out ≤ 5e-4 |
| P4 | Memory state after N writes | a scripted stream of 500 events (dev days 1–2), from an empty store | same pebbles written (ids and tokens identical); int8 keys differ by at most 1 unit in ≤ 0.1% of entries; `E` max abs diff ≤ 1e-3 nats; `r`, `h`, status identical |
| P5 | Guard band | same stream | events whose decision statistic lies within 1e-3 of a threshold are forced to the reference decision and counted: ≤ 0.5% of events. Without forcing, the run must still end with the same set of earned pebbles |
| P6 | Persistence | snapshot → restore → snapshot; a state saved under WASM loaded natively and in Python, then 100 more events | byte-identical snapshots; identical decisions afterwards |
| P7 | Native against WASM | P2–P4 dumps | max abs diff ≤ 1e-5 (baseline SIMD build); relaxed-SIMD build ≤ 5e-4 |
| P8 | Habit | apply a habit file, repeat P2 | same thresholds |
| P9 | Device | PyTorch CPU against MPS and CUDA: 1,000 keys | top-4 agreement ≥ 99.5% |

Because the canonical base is the dequantised Q8_0 file, the Q8_0 run is held to the same thresholds as F32. Separately reported, not gated: dev open-book EM at Q8_0 against F32 (the 1-point rule of §7 risk 11).

The gate passes only if P1–P9 all pass on native and on WASM. A failure blocks M6 and any statement that "the page does what the paper measured".

---

## 11. Browser demo

### 11.1 What the page is

A static site (`web/`, TypeScript, no framework, one Worker), hosted on GitHub Pages and as a static HF Space. Model files come from the Hub model repo (`manifest.json`, base GGUF, `habits/`), and are cached in OPFS after the first visit. First screen, in plain words: what Poucet is, what it is not (it is not an assistant), and that everything stays in this browser.

### 11.2 Panels

1. **Talk.** A text box. A line ending in a question is completed by Poucet; any other line is fed as a user event. Each generated token is tinted by its readout (habit, memory, unknown) and hovering shows `pOpen`, `pClosed` and the pebbles it came from. When the readout at the first answer token is unknown, the page shows "does not know yet" instead of a guess.
2. **Memory off.** The same prompt with the port closed, side by side, always visible.
3. **Pebbles.** The live table: text, origin, status (quarantine, earned, reserve), `E`, `r − h`, age; pin and forget buttons. After each fed line, a one-line receipt: wrote a pebble, credited pebble #12 with 3.1 nats, nothing to learn.
4. **Life.** Day counter, store size, and two modes:
   - **Scripted life.** The dev-world stream of the pilot, fed at speed in the page. At each "night" the page loads the habit file the pilot's arm A-live produced for that exact stream. The visitor watches the curve the project is named for: live-store size and memory mass fall on returning facts while closed-book answers hold. Because of the parity gate, the page's ledger at each night matches the one the fold was computed from, and the page checks it by comparing `stateHash()` with the hash stored in the manifest.
   - **Own life.** Export the day file; run `uv run scripts/sleep_local.py store.pbs` on a laptop (minutes on CPU or MPS, est.), or, for the owner, upload it to the bucket where `night_cron.py` folds it at 03:00; then load the new habit file. The owner's token is typed into the page's local settings and never shipped.
5. **Visits.** A banner on return: "Back after 3 days. 212 pebbles restored, 14 folded into habit since."
6. **Parent (flag, M8).** If a local llama.cpp server with LFM3-1.7B answers on `localhost`, the page uses it as restater and as the answer of last resort; its pebbles are shown with their origin and their expiry.

### 11.3 Gates (M6, automated with Playwright against the built page)

| Gate | Procedure | Threshold |
|---|---|---|
| W1 persistence | teach 20 held-out facts; close the context; reopen with the same storage; ask 20 questions | answers and `stateHash()` identical before and after; open EM ≥ the PyTorch open EM on the same 20 minus 1 item |
| W2 the fold is visible | scripted life to night 10 with the pilot's habit files; memory-off EM on returning facts | within 2 items of the PyTorch value for A-live; state hash equal to the manifest's at every night |
| W3 forgetting | feed 20 noise events and 5 one-shot lies; advance the clock 3 days of scripted stream | none of them earned; lies not answered with the port closed; evictions logged |
| W4 speed | §9.6 on the owner's Mac, Chrome and Safari | ≥ 30 tokens/s |
| W5 honesty | the first screen states the scope; every answer shows its memory-off twin | manual check |

---

## Appendix A. Prior work to cite

| Topic | Works |
|---|---|
| Pointer read | Pointer Sentinel (Merity et al.), kNN-LM, TRIME, Memorizing Transformers, Memory Layers at Scale 2412.09764, Larimar 2403.11901 |
| The fold | Behrouz et al. 2606.03979, SDFT 2601.19897, Deep Context Distillation 2503.08727, Cartridges 2506.06266, ResMem 2611.00450, the Sompolinsky-lab CLS paper (bioRxiv, Aug 2026) |
| Counterfactual credit | MemCredit 2611.15600, ConMem 2610.33432, MEMOIR 2611.07631, HiMPO 2606.16285, Mattar and Daw 2018 |
| Selection for parametric consolidation | PEAM 2605.27762, ENGRAM 2611.09472, EVAF 2606.26806, LSCP 2604.01951, UniMem 2607.26017, SAGE 2609.35568, RecMem 2605.16045, DELIFT (ICLR 2025), holdout-loss ICL selection 2510.14459 |
| Release | ENGRAM, Dual-Layer Agentic Memory 2608.22215, Behrouz and Mouchon 2606.31495 |
| Threats | Route to Remember 2611.05636, Externalise the Memory 2610.30478, O'Neill et al. 2607.11020, Allen-Zhu and Li 2309.14316, Saka 2610.33025, Beyond Perplexity 2607.00368 |
| Lies and poison | Surprise Alone Learns Lies 2610.39840, Souly et al. 2510.07192, Anti-Backdoor Learning 2110.11571, The Consolidation Sieve, 2605.12978 |
| Parent | Inter-Cascade 2509.22984, Cache and Distil, Online Cascade Learning 2402.04513, Kujanpää et al. 2412.14964, Alemohammad et al. 2605.31126 |
| Browser and on-device | tiny-lm, gpt-in-a-tab, Online-SDFT (LFM2.5-230M on Android), ExecuTorch WebGPU |

## Appendix B. What is not attacked

Cross-session persistence of a *test-time-training* state (a Titans, TTT or delta-rule sequence layer) is still not shown by anyone, and not by this project either: what persists here is a slot memory with its ledger, plus nightly adapters. The write-up must say so.

## Files read for this specification

- `docs/design/grounding.md`
- `docs/research/00-constraints.md` to `06-browser-wasm-gguf.md`
- The skycmd crates were not opened; everything said about them comes from `06-browser-wasm-gguf.md` and `01-skycmd-lessons.md`.
