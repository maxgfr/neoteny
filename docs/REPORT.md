# neoteny: final report

Project closed on 2026-12-02 (issue #3), revised on 2026-12-03 (issues #47, #48, #12 and #54), and
completed on 2026-12-04 with pilot v3 (issue #54). This page lists every result, positive and negative, with
its number, the write-up that holds the details and the run that produced it. Job ids are Hugging
Face Jobs ids; `runs/…` paths are in the public bucket `hf://buckets/maxgfr/neoteny/`. How to redo
each step from zero is in [`REPRODUCE.md`](../REPRODUCE.md).

## What was built

- **Poucet-30**: a llama decoder of 30.2M parameters (8 blocks, d 512, SwiGLU, context 256, an
  8,192-token byte-level BPE), raised from scratch on BabyLM 2026 strict and Simple English
  Wikipedia (237M human tokens seen) plus episodes of a programmatic fictional world whose sentence
  frames were written by GLM 5.3 flash (open weights, MIT). Specification: [`SPEC.md`](SPEC.md) and
  [`AMENDMENTS.md`](AMENDMENTS.md); data: [`DATA.md`](DATA.md).
- **Pebbles and the pointer port.** By day the model writes *pebbles* (verbatim spans of at most 32
  tokens, with an address and int8 keys) and reads them through a pointer port on the residual after
  the 4 reader blocks. The port is linear in probability, so the exact leave-one-out relief of every
  pebble read falls out of the forward pass, and a ledger keeps it per pebble.
- **The night fold.** Pebbles that earned relief are folded into *habit* (the weights of blocks 5–8,
  as full blocks or a LoRA) by self-distillation of the open-book model into the closed-book one,
  with a keep anchor on human text, a commit suite and a line search over the scale a ∈ {1, ½, ¼}.
  Habits are GGUF files ([`GGUF.md`](GGUF.md)); the store is a PBS1 file ([`STORE.md`](STORE.md)).
- **The engine and the page.** A Rust engine, native and WebAssembly, held to PyTorch by the fixture
  parity gates ([`PARITY.md`](PARITY.md), [`M0-engine.md`](M0-engine.md)); a browser page
  ([`M6.md`](M6.md)) whose backbone runs in webslm and whose port, store and ledger run in the engine,
  with the store kept in the browser (OPFS).

## Results

**Pre-registered** (tag `prereg-v1`, gates file sha256 `6c6bebd7…c2d2cf`; canonical base
[`maxgfr/poucet`](https://huggingface.co/maxgfr/poucet), seed 0, step 6,000):

| Result | Number | Doc | Run |
|---|---|---|---|
| **G0 passes**: open-book exact match on held-out question frames, store of 2,048 | **84.4%** (bound ≥ 70%); closed book 0.98% against a baseline of 1.17% | [`M2.md`](M2.md) | `6b0decd66c5d61fff192376f`, `runs/g0/seed0/` |
| K0b, G0c, G0k pass | recall@4 100%; canon EM 93.2%; AUC 1.000 | [`M2.md`](M2.md) | same |
| Q8_0 stays the canonical base (risk 11) | G0 84.4% against 84.4% | [`M2.md`](M2.md) | same |
| **G0t fails**: store-off perplexity against a no-store twin at matched human tokens | ratio **2.43** (bound 1.05); BLiMP 1.5 points below (bound 2) | [`M2.md`](M2.md) | `6b0dedce6c5d61fff192390f`, `runs/twin/` |
| **G1 fails as pre-registered**: one night folds facts but **erases canon** | up to 84.0% closed-book EM on 256 new facts, but each of the 24 configurations loses 8.5 to 70.5 points of canon EM (bound 3) | [`M3.md`](M3.md) | `6b0defec6c5d61fff1923c71`, `runs/g1/` |
| Consequence of G1 | the registered pilot (M5) and experiment 1 (M7) were never run; the test world was never read | [`M3.md`](M3.md) | — |
| M0 smoke K0c (before the hash) fails as written | pointer 86.7–89.3% open EM at Poucet-7 (bound 90%); the pointer stays the port (Amendment 5) | [`M0.md`](M0.md) | `k0c/` |

**Exploratory, outside the pre-registration** (G1 stays failed whatever these show):

| Result | Number | Doc | Run |
|---|---|---|---|
| **M3b: canon replay at a = ½ passes** issue #22's criterion | 55.1% closed-book EM, canon −1.5 points, BLiMP +0.3 (V 24, generative replay); nothing passes at a = 1, and no LoRA does | [`M3b.md`](M3b.md) | `6b0dfbdb54072e8b7173ace3`, `runs/m3b/` |
| **M5a: confirmed on 2 seeds** on fresh facts | 8 of 8 nights keep a = ½: 54.3–60.9% closed EM, canon −2.5 to +1.5 points | [`M5a.md`](M5a.md) | `6b0e03756c5d61fff1925d74`, `runs/m5a/confirm/` |
| **M5a: multi-night erosion** | canon 97.0% → 96.5, 94.5, 90.5% (**−6.5**) over five nights, nights 4 and 5 rejected; the night-1 facts are kept (84.4%) | [`M5a.md`](M5a.md) | `6b0e088b54072e8b7173c50d`, `runs/m5a/nights/` |
| **G0t read with raw windows** (addendum; the registered fail stands) | ratio **1.11** instead of 2.43, still above 1.05; the twin's learning-rate schedule still confounds it | [`M2-addendum-g0t.md`](M2-addendum-g0t.md) | `6b0ebc016c5d61fff1931c31`, `runs/twin/g0t_raw/` |
| **#36: the multi-night criteria are not met** (absolute guard, Fisher anchor, per-night modules) | best variant E30 after 8 nights: canon −6.5 points, own-night EM 10.2, 14.1, 17.2 and 5.1%, nights 5–8 rejected | [`NIGHTS.md`](NIGHTS.md) | `6b0ee43054072e8b7174c637`, `6b0eea9354072e8b7174d9f2`, `runs/nights/` |
| **#37: against the hypothesis, then superseded** | recurrence ahead of earned relief: A − B′ = −6.1 and −7.0 points of RET closed-book EM; the one-sided τ_open (0.879) blocked the reads that earn A its credit | [`PILOT.md`](PILOT.md) | `runs/pilot-x/report.json` |
| **#42: earned relief wins** under the two-sided τ_open (0.644), same rule | RET closed-book EM at night 8: A 16.2% and 13.4%, B′ 3.8% and 5.6%; A − B′ = +12.5 [9.8, 15.4] and +7.8 [5.2, 10.5]; A ahead of B, B′ and random on both seeds. **Superseded** by pilot v2 (registered rule on a clean null): *not separated* (Revision below) | [`PILOT.md`](PILOT.md) | `runs/pilot-x-tau/report.json` |
| …and canon erodes in every arm | canon cost at night 8: 4.5 to 15.0 points; no lineage passes the keep check | [`PILOT.md`](PILOT.md) | same |
| **Pilot v3 (#54, `prereg/prereg-v3.md`): not separated at equal canon spend** | RET closed-book EM at a canon cost of 6 points: A − B′ +4.1 [+1.5, +8.5] and −0.8 [−2.6, +6.2]; the dose (A − A-u) not separated; against random C only A-u is ahead (+5.6 and +7.0). At night 8 under v2's rule A leads B′ by +8.5 and +7.8, but after 15.0 and 13.5 points of canon spent (B′ 12.0 and 10.5) | [`PILOT.md`](PILOT.md) | `6b12e26cdccc34da944e1e63`, `6b12e26edccc34da944e1e6a`, `runs/pilot-v3/report.json` |

**The demo** (exploratory; https://maxgfr.github.io/neoteny/ and
https://huggingface.co/spaces/maxgfr/poucet):

| Result | Number | Doc | Run |
|---|---|---|---|
| Browser gates W1, W3, W4, W5 pass; W2 deferred (no night on the page). W3 is one fixture visit: on 30 dev visits of the same shape the page's constants fail it on 26 ([`DEMO-BUILD.md`](DEMO-BUILD.md) §11), so its pass does not generalise | W4: 328–526 tokens/s on the CPU, 401–489 on WebGPU | [`M6.md`](M6.md) | `docs/m6/gates.json` |
| The canonical base does not read visitor phrasing | 0.0% open-book EM on the 314-item visitor probe | [`M6.md`](M6.md) | `6b0df8ab6c5d61fff1924a91` |
| The demo build [`maxgfr/poucet-demo`](https://huggingface.co/maxgfr/poucet-demo) | visitor test 41.8% (base 0.2%), probe 8.6%; G0 85.9%, canon 94.3%, BLiMP 70.5% | [`DEMO-BUILD.md`](DEMO-BUILD.md) §4 | `6b0e86106c5d61fff192ebf5` |
| **`stream` is the page's default** (ring prior and preamble, issue #33) | visitor test 42.0%, a fact typed first read back 50.0% (0% before), probe 11.5% | [`DEMO-BUILD.md`](DEMO-BUILD.md) §8 | `6b0eb7476c5d61fff19316fe` |
| **Chat mode stays behind `?mode=chat`: it fails the safety margins** (issue #38) | visitor test 55.3% (+13.3 points), but on never-stated questions "does not know yet" 78.8% against 81.2% and the memory readout 14.6% against 11.7%, both outside the 2-point margins | [`DEMO-BUILD.md`](DEMO-BUILD.md) §9 | `6b1003d42568543f63dcb63c` |
| **The address by meaning fails** (`?mode=chat-meaning`) | visitor test 21.7% against 42.0%; failed W3 and the control on dev; only the probe gains (19.4% against 11.5%) | [`DEMO-BUILD.md`](DEMO-BUILD.md) §9 | same |
| **The SmolLM2-135M host build does not ship** (issue #39) | visitor test 42.2%, probe 14.3%, but the memory readout on never-stated questions is 24.6% (+12.9 points) and G0 28.7%; published under `exploratory/host-smollm2/` of `maxgfr/poucet` only | [`HOST.md`](HOST.md) | `6b1030b62568543f63dd3288` |

## What remains open

- **Canon erosion in every arm.** No night configuration keeps canon over several nights: M5a −6.5
  points after night 3, #36's best variant −6.5 after 8 nights, the #42 pilot 4.5 to 15.0 points in
  every arm (pilot v2: 6.5 to 11.5), and every night learning rate from 5e-5 to 1e-3, 7.0 to 14.5
  points after 4 nights (issue #48, [`LR.md`](LR.md)). One night at a = ½ with canon replay is the
  only setting that holds.
- **The parent mode (M8) was not done**: no restater, no memory editor, no weaning. Only its write-gate
  criterion was read, at day level (issue #5, [`PARENT.md`](PARENT.md), section below).
- The pre-registered pilot and experiment 1 (M5, M7) were never run, and there is one gestation
  seed.

## Addendum (issue #47): three bugs found after the report

Found in a code review after this report was written. None of the rows above is rewritten. Each is
corrected in its own file:
- **τ_open's null sample was contaminated.** 95 of its 1,024 questions read a store holding a
  pebble of their own fact. On a clean null the registered rule gives 0.694 on the canonical base,
  not 0.879; ε, E_cap and θ_h move with it (`prereg/gates.rederived-47.yaml`, [`M3.md`](M3.md)).
  G0 read through the day path at 0.694 is 82.8% (0.879: 8.0%; [`M2.md`](M2.md)). So the #37 row
  above was confounded by the contaminated sample, not by "the one-sided rule"
  ([`PILOT.md`](PILOT.md), [`M6.md`](M6.md)). The demo build's τ_one is 0.681 on a clean null, not
  0.870 ([`DEMO-BUILD.md`](DEMO-BUILD.md)).
- **The LoRA commit did not scale the function by a.** So "no LoRA does" in the M3b row is not
  supported: the LoRA was never read at an effective a = ½ or ¼. The full-block results stand
  ([`M3b.md`](M3b.md)). Issue #48 read the LoRA again with the exact commit, and the verdict holds:
  no LoRA passes (9.4–14.5% at a = ½; Revision below and the classed table).
- **The pilots' days read the dev text their perplexity and cloze are read on.** The preservation
  readings of arms that fold human text (B′ and C in #42) are optimistic. RET closed-book EM, canon
  and BLiMP are not affected ([`PILOT.md`](PILOT.md)).

## Revision (issue #48): the headline results now

Issue #48 went back over the negatives on dev, after the three bugs of #47 were fixed. No
registered verdict above is rewritten; the rows above stand as they were read, and these are the
numbers to quote now.

| Result | Number | Doc |
|---|---|---|
| **G0 through the path the page runs** (day path, registered τ_open rule on a clean null, 0.694) | **82.8%** open-book EM (G0 as registered, top 4 and no threshold: 84.4%; at the contaminated 0.879: 8.0%) | [`M2.md`](M2.md) |
| One night, full habit blocks, canon replay, a = ½ (M3b, M5a) | 55.1% closed-book EM for canon −1.5 points (M3b's best); 54.3–60.9% for −2.5 to +1.5 on M5a's 2 seeds | [`M3b.md`](M3b.md), [`M5a.md`](M5a.md) |
| One night, rank-64 LoRA, read at the effective a with the exact commit | 9.4–14.5% closed-book EM at a = ½ with canon kept; **no LoRA passes** | [`M3b.md`](M3b.md) |
| The night's learning rate over 4 nights, 5e-5 to 1e-3 | canon cost after night 4: 7.0 to 14.5 points at every rate; no rate erodes less | [`LR.md`](LR.md) |
| Earned relief against surprise, recurrence and random (pilot v2: registered rule on a clean null) | **not separated**: A ahead of B on both seeds, not separated from B′ or C on seed 0 (A − B′ +2.2 [−0.2, +4.6]); A is the most efficient per pebble folded. The rule holds the folds, not the canon spend. Read post hoc at 6 points of canon spent (issue #54), it is still not separated: A − B′ +3.5 and +2.4, A − C +7.3 and +2.0, under 3 points on seed 1 | [`PILOT.md`](PILOT.md) |
| Earned relief against recurrence at equal canon spend, with the dose isolated (pilot v3, pre-registered in `prereg/prereg-v3.md`) | **not separated** at 6 points of canon cost: A − B′ +4.1 [+1.5, +8.5] and −0.8 [−2.6, +6.2]; A − A-u not separated; only A-u (A's selection, uniform dose) is ahead of random, +5.6 and +7.0. A's night-8 lead under v2's rule (+8.5 and +7.8 over B′) is bought with more canon spend (15.0 and 13.5 points) | [`PILOT.md`](PILOT.md) |
| Chat mode against `stream` on never-stated questions (#38), paired noise | "does not know yet" −2.5 [−4.6, −0.8], memory readout +2.9 [+0.8, +5.4]: real moves, inside the noise of the 2-point margins | [`DEMO-BUILD.md`](DEMO-BUILD.md) §9 |
| The SmolLM2 host against the demo build (#39), paired noise | memory readout on never-stated questions +12.9 [+6.7, +19.2], 4.1 SD | [`HOST.md`](HOST.md) |
| The demo build's day constants on a clean null | ε 0.497 → 0.122, R 1 → 2, E_cap 40.5 → 57.2, τ_open 0.594 → 0.579 by §3's rule. On test, `stream` moves by a question or a few, inside the noise (visitor +1.0, probe −0.3, "does not know yet" −0.8, memory readout +1.3), but the probe is one question lower and W3 fails on dev (one pebble), so **the page keeps its constants** | [`DEMO-BUILD.md`](DEMO-BUILD.md) §10 |

## The negative verdicts, classed (issue #48)

Each negative verdict of the project is put in one of three classes:
- **touches the idea**: the idea, as built, does not do what was hoped;
- **a setting never explored**: one setting was judged and others were never tried;
- **a measurement artefact**: the way it was measured made the verdict.

| Verdict | Class | Evidence | Doc |
|---|---|---|---|
| **G1 fails as pre-registered**: one night erases canon (−8.5 to −70.5 points) | a setting never explored | Read at a = 1, without the line search and without canon replay, at the declared learning rate. Its stop rule ended the plan, so M5 and M7 never ran. The same evening, M3b's full blocks with replay pass the same thresholds at a = ½ (55.1%, canon −1.5), and M5a confirms this on 2 seeds. | [`M3.md`](M3.md), [`M3b.md`](M3b.md), [`M5a.md`](M5a.md) |
| **G0t fails**: store-off perplexity ratio 2.43 against a no-store twin | a measurement artefact, in part | The windows started with `<|bos|>` mid-document. With raw windows the ratio is 1.11, still above 1.05, and the twin's learning-rate schedule (finished in 902 steps, while the main run was near its peak) confounds what is left. | [`M2.md`](M2.md), [`M2-addendum-g0t.md`](M2-addendum-g0t.md) |
| K0c (smoke, before the hash): pointer 86.7–89.3% against 90% | a setting never explored | Read at Poucet-7 only. At Poucet-30 the pointer passes G0 (84.4%, bound 70%) and stayed the port. | [`M0.md`](M0.md) |
| **The day path reads almost nothing** (2.5% on M6's control; G0 through the day path 8.0%) | a measurement artefact | τ_open's null sample held a pebble of the queried fact for 95 of 1,024 questions. On a clean null the registered rule gives 0.694, and G0 through the day path reads 82.8%. | [`M3.md`](M3.md), [`M2.md`](M2.md), [`M6.md`](M6.md) |
| **#37: recurrence ahead of earned relief** (A − B′ −6.1 and −7.0) | a measurement artefact | Read through the contaminated τ_open, which blocked the reads that earn A its credit. | [`PILOT.md`](PILOT.md) |
| #42: earned relief ahead (a positive, superseded) | a measurement artefact | τ_bal came from another rule, every other day constant was derived with reads blocked, and the days read the text that perplexity and cloze are read on. | [`PILOT.md`](PILOT.md) |
| **Pilot v2: not separated** (#37 → #42 → v2) | touches the idea | Registered rule on a clean null, constants derived with it, days off the evaluation slices. A leads B on both seeds and leads B′ and C on seed 1, but not on seed 0, where its lead depends on how many nights the canon check lets through. One base, two seeds, 8 nights, at a fixed night that erodes. The rule holds the folds, not the canon spend (issue #54). Read post hoc at a canon cost of 6 points, fixed before the reading, the verdict is the same under both brackets of the canon noise. A − B′ is +3.5 and +2.4, A − C +7.3 and +2.0: pricing canon moves A's lead from seed 1 to seed 0 and does not separate it. The class is kept: priced, the verdict holds. The dose was never varied there; pilot v3 (next row) varies it. | [`PILOT.md`](PILOT.md), [`prereg-v2.md`](../prereg/prereg-v2.md) |
| **Pilot v3: not separated at equal canon spend** (issue #54) | touches the idea | Pre-registered (`prereg/prereg-v3.md`), read at a canon cost of 6 points fixed in advance, with canon per fact and every night evaluated. A − B′ +4.1 and −0.8; the dose (A − A-u) not separated. A's night-8 lead under v2's rule (+8.5 and +7.8 over B′, +6.0 and +6.4 over C) comes with more canon spent (15.0 and 13.5 points against 10.5–13.0), and does not hold at equal spend. The one arm ahead of random at equal spend is A-u (selection by earned relief, uniform dose): a hint that the selection, not the proportional dose, carries what works. Exploratory, two seeds, one base, and A-u had 4 of 8 nights rejected on seed 0. | [`PILOT.md`](PILOT.md), [`prereg-v3.md`](../prereg/prereg-v3.md) |
| Earned relief does not keep repeated lies out (v2 lies check fails on both seeds) | touches the idea | A's false-value rate is 3.5% and 4.9%, against 6.5% and 7.1% for B′, so it is not ≤ ½ of B′'s. A repeated lie earns returns like a truth (the declared limit of SPEC §2.5). | [`PILOT.md`](PILOT.md) |
| **"No LoRA passes"** (M3b) | a measurement artefact, then confirmed | The commit scaled a LoRA by about a², not a. Read again with the exact commit, the rank-64 night keeps 9.4–14.5% at a = ½, under 30%, so the verdict holds and is now supported. | [`M3b.md`](M3b.md) |
| **Multi-night erosion** (M5a −6.5 after 3 nights; #36 −6.5 after 8; every pilot arm 4.5–15.0) | touches the idea | It appears with every method tried: replay, an absolute guard, a Fisher anchor, per-night modules, earned selection. It appears on 2 seeds and at every learning rate from 5e-5 to 1e-3 over 4 nights (7.0–14.5 points after night 4). The commit suite compares each night with the one before, so nothing bounds the cumulative loss. | [`M5a.md`](M5a.md), [`NIGHTS.md`](NIGHTS.md), [`PILOT.md`](PILOT.md), [`LR.md`](LR.md) |
| The canonical base does not read visitor phrasing (0.0% on the probe) | a setting never explored | It was trained on gestation frames only. The demo build, trained on visitor-style lines, reads 42.0% of held-out visitor frames (probe 11.5%). | [`M6.md`](M6.md), [`DEMO-BUILD.md`](DEMO-BUILD.md) |
| **#38: chat mode fails the 2-point safety margins** | a measurement artefact (the margin) | The moves are real: the 95% intervals exclude 0, and the 6 and 7 of 240 questions that differ all move one way. Their excess over the margins is 0.5 and 0.85 SD, inside the noise. The decision stands. | [`DEMO-BUILD.md`](DEMO-BUILD.md) §9 |
| #38: the address by meaning fails (visitor test 21.7% against 42.0%) | a setting never explored | Only a static embedding was tried (potion-base-8M), and the loss is far outside the noise (−20.3 [−24.7, −16.0]). An encoder (webslm#17) was not tried. It is the better reader on the probe (+8.0 [+3.8, +12.1]). | [`DEMO-BUILD.md`](DEMO-BUILD.md) §9 |
| **#39: the SmolLM2-135M host does not ship** | touches the idea | Memory readout on never-stated questions +12.9 [+6.7, +19.2] (4.1 SD; the whole interval lies above the margin). The port's address on a frozen host separates told from never-told facts less well (balanced accuracy 0.82 against 0.91). LoRA on the host's blocks and longer address training were not tried. | [`HOST.md`](HOST.md) |
| The demo build's re-derived day constants do not ship (§10, §11) | a measurement artefact, then not confirmed | The build's ε, R and E_cap were derived with reads blocked by the contaminated τ_one. Re-derived on a clean null and read once on test under a rule committed first, they change nothing beyond the noise, except W3 (one noise or lie pebble earned on dev) and the probe (one question of 314). On 30 more dev visits (issue #54) the clean set earns 3.6 noise or lie pebbles a visit against 1.6, +2.0 [+1.5, +2.6]: worse beyond the noise. The page keeps the constants it had, which are §3's, derived under the defect of #47. They too fail W3 on 26 of those 30 visits: the gate's single fixture visit passes, and other visits do not. | [`DEMO-BUILD.md`](DEMO-BUILD.md) §10, §11 |
| #5 (exploratory): the parent-relative write gate admits fewer new facts and more noise | touches the idea | At equal write spend on pilot v2's day (no night, one run), parent-relative surprise (LFM3-1.7B-Base) writes −6.5 [−9.9, −3.1] points of first statements of returning facts and +5.1 of noise, +6.5 of human text; open-book EM on RET at day 7 −2.8 [−4.9, −0.8] (inside the 3-point margin). The known risk of idea A, measured: on new facts the parent is as surprised as the child (median Δ −0.09 bits per byte, 65% ≤ 0), and Δ does not tell a fact from a one-shot lie (AUROC 0.48). The product with relief after one return erases true facts with the lies (−39.6 points earned on first statements, EM −8.0 [−11.0, −5.0]). Untried: a parent that knows part of the world, and a stricter gate than 88% admission. | [`PARENT.md`](PARENT.md) |

Two negatives are left touching the idea at this scale: **canon erodes over several nights**, and
**a frozen pretrained host reads never-stated questions from other pebbles**. The pilot's question,
whether earned relief is the better selector for the night, is **not separated** under the
registered rule, and earned relief does not keep repeated lies out (a limit the specification
declared). That rule holds the number of folds, not what the arms spend on canon. Read after the
fact at a canon cost of 6 points, fixed by issue #54 before the reading, pilot v2 is still not
separated: A leads B′ by +3.5 and +2.4 points and C by +7.3 and +2.0, under 3 points on seed 1
([`PILOT.md`](PILOT.md)). Pilot v3, pre-registered at equal canon spend with the dose isolated, is
not separated too (A − B′ +4.1 and −0.8 at 6 points); only A-u, A's selection with a uniform dose,
is ahead of random there, a hint for exploration and not a confirmatory test. The other negatives
judged one setting or a measuring path.

## Method: frozen before the test, not before any experiment

**Right: the test set and the decision rule frozen before the test is read, and the test read
once.** The demo build's checkpoint and τ_open were chosen on dev by rules committed before any
result (DEMO-BUILD §3, §4). The cold start (§8), chat mode and τ_emb (§9), the host's rule (HOST
§3), pilot v2 (`prereg/prereg-v2.md`), the learning-rate plan (LR.md) and the demo constants of §10
were all committed before their test or their first job. None of these decisions was reversed by
what came later. Some were annotated, and the record shows what each rule saw.

**Wrong: a setting frozen before any experiment on it, with a verdict on that one setting taken as
final.**
- **G1** froze the night at a = 1, without the line search or replay, at a learning rate (5e-4)
  that was never varied, and its stop rule ended the plan. M3b passed the same thresholds the same
  evening (its jobs ran on 30 November, about half an hour after G1's).
- **τ_open** was a sound rule derived once from a sample nobody checked. The contaminated value
  blocked the day path and decided #37; one threshold turned the central verdict from *against*
  (#37) to *for* (#42), and the clean rule gives *not separated* (v2).
- **G0** was read on gestation's path (top 4, no threshold): 84.4%, while the path the page runs
  read 2.5–8.0% at the registered threshold. The gate measured a path the page never used.
- **The 2-point margins** of #38 and #39 were fixed before any noise was measured. They turned out
  to be 2 SD for two configurations of one model and 0.6 SD for two models.
- **The LoRA commit** was tested on its parameters, not its outputs, so the test locked the bug in.

What to do instead: freeze the test set and the rule before the test, not the setting before it is
explored on dev; measure the noise on dev before fixing a margin; check every derived sample's
invariants; test functions, not parameters.

## Issue #12 (exploratory): attention mass against exact relief, and eviction by mass

Outside the pre-registration, reported and not gated; the plan was committed before any job
([`KV.md`](KV.md)). CPU only, no night, about $0.01.

- **Attention mass ranks the size of a pebble's effect, not its sign.** Over every pebble read in
  pilot v2's day passes (8 lineages, about 3,000 pebbles each), Spearman(mass, relief) is 0.00–0.05,
  but Spearman(mass, |relief|) is 0.85–0.86. The top 10% by mass hold 70–73% of the top 10% by
  relief (chance 10%), and 95–97% of them help. Read count is weak (ρ 0.21–0.25), and surprise at
  write does not predict later relief (ρ 0.06–0.08).
- **Credit is not stable from day to day.** The relief a pebble earns on day d does not rank what it
  earns on day d + 2 (Spearman −0.27 to +0.04).
- **Eviction by accumulated mass (the H2O analogue, without H2O's recency window) loses to the
  ledger's eviction** at the same cap, day-level only. Open-book EM on RET items through the day path
  at the end of day 7 is 26.7% for the ledger and 14.3% for mass, −12.4 points [−17.0, −7.8]. On all
  400 RET items it is 21.5% against 11.6%. Mass keeps human text (373 live pebbles against 182),
  one-shot facts (135 against 57), noise and one-shot lies, and drops returning facts (168 against
  283) and revisions. It keeps fewer repeated lies (68 against 106). Days 0–5 are one run for both
  seeds by design: the seed reaches the day only through the human text of days 6–7.
- **Related work** ([`KV.md`](KV.md#related-work)): to our knowledge, no published method evicts a
  persistent store by exact, online, loss-level leave-one-out relief summed over later text. The
  nearest are HOLA, SP-KV, LORE-KV and GateSight.

| Reading (issue #12) | Number | Words fixed in the plan |
|---|---|---|
| Spearman mass ~ relief / mass ~ \|relief\| | 0.005–0.047 / 0.85–0.86 | no rank relation / strong |
| Top 10% overlap with relief: mass, reads, surprise (chance 0.10) | 0.70–0.73, 0.23–0.27, 0.06–0.13 | mass and reads above chance |
| Credit stability, relief on day d against d + 2 | −0.27 to +0.04 | no rank relation to weak negative |
| Mass − ledger eviction, open-book EM on RET stated by day 7 | −12.4 [−17.0, −7.8] | **mass behind** (from day 4 on) |

## Issue #5 (exploratory): the parent-relative write gate, day level

Outside the pre-registration, reported and not gated; the plan was committed before any job
([`PARENT.md`](PARENT.md)). The parent is `LiquidAI/LFM3-1.7B-Base` at revision `52affabf…a0`,
under the LFM Open License v1.0. Running it for research and publishing losses is allowed under
that text (the ruling SPEC §2.8 left open, recorded there); no parent text shaped the child. Pilot
v2's day, no night, seed 0 only (the day passes of the two seeds are identical through day 5), three
write gates at equal write spend (3,429, 3,405 and 3,403 pebbles over 8 days). About $0.13.

- **The known risk is borne out.** The parent never saw the made-up world, so on a new fact it is as
  surprised as the child: Δ (child − parent, bits per byte) has median −0.09 on first statements of
  returning facts (65% ≤ 0), −0.08 on one-shot facts and on one-shot lies, +0.29 on noise and +0.01
  on human text.
- **(b) parent-relative surprise** writes fewer first statements of returning facts than raw surprise
  (90.4% against 96.9%, −6.5 [−9.9, −3.1]) and more noise (+5.1 [+2.0, +8.2]) and human text (+6.5
  [+4.8, +8.2]). It does not filter lies: repeated lies written +3.9 [+0.4, +7.6], earned +1.0
  [−1.0, +3.1]. Open-book EM on RET at day 7: 23.9% against 26.7%, −2.8 [−4.9, −0.8], not separated
  by the 3-point margin, and lower on every day.
- **(c) × relief after one return** erases a pebble at its first return unless Δ > 0 and relief > ε.
  It earns fewer repeated lies (−5.6 [−8.1, −3.3]) and far fewer true facts (first statements
  earned 25.1% against 64.7%); open-book EM on RET at day 7 is 18.6%, −8.0 [−11.0, −5.0]: behind.
- Arm (a) reproduces the ledger arm of issue #12 exactly, on all 8 days.

## Future work

- [#5](https://github.com/maxgfr/neoteny/issues/5), done at day level (section above,
  [`PARENT.md`](PARENT.md)). Not done: the rest of M8 (restater, memory editor, weaning), a parent
  that knows part of the world, a stricter write percentile, and a night under each gate.
- [#54](https://github.com/maxgfr/neoteny/issues/54), done: pilot v3 at equal canon spend, with arm
  A-u, pre-registered in [`prereg/prereg-v3.md`](../prereg/prereg-v3.md) and run on 2026-12-04
  ([`PILOT.md`](PILOT.md), [`REPRODUCE.md`](../REPRODUCE.md) step 30). Verdict: *not separated*.
  Not done: a confirmatory test of the selection with a uniform dose (A-u against B′ and C), with
  more seeds and the commit check's rejections accounted for; and any night that does not erode
  canon, which every pilot still lacks.
- The night is not bitwise reproducible on the GPU: pilot v3 reran v2's A, B′ and C with the same
  inputs and night code, and the lineages diverged from night 1 (A on seed 0: 11.2% at 6.5 points
  of canon in v2, 16.6% at 15.0 in v3; [`PILOT.md`](PILOT.md)). A future pilot should either set
  PyTorch's deterministic flags (and measure their cost) or run replicates of each night seed.
- [#12](https://github.com/maxgfr/neoteny/issues/12), done at day level (section above, [`KV.md`](KV.md)).
  Not done: the 'mass' arm with nights (the H2 lifecycle with folding), and a mass arm with a
  recency window.
- [maxgfr/webslm#45](https://github.com/maxgfr/webslm/issues/45) (a Q8_0 checkpoint downloaded at
  Q8_0 size) was **closed as completed** on 2026-12-02 by webslm 0.5.0 (a GGUF reader and
  pre-quantized Q8_0 checkpoints). The page pinned webslm 0.5.0 from
  [PR #51](https://github.com/maxgfr/neoteny/pull/51) and pins 0.19.1 since
  [issue #60](https://github.com/maxgfr/neoteny/issues/60) (no change to the API the page uses;
  CI's web job, gate PW and the demo-session replay pass with it). It still hands webslm the f32 export (119.6 MB, against 32.7 MB for the
  Q8_0 file), so what it downloads has not changed. Loading the Q8_0 GGUF through webslm's new
  reader needs page code and a new PW reading; that is not done.
- Not measured: Safari, a 2020-class x86 laptop, a night in the browser.

## Transparency note

- In an earlier commit a local temporary path appeared in `docs/demo/tau_choice.json`. It was fixed
  by [PR #28](https://github.com/maxgfr/neoteny/pull/28). The git history was deliberately not
  rewritten, so that the commit SHAs pinned by the jobs and the docs stay valid for reproducibility.
- The dataset [`maxgfr/neoteny-world`](https://huggingface.co/datasets/maxgfr/neoteny-world) was
  recreated on 2026-12-02 (revision `47c3508f6a1986857c3056fc747aad31641496da`) to drop raw error
  text from the synthetic-data tooling that had leaked into an early commit of its history. A
  backup of the pre-recreation dataset is kept privately by the maintainer. The new revision holds the same 31 files; only provenance strings of the GLM caches and
  the card were rewritten, and every file a job reads is byte-identical. The repository's pins moved
  from `db04188c…`, `e6142169…` and `8b3291b5…` to the new revision
  ([`REPRODUCE.md`](../REPRODUCE.md#the-dataset-revision)).

## Spend

HF Jobs spend, from `hf jobs ps -a` on 2026-12-04 (227 jobs), running time × list price: **$21.34**.
The budget was $20; the owner raised it to **$30** before pilot v3 was launched. On 2026-12-03 (207
jobs) the spend was $18.81; pilot v3 (issue #54) added 20 jobs and $2.53. At the close (161 jobs)
the billed figure was about $15.4 against $14.96 at list price; the job list does not show where the
difference comes from. Carried over, the billed total is about **$21.7** (issue #5 added about
$0.13, pilot v3 about $2.53). GLM 5.3 flash ran on the owner's machine (no HF cost). List prices: l40sx1 $1.80/h,
a10g-small $1.00/h, l4x1 $0.80/h, t4-small $0.40/h, cpu-upgrade $0.03/h, cpu-basic $0.01/h.

| Milestone | Jobs | Cost (list) |
|---|---:|---:|
| M0: data, K0c, J0, G1-mini ([`M0.md`](M0.md)) | 26 | $1.78 |
| M1: smoke runs ([`M1.md`](M1.md)) | 11 | $0.83 |
| M2: gestation, G0, twin, export, and the G0t addendum ([`M2.md`](M2.md)) | 7 | $2.56 |
| M3: thresholds and G1 ([`M3.md`](M3.md)) | 2 | $0.23 |
| M3b ([`M3b.md`](M3b.md)) | 4 | $0.37 |
| M5a ([`M5a.md`](M5a.md)) | 3 | $0.62 |
| M6: the visitor probe ([`M6.md`](M6.md)) | 3 | < $0.01 |
| Demo build, #31, #33, #38 ([`DEMO-BUILD.md`](DEMO-BUILD.md)) | 37 | $1.61 |
| #36 nights ([`NIGHTS.md`](NIGHTS.md)) | 5 | $0.75 |
| #37 pilot ([`PILOT.md`](PILOT.md)) | 25 | $2.53 |
| #42 pilot rerun ([`PILOT.md`](PILOT.md)) | 22 | $2.34 |
| #39 host build ([`HOST.md`](HOST.md)) | 12 | $1.33 |
| cancelled, or empty (0 s) | 4 | $0.00 |
| **At the close** | **161** | **$14.96** |
| closure (#3): dataset backup and recreation | 4 | < $0.01 |
| #47: τ_open and the day constants on a clean null, G0 through the day path ([`M3.md`](M3.md), [`M2.md`](M2.md)) | 3 | $0.01 |
| #48, items 5 and 1: pilot v2 and the learning-rate sweep ([`PILOT.md`](PILOT.md), [`LR.md`](LR.md)) | 20 | $3.61 |
| #48, final pass: the LoRA re-read of #47, the demo constants on a clean null (one launch cancelled before it ran) ([`M3b.md`](M3b.md), [`DEMO-BUILD.md`](DEMO-BUILD.md) §10) | 8 | $0.09 |
| #12: credit readings, day-only eviction, two seed checks ([`KV.md`](KV.md)) | 4 | $0.01 |
| #54: W3 on 30 dev visits under both demo constant sets (two launches cancelled before they ran) ([`DEMO-BUILD.md`](DEMO-BUILD.md) §11) | 4 | < $0.01 |
| #5: the parent's statistics (LFM3-1.7B-Base) and three write-gate arms at day level (one check job failed on loading the model) ([`PARENT.md`](PARENT.md)) | 3 | $0.13 |
| **Total on 2026-12-03** | **207** | **$18.81** |
| #54: pilot v3, two drivers, 16 night jobs and the report (the first report job failed on a network timeout) ([`PILOT.md`](PILOT.md)) | 20 | $2.53 |
| **Total** | **227** | **$21.34** |

By flavor, recomputed from the job list on 2026-12-04: a10g-small $12.94 (88 jobs), l40sx1 $4.54
(12), t4-small $1.88 (20), l4x1 $1.29 (3), cpu-upgrade $0.68 (83), cpu-basic $0.01 (21).
