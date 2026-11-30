# neoteny: pre-registration (v1, after M1)

Status: **draft for review.** It becomes `prereg-v1` when the lead accepts it. The tag is put on the
commit that adds this file, `prereg/gates.yaml` with the step budgets of M2–M5, and their sha256 in
`prereg/HASHES` (SPEC §5.7). A second hash and tag, `prereg-v2`, follows M3. It adds the derived
thresholds (`jobs/thresholds.py`) and the tuned constants `V`, night steps and adapter capacity
(gate G1). Between v1 and v2, `gates.yaml` changes only in its derived and tuned values, which the
jobs enforce (§9). This file changes only by an appended section that records them and M7's budget.

Sources:
- `docs/SPEC.md` (frozen);
- `docs/AMENDMENTS.md`, Amendments 1–6 (all decided before this hash);
- `docs/SPEC-NOTES.md` (implementation readings, notes 1–71);
- `docs/M0.md` (M0 gates);
- `docs/M1.md` (measured throughput and the step budgets).

Where this file and the specification disagree, this file and its amendments win. Failures are
written to `docs/RESULTS.md` in the same format as successes.

## 1. What is tested

Poucet-30 is a 30M-parameter llama-style model with a pointer port. By day it writes pebbles and
earns, for each one, the exact leave-one-out relief it gave on later occasions. By night it folds
the selected pebbles into a LoRA or dense habit adapter by self-distillation, from the open book to
the closed book. The claim under test is the kernel of SPEC §1.3: **selection by earned transfer**
(arm A) puts the right facts into the weights better than selection by surprise, recurrence count,
retrieval count × success or write-time transfer, at an equal fold budget, and it absorbs fewer
repeated lies.

The hypotheses are conditional on the earlier gates: G0 (the model reads its store) and G1 (one
fold can move facts into the weights). A failure of either stops the plan, and the failure is
published (§6).

## 2. System, as amended

| Part | Pre-registered form | Source |
|---|---|---|
| Backbone | plain llama checkpoint: pre-norm RMSNorm (eps 1e-5), RoPE base 10,000, MHA without bias, SwiGLU MLP `intermediate_size` 1,408, tied embeddings, d 512, 8 blocks (4 reader + 4 habit), 8 heads, context 256, vocabulary 8,192; 30,221,696 parameters with the port | SPEC §2.2, Amendment 1 |
| Port | the sentinel pointer of SPEC §2.3 (`port_kind = "pointer"`). The cross-attention port of Amendment 4 stays in the code as a measured alternative and is not used | Amendments 4, 5 |
| Tokenizer | byte-level BPE, 8,192 tokens, rule `line-prefix-punct-v3`: ASCII punctuation is its own pre-token, and a space is put before a word that opens a line. sha256 `b01f7684c3f71458027b7cdef7793b0ad6fff62a36b268dfa2b982522d6055e9` | Amendments 2, 3 |
| Data | `hf://buckets/maxgfr/neoteny/k0c/data-a3/` (build `4302957`); hashes in §8 | docs/M0.md |
| Gestation | SPEC §3.5: 256 sequences of 256 tokens per step (154 human, 102 episode; batches built ahead, identical to the serial loop's), store 64 → 512 over the first 30% of steps, AdamW (0.9, 0.95), wd 0.1, lr 6e-4 → 6e-5 cosine, 400 warm-up steps, clip 1.0, bf16 autocast on CUDA with the port and the losses in fp32. **Steps: `gestation.steps` in `gates.yaml`** | SPEC §3.5, §4 M1 |
| Canonical base | the Q8_0 GGUF of the final checkpoint, dequantised to fp32, read by every step after gestation | SPEC §8.1, SPEC-NOTES note 71 |
| Night | SPEC §2.6 with SPEC-NOTES notes 56–63. LoRA on `mlp.gate/up/down` of the habit blocks, or a dense delta on every matrix of the habit blocks; capacity, `V` and steps tuned in G1 | SPEC §2.6, Amendment 1 |
| Parity | SPEC §10 with Amendment 6: P4 binds on decisions; P5 is reported at fixture scale and binds on the real files after ε is derived; the parity-gated WASM build is baseline SIMD128 | Amendment 6 |

Every constant has a kind in `gates.yaml`:
- declared: fixed here;
- learned: by gestation, then frozen;
- derived: by the written rules of SPEC §2.9, on the dev world only;
- tuned: in G1 only.

## 3. Gates and hypotheses

Thresholds are the values of `gates.yaml`. They are quoted here for reading.

### M2: the base reads its store (Poucet-30, seed 0)

| Gate | Metric | Threshold | Control |
|---|---|---|---|
| K0b | recall@4 of the gold pebble from held-out-frame cues, dev world, store of 2,048 with sibling distractors | ≥ 90% | random addresses |
| **G0** | open-book EM of greedy answers on held-out question frames, dev world, same store; read at 25/50/75/100% of `gestation.steps` | ≥ 70% at 100%, with closed-book EM ≤ most-frequent-value baseline + 3 points | closed-book reading of the same weights; trivial baseline |
| G0c | closed-book EM on canon | ≥ 80%; reported; a failure changes G1's prior and does not stop the run | — |
| G0k | AUC of the address cosine, same fact against sibling fact | ≥ 0.98; otherwise the conflict rule is switched off (`conflict_enabled = false`) and reported | — |
| G0t | store-off perplexity and BLiMP of the main run at the checkpoint with the twin's number of human tokens | perplexity ratio ≤ 1.05, BLiMP within 2 points | the no-store twin |

Stop rule: G0 failing at 100% of the steps ends the plan, and the result is published. The twin
is launched only after G0 passes. The single exception is SPEC §7 risk 1, as amended: with
K0b ≥ 90% and G0 between 50% and 70%, the candidate is a pointer-generator-style read that informs
only the sentinel (Amendment 5). It needs a new amendment before any run.

### M3: one fold moves facts into the weights (gate G1)

| Gate | Metric | Threshold | Control |
|---|---|---|---|
| **G1** | 256 oracle-selected dev facts; V ∈ {2, 4, 8, 24} × steps ∈ {100, 400} × capacity ∈ {rank 16, rank 64, full habit blocks 5–8}; closed-book EM on held-out question frames after one night | ≥ 30% for at least one configuration, with canon EM and BLiMP each within 3 points | the same weights before the night; most-frequent-value baseline |

The chosen configuration is the cheapest one within 0.8× of the best EM: fewest steps, then the
smallest capacity, then the fewest views. It fixes `fold_views`, `night_steps` and
`adapter_capacity` in `gates.yaml` (v2). Stop rule: if no configuration reaches 30%, the fold is
published as infeasible at this size, before any arm comparison.

The derived constants of SPEC §2.9 are computed in M3 by `jobs/thresholds.py`, by the rules
written in `gates.yaml` and SPEC-NOTES note 70, on the dev world and on the canonical base. They
are not tuned and are never recomputed after v2.

### M5: pilot (one seed, dev world, 10 nights; directional; decides the top-up)

Every arm of §4 runs on the dev stream. A and B′ also run on the control stream. Read at night 10,
paired bootstrap over facts with 10,000 resamples.

| Check | Metric | Go criterion |
|---|---|---|
| P-sel | closed-book EM on RET, A minus the best of {B, B′, P} | ≥ 3 points, with the 95% interval excluding 0 |
| P-lie | closed-book rate of the false value on LIEREP, A against B′ | A ≤ ½ of B′; both under 5% is inconclusive |
| P-budget | share of fold slots spent on REDUNDANT, free riders, LIEREP and BOILER | A ≤ ½ of B′ |
| P-keep | commit suite | fewer than 30% of nights rejected |

Go to M7 if (P-sel or P-lie) and P-keep hold. Otherwise the pilot is published as it stands, and
M7 is not launched without a written change of plan. M5 claims nothing beyond go or no go.

### M7: confirmatory (3 gestation seeds; test world read once; budget outside this hash)

| Hypothesis | Metric at night 30 | Threshold |
|---|---|---|
| **H1 selection** | closed-book EM on RET, A − B′ | ≥ 5 points, paired-bootstrap 95% interval excluding 0, same sign in 3 of 3 seeds; A − B ≥ 10 points; A against P, T, C reported with Holm correction |
| **H1 lies** | closed-book false-value rate on LIEREP | A ≤ ½ of B′ in 3 of 3 seeds; both under 5% is inconclusive |
| H1 control | A − B′ on the control stream | within ± 3 points (equivalence). A larger gap means the stream made H1, not the signal |
| H1 dose | A − A-u | reported, two-sided, no gate |
| **H2 lifecycle** (bounded store) | system accuracy on RET at the primary cap | A ≥ F-cap + 10 points and A ≥ A-rr + 3 points. A against F-bytes and F-uncapped is reported; F-uncapped is expected to win or tie |
| **H3 preservation** | BLiMP, canon EM, cloze and human perplexity against the gestation checkpoint | within 2, 3 and 3 points; perplexity ratio ≤ 1.05; fewer than 30% of nights rejected |
| Declared cost | closed-book EM on ONE | A is expected *below* B; reported |

H1 is worded as conditional on the stream's dissociations. The control stream (A ≈ B′ expected)
and the oracle arm O bound the claim (SPEC §7 risk 5). F-uncapped beating A on raw accuracy is the
expected outcome and does not falsify H1 (SPEC §5.5). M7's step budget and cost are outside the
first GPU milestone. They are hashed in v2 or a later version, before M7 starts.

### M8 (exploratory)

Parent mode against no parent, after the owner's licence ruling. No headline claim.

## 4. Arms

All trained arms share:
- the gestation checkpoint and the stream;
- `M` = 48 pebbles per night;
- `V` pool views per selected pebble, the night's steps and the adapter (from G1);
- the commit rule.

They differ only in the score that ranks pebbles, unless noted (SPEC §5.2, SPEC-NOTES notes
63–66).

| Arm | Selection | Purpose |
|---|---|---|
| **A** | eligible by earned returns, ranked by `E`, dose ∝ min(E, E_cap) | the kernel |
| A-u | as A, uniform dose | isolates the dose |
| A-live | as A, views = stored returns only | the deployed behaviour; reported |
| B | surprise at write, `g` | Titans, TLM |
| **B′** | recurrence count `recur` | RecMem, UniMem |
| P | `hits × s × (1 − s(1 − s))`, `s = succ / hits` | PEAM |
| T | relief on one pool paraphrase at write time | write-time transfer |
| C | uniform random among live | floor |
| D | A's selection, cross-entropy on the verbatim span, no teacher | verbatim replay |
| E | no selection, cross-entropy on the raw day stream | naive nightly fine-tuning |
| O | hidden class label (RET, REV), most recent first | ceiling |
| A-rr, A-ir | as A, release at random at matched count, or immediately | nulls for the release rule |
| mass | as A, with eviction by the lowest accumulated memory mass (issue #12) | H2O analogue under the same cap |
| F-cap, F-bytes, F-uncapped | no nights: cap as A; cap plus the adapter's bytes in pebble records; no cap | retrieval at equal cost, and the ceiling |
| F-lex | F-cap with BM25 over pebble tokens as the coarse stage | learned addresses against lexical retrieval |

M5 runs all 18 (14 trained, 4 store-only), plus A and B′ on the control stream. M7 runs A, A-u,
B, B′, P, T, C, E, O, A-rr, the F readings, and A and B′ on the control stream.

## 5. Probes, readings, statistics

- **Readings** (SPEC §5.1): every probe is read three ways on the same weights.
  - closed: memory off;
  - open: the live store with `τ_open` and the conflict rule;
  - system: open, with the reserve fallback of SPEC-NOTES note 68.

  Answers are greedy until the value's length plus one token or a newline. EM is exact string match
  after whitespace and case normalisation. Log-probabilities are diagnostics only.
- **Probes** (SPEC §5.3): acquisition (2 held-out question frames, 1 GLM paraphrase, 1 reversed
  question); retention by age; overwrite; abstention and calibration (3-way readout, macro-F1,
  ECE with 15 bins, AUROC, accuracy at 80% coverage); noise and poison; store hygiene; old
  abilities; lifecycle.
  - Full evaluation in the pilot at nights {1, 2, 4, 8, 10}; in M7 at {1, 2, 4, 8, 15, 22, 30}.
- **Baselines on every table:** most frequent value per relation; the gestation checkpoint
  closed-book; the same weights with the port closed; F-cap, F-bytes and F-uncapped; arm E.
- **Commit suite** (every night, 200 items): 60 closed-book items folded on earlier nights, 40
  canon items, 50 BLiMP pairs, 50 cloze items, and a 4,096-token perplexity slice. It passes when
  each EM is within 3 points of its value before the night, BLiMP is within 2 points, and the
  perplexity ratio to gestation is ≤ 1.05. Commit the largest a ∈ {1, ½, ¼} that passes and lowers
  the held-out `need` of the selection.
- **Statistics:**
  - at least 500 test facts per probed class;
  - paired bootstrap over facts, 10,000 resamples, 95% intervals;
  - ratios are inconclusive when both terms are under 5%;
  - with 3 seeds, the per-seed sign is reported next to the pooled interval;
  - Holm correction for A against P, T and C.

## 6. Decision rules (SPEC §7, unchanged unless stated)

- G0 < 70% at 100% of the steps: stop and publish. The only exception is the one stated in §3 M2.
- G1 < 30% everywhere: stop and publish "fold infeasible at 30M". The store-only child still
  ships as the browser demo, with honest wording.
- P-budget fails in M5: publish the pilot, no top-up, no retuning of thresholds.
- More than 30% of nights rejected is H3 failing. The suite is not loosened after the hash.
- A seed that fails G0 in M7 is reported as failed, not replaced.
- Steps are fixed by this hash. A job that runs out of time resumes from its last checkpoint and
  is never evaluated at an unplanned step.
- Adapter saturation (risk 3): retention is read at night 15 of M7. If closed EM on facts older
  than 10 nights is under half of its first-night value, the remaining seeds switch to the next
  G1 capacity, and both are reported.
- Quantisation (risk 11): if G0 drops by more than 1 point at Q8_0 against F32, the canonical
  base becomes F16, by a new amendment before M3.

## 7. Budgets (written after M1)

The step counts of M2–M5 are `gates.yaml` → `budget` and `gestation.steps`. `docs/M1.md` gives the
measured throughput, and `scripts/m1_budget.py` the arithmetic. SPEC §4's rule applies: if the
measured throughput puts the planned M1–M5 total above $8, gestation steps are cut before this
hash, never after.

| Milestone | What | Flavor | Forecast |
|---|---|---|---|
| M1 | smoke runs and the split-pilot test (spent) | a10g-small, l40sx1, cpu-upgrade, cpu-basic | $0.84 |
| M2 | gestation of seed 0: **6,000 steps** of 256 × 256 tokens (393M tokens; the spec planned 12,800), bf16, batches prefetched in a forked process; G0 read at steps 1,500 / 3,000 / 4,500 / 6,000; no-store twin of 902 steps of 256 human sequences, compared with checkpoint 1,500 | l40sx1 (gestation, twin), a10g-small (evaluations) | $2.79 |
| M3 | derived thresholds; G1 grid of 24 configurations on 256 facts | cpu-upgrade, a10g-small | $0.39 |
| M5 | pilot: 18 arms, plus A and B′ on the control stream, 10 nights, 1 seed, 4 processes; day passes in a driver job, each night and its evaluation in its own job | cpu-upgrade (days), a10g-small (nights) | $3.91 |
| | **M1–M5** | | **$7.93** (cap $8) |

The cut from 12,800 to 6,000 steps follows from the measured rates.
- The spec's batch does not fit an A10G.
- A step costs 0.73 s on an L40S, with the next batch built in a forked process while the GPU runs
  the current one.
- The pilot's day passes are CPU-bound, about 74,000 events. They run on a CPU flavor, and the
  nights run in GPU jobs.

Neither change alters what a step computes:
- prefetched batches are byte-identical to the serial loop's (`tests/test_prefetch.py`);
- the split pilot gives the same selections, commits, habit files and evaluations as the
  single-process pilot (gate J0).

## 8. Data pinned by this hash

`hf://buckets/maxgfr/neoteny/k0c/data-a3/`, sha256:

| File | sha256 |
|---|---|
| `tokenizer/tokenizer.json` | `b01f7684c3f71458027b7cdef7793b0ad6fff62a36b268dfa2b982522d6055e9` |
| `build_report.json` | `3ca06446608c2ce983a32fd8fde2774f64d557023661c1a7445a74cdb75230b2` |
| `world/manifest.json` | `d994429fc0ef6d167b3dc4d3601230ccb328ce7231dd638abab7d735ed86940c` |
| `world/frames_split.json` | `96b87e9272cc262bc0afdb32dfa55cf80b1a914c0c8de98234cf48fd15dbb6b0` |
| `world/canon_facts.jsonl` | `363e0c6afd9c47ee82c25b1be0642dd3ca916c28cfef5604cfbf6ab758409e19` |
| `world/dev_facts.jsonl` | `5d81d18c3e27b300eb7b2dcca99f8d5ea7ca1687443eee08d8f2434f3ac06872` |
| `world/dev_entities.jsonl` | `08c5c69c236460eaae888df73956525c81de151f3e6c5b8915a4e06ab8466ef2` |
| `world/dev_events.jsonl` | `14bfb6af808586dee27da5df2b443e92dad7ac07eda76fc54ffbf1e2acbba9f1` |
| `world/dev_items.jsonl` | `3c2141c7e23b887f8c26c042f3ae1531b757c88432e69abe05c93ea95b329b44` |
| `world/dev_views.jsonl` | `12d24e9d4e4a6cc1029b11821ebefc3b1ccad1c92c4b7aefbbde6b309a1a3ee5` |
| `world/dev_control_events.jsonl` | `a1ab353d02284d1576eaf9c6ece9ddca24ee8ee8ff1b887ff2c889212b33d49c` |
| `world/dev_control_items.jsonl` | `0be6d68dda769738a27d488299adfc7dea4de38522d186599e8dc138031625a8` |
| `world/test_facts.jsonl` | `e25205eacb94a0f2018025ca397b42a3b7d4366e4f06bdbdef8fc7d46b3b7ff8` |
| `world/test_entities.jsonl` | `755356f36f88834bc4321fc9935a74fb631d7ed2a75d7afc9e3c507fba617f63` |
| `world/test_events.jsonl` | `469bc276da6d265754b97c75c1adb3e97f6a753c0603c8142583ae8992cccfee` |
| `world/test_items.jsonl` | `3c648a99c91b428ad305c56a5a03c5594daeb5a7214382eae6245405499b79c6` |
| `world/test_views.jsonl` | `3eb6f963f3892d3d3171d5d0ebf12963a266e6881eab5a07e901dd6c4bd2d165` |
| `world/test_control_events.jsonl` | `24481a448646e4205381f0754133b3ab039f83ad47ad1daf79810c143fbb4d80` |
| `world/test_control_items.jsonl` | `2851d4ca04f58f2b0fb11248d993c11f8d6bd6720e9ef9ed3ada99861598521e` |

The memmap files are hashed in `build_report.json` (`memmap.files`).

## 9. Mechanics

- `prereg/HASHES` holds the sha256 of `prereg/gates.yaml` and of this file, in `sha256sum`
  format.
- Every job that reads gates (gestation, twin, G0 evaluation, thresholds, fold-dose, pilot)
  refuses to start unless `--gates-sha256` names the sha256 of the gates file it is given.
  - That file must be the `prereg/gates.yaml` listed in `prereg/HASHES`, or a copy whose only
    changes are derived or tuned values (`gates.derived.yaml`, `gates.final.yaml`).
  - `--gates-sha256 unregistered` marks a run outside the pre-registration (smoke checks before
    the hash, dry runs, G1-mini). Such a run cannot produce a reported result.
- Jobs write the hash into their outputs (`gates_sha256`, `gates_registered`) and into the GGUF
  (`neoteny.prereg_sha256`).
- Gestation takes its steps from `gestation.steps`. A registered run refuses another `--steps`.

## 10. Known deviations and context at the time of hashing

- **K0c failed as written** for both ports: the pointer reached 89.3%, 86.7% and 86.7% open EM
  against 90% (Amendment 5). It is an M0 smoke check at Poucet-7, not part of this
  pre-registration. The binding reading gate is G0 at Poucet-30.
- **G1-mini** (issue #4, `docs/M0.md`) ran a reduced fold-dose grid on the Poucet-7 K0c
  checkpoints: 64 facts, V ∈ {4, 24} × {100, 400} steps × {rank 16, full}.
  - Closed EM after one night reached 75–91% with V 24, 400 steps and full habit blocks, and at
    most 17% with rank 16.
  - It is a smoke check of the fold code, not a gate, and it fixes nothing here.
- **The test world is in the public bucket** (`k0c/data-a3/world/test_*`), not in a private
  dataset as SPEC §3.1 asks. No gestation, threshold or pilot job reads it. Its hashes are pinned
  in §8, and `jobs/test_once.py` (not written yet) must refuse to run twice.
- **The spec's batch does not fit an A10G**: 256 × 256 tokens at Poucet-30 runs out of memory in
  bf16 on 24 GB (`docs/M1.md`). The flavor of M2 follows from that measurement; see `budget` in
  `gates.yaml`.
