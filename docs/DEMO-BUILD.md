# The demo build of Poucet-30 (exploratory)

Issue #24. **Exploratory: outside the pre-registration `prereg-v1`.** Nothing here changes a
registered gate, threshold or verdict of M2 and M3. The canonical base stays Poucet-30 seed 0,
step 6,000 (`maxgfr/poucet`); the demo build is a separate model, continued from it, published
apart as `maxgfr/poucet-demo`, so that the browser demo works on what a visitor types.

The M6 probe (docs/M6.md §4) found two failures of the canonical base on the demo's path:

1. *Phrasing.* On 314 facts and questions typed as a visitor types them, open-book EM is 0%. The
   address finds the fact's pebble (rank 1 for 70%), but the pointer does not read it (memory
   mass 0.004 at the first answer token against 0.95 in the dev world), and the model answers in
   the child-transcript style of its human text ("*CHI: …").
2. *Threshold.* The derived τ_open (0.879, one-sided) blocks the day path even in distribution
   (2.5% against 68.8% without it).

## Rules written before the results

These rules were committed before any checkpoint of the demo build was read.

**Data.** Relations, slot vocabularies and frames come from GLM 5.3 flash only; items are
rendered programmatically. Frames are split by frame id into train, dev and test. The 314 probe
items are never trained on; any frame that could render a probe item, or that shares at least 2
literal word 3-grams with a probe text making half of its own, is dropped. The probe is read once,
on the selected build and on the canonical base.

**Checkpoint selection (dev only).** Checkpoints every 1,000 steps and the last one. A checkpoint
is admissible if, on the dev world, G0 open EM ≥ 79.4% (the base's 84.4% − 5 points), canon EM ≥
88.2% (93.2% − 5) and BLiMP ≥ 68.1% (70.1% − 2). Among admissible checkpoints the one with the
highest open-book EM on the visitor dev visits through the day path read without τ_open is
selected (τ_open is not yet chosen at that point); ties go to the earlier checkpoint. If none is
admissible, the last checkpoint is selected and the failure is reported.

**Day constants.** `jobs/thresholds.py` derives every constant of SPEC §2.9 on the selected
build by the registered rules (dev world), including the one-sided τ_open (τ_one). Then τ_open
is chosen among three candidates:

- τ_one: the one-sided rule (99th percentile of the top-1 address cosine with no pebble of the
  queried fact);
- τ_bal: the two-sided rule: on the selected build, day path read without τ_open, the address
  cosine of the gold pebble of answerable questions (the fact was written) against the top-1
  cosine of questions about facts never stated (no pebble of the fact in the store); τ_bal
  maximises the balanced accuracy, averaged over the two dev worlds (visitor dev visits and the
  dev-world control);
- none (τ_open = −1): the top-4 pebbles are always read; the port's sentinel and the three-way
  readout alone keep the page from answering what it was never told.

Each candidate is read through the day path on the two dev sets. A candidate is admissible if,
averaged over the two dev sets, its rate of "does not know yet" on questions about facts never
stated is at most 10 points below τ_one's, and its rate of memory readout on those questions is at
most 10 points above τ_one's (τ_one is admissible by construction). Among admissible candidates
the one with the highest mean open-book EM (visitor dev answerable questions, dev-world control)
on the day path is chosen; ties go to the higher τ_open.

## 1. Data: the visitor-style world

GLM 5.3 flash wrote **frames** (sentences with slots) and **slot vocabularies**, never finished
items (`neoteny/glm/demo_world.py`, `scripts/glm_demo_world.py`). Everything else is programmatic
and seeded (`neoteny/demo/world.py`, `scripts/demo_world.py`), so every gold answer is a slot value
copied verbatim into the fact. Calls: the model always named (`zai/glm-5.3-flash`), one call per
prompt from an empty directory, JSON output, at most 2 at a time, at least 1 s apart, with a
resumable cache keyed by the prompt's sha256; at most 2 retries of a rejected reply.

| Prompts | Attempts | Rejected replies | Relations | Vocabulary values | Frames accepted | Dropped (shared by two relations / probe overlap) | Kept |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 372 | 401 | 35 | 48 (47 with frames in every split) | 1795 values in 29 classes, 40 kin words, 56 animals | 2636 | 24 / 104 | 2508 |

| Kind | train | dev | test |
|---|---:|---:|---:|
| fact | 555 | 121 | 121 |
| question | 552 | 127 | 127 |
| correction | 540 | 96 | 96 |
| reversed | 125 | 24 | 24 |

Eval visits: dev 30 visits, 695 lines; questions: 455 about stated facts, 120 about corrected facts, 240 about facts never stated; test 30 visits, 715 lines; questions: 475 about stated facts, 120 about corrected facts, 240 about facts never stated. Mean latency 33 s per reply.

Published in `maxgfr/neoteny-world` under `visitor_world/` (revision `8b3291b57b374e900be1231a4a78f4cc1d7a8154`) with every prompt, every attempt and a section of the dataset card. GLM ran on the owner's Mac (no HF cost): 401 calls.

**Rendering.** A visitor binds each person once (`{kin}`, `{name}`: "my sister Amara") and each pet
once (`{animal}`, `{pet}`), so all the facts of one visitor agree. A fact fills a fact frame; its
question fills a question frame of the same relation whose slots all appear in what the visitor
said; the gold answer is the value exactly as it was typed. Quick-style frames lowercase the
filled names and values half of the time. Facts may be typed two to a line ("my brother lives in
Oslo and my dog is called Rex"), and some are corrected later ("actually my sister moved to
Porto"); the gold answer is then the corrected value.

**Eval visits** (`visitor_world/eval_{dev,test}.jsonl`, rendered once from dev or test frames,
seed 0): 30 visits per split, each with up to 20 facts fed as lines, then 4 corrections, then the
questions: one per fact (the corrected value for the 4 corrected facts) and 8 about facts the
visitor never stated (no gold answer: they measure the unknown readout).

## 2. Continued gestation

`jobs/demo_gestate.py` (l40sx1) starts from the weights of the canonical base's checkpoint
(`runs/g0/seed0/ckpt_6000.pt`; same model, same tokenizer) with a fresh AdamW (betas, weight decay
and clipping of the gates file), bf16 autocast, the same losses as gestation (SPEC §3.5) and one
more: at a question about a fact never stated, nothing is rewarded at the answer position and the
sentinel loss `−log α_0` (weight 0.5) asks the port not to read. Each step has 192 sequences of
256 tokens (a first sanity run with 256 sequences ran out of GPU memory: the visitor stores add
pebbles to encode):

| Part | Sequences per step | What |
|---|---:|---|
| human text | 58 (30%) | store off, as in gestation (replay) |
| original episodes | 67 (35%) | world episodes of SPEC §3.5 with their in-batch store of 512 pebbles (replay: G0 and canon EM) |
| visitor episodes | 67 (35%) | below |

**Visitor episodes** (`neoteny/demo/episodes.py`), in the page's exact format. The page feeds a
typed line as `line + "\n"`; the day cuts it into events and writes an event as a pebble whose span
is the event's tokens (the newline included) and whose cue is the last 16 tokens fed before it. A
line ending with `?` is answered in a fresh context, `<|bos|>` + the question, greedily until a
newline. In training, a visitor (one store of 256 pebbles, read by 15 sequences) has 96 facts,
typed as a transcript of lines and written as pebbles exactly as the day writes them, plus
distractors (facts of other visitors 45%, world facts 30%, human spans 15%, noise 10%). Each
visitor sequence opens with a question right after `<|bos|>` and continues with lines of these
kinds: question and value (50%), question about a corrected fact (10%), question about a fact never
stated (15%), reversed question (5%), the fact in another frame (5%), human line (15%). Human lines
in visitor sequences never contain `*`, so a transcript speaker tag ("*CHI:") never follows a
visitor's question; value tokens are never closed-book targets (as for world facts).

Schedule: 3,000 steps; AdamW peak learning rate 2e-4 (a third of gestation's), 100 warm-up steps,
cosine to 2e-5; gold forcing decays from 1 to 0 over the first 15% of steps; stores of 512 pebbles
(world) and 256 (visitor) from the start; checkpoints at 1,000, 2,000 and 3,000 steps.

Job `6b0e86106c5d61fff192ebf5` (l40sx1, image mode, 2,244 s running, 0.74 s per step). At step
3,000: open-book value NLL 0.07 nats and memory mass 0.97 at answer tokens (both worlds pooled),
sentinel loss 0.003 at questions about facts never stated (mass 0.003 there in training).

**Checkpoint selection (dev, by the rule above).** World metrics read on each checkpoint's Q8_0
export (`jobs/demo_eval.py --parts world`, a10g-small); visitor dev and control read through the
day path without τ_open, with the canonical base's derived day constants (τ_open not chosen yet).

| | canonical base | step 1,000 | step 2,000 | **step 3,000** |
|---|---|---|---|---|
| G0 open EM, dev world (admissible ≥ 79.4%) | 84.4% | 86.1% | 85.7% | **85.9%** |
| G0 closed EM | 1.0% | 0.8% | 0.6% | 0.8% |
| canon EM (≥ 88.2%) | 93.4% | 92.2% | 92.0% | **94.3%** |
| BLiMP, 67,000 pairs (≥ 68.1%) | 70.1% | 69.7% | 70.1% | **70.5%** |
| human perplexity, memory off (reported) | 50.5 | 55.8 | 53.4 | 55.0 |
| **visitor dev, day path, no τ_open** (575 answerable questions) | 0.0% | 47.7% | 45.7% | **49.0%** |
| control (80 dev-world facts), same | 66.2% | 67.5% | 70.0% | 67.5% |

All three checkpoints are admissible; step 3,000 has the highest visitor dev EM and is selected.

## 3. Read threshold

## 4. Results

## 5. Publication

## 6. Jobs and cost
