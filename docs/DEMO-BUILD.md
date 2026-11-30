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

## 2. Continued gestation

## 3. Read threshold

## 4. Results

## 5. Publication

## 6. Jobs and cost
