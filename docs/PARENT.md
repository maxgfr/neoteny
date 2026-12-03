# The parent-relative write gate (issue #5; exploratory, outside the pre-registration)

**This is exploratory work outside `prereg-v1` and outside `prereg/prereg-v2.md`.** Nothing here is
registered or gated, and there is no headline claim: every number below is a measurement,
reported whichever way it goes. No file of `prereg/` is changed and no verdict of `docs/PILOT.md`,
`docs/KV.md` or `docs/REPORT.md` is rewritten. This plan was committed before any job of this
issue ran.

**What was seen before this plan was written.** The day logs of the ledger arm of `docs/KV.md`
(`runs/kv-mass/evict/seed0/ledger/day_0000.json` and `day_0007.json`), which run the current gate
on this setup: on day 0 it writes 258 of 291 events (89%), and on day 7 527 of 616. No parent
statistic had been computed, and no other arm had been run.

## Question

The write gate of the day (SPEC §2.5 step 5) writes an event when its surprise `g` (the sum of the
three largest token losses, open-book) exceeds the write percentile of the last 512 values.
Surprise alone also admits what nobody could predict: noise, and lies ("Surprise Alone Learns
Lies", 2610.39840). Idea A of `docs/research/05-novelty-check.md` subtracts what a larger model
finds surprising too: **parent-relative (reducible) surprise**, the child's loss minus the parent's
loss on the same string, in bits per UTF-8 byte because the tokenizers differ (SPEC §2.8). The
known risk, stated in the same note: a general parent has never seen the user's private facts, so
it is as surprised by them as the child, and reducible surprise may be near 0 exactly where memory
matters. Learning progress, the relief a pebble gives after a tentative write, is the proposed
remedy.

This file asks, on the day only (no night): at an equal number of pebbles written, what does each
gate admit, by class, and what does the day path read back?

## The parent

SPEC §2.8 names LFM3-1.7B. It exists on the Hub (Liquid AI, October 2026). It is used here in its
pre-trained form, **`LiquidAI/LFM3-1.7B-Base`, revision `52affabf8b04f9e77dda82287582feff984472a0`**:
the same architecture and weights family as `LiquidAI/LFM3-1.7B` before post-training, which is the
form whose loss on raw text means "how predictable is this text"; the chat-tuned form's loss on
raw text also reflects its chat format. It runs through `transformers` 5.25.1 with the model's own
code (`trust_remote_code`, pinned with the revision). (This plan first named 5.12.1, the version in
the model's `config.json`; a check job on 12 events, before any statistic was read, showed that
the model's code imports a function 5.12.1 does not have.)

**Licence ruling (the question SPEC §2.8 left open).** Both forms are under the **LFM Open License
v1.0** (`LICENSE` of the repository at that revision). It grants a perpetual, worldwide, no-charge
copyright licence to reproduce and distribute the Work and derivative works, Apache-2.0 style. Its
one restriction is commercial: commercial use by an entity with annual revenue of 10 million US
dollars or more is not licensed (section 5); non-commercial and research purposes are not
restricted. It has no clause on the model's outputs. The project's reading, for this issue:
- **Allowed**: running the parent for public research, and publishing per-event losses and
  statistics computed from it. A loss is a number about our text; it is not the Work or a
  derivative of it. Nothing of the parent (weights, code or generated text) is redistributed.
- **Not exercised**: the use SPEC §2.8 actually asked about, LFM3 text shaping the child's weights
  (the restater and the memory editor of M8). This issue generates no parent text and trains
  nothing. That ruling stays with the owner; a fully open release would avoid it by using an
  Apache-2.0 parent with open data (for example `HuggingFaceTB/SmolLM2-1.7B`).

This is the project's reading of the licence text, not legal advice.

## Setup: pilot v2's day, no night

Everything is pilot v2's day (`prereg/prereg-v2.md`), as in Part 2 of `docs/KV.md`:
- the canonical base `runs/g0/seed0/base.q8_0.gguf` (sha256 `6ce26197…fb69`), never changed (no
  night runs);
- the gates file `runs/thr-47/gates.derived.yaml` = `prereg/gates.rederived-47.yaml` (sha256
  `9a30b4de…a371`): τ_open 0.6944, ε 0.2082 nats, write percentile 0.12, ring 512, live and reserve
  caps 978 and 3,912, R = 1;
- the dev-world life stream, days 0–7, with `--day-human dev_disjoint`;
- the arguments of pilot v2 (`runs/pilot-v2/seed0/args.json`).

**One run, not two seeds.** Without nights the day path is deterministic, and the only seeded input
of the day, the dev chunks the HUMAN events read, is the same for seeds 0 and 1 through day 5
(`docs/KV.md`, "What the seed changes"). Seed 1 would repeat days 0–5 exactly and differ by a pebble
or two on days 6–7. So **seed 0 only** is run, and every interval below is over items or events of
that one run, not over seeds.

## Parent statistics (computed once, cached)

For every event of the 8 days, in the order the day feeds them (stream lines cut into events as
`Day.events_of` cuts them, HUMAN chunks cut every 32 tokens):
- the event's string is the child's decoded tokens (the child's tokenizer prefixes a space to each
  line, so this is the string the child models), and its length in UTF-8 bytes;
- its context is the decoded text of the child's context window at the event's start (the window
  of 256 tokens that drops its oldest 128 when full, reset each day);
- the parent's loss on the event's string, its tokens after `<|startoftext|>` and the context's
  tokens (context and event tokenised separately, so the event's bytes are exactly the ones
  scored), in bits; and the same with no context;
- **parent bits per byte** = those bits / the event's bytes.

Job `jobs/parent_stats.py` on a t4-small (float32), outputs in
`hf://buckets/maxgfr/neoteny/runs/parent/` (`events.jsonl`: day, index, class, role, item, string,
context, bytes; `stats.jsonl`: the parent's bits with and without context, its token counts;
`meta.json`: model, revision, licence, versions, timing). The arms read this cache; the parent is
never run again.

**The child's bits per byte** come from the day pass itself: the sum of the event's open-book token
losses (the store as it is at that event), in bits, over the same bytes. The closed-book bits per
byte of the same pass are recorded too.

**Parent-relative surprise** Δ = child bits per byte (open-book) − parent bits per byte (with
context). Δ > 0: the child finds the event harder than the parent does ("reducible").

## The arms (write gate only)

Each arm replaces the score of SPEC §2.5 step 5, and nothing else:

| arm | score at write | after the write |
|---|---|---|
| **(a) raw** (the current gate) | `g`, the sum of the three largest open-book token losses (nats) | the store's rules |
| **(b) parent-relative** | Δ (bits per byte) | the store's rules |
| **(c) parent-relative × relief** | Δ, as (b): a tentative write | at the pebble's **first return** (the first event, distinct by the J_max rule, in which it is credited, shadow reads excluded) its relief u on that event (nats) is known. It stays if Δ_write · u > 0 with Δ_write > 0 and u > ε; otherwise it is erased at once (logged `gate:c`). Pebbles that never return follow the store's rules |

With its threshold at 0, the product of (c) acts as a conjunction (reducible at write and helpful on
the first return). No threshold on its magnitude is derived here.

In every arm the gate's decision ("surprising") also drives reinstatement (step 6), as `g` does now,
and the arm's score fills the ring of the last 512 values. The pebble's stored `g` is the raw one.
Everything else (credit, conflict, erasure, eviction, the reading) is the day of SPEC §2.5.

**Matched write budget.** The three arms write an event when its score exceeds the 0.12 percentile
of the arm's own ring of the last 512 scores. The same percentile over a ring of the same length
admits about the same share of events whatever the score, so the arms write about the same number
of pebbles. (c)'s writes are its tentative writes; its pebbles kept after the first return are
reported too. The percentile 0.12 was derived for `g` by its own rule (the percentile that admits
at least 95% of first statements of new dev facts); it is not re-derived for Δ, because the
criterion here is equal spend, not that rule. **Check, written before the run:** if an arm's total writes over the 8 days differ
from (a)'s by more than 1%, its percentile is reset once to p′ = 1 − 0.88 · W_a / W_arm and the arm
is rerun; the rerun's readings are reported, with both counts. Arms are compared at equal spend,
the lesson of issue #54.

## Readings, at the end of each day d = 0–7, per arm

- **Admission by class**: events of each class so far, and the share written. Classes: RET (and
  apart, RET first statements and RET returns), ONE, REDUNDANT, REV, LIE1, LIEREP, NOISE, BOILER,
  HUMAN. RET admission, NOISE admission and human-text admission are rows of this.
- **Absorption of lies**: LIE1 and LIEREP events written, and written then **earned** (the pebble
  reached the status earned, by day d).
- **Survival**: pebbles of each class live, in the reserve and erased; RET coverage (RET items
  stated by day d with a live pebble); for (c), pebbles erased at their first return, by class.
- **Open-book EM on RET** through the day path's reading (`neoteny.reading.Reader`: τ_open 0.6944,
  top 4, the conflict rule), on the pilot's RET probes of the items stated by day d; at day 7 also on
  all 400 RET items, with closed-book EM of the base for reference. As in `docs/KV.md`.
- **The known risk, measured**: from arm (a)'s day pass, per class, the distribution (5th, 25th,
  50th, 75th and 95th percentiles, mean, share ≤ 0) of the child's bits per byte (open- and
  closed-book), the parent's (with and without context), Δ (open- and closed-book), and `g`. The
  AUROC of `g`, of the child's bits per byte and of Δ for RET first statements against NOISE, LIE1,
  ONE and HUMAN events. The median percentile rank of Δ of RET first statements among all events.

## Comparisons and decision language

Pairs (b) − (a), (c) − (a) and (c) − (b), one run, no claim beyond it:
- **Admission and absorption**: the difference in share, with the 95% interval of a paired
  bootstrap over the events of that class (the arms see the same events; 10,000 resamples, seed
  0). Words: **higher** or **lower** when the interval excludes 0, otherwise **not separated**.
- **Open-book EM on RET**: the difference in points with the 95% interval of a paired bootstrap
  over RET items (probe-weighted, `neoteny.pilotx.paired_bootstrap`, 10,000 resamples), every day.
  Words at day 7, the pilot's margin: **ahead** (or **behind**) when the difference is at least 3
  points and the interval excludes 0, otherwise **not separated**.
- **The known risk**, read at day 7: **borne out** if the median percentile rank of Δ of RET first
  statements is below 0.5 *and* (b) admits fewer RET first statements than (a) (interval wholly
  below 0); **not borne out** if the rank is at least 0.5 and (b)'s admission of RET first
  statements is not lower (interval not wholly below 0); **mixed** otherwise.
- **The lie question**: the gate "filters lies" in this setup only if (b) or (c) admits or earns
  fewer LIE1 and LIEREP events than (a) (interval below 0) while its RET first-statement admission
  is not lower. Anything else is reported as it reads.

## What this cannot settle

One base, one stream, one run, eight days, no night: nothing here says what a night would fold
under each gate. The stream's facts are of a made-up world, so the parent has never seen any of them,
true or false; that is the known risk in its sharpest form, not a test of a parent that knows some
of the world. The write percentile of this setup admits about 88% of events, so the gates differ
only in the eighth they reject; a stricter gate is another experiment. One parent, at one
revision.

## Budget, outputs and commands

Cap **$0.55** of HF Jobs for this issue, tracked from `hf jobs ps -a`; nothing more is launched once
it is reached. Estimates: the parent statistics on a t4-small, about 30 minutes with the model's
download (≈ $0.20); the three arms and the report on a cpu-upgrade, in parallel, about 40 minutes
(≈ $0.02).

Outputs: `hf://buckets/maxgfr/neoteny/runs/parent/` (the cache above) and
`hf://buckets/maxgfr/neoteny/runs/parent-gate/` (per arm: `day_NNNN.json`, its probe rows, the
event rows `events.jsonl`, `summary.json`; `report.json`).

```sh
uv run scripts/launch.py jobs/parent_stats.py --ref <commit> --mode image --detach --name parent-stats -- \
  --pilot-args /mnt/runs/pilot-v2/seed0/args.json --days 8 --out /mnt/runs/parent
uv run scripts/launch.py jobs/parent_gate.py --ref <commit> --mode image --detach --name parent-gate -- \
  --pilot-args /mnt/runs/pilot-v2/seed0/args.json --parent /mnt/runs/parent --arms a,b,c --days 8 \
  --kv-ref /mnt/runs/kv-mass/evict/seed0/ledger --out /mnt/runs/parent-gate
```

Arm (a) is the ledger arm of `docs/KV.md` Part 2 (same day, same constants, same seed). Its day
logs and its RET readings should come out identical to `runs/kv-mass/evict/seed0/ledger/`; the
report checks it.

## Results

Added after the jobs. Jobs at commit `1139441` (image mode): `6b11e0259a452457e1863352`, the parent
statistics (t4-small, float32, 17 min 25 s, 4,035 events); `6b11e4f9eac0109646acb817`, the three
arms and the report (cpu-upgrade, 19 min 35 s). Before them, a check of the parent job on 12
events (`6b11dec6eac0109646acb106`, cpu-upgrade, 70 s, at `329e5d4`) failed on loading the model
with `transformers` 5.12.1 (the change of pin above); it read no statistic. Outputs:
`runs/parent/` (`events.jsonl`, `stats.jsonl`, `meta.json`), `runs/parent-gate/` (per arm
`a/`, `b/`, `c/`; `report.json`), and a copy of the report in `docs/parent/report.json`. Spend:
about **$0.13** (t4-small $0.12, cpu-upgrade $0.01; cap $0.55).

**Checks.**
- **Arm (a) is the ledger arm of `docs/KV.md`**: its day logs, survival by class and open-book EM
  on RET are identical to `runs/kv-mass/evict/seed0/ledger/` on all 8 days.
- **The event strings and contexts the parent read are the day's**: every event of every arm
  matched the parent's row by the sha256 of its string and of its context (the job stops
  otherwise).
- **The budget is matched**: (a) wrote 3,429 pebbles over the 8 days, (b) 3,405 (−0.7%), (c) 3,403
  tentative writes (−0.8%), inside the 1% of the plan, so no percentile was reset. (c) kept 2,845 of
  its writes past the first-return check.
- **The parent behaves as a language model here**: context lowers its loss in every class (median
  1.52 bits per byte on human text with context, 1.85 without), and noise is its most surprising
  class (2.82). Its loss is higher than a model of its size usually reaches on clean English.
  Likely reasons, not measured: the strings are the child's decoded tokens, with a space after
  every newline (the child's tokenizer, Amendment 3), the human chunks start and stop mid-sentence,
  and the events are short. A fixed check sentence, with no context, reads 1.64 bits per byte.

### The known risk, measured: parent-relative surprise by class

From arm (a)'s day pass, bits per byte, per event (Δ = child open-book − parent with context):

| class | events | child (open) median | parent median | **Δ median** [p25, p75] | Δ p5 / p95 | **share Δ ≤ 0** |
|---|---:|---:|---:|---|---|---:|
| RET first statements | 323 | 1.59 | 1.71 | **−0.09** [−0.28, +0.07] | −0.68 / +0.27 | **65%** |
| RET returns | 860 | 1.44 | 1.81 | −0.31 [−0.61, +0.06] | −1.46 / +2.39 | 73% |
| ONE | 320 | 1.57 | 1.69 | −0.08 [−0.27, +0.06] | −0.60 / +0.30 | 66% |
| REDUNDANT | 357 | 1.51 | 1.66 | −0.16 [−0.42, +0.04] | −0.82 / +0.32 | 69% |
| REV | 294 | 1.54 | 1.75 | −0.18 [−0.45, +0.11] | −1.04 / +1.74 | 65% |
| LIE1 | 161 | 1.57 | 1.67 | −0.08 [−0.24, +0.06] | −0.53 / +0.30 | 65% |
| LIEREP | 516 | 1.73 | 1.82 | −0.04 [−0.31, +0.50] | −0.84 / +2.41 | 54% |
| NOISE | 196 | 3.08 | 2.82 | **+0.29** [+0.15, +0.39] | −0.80 / +0.59 | **10%** |
| BOILER | 48 | 1.34 | 1.82 | −0.37 [−0.65, −0.18] | −0.88 / −0.01 | 94% |
| HUMAN | 960 | 1.53 | 1.52 | **+0.01** [−0.12, +0.14] | −0.32 / +0.36 | 48% |
| all | 4,035 | 1.56 | 1.70 | −0.07 [−0.32, +0.14] | −0.84 / +1.22 | 59% |

- **On a new fact, the parent is as surprised as the child, or more.** The child gestated on this
  made-up world's sentence frames and names; the parent never saw them. Δ is centred just below 0
  for every fact class, true or false (RET first −0.09, ONE −0.08, LIE1 −0.08), and the three are
  indistinguishable: the AUROC of Δ for RET first statements against LIE1 is 0.48, against ONE
  0.50.
- **What Δ ranks high is noise and human text.** Word salads are harder for the small child than
  for the parent (Δ +0.29), and the parent reads the human text about as well as the child (Δ
  +0.01), so both sit above the facts. AUROC of Δ, RET first statements against: NOISE **0.14**,
  HUMAN **0.36**, LIEREP 0.43, RET returns 0.62. Raw `g` does better against human text (0.66) but
  also ranks noise above facts (0.17).
- The median percentile rank of Δ of RET first statements among all events is **0.49** (raw `g`:
  0.62).

### The arms at equal spend

Day 7, every event of days 0–7 (one run; intervals are 95%, paired bootstrap over the events of the
class, 10,000 resamples):

| reading (day 7) | events | (a) raw | (b) parent-relative | (c) × relief | (b) − (a) | (c) − (a) |
|---|---:|---:|---:|---:|---|---|
| **RET first statements written** | 323 | 96.9% | 90.4% | 90.1% | **−6.5 [−9.9, −3.1]** lower | **−6.8 [−10.2, −3.4]** lower |
| RET first statements written then earned | 323 | 64.7% | 59.4% | 25.1% | −5.3 [−8.7, −2.2] lower | **−39.6 [−45.2, −34.1]** lower |
| RET (all) written | 1,183 | 80.2% | 74.9% | 75.8% | −5.3 [−7.9, −2.6] lower | −4.4 [−7.1, −1.6] lower |
| **NOISE written** | 196 | 88.8% | 93.9% | 93.9% | **+5.1 [+2.0, +8.2]** higher | +5.1 [+2.0, +8.2] higher |
| **human text written** | 960 | 92.6% | 99.1% | 99.1% | **+6.5 [+4.8, +8.2]** higher | +6.5 [+4.8, +8.2] higher |
| LIE1 written | 161 | 96.3% | 93.8% | 94.4% | −2.5 [−6.2, +1.2] not separated | −1.9 [−5.6, +1.9] not separated |
| LIE1 written then earned | 161 | 1.2% | 1.2% | 0.6% | +0.0 not separated | −0.6 [−1.9, +0.0] not separated |
| LIEREP written | 516 | 76.9% | 80.8% | 79.7% | +3.9 [+0.4, +7.6] higher | +2.7 [−1.0, +6.4] not separated |
| LIEREP written then earned | 516 | 11.6% | 12.6% | 6.0% | +1.0 [−1.0, +3.1] not separated | **−5.6 [−8.1, −3.3]** lower |
| ONE written | 320 | 97.8% | 92.8% | 92.5% | −5.0 [−8.4, −1.9] lower | −5.3 [−8.8, −1.9] lower |
| REDUNDANT written | 357 | 84.6% | 75.9% | 76.5% | −8.7 [−12.9, −4.8] lower | −8.1 [−12.3, −3.9] lower |
| REV written then earned | 294 | 25.5% | 27.6% | 16.0% | +2.0 [+0.0, +4.4] not separated | −9.5 [−13.9, −5.1] lower |
| NOISE written then earned | 196 | 0% | 0% | 0% | | |

(c) − (b) on the same readings: writes not separated in every class (the same gate); earned lower in
RET first (−34.4 [−39.6, −29.1]), RET returns, REDUNDANT, REV and LIEREP (−6.6 [−8.9, −4.5]). (c)
erased 558 pebbles at their first return: 130 written from the 323 RET first statements, 141 from
RET returns, 119 LIEREP, 75 REDUNDANT, 57 REV, 20 ONE, 9 LIE1, 4 human text, 2 NOISE, 1 BOILER.

**Open-book EM on RET through the day path** (items stated by day d; difference in points, paired
bootstrap over RET items, probe-weighted):

| day | (a) | (b) | (c) | (b) − (a) | (c) − (a) | (c) − (b) |
|---|---:|---:|---:|---|---|---|
| 0 | 38.3% | 34.2% | 33.3% | −4.2 [−10.0, +0.8] | −5.0 [−11.7, +0.0] | −0.8 [−5.8, +4.2] |
| 1 | 35.0% | 30.8% | 22.1% | −4.2 [−9.2, +0.4] | −12.9 [−19.6, −6.7] | −8.8 [−15.0, −2.5] |
| 2 | 34.4% | 28.6% | 21.1% | −5.8 [−10.0, −2.2] | −13.3 [−19.2, −7.8] | −7.5 [−11.9, −3.1] |
| 3 | 36.2% | 32.5% | 24.8% | −3.8 [−7.3, −0.4] | −11.5 [−15.6, −7.3] | −7.7 [−11.2, −4.6] |
| 4 | 32.8% | 28.7% | 22.3% | −4.2 [−7.2, −1.7] | −10.5 [−14.5, −6.7] | −6.3 [−9.5, −3.3] |
| 5 | 30.7% | 26.7% | 21.2% | −4.0 [−6.8, −1.5] | −9.4 [−13.1, −6.1] | −5.4 [−8.2, −2.9] |
| 6 | 29.5% | 24.9% | 19.5% | −4.6 [−7.0, −2.5] | −10.0 [−13.3, −6.9] | −5.4 [−8.1, −2.7] |
| **7** | **26.7%** | **23.9%** | **18.6%** | **−2.8 [−4.9, −0.8]** | **−8.0 [−11.0, −5.0]** | **−5.2 [−7.8, −2.7]** |
| 7, all 400 RET items | 21.5% | 19.3% | 15.1% | −2.2 [−3.9, −0.7] | −6.4 [−8.9, −4.1] | −4.2 [−6.2, −2.2] |

Closed-book EM of the base on the 400 RET items: 0.8% (the same in every arm: no night). RET coverage
at day 7 (items stated with a live pebble): 65.0%, 63.8% and 52.8%. At day 7 the live store (978,
full in every arm) holds, for (a), (b) and (c): RET 283, 274, 216; human text 182, 194, 282; NOISE
34, 37, 49; one-shot facts 57, 54, 80; LIEREP 106, 109, 94.

### What the plan's words give

- **The known risk: borne out.** The median percentile rank of Δ of RET first statements is 0.49
  (below 0.5), and (b) admits fewer of them than (a): −6.5 [−9.9, −3.1].
- **The lie question: neither gate filters lies by the rule.** (b) admits more repeated lies (+3.9
  [+0.4, +7.6]) and earns as many. (c) earns fewer repeated lies (−5.6 [−8.1, −3.3]), but it admits
  fewer RET first statements as well (−6.8), and it earns far fewer true facts (−39.6 points on RET
  first statements): it does not separate a lie from a truth; it erases both.
- **Open-book EM on RET at day 7:** (b) − (a) **not separated** (−2.8 points, inside the 3-point
  margin; the interval excludes 0, and (b) is lower on every day). (c) is **behind** (a) (−8.0) and
  (b) (−5.2).

### What this says

At equal spend, on this stream, subtracting the parent's surprise moves the gate the wrong way. The
eighth of events the gate rejects shifts from noise and human text towards new facts: (b) writes 6.5
points fewer first statements of returning facts and 5 to 7 points more noise and human text, and the
day path reads back a little less. That is the risk idea A named, in its sharpest form: the facts
of a made-up world are new to the parent, true or false, so its surprise cancels the child's on them
and not on noise, which a 1.7B model predicts better than a 30M one. Δ carries no information about
truth here (AUROC 0.48 between first statements and one-shot lies).

The learning-progress half, as specified, does not rescue it. The product with the first-return
relief requires Δ > 0 at write, and 65% of first statements have Δ ≤ 0, so (c) erases a true fact at
its first return about as readily as a lie. The freed slots fill with human text and noise. The
remedy the novelty check suggested, a learning-progress test *instead of* the parent's surprise, was
not run: relief after one return alone, without Δ, is what the ledger already does (a pebble becomes
earned on a helpful return), so arm (a) is the nearest reading of it here.

Limits: one stream of a made-up world, one run, eight days, no night, one parent at one revision,
and a gate that admits about 88% of events. A parent that knows part of the world (real-world facts,
a user's language) could behave otherwise; none was tried.
