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

Added after the jobs.
