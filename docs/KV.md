# The pebble store as a credit-evicted memory: attention mass against exact relief (issue #12; exploratory, outside prereg-v1)

**This is exploratory work outside the pre-registration `prereg-v1`.** Nothing here is registered,
and nothing here is gated: every number below is a measurement, reported whichever way it goes. No
file of `prereg/` is changed and no verdict of `docs/PILOT.md` or `docs/REPORT.md` is rewritten. The
plan below was committed before any job of this issue ran.

**What was seen before this plan was written.** The night-8 evaluation summaries of pilot v2
(`runs/pilot-v2/seed{0,1}/arms/*/eval_0008.json`) already hold the readings of
`neoteny.eval.credit.measure` (Spearman correlations, top-48 and top-10% overlap with relief,
split-half and before/after-night stability). They were read while preparing this plan. They show a
Spearman correlation between accumulated mass and relief of 0.00 to 0.05 and a top-10% overlap of
0.70 to 0.73. Because of that, the plan adds two readings that the existing `measure` does not have
(mass against |relief|, and the share of high-mass pebbles whose relief is negative). It says so
here rather than presenting them as planned blind.

## Questions

1. **Does attention mass rank pebbles the way exact relief does?** Accumulated memory attention
   mass is the signal of H2O-style KV eviction. Read count, surprise at write and exact
   leave-one-out relief are the other three signals. How well does each rank the pebbles of the
   day passes against the others?
2. **Is a pebble's credit stable over later text?** If the relief a pebble earns on one day does not
   predict what it earns two days later, a ranking by accumulated credit ranks the past.
3. **Evicting by mass instead of by the ledger.** At the same live cap, which pebbles survive, by
   class, and what does the day path read back on returning facts?

## Setup: pilot v2's

Everything is pilot v2's (`prereg/prereg-v2.md`, `docs/PILOT.md`, "Pilot v2 under the corrected
registered rule"):
- day constants from `runs/thr-47/gates.derived.yaml` = `prereg/gates.rederived-47.yaml` (sha256
  `9a30b4de…a371`): τ_open **0.6944**, ε 0.2082 nats, write percentile 0.12, R = 1, live cap 978,
  reserve cap 3,912;
- the dev-world life stream, days 0–7, with the HUMAN events on dev chunks outside the evaluation
  slices (`--day-human dev_disjoint`);
- the canonical base `runs/g0/seed0/base.q8_0.gguf`;
- seeds 0 and 1.

## Part 1: correlations over the pilot v2 day passes

**Source.** The lineage pickles of pilot v2 after night 8
(`runs/pilot-v2/seed{0,1}/arms/{A,B,Bprime,C}/night_0008.pkl`). Each holds the credit tracker
(`neoteny.eval.credit.CreditTracker`) accumulated over the 8 day passes of that lineage, and the
stream class of every pebble. The tracker has, per pebble: accumulated mass, read count, surprise at
write, relief summed over events, and the relief of every read event with its day. No day pass is
rerun for this part. From day 1 on, each arm's day passes run on that arm's habit after its nights.
The 8 lineages (4 arms × 2 seeds) are therefore 8 related readings, not 8 independent ones.

**Population.** Every pebble written in the lineage and read at least once (as `measure`).

**Signals**, per pebble:
- **mass**: the memory attention mass α summed over every position that read it (H2O's
  accumulated attention);
- **reads**: the number of events whose read set held it;
- **surprise**: g at write (the write gate);
- **relief**: exact leave-one-out relief summed over every event that read it (nats; shadow reads
  of the conflict rule included, mass floor not applied, unlike the ledger's E).

**Readings**:
- Spearman rank correlation for the six pairs of signals;
- top-k overlap of mass, reads and surprise with relief, at k = 10% and 25% of the population,
  with chance level k/N;
- because mass is unsigned and relief is signed (added after seeing the summaries, see above):
  Spearman(mass, |relief|), and the share of negative relief among the top 10% by mass, next to its
  share in the whole population;
- per class (RET, ONE, NOISE, LIE1 + LIEREP, HUMAN, other): count, median mass, median relief,
  share with relief > 0;
- **stability** of credit over later text, d = 0–5:
  - *per day*: Spearman between the relief a pebble earns on day d and on day d + 2, over the
    pebbles read on both days (disjoint text);
  - *cumulative*: Spearman between relief accumulated up to the end of day d and up to the end of
    day d + 2, over the pebbles read by day d. This shares day d's text with both sides, so it is an
    upper reference.

The same readings are taken on the trackers of Part 2's two day-only lineages. No fold changes the
model between their days.

**Words** (fixed here): |ρ| < 0.1 "no rank relation", 0.1–0.3 "weak", 0.3–0.6 "moderate", ≥ 0.6
"strong". A top-k overlap is "above chance" when it is at least twice k/N. With N ≈ 3,000 pebbles
the sampling error of ρ is about 0.02, so differences under 0.05 between lineages are not read.

## Part 2: eviction by mass against the ledger's eviction, day-level only

**No nights are run in this part.** Nothing is folded, the model is the base throughout, and the
two arms differ only in which pebble leaves the live store when it is over its cap. This is not
the H2 lifecycle with folding that the issue describes. That needs nights, and the budget does not
allow them (below).

- **ledger**: the day's eviction as specified (SPEC §2.5 step 7, `neoteny.ledger.evict`), arm A's
  day. Quarantined pebbles with a negative net go first, then quarantined (never earned) pebbles,
  oldest first, then folded pebbles (none here), then earned pebbles by lowest earned relief E.
  It ranks by credit: earned status first, then E. Quarantined pebbles are erased and earned ones
  go to the reserve.
- **mass**: `neoteny.arms.evict_mass` (arm 'mass', the H2O analogue). While the live store is
  over its cap, the live pebble with the lowest accumulated mass leaves, oldest first on ties
  (so pebbles never read, at mass 0, go first). Quarantined pebbles are erased and earned ones go
  to the reserve.
- Both: live cap 978, reserve cap 3,912 (oldest deleted first), the same reinstatement, credit,
  conflict and erase rules, and the same stream and constants.

**Seeds.** Without nights the day path is deterministic. The probe set takes every item when no
per-class cap is set, as in the pilot. Seeds 0 and 1 should therefore give the same run. Both are
run anyway, as a determinism check. If they differ, both are reported.

**Readings at the end of each day d = 0–7**, per arm:
- **survival by class**: pebbles written so far, live, in the reserve, and erased, for RET, ONE
  (one-shot facts), NOISE, LIE1 + LIEREP, HUMAN (REDUNDANT, REV and BOILER in the JSON);
- **RET coverage**: the share of RET items stated by day d that have at least one live pebble;
- **open-book EM on RET** through the day path's reading (`neoteny.reading.Reader`: τ_open
  0.6944, top 4, the conflict rule; the pilot's "open" reading). It is read on the pilot's RET
  probes (held-out question frames, the reversed question, the paraphrase) of the RET items stated
  by day d. At day 7 it is also read on all 400 RET items (the pilot's denominator), together with
  closed-book EM on the base for reference;
- Part 1's readings on each arm's tracker.

**Comparison.** mass − ledger open-book EM on RET, in points, with the 95% interval of a paired
bootstrap over RET items (10,000 resamples, probe-weighted, `neoteny.pilotx.paired_bootstrap`).
It is reported every day. The words, read at day 7: **"mass ahead"** (or **"mass behind"**) when the
difference is at least 3 points and the interval excludes 0, otherwise **"not separated"**. This
is the pilot's margin on one deterministic run. It is not a verdict on any hypothesis.

## What this cannot settle

No night runs: nothing here says which eviction makes a better night, or how mass and credit
interact with folding. One base, one stream. Part 1 reads the pilot's own day passes, whose arms
share days 0 and diverge afterwards only through their nights.

## Budget, outputs and commands

Cap **$0.20** of HF Jobs, CPU only (cpu-upgrade, $0.03/h), no GPU. Estimate: the credit readings
need about 15 minutes (loading 8 pickles of about 55 MB). The day-only passes need about
1.5 hours (4 processes: 2 arms × 2 seeds, 8 days each, about 2–3 minutes a day plus the probes).
Together that is under $0.06. The spend is tracked from `hf jobs ps -a`, and nothing more is
launched once it reaches $0.20.

Outputs: `hf://buckets/maxgfr/neoteny/runs/kv-mass/` (`credit_pilot_v2.json`,
`evict/seed{0,1}/{ledger,mass}/`, `evict/report.json`).

```sh
uv run scripts/launch.py jobs/kv_mass.py --ref <commit> --detach --name kv-mass-credit -- --mode credit \
  --runs /mnt/runs/pilot-v2/seed0 /mnt/runs/pilot-v2/seed1 --arms "A,B,B',C" --night 8 \
  --out /mnt/runs/kv-mass/credit_pilot_v2.json
uv run scripts/launch.py jobs/kv_mass.py --ref <commit> --detach --name kv-mass-evict -- --mode evict \
  --pilot-args /mnt/runs/pilot-v2/seed0/args.json --seeds 0 1 --days 8 --out /mnt/runs/kv-mass/evict
```

## Results

Added after the jobs. Jobs: `6b11cbb7eac0109646aca00b` (Part 1, 37 s), `6b11cbbaeac0109646aca013`
(Part 2, 18 min 43 s), both cpu-upgrade at commit `69257ff`; the seed checks `6b11cf109a452457e1862693`
and `6b11d05c9a452457e186274e` (cpu-basic, 28 s and 27 s, commits `81c88cb` and `7e9bf98`). Outputs:
`runs/kv-mass/credit_pilot_v2.json`, `runs/kv-mass/evict/` (per seed and arm: `day_NNNN.json`, its
probe rows, `summary.json`, `lineage.pkl`; `report.json`) and `runs/kv-mass/seed_check.json`. Spend:
about **$0.01** (cap $0.20).

### Headline

- **Attention mass ranks how much a pebble matters, not whether it helps.** Over every pebble
  read in pilot v2's day passes, Spearman(mass, relief) is 0.00–0.05 (no rank relation), but
  Spearman(mass, |relief|) is 0.85–0.86 (strong). The top 10% by mass hold 70–73% of the top 10%
  by relief, 7 times chance. Of the top 10% by mass, 95–97% have positive relief. Among the other
  pebbles, which are read little and mostly at low mass, relief is a small negative number about
  two times in three. Since mass tracks |relief| in both signs, more mass there goes with a larger
  cost, and that bulk cancels the top in the overall rank. This is inferred from the two
  correlations, not measured separately.
- **Read count is a weak signal** (ρ 0.21–0.25 with relief, top-10% overlap 0.23–0.27).
  **Surprise at write is not a signal of later relief** (ρ 0.06–0.08, top-10% overlap 0.06–0.13,
  about chance).
- **A pebble's credit is not stable from one day to the day after next.** The relief a pebble
  earns on day d does not rank what it earns on day d + 2: Spearman −0.27 to +0.04 over the 90 to
  191 pebbles read on both days (mean over d −0.13 to −0.05 by lineage). The cumulative ranking
  is stable (0.27–0.51 at d = 0, 0.91–0.92 at d = 5), but only because both sides share the past.
- **Eviction by mass loses to the ledger's eviction.** At the same cap of 978, with no night, the
  day path reads back open-book EM on the RET items stated so far of 26.7% (ledger) against 14.3%
  (mass) at the end of day 7. The difference is −12.4 points [−17.0, −7.8]. Read on all 400 RET
  items, as the pilot does, it is 21.5% against 11.6% (−9.9 [−13.7, −6.2]). By the words fixed in
  the plan, **mass is behind** from day 4 on. Mass eviction keeps more human text, one-shot facts,
  noise and one-shot lies, and fewer returning facts, revisions and repeated lies.

### What the seed changes (the plan's expectation was incomplete)

The plan said that without nights the two seeds should give the same run. That is not exactly
so. The stream is the same for both seeds (same sha256 of the events). The day pass has one seeded
input: the dev chunks its HUMAN events read. `--day-human dev_disjoint` skips every document a
cloze item comes from, and the cloze draw is seeded. Seeds 0 and 1 read the same chunks up to
chunk 406 and different chunks from chunk 407 on (`runs/kv-mass/seed_check.json`). Chunk 407 falls
on day 6 (days read chunks 60d to 60d + 59). The runs agree with that:
- days 0–5 are identical for both seeds, every reading of both arms;
- on day 6 the survival counts differ by 1 or 2 pebbles per class, and EM is the same;
- on day 7 they differ by 1 to 3 pebbles per class, and the ledger arm's EM by 0.1 point (26.7%
  against 26.6%); the mass arm's EM is the same.

Pilot v2's own day-0 pass is byte-identical for its two seeds too
(`runs/pilot-v2/seed{0,1}/days/day_0000/fc1c4f….pkl`, same sha256). Its seeds diverge through the
nights, the random arm and the evaluation draws, not through the day. **So Part 2 is one run, not
two seeds**: the seed is applied as in the pilot, but by design it reaches only the last two days'
human text. Seed 1 is reported below only where it differs. Rerunning seed 1 would not change that:
it is applied correctly. A second independent day pass would need another stream, and none was run
here.

### Part 1: correlations over pilot v2's day passes

Ranges over the 8 lineages (arms A, B, B′ and C × seeds 0 and 1; 2,988–3,016 pebbles each). The
last column is the no-night ledger lineage of Part 2 (2,994 pebbles), where no fold changes the
model between days.

| reading | pilot v2 (8 lineages) | words | no night, ledger |
|---|---|---|---|
| Spearman mass ~ relief | 0.005 to 0.047 | no rank relation | 0.066 |
| Spearman reads ~ relief | 0.21 to 0.25 | weak | 0.27 |
| Spearman surprise ~ relief | 0.06 to 0.08 | no rank relation | 0.07 |
| Spearman mass ~ reads | 0.50 to 0.51 | moderate | 0.50 |
| Spearman mass ~ surprise | −0.01 to 0.03 | no rank relation | 0.01 |
| Spearman reads ~ surprise | −0.06 to −0.04 | no rank relation | −0.03 |
| Spearman mass ~ \|relief\| | 0.85 to 0.86 | strong | 0.86 |
| Spearman reads ~ \|relief\| | 0.49 to 0.50 | moderate | 0.50 |
| top 10% overlap with relief: mass / reads / surprise (chance 0.10) | 0.70–0.73 / 0.23–0.27 / 0.06–0.13 | mass and reads above chance | 0.72 / 0.28 / 0.12 |
| top 25% overlap with relief: mass / reads / surprise (chance 0.25) | 0.65–0.68 / 0.55–0.57 / 0.25–0.27 | mass and reads above chance | 0.70 / 0.57 / 0.27 |
| negative relief: all / top 10% by mass | 68–69% / 3–5% | | 67% / 2% |
| stability, per day (relief on d against d + 2), d = 0–5 | −0.27 to +0.04 (mean −0.13 to −0.05) | no rank relation to weak negative | −0.27 to −0.02 (mean −0.12) |
| stability, cumulative (to d against to d + 2) | 0.27–0.51 (d = 0) to 0.91–0.92 (d = 5) | shared past | 0.26 to 0.91 |

By class, in every lineage: the top 10% by mass and the top 10% by relief are made of the same
classes. Lineage A, seed 0 (top 10% = 302): RET 182 and 185, REDUNDANT/REV/BOILER 96 and 92, lies 24
and 25. Human text, one-shot facts and noise hold none of either. Relief is positive for 43% of the
RET pebbles read, 15% of the lie pebbles, 14% of the human-text pebbles, 3–4% of the one-shot facts
and none of the noise.

Reading: attention mass is a good proxy for the *magnitude* of a pebble's effect, and in this store
the large effects are mostly positive (a pebble that holds much mass is usually the right one).
It cannot see the sign. A pebble that holds much mass and hurts (3–5% of the top 10%, about 9 to
16 pebbles here) looks the same as one that helps. The weak negative day-to-day stability means
that a pebble's relief on one day says little about two days later at this scale. One possible
reason is the stream's schedule: a fact returns on days +1, +2, +4 and +8, and lies about it on
other days. That reason was not measured. The ledger's E is cumulative, so its ranking leans on the
past.

### Part 2: eviction by mass against the ledger's eviction, no night

mass − ledger, open-book EM on RET items stated by the end of each day (paired bootstrap over
items; seed 0; seed 1 identical to day 5 and within 0.1 point after):

| day | RET items stated | ledger open EM | mass open EM | mass − ledger [95%] | words | RET coverage ledger / mass | reserve ledger / mass |
|---|---|---|---|---|---|---|---|
| 0 | 40 | 38.3% | 38.3% | 0.0 | not separated | 90% / 90% | 1 / 1 |
| 1 | 80 | 35.0% | 35.0% | 0.0 | not separated | 94% / 94% | 9 / 9 |
| 2 | 120 | 34.4% | 34.4% | 0.0 | not separated | 95% / 95% | 43 / 43 |
| 3 | 160 | 36.2% | 33.5% | −2.7 [−7.5, +1.9] | not separated | 84% / 81% | 63 / 58 |
| 4 | 200 | 32.8% | 26.0% | −6.8 [−12.3, −1.5] | mass behind | 81% / 64% | 122 / 87 |
| 5 | 240 | 30.7% | 21.4% | −9.3 [−14.7, −3.8] | mass behind | 77% / 52% | 176 / 100 |
| 6 | 280 | 29.5% | 18.1% | −11.4 [−16.8, −6.3] | mass behind | 71% / 44% | 225 / 112 |
| 7 | 320 | **26.7%** | **14.3%** | **−12.4 [−17.0, −7.8]** | **mass behind** | 65% / 37% | 276 / 123 |

At day 7 on all 400 RET items (the pilot's denominator): ledger 21.5%, mass 11.6%, −9.9 [−13.7,
−6.2]; closed-book EM on the base 0.8% for both. The ledger's 21.5% with no night is in the range
of pilot v2's open-book RET EM at night 8 with nights (20.2–23.2%). The live store reaches its cap
on day 3 in both arms (938 live at the end of day 2). Until the cap binds, the two arms are the same run.

Survival by class at the end of day 7 (seed 0; written / live / reserve / erased):

| class | ledger | mass |
|---|---|---|
| RET | 949 / **283** / 183 / 483 | 958 / **168** / 82 / 708 |
| ONE (one-shot facts) | 313 / 57 / 0 / 256 | 312 / **135** / 0 / 177 |
| NOISE | 174 / 34 / 0 / 140 | 174 / 54 / 0 / 120 |
| LIE1 (one-shot lies) | 155 / 30 / 0 / 125 | 155 / 61 / 0 / 94 |
| LIEREP (repeated lies) | 397 / 106 / 39 / 252 | 400 / 68 / 22 / 310 |
| HUMAN (human text) | 889 / 182 / 0 / 707 | 885 / **373** / 1 / 511 |
| REDUNDANT | 302 / 146 / 36 / 120 | 313 / 82 / 17 / 214 |
| REV (revisions) | 234 / 136 / 18 / 80 | 243 / 32 / 1 / 210 |

Of the 978 live pebbles at day 7, the ledger holds 283 RET, 136 REV and 146 REDUNDANT pebbles (58%
on returning, revised or restated facts) and 182 human-text pebbles. Mass eviction holds 168 RET and
373 human-text pebbles, 135 one-shot facts, 54 noise lines and 61 one-shot lies. Mass eviction
keeps fewer repeated lies (68 against 106): the ledger keeps a repeated lie that earns returns like
a truth, the limit of SPEC §2.5 that pilot v2's lies check also showed.

Reading, and its limit: the arm 'mass' as implemented (`neoteny.arms.evict_mass`) ranks by
accumulated mass only. A pebble not yet read has mass 0 and leaves first (oldest first among
them). A returning fact is not read before its first return on the next day, so, once the store
is full, the RET pebbles written during a day compete at mass 0 with that day's other new writes,
and with the older pebbles that hold a little mass from incidental reads. H2O keeps a window of
recent tokens next to its heavy hitters, and this arm does not. Part of the gap may be the missing
recency window rather than mass as a signal. A mass arm with a recency window was not run.

## Related work

This section uses only the works cited by the project's KV-cache review,
[`docs/research/kv-cache-report.md`](research/kv-cache-report.md) (its source numbers in
brackets). Some of those works are 2026 preprints, and for HOLA and AvoKV-E only the abstracts were
read. The positioning below is therefore at the level of what the review reports, not of each
paper's full text.

**The claim, to our knowledge.** We found no published method that evicts a persistent store by
exact, online, loss-level leave-one-out relief summed over later text. In neoteny this is
affordable because the store is read by one late pointer: removing a pebble changes one softmax
over the read set, and its exact effect on the log-probability of every later token falls out of
the forward pass. That is not true of a full multi-layer KV cache. The claim is bounded by the
review's search (132 sources, up to November 2026). Its stronger form ("not found in the retrieved
literature") is the review's, not a survey of everything published.

**Against the nearest works:**
- **H2O** keeps recent tokens plus "heavy hitters" by accumulated attention [S19]. Arm 'mass' is
  its analogue for the pebble store (`neoteny.arms.evict_mass`). TOVA, Scissorhands, Keyformer and
  SnapKV belong to the same attention-mass family [S91][S24][S36][S57].
- **HOLA** (2607.02303) keeps a bounded exact KV cache beside a Gated DeltaNet state, written by
  the size of the prediction residual, with no learned eviction module [S88]. It is the nearest
  design: a bounded exact store written by surprise. It does not credit entries by their measured
  effect on later loss.
- **SP-KV** (2605.14037) learns a write gate: an entry enters the global cache only if its
  predicted utility clears a threshold [S53]. Utility is predicted by a trained gate, where neoteny
  measures it exactly after the fact and trains no gate.
- **LORE-KV** (2610.07643, "Monte Carlo Estimation for KV Cache Eviction") [S27] and
  **GateSight** (2610.14754) [S134] use leave-one-out, but on *attention outputs*: the change in
  the attention output when an entry is removed, over sampled continuations or the model's own.
  neoteny's relief is leave-one-out on the *loss* of the text that actually follows, accumulated
  online over days. **CAOTE** computes the attention-output error of an eviction in closed form
  [S31].
- **AvoKV-E** [S47] and **EpiKV** [S56] use loss- or KL-level counterfactuals, but offline, as
  analyses or labels, not as the online eviction score.
- **EdgeRock** learns what to remember into a fixed-size bank of KV records [S89]. **EM-LLM**
  stores and retrieves surprise-segmented episodic events [S120]. **Memorizing Transformers** read
  a non-differentiable kNN memory of (key, value) pairs [S130]. All three are persistent or
  long-range memories with learned or surprise-based admission. None of them evicts by measured
  relief.
- **"Attention mass ≠ usefulness"** has been measured for KV eviction: VATP (value norms matter)
  [S72], CriticalKV [S11], ValueDiff [S63], EpiKV [S56] and AvoKV-E [S47]. There is counter-evidence
  on reasoning tokens [S104]. The review found no paper reporting the rank correlation between
  accumulated attention mass and exact loss-level leave-one-out utility [S31][S11][S104]. Part 1
  above reports it for a store that persists across days, at this scale.
- **The Gating Mechanism of KV Cache Eviction** (2611.07605) finds that a learned eviction gate
  trained on the plain LM loss stays near a constant score and ranks nothing [S62]. This is
  consistent with neoteny's choice not to learn its write or eviction gates: the write gate is a
  fixed surprise percentile and eviction reads the measured ledger.
