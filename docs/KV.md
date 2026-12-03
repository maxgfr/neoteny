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

Added after the jobs, below this line.
