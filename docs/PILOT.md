# Pilot: earned credit against surprise and recurrence for choosing what the night folds (issue #37, exploratory, outside prereg-v1)

**This is exploratory work outside the pre-registration `prereg-v1`.** G1 failed as registered
(`docs/M3.md`), so the registered pilot M5 was never run and is not run here. Nothing below is
registered: not the night, not the arms run, not the rule. No file of `prereg/` was changed. The
comparison rule below was committed before any pilot job ran, and the result is reported
whichever way it goes.

## Verdict

> **Superseded by the rerun of issue #42 below**: this first pilot read the store through the one-sided
> τ_open (0.879), which blocks almost every read and so starves arm A of credit. With the two-sided
> τ_open, under the same rule, A is ahead of B, B′ and random on both seeds.
>
> **Addendum (issue #47), at the end of this file**: the 0.879 came from a contaminated null
> sample, not from the one-sided rule (clean: 0.694). In both runs the days fed the dev text that
> perplexity and cloze are read on, so the preservation readings of arms that fold human text are
> optimistic.
>
> **Pilot v2 (issue #48), at the end of this file**: with τ_open from the registered rule on a
> clean null (0.6944), the day constants re-derived with it and days fed outside the evaluation
> slices, under the same rule, the verdict is *not separated*. A is ahead of B on both seeds, but
> not separated from B′ or C (seed 0: +2.2 [−0.2, +4.6] and +0.1 [−2.9, +3.2] points).
>
> **Re-read at equal canon spend (issue #54), at the end of this file**: post hoc, and no verdict
> above is rewritten. The rule holds the number of folds, not what the arms spend on canon. Read at
> a canon cost of 6 points, fixed by the issue before the reading, v2 is still *not separated*:
> A leads B′ by +3.5 and +2.4 points and C by +7.3 and +2.0, under 3 points on seed 1.
>
> **Pilot v3 at equal canon spend (issue #54), at the end of this file**: pre-registered
> (`prereg/prereg-v3.md`), with arm A-u (A's selection, uniform dose), run on 2026-12-04. Under its
> rule, at a canon cost of 6 points, the verdict is *not separated*: A − B′ is +4.1 and −0.8 points.
> The dose (A against A-u) is not separated either. Against the random floor C, only A-u is ahead
> (+5.6 and +7.0). At night 8, under v2's rule, A is ahead of B′ and C on both seeds, but it has
> spent more canon to get there (15.0 and 13.5 points).

**Against the hypothesis, in this pilot: recurrence (B′) is ahead of earned relief (A).** Under the
rule written before the jobs, B′ leads A on closed-book EM on RET at night 8 by 6.1 and 7.0 points
on the two seeds (95% intervals [3.3, 9.0] and [4.8, 9.2]). A and surprise (B) are not separated
(+4.7 and +0.4 points), and A is not separated from random selection (C): it is 1.4 and 4.1 points
behind it. B′ is the only selector to lead random on both seeds by its point estimate (+4.7, +2.9)
but misses the 3-point margin on seed 1; B is behind random on both seeds.
- **Why A loses here.** A folds only pebbles with an earned return: 1 pebble on night 1 and 21 on
  night 2, then 48. Its candidates then cost more canon than the others' (the same 48-pebble budget
  concentrated on fewer, more often repeated facts), and the commit suite rejects or scales them
  down: 2 nights rejected and 2 at a = ¼ on seed 0, 4 rejected and 2 at a = ¼ on seed 1, every time
  on the suite's canon check. A therefore folds 214 and 118 pebbles in 8 nights against 384 for the
  other arms. What it folds is the most targeted: 68% of its folded pebbles are RET facts (B′ 53%,
  C 25–28%, B 8–10%), and no noise or human text.
- **Lies.** A's earned-return rule does not keep repeated lies out: LIEREP pebbles earn returns
  like truths (the declared limit of SPEC §2.5), and 19% (seed 0) and 22% (seed 1) of A's folds are
  lies (B′ 22%, C 15–17%). The closed-book rate of the false value on LIEREP stays low everywhere
  (A 4.7% and 2.4%, B′ 8.0% and 6.5%); the lies check (A ≤ ½ of B′) holds on seed 1 only.
- **Waste.** Facts folded that never return (ONE): A 2 on each seed, B′ 17, B 16–19, C 30–41.
  Surprise (B) spends 62% of its slots on noise lines. By the pre-written wasted share (ONE,
  REDUNDANT, BOILER, NOISE and lies), A 26% and 32%, B′ 38–39%, C 38%, B 81%: the budget check
  (A ≤ ½ of B′) fails on both seeds.
- **Keep.** M5a's night, without the guard of issue #36, lets canon erode in every arm: canon EM
  at night 8 is 5 to 16 points below the gestation model on the same 200 facts (A seed 1 is the
  only lineage within 3 points, because 4 of its nights were rejected). BLiMP stays within 1.6
  points (above the gestation model everywhere). No arm passes the keep check.
- Absolute levels are low: RET closed EM 3.5–14.2% at night 8, of 400 RET items (320 of them seen
  by night 8), and open-book EM on RET is about the same (the live store reads little: memory mass
  on RET 0.07–0.08). The comparison is between ways of filling 48 slots a night, at a scale where
  even the best selector folds a few RET facts a night into the weights.

## Question

When a night selects which pebbles to fold into the weights, does selecting by **earned relief**
(arm A: pebbles eligible by earned returns, ranked by the leave-one-out relief E they earned on
returns, dose ∝ min(E, E_cap)) beat selecting by **surprise at write** (arm B, the write gate g,
Titans-style) or by **recurrence** (arm B′, the count of distinct later events that address the
pebble), at equal fold budget? Random selection among live pebbles (arm C) is the floor.

## What is run

- **Stream**: the dev-world life stream of SPEC §3.1 (`data.stream("dev")`), days 0–7, the same for
  every arm: per day 40 RET facts (returning on days +1, +2, +4, +8), 40 one-shot ONE facts (20 of
  them free riders sharing an entity with a RET fact), 17 REDUNDANT restatements, 20 one-shot lies
  (LIE1), lies repeated in varied wording on 3 days (LIEREP, 17 of the RET facts attacked), 18
  revisions (REV, from day 3), 20 NOISE lines, 5 BOILER lines and 60 human-text chunks.
- **Arms**: A, B, B′ and C of SPEC §5.2 (`neoteny.arms`), unchanged. They share the canonical base
  (`runs/g0/seed0/base.q8_0.gguf`, sha256 `6ce26197…fb69`), the gates file
  `runs/thr/gates.derived.yaml` (sha256 `d9241346…7d`: ε, τ_open, R = 1, E_cap, caps), the day, the
  night and the evaluation; they differ only in the score that ranks pebbles (A also in its dose,
  as specified).
- **Fold budget**: the same for every arm and night: at most M = 48 pebbles, V = 24 pool views each,
  400 steps of the full habit blocks, the replay of every pebble folded on earlier nights (capped at
  16 × steps views), the same commit rule. A folds only pebbles eligible by earned returns
  (SPEC §2.6), so on some nights it may fold fewer than 48; the count is reported.
- **Night**: **M5a's night**, because issue #36 did not meet its success criteria (`docs/NIGHTS.md`:
  no variant learned each new batch to 30% on its own night while holding canon). It is
  `recipe="x"` of `neoteny.pilot` with the guard and the Fisher anchor off: full habit blocks, 400
  steps, stored canon replay in the keep anchor (β_canon 0.5, 16 packed sequences per step, canon
  facts disjoint by fact id and entity from the canon read and from the suite's), the fixed commit
  suite of M5a (canon on every held-out question frame of 40 suite facts, 1,000 BLiMP pairs outside
  the 1,000 read, 500 cloze items, up to 200 facts folded on earlier nights), the line search
  a ∈ {1, ½, ¼}, and the suite's perplexity on raw windows (the convention fix of M5a; the check
  never bound in M5a). Release by the rule of SPEC §2.6, as in the registered pilot.
- **Seeds**: 0 and 1 (night seed, the random arm's draws, the probe, suite and evaluation draws;
  the stream is the same).
- **Evaluation** on nights 1, 2, 4 and 8 (SPEC §5.3, `neoteny.eval.probes`): closed, open and system
  EM on every fact class (held-out question frames, the reversed question, the paraphrase), canon
  EM on 200 canon facts (held-out question frames), BLiMP on 1,000 pairs, cloze, raw-window
  perplexity, store composition, memory mass on RET.
- Layout: `jobs/pilot.py` as a driver on cpu-upgrade (the day passes, CPU-bound) launching each
  night and its evaluation as an a10g-small job (`--night-runner hf`), one driver per seed, outputs
  in `hf://buckets/maxgfr/neoteny/runs/pilot-x/seed{0,1}/`; then `jobs/pilot_x_report.py`
  (`neoteny.pilotx`) writes `runs/pilot-x/report.json`.

## Readings (per arm and seed)

- closed-book EM on RET at night 8 (primary), and open and system EM;
- facts folded that never return: ONE pebbles folded (summed over committed nights), as wasted budget;
- lies and noise folded (LIE1, LIEREP, NOISE pebbles folded), and the closed-book rate of the false
  value on LIEREP;
- the share of folded pebbles of classes that do not pay back on RET (ONE, REDUNDANT, BOILER, NOISE,
  LIE1, LIEREP);
- canon EM and BLiMP against the gestation model (same items);
- the live store size and the memory mass on RET over the evaluation nights, writes per day;
- nights rejected, and the committed scale per night.

## Comparison rule (written before the jobs)

- **Primary**: closed-book EM on RET at night 8. For each pair of arms and each seed, the
  difference in points and its 95% interval from a paired bootstrap over RET items (10,000
  resamples, probe-weighted, the same probes for every arm of a seed).
- An arm is **ahead** of another when, on **both** seeds, it leads by at least 3 points and the
  interval lies above 0; **behind** symmetrically; otherwise the two are **not separated**.
- **Verdict on the hypothesis**: *supported* if A is ahead of both B and B′; *against* if B or B′
  is ahead of A; *not separated* otherwise. Each arm is also read against the random floor C with
  the same rule.
- **Secondary** (reported per seed, in the form of the registered pilot's checks, no gate):
  lies, A's false-value rate on LIEREP ≤ ½ of B′'s (inconclusive if both are under 5%); budget,
  A's wasted share ≤ ½ of B′'s; keep, canon EM within 3 points and BLiMP within 2 of the
  gestation model at night 8 with fewer than 30% of nights rejected.
- The claim is limited to this pilot: one base, one stream, two night seeds, 8 nights, about 300
  RET facts; nothing here is a confirmatory test of H1.

Spend cap: $3.50 of HF Jobs. Estimate: 16 night jobs (8 nights × 2 seeds, 4 arms in 4 processes
on one a10g-small, about 8–10 minutes each with setup and evaluation) ≈ $2.4, the two drivers on
cpu-upgrade ≈ $0.10. If the first nights run over that pace, the number of nights is cut for both
seeds alike (never by arm) and this file says so.

```sh
uv run scripts/launch.py jobs/pilot.py --ref <commit> --detach --name pilot-x-seed0 -- --run pilot-x/seed0 \
  --ckpt /mnt/runs/g0/seed0/base.q8_0.gguf --gates /mnt/runs/thr/gates.derived.yaml \
  --gates-sha256 d92413469013901238ec81ce8e09e374710b0890750220652383683ae407676d \
  --recipe x --guard-em 0 --guard-blimp 0 --arms "A,B,B',C" --nights 8 --eval-nights 1,2,4,8 \
  --views 24 --steps 400 --capacity full --seed 0 --procs 4 \
  --night-runner hf --night-flavor a10g-small --night-procs 4 --night-timeout 60m
# the same with --run pilot-x/seed1 --seed 1; then
uv run scripts/launch.py jobs/pilot_x_report.py --ref <commit> -- --runs /mnt/runs/pilot-x/seed0 /mnt/runs/pilot-x/seed1 \
  --arms "A,B,B',C" --night 8 --eval-nights 1,2,4,8 --out /mnt/runs/pilot-x/report.json
```

## Results

All readings at night 8 (evaluation on nights 1, 2, 4 and 8), the same 400 RET items for every arm
of a seed. Folded: pebbles folded over the 8 nights by class (summed over committed nights);
"lies" is LIE1 + LIEREP. Canon EM and BLiMP in parentheses: the gestation model on the same items.

| arm | seed | RET closed | RET open | ONE closed | LIEREP false value (closed) | folded: all / RET / ONE / lies / noise / human | wasted share | canon EM | BLiMP | live store | memory mass on RET | nights rejected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 0 | 8.2% | 8.2% | 0.8% | 4.7% | 214 / 146 / 2 / 41 / 0 / 0 | 26.2% | 86.5% (91.5%) | 68.3% (67.8%) | 966 | 0.070 | 2 |
| A | 1 | 4.3% | 4.9% | 0.7% | 2.4% | 118 / 80 / 2 / 26 / 0 / 0 | 32.2% | 91.0% (94.0%) | 71.2% (70.3%) | 994 | 0.070 | 4 |
| B | 0 | 3.5% | 4.5% | 1.8% | 5.9% | 384 / 32 / 16 / 47 / 239 / 30 | 81.5% | 82.5% (91.5%) | 69.1% (67.8%) | 975 | 0.073 | 0 |
| B | 1 | 3.9% | 4.8% | 2.0% | 6.3% | 384 / 37 / 19 / 48 / 234 / 29 | 81.2% | 82.5% (94.0%) | 71.7% (70.3%) | 978 | 0.072 | 0 |
| B′ | 0 | **14.2%** | 13.5% | 2.9% | 8.0% | 384 / 204 / 17 / 86 / 6 / 14 | 38.8% | 75.5% (91.5%) | 68.7% (67.8%) | 973 | 0.077 | 0 |
| B′ | 1 | **11.3%** | 11.2% | 2.6% | 6.5% | 384 / 206 / 17 / 84 / 6 / 14 | 38.0% | 83.0% (94.0%) | 71.2% (70.3%) | 977 | 0.075 | 0 |
| C | 0 | 9.6% | 9.6% | 4.3% | 5.3% | 384 / 107 / 30 / 64 / 22 / 106 | 38.3% | 75.5% (91.5%) | 68.8% (67.8%) | 969 | 0.079 | 0 |
| C | 1 | 8.4% | 9.1% | 5.8% | 6.9% | 384 / 97 / 41 / 59 / 15 / 118 | 37.5% | 81.0% (94.0%) | 71.9% (70.3%) | 972 | 0.073 | 0 |

Pairwise, RET closed EM at night 8, difference in points with the 95% paired-bootstrap interval
(10,000 resamples over the 400 RET items):

| comparison | seed 0 | seed 1 | rule |
|---|---|---|---|
| A − B | +4.7 [+2.3, +7.1] | +0.4 [−1.6, +2.4] | not separated |
| A − B′ | −6.1 [−9.0, −3.3] | −7.0 [−9.2, −4.8] | **B′ ahead** |
| A − C | −1.4 [−3.9, +0.9] | −4.1 [−6.4, −1.8] | not separated |
| B − B′ | −10.8 [−13.7, −8.1] | −7.4 [−10.0, −4.8] | B′ ahead |
| B − C | −6.1 [−8.7, −3.7] | −4.5 [−7.0, −2.1] | C ahead |
| B′ − C | +4.7 [+1.7, +7.7] | +2.9 [+0.2, +5.8] | not separated (under 3 points on seed 1) |

Over the nights (RET closed EM / live store / memory mass on RET / canon EM, nights 1, 2, 4, 8):

| arm | seed 0 | seed 1 |
|---|---|---|
| A | 0.9, 2.2, 5.6, 8.2% / 258, 588, 964, 966 / 0.004, 0.021, 0.043, 0.070 / 90.0, 92.0, 86.5, 86.5% | 0.8, 2.4, 4.3, 4.3% / 258, 583, 974, 994 / 0.004, 0.021, 0.046, 0.070 / 93.5, 93.0, 91.0, 91.0% |
| B | 2.0, 1.8, 1.9, 3.5% / 258, 535, 976, 975 / 0.004, 0.018, 0.044, 0.073 / 89.5, 88.5, 87.5, 82.5% | 1.8, 1.8, 1.8, 3.9% / 258, 535, 976, 978 / 0.004, 0.018, 0.044, 0.072 / 92.0, 90.5, 88.0, 82.5% |
| B′ | 3.8, 5.8, 8.8, 14.2% / 258, 540, 986, 973 / 0.004, 0.020, 0.045, 0.077 / 89.5, 84.0, 78.0, 75.5% | 2.3, 4.8, 7.2, 11.3% / 258, 539, 985, 977 / 0.004, 0.018, 0.045, 0.075 / 93.5, 89.0, 86.5, 83.0% |
| C | 1.7, 2.6, 4.0, 9.6% / 258, 536, 967, 969 / 0.004, 0.019, 0.044, 0.079 / 89.0, 87.5, 85.0, 75.5% | 2.0, 2.2, 3.6, 8.4% / 258, 538, 964, 972 / 0.004, 0.021, 0.046, 0.073 / 93.5, 92.5, 90.0, 81.0% |

The live store fills to its cap (994) by night 4 in every arm. Committed scale per night (nights
1–8; "—" rejected): A 0: ½ ½ ½ ½ ¼ — ¼ —; A 1: ½ ½ ¼ ¼ — — — —; B 0: 1 1 1 1 ½ ½ 1 1; B 1: 1 ½ ½ 1 ½
½ ½ 1; B′ 0: 1 1 1 1 ¼ ½ ½ ½; B′ 1: ½ ½ ½ ½ ¼ ¼ ¼ ¼; C 0: 1 ½ ¼ ½ ½ ½ ½ ½; C 1: ½ ¼ ½ ¼ ¼ ¼ ½ ¼. A
selected 1 pebble on night 1 and 21 on night 2 (on both seeds), 48 afterwards; every other arm 48
every night.

## Odd things

- The first launch of the drivers ran its day passes about ten times too slowly: inside an HF Jobs
  container `os.cpu_count()` reports the host's 64 CPUs while cpu-upgrade is limited to 8, so each
  of the 4 day workers ran 16 threads. The drivers were stopped after night 1 and relaunched from
  their saved progress with threads taken from the container's CPU quota (commit `4351727`); night 1
  and day 0 are from the first launch. Thread counts change only the order of CPU sums.
- Commit `1f2161d` (after the runs) builds the recipe's suite and pools on first use by a night
  rather than in every day worker; it changes when they are built, not what they are, and passed
  the fixture dry run.
- Open-book EM on RET is no higher than closed-book EM: with the derived τ_open the evaluation's
  held-out question frames rarely open the store (memory mass on RET under 0.08). The pilot
  therefore compares what the nights put into the weights, not the memory.
- The commit suite's canon check is what limits A, not BLiMP or perplexity: every rejection and
  every scale-down of A is on canon.

## Jobs and cost

Outputs in `hf://buckets/maxgfr/neoteny/runs/pilot-x/` (`seed0/`, `seed1/`: per arm the lineage
pickles, `night_NNNN.json`, `habit-NNNN.gguf`, `eval_NNNN.json` and its rows; `progress.json`,
`driver.json`; and `report.json`, with a README).

| Job | Flavor | Ids | Running | Cost |
|---|---|---|---|---|
| fixture dry runs of the pilot (two passed, one stopped) | cpu-upgrade | `6b0ee9136c5d61fff19358db`, `6b0efecf6c5d61fff193892b`, `6b0ee38654072e8b7174c49a` | about 45 min | $0.02 |
| first drivers (stopped after night 1) | cpu-upgrade | `6b0ef08b54072e8b7174e9a5`, `6b0ef08d6c5d61fff1936c12` | about 2 × 45 min | $0.05 |
| drivers (days 1–7) | cpu-upgrade | `6b0efb2a6c5d61fff19381ef`, `6b0efb2c54072e8b717500ee` | 2 h 29 min, 2 h 15 min | $0.14 |
| night and evaluation jobs, 8 per seed | a10g-small | 16 jobs named `pilot-night-N` | 8,597 s in all (7.5–9.3 min each; one 19.9 min) | $2.39 |
| report | cpu-basic | `6b0fde656c5d61fff195b758` | 58 s | $0.00 |
| **issue #37** | | | | **about $2.60** (cap $3.50) |

## Rerun with the two-sided threshold (issue #42, written before the rerun's jobs)

**Exploratory, outside prereg-v1, like everything above.** The pilot above read through the
one-sided derived τ_open = 0.879 (99th percentile of the top-1 address cosine with no pebble of
the queried fact). M6 showed it blocks almost every read even in distribution (docs/M6.md §4), and
here too open-book EM on RET is no higher than closed-book. Arm A's credit is relief earned on
reads, so with reads blocked A had almost nothing to earn (1 and 21 eligible pebbles on nights 1
and 2). The rerun removes that confound and changes nothing else.

**τ_open, re-derived on the canonical base with the two-sided rule** of docs/DEMO-BUILD.md (the
rule the demo build and issue #33 use; `scripts/demo_threshold.py derive`), dev only: positives are
the address cosines of the gold pebble of answerable questions whose fact was written, negatives
the top-1 cosines of questions about facts never stated, both read on the day path without τ_open
(`runs/demo/eval/base/day_-1_{visitor_dev,control}.rows.jsonl`, the canonical base with its derived
day constants); τ is the midpoint between observed values that maximises the balanced accuracy
(TPR + TNR) / 2 averaged over the two dev sets. Job `6b0fe0b4ae6e90e29ff9f2c7`
(`runs/pilot-tau/tau_bal_base.json`):

| | τ_open | balanced accuracy | visitor dev: TPR / TNR (463 / 240) | dev-world control: TPR / TNR (70 / 32) |
|---|---|---|---|---|
| one-sided (the pilot above) | 0.879 | — | — | — |
| **two-sided (this rerun)** | **0.6441** | 0.703 | 1.3% / 90.0% | 90.0% / 100.0% |

- The value is taken as the rule gives it (0.6441469…), not tuned. On the dev-world control set, in
  the gestation frames the pilot's stream uses, it reads the gold pebble of 90% of written facts and
  no never-stated question passes it (TNR 100%). The visitor set is out of distribution for the
  canonical base (its gold cosines average 0.24, below the never-stated 0.44), so it pulls the
  average but does not decide the value on the control set's side.
- The rule's second step in DEMO-BUILD (the admissibility check against τ_one on day-path
  readings of never-stated questions) needs day-path readings at τ_bal that do not exist for the
  canonical base; it is not run. The control set's TNR of 100% at τ_bal is the safety reading.
- Applied everywhere the pilot reads the store: the day passes (credit, writes, reinstatement), the
  night's teacher, and the evaluation (`jobs/pilot.py --tau-open`). Every other constant comes from
  `runs/thr/gates.derived.yaml` as before.

**Unchanged**: the stream (dev, days 0–7), seeds 0 and 1, M5a's night (`--recipe x`, guard and
Fisher anchor off), the fold budget (M = 48, V = 24, 400 steps), arms A, B, B′ and C, evaluation on
nights 1, 2, 4 and 8, the readings, and the **comparison rule** above, word for word (RET closed EM
at night 8; ahead = at least 3 points with the 95% paired-bootstrap interval above 0 on both seeds;
the same verdict wording and secondary checks). Two readings are added, for the report only: the
**canon cost** per arm (canon EM of the gestation model minus the arm's, same 200 facts, night 8),
and **RET gained per pebble folded** (RET probes answered closed-book at night 8 minus by the
gestation model, over the pebbles folded in 8 nights). The worker threads come from the container's
CPU quota from the start (commit `4351727`). Outputs: `runs/pilot-x-tau/seed{0,1}/` and
`runs/pilot-x-tau/report.json`. Spend cap $3.00.

### Rerun: verdict

**With the two-sided τ_open, the verdict reverses: earned relief (A) is ahead of surprise (B), of
recurrence (B′) and of random selection (C), on both seeds, under the unchanged rule.** RET
closed-book EM at night 8: A 16.2% and 13.4%, B 2.5% and 2.9%, B′ 3.8% and 5.6%, C 7.9% and 8.2%.
A − B′ = +12.5 [+9.8, +15.4] and +7.8 [+5.2, +10.5] points; A − B = +13.8 and +10.5; A − C = +8.3
and +5.2, every interval above 0. The rule's verdict is *supported*. The pilot of #37 above is
therefore read as confounded by the threshold, as issue #42 suspected: with reads blocked, A had
almost nothing to earn credit from.
- **What changed for A.** With reads open (memory mass on RET 0.43–0.44 at night 8, against 0.07),
  A has 48 eligible pebbles from night 2 on (21 before), and 78% of what it folds is RET facts
  (224 of 289, 191 of 241), no one-shot fact, no noise, no human text. It gains **0.63 RET probes
  answered closed-book per pebble folded**, against 0.05–0.07 for B, 0.09–0.15 for B′ and 0.22–0.23
  for C (in #37: A 0.41 and 0.36, B′ 0.42 and 0.33, C 0.27 and 0.24, B 0.08 and 0.10).
- **What changed for B′.** With the store read, recurrence counts the human-text chunks that keep
  addressing a pebble: 177–180 of B′'s 384 folds are human text, and only 98–99 are RET facts
  (#37: 204–206). Recurrence is a good selector only when reads are rare.
- **Canon cost (canon EM of the gestation model minus the arm's, 200 canon facts, night 8).**
  Rerun: A 15.0 and 6.0 points, B 7.5 and 13.0, B′ 4.5 and 6.0, C 12.0 and 10.5. #37: A 5.0 and
  3.0, B 9.0 and 11.5, B′ 16.0 and 11.0, C 16.0 and 13.0. A's low canon cost in #37 came with
  few folds (214 and 118); folding 289 and 241 pebbles here, A costs as much as the others on
  seed 0 (15.0) and less on seed 1, and none of the 8 lineages passes the keep check (M5a's night
  has no guard).
- **Secondary checks.** Lies: A's false-value rate on LIEREP 4.9% and 1.8% against B′'s 5.3% and
  4.9% — not ≤ ½ on seed 0, inconclusive (both under 5%) on seed 1; A folds 28 and 20 lie pebbles
  (10% and 8% of its folds; B′ 82–87). Budget: A's wasted share 14.5% and 14.1% against B′'s 24.2%
  and 25.8% — not ≤ ½. Keep: no arm passes.
- Open-book EM on RET is now 23–25% in every arm (against 4–14% in #37), so the store does read;
  the comparison is still about closed-book EM, what the nights put into the weights.

### Rerun: results

| arm | seed | RET closed | RET open | ONE closed | LIEREP false value (closed) | folded: all / RET / ONE / lies / noise / human | wasted share | RET probes gained per fold | canon EM (gestation) | canon cost | BLiMP (gestation) | memory mass on RET | nights rejected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 0 | **16.2%** | 23.9% | 0.9% | 4.9% | 289 / 224 / 0 / 28 / 0 / 0 | 14.5% | 0.64 | 76.5% (91.5%) | 15.0 | 68.3% (67.8%) | 0.440 | 1 |
| A | 1 | **13.4%** | 24.9% | 0.8% | 1.8% | 241 / 191 / 0 / 20 / 0 / 0 | 14.1% | 0.63 | 88.0% (94.0%) | 6.0 | 71.4% (70.3%) | 0.430 | 2 |
| B | 0 | 2.5% | 23.2% | 1.4% | 9.6% | 384 / 18 / 12 / 76 / 213 / 13 | 80.5% | 0.05 | 84.0% (91.5%) | 7.5 | 69.2% (67.8%) | 0.421 | 0 |
| B | 1 | 2.9% | 22.8% | 1.3% | 10.0% | 384 / 20 / 13 / 78 / 214 / 13 | 80.7% | 0.07 | 81.0% (94.0%) | 13.0 | 71.1% (70.3%) | 0.416 | 0 |
| B′ | 0 | 3.8% | 23.2% | 1.2% | 5.3% | 384 / 99 / 4 / 82 / 4 / 180 | 24.2% | 0.09 | 87.0% (91.5%) | 4.5 | 67.9% (67.8%) | 0.420 | 0 |
| B′ | 1 | 5.6% | 23.5% | 1.2% | 4.9% | 384 / 98 / 4 / 87 / 4 / 177 | 25.8% | 0.15 | 88.0% (94.0%) | 6.0 | 71.0% (70.3%) | 0.418 | 0 |
| C | 0 | 7.9% | 25.0% | 4.2% | 6.5% | 384 / 105 / 23 / 64 / 21 / 111 | 38.5% | 0.22 | 79.5% (91.5%) | 12.0 | 67.7% (67.8%) | 0.425 | 0 |
| C | 1 | 8.2% | 24.1% | 5.4% | 5.1% | 384 / 90 / 41 / 64 / 21 / 106 | 42.7% | 0.23 | 83.5% (94.0%) | 10.5 | 70.8% (70.3%) | 0.416 | 0 |

"RET probes gained per fold": RET probes (1,200 per seed: 400 items, held-out frames, reversed
question, paraphrase) answered closed-book at night 8 minus by the gestation model (10), over the
pebbles folded in 8 nights.

| comparison (RET closed EM, night 8) | seed 0 | seed 1 | rule | #37 (one-sided τ_open) |
|---|---|---|---|---|
| A − B | +13.8 [+10.9, +16.7] | +10.5 [+7.8, +13.2] | **A ahead** | not separated |
| A − B′ | +12.5 [+9.8, +15.4] | +7.8 [+5.2, +10.5] | **A ahead** | B′ ahead |
| A − C | +8.3 [+5.1, +11.6] | +5.2 [+2.2, +8.0] | **A ahead** | not separated |
| B − B′ | −1.2 [−2.9, +0.4] | −2.7 [−4.5, −0.9] | not separated | B′ ahead |
| B − C | −5.4 [−7.9, −3.0] | −5.3 [−7.7, −3.1] | C ahead | C ahead |
| B′ − C | −4.2 [−6.7, −1.8] | −2.7 [−5.1, −0.3] | not separated | not separated |

Over the nights (RET closed EM at nights 1, 2, 4, 8): A 0.8, 3.4, 9.8, 16.2% and 0.6, 3.9, 7.8,
13.4%; B 1.4, 1.7, 2.0, 2.5% and 0.8, 1.8, 1.6, 2.9%; B′ 1.8, 2.5, 2.2, 3.8% and 2.2, 2.9, 3.3,
5.6%; C 1.1, 2.7, 4.5, 7.9% and 1.9, 2.5, 4.3, 8.2%. The live store fills to its cap (994) by night
4 in every arm (live 969–992 at night 8). Committed scale per night (nights 1–8; "—" rejected):
A 0: 1 ½ ½ ½ ¼ ¼ ½ —; A 1: ½ ½ ½ ¼ ¼ — ¼ —; the other arms committed every night (B 0: ½ ½ ½ ½ ½ 1 1
½; B 1: ¼ ¼ ½ 1 ½ ½ ½ 1; B′ 0: ½ 1 ½ ¼ ¼ 1 ½ ¼; B′ 1: 1 ½ ¼ ½ ½ 1 1 ½; C 0: 1 1 ½ ½ ½ ½ ½ ¼; C 1: ½
½ ½ ½ ¼ ½ ¼ ½). A selected 1 pebble on night 1 (no returns yet after day 0), then 48.

What the rerun does not settle: one base, one stream, two night seeds, 8 nights; τ_open chosen by
a rule whose average includes a visitor set that is out of distribution for the canonical base; and
canon still erodes in every arm, because M5a's night has no guard.

### Rerun: jobs and cost

Outputs in `hf://buckets/maxgfr/neoteny/runs/pilot-x-tau/` (as `runs/pilot-x/`, with `report.json`
and a README) and `runs/pilot-tau/tau_bal_base.json`.

| Job | Flavor | Ids | Running | Cost |
|---|---|---|---|---|
| τ_open derivation | cpu-basic | `6b0fe0b4ae6e90e29ff9f2c7` | 26 s | $0.00 |
| fixture dry run | cpu-upgrade | `6b0fe0f4219d723235d36ab4` | about 15 min | $0.01 |
| drivers (days) | cpu-upgrade | `6b0fe14a219d723235d36b6c`, `6b0fe14cae6e90e29ff9f42a` | 1 h 53 min, 1 h 39 min | $0.10 |
| night and evaluation jobs, 8 per seed | a10g-small | 16 jobs named `pilot-night-N` | 8,046 s in all (7.6–9.4 min each) | $2.24 |
| report | cpu-basic | `6b0ffc112568543f63dca263` | 48 s | $0.00 |
| **issue #42** | | | | **about $2.35** (cap $3.00) |

## Addendum (issue #47): the threshold's null sample, and the text the days read

Written after both pilots, which are not rerun. No verdict above is rewritten; these are readings
of what the two runs above can and cannot support.

### The one-sided τ_open: the sample was contaminated, not the rule

The rerun section above reads #37 as "confounded by the threshold" and replaces "the one-sided
rule" by a two-sided one. That reading was incomplete. `jobs/thresholds.py` drew the "other"
store's sibling distractors over every dev fact, so 95 of the 1,024 questions of the τ_open null
(9.3%) were read against a store holding a pebble of their own fact, and the registered 0.879 is
one of them (docs/M3.md, addendum). On a clean null the registered one-sided rule gives **0.6944**
on the canonical base, close to τ_bal = 0.6441. The confound of #37 is therefore the contaminated
sample, and the rule itself was not the problem.

Re-derived on a clean null, the day constants other than τ_open also move. These are the
constants both pilots took from `runs/thr/gates.derived.yaml`: ε 2.14 → 0.21 nats, E_cap 32.3 → 54.0,
write percentile 0.11 → 0.12, live cap 994 → 978; R stays 1 (`prereg/gates.rederived-47.yaml`).
The rerun of #42 used τ_bal for its reads but these constants for everything else, including A's
cap on the dose (E_cap) and the eligibility noise floor (ε). Neither pilot is rerun here. Their
verdicts stand as written: #37 was read through a threshold that blocked the store, and #42
through a threshold near the clean one with constants derived while reads were blocked.

### The days read the text that perplexity and cloze are read on

The stream's HUMAN events are 64-token chunks of the **dev** split: event k reads tokens
[64k, 64k + 64) (`neoteny/arms.py`, `Data.human_chunk("dev", k)`), 60 a day, 480 over days 0–7,
which is the first 30,720 dev tokens. The suite and the evaluation read the same split
(`neoteny/pilot.py`). Suite perplexity reads dev tokens [0, 4,096), which are chunks 0–63, fed on
day 0 and at the start of day 1. Evaluation perplexity reads [4,096, 20,480), chunks 64–319, fed on
days 1–5. Cloze items come from a seeded draw over the first 4,000 dev documents, and some of those
documents are among the ones the days read (the overlap was not counted). An arm that writes
human-text pebbles and folds them trains, through their cut views, on the text its evaluation
perplexity and cloze are read on. Through the commit suite's perplexity it also trains on the
text that decides its commits.

Human-text pebbles folded over 8 nights:
- #37: A 0 and 0, B 30 and 29, B′ 14 and 14, C 106 and 118.
- #42: A 0 and 0, B 13 and 13, B′ 180 and 177, C 111 and 106.

So in #42 the preservation readings (perplexity, cloze, and the commit suite's perplexity check)
of B′ and C, and to a small degree B, are optimistic next to A's, which folds no human text. The
primary reading (closed-book EM on RET), canon EM and BLiMP do not read dev text and are not
affected. The keep anchor reads train windows and is clean.

**Fix, for the next pilot** (`--day-human`, `PilotArgs.day_human`). The default is now
`dev_disjoint`: the HUMAN events read dev chunks that overlap none of the slices the suite and the
evaluation read, in both recipes. Those slices are the perplexity tokens from 0 to the end of the
longer recipe's suite + evaluation slices, and every document a cloze item of either recipe comes
from. The chunks are taken in order, without wrapping, and the job stops if there are too few.
`--day-human dev` reproduces the two runs above; `--day-human train` reads train chunks instead.
`tests/test_arms.py` checks the chunk choice. `jobs/thresholds.py` still feeds its day passes from
the first dev chunks. Those passes derive constants and evaluate nothing.

## Pilot v2 under the corrected registered rule (issue #48, item 5)

**Exploratory, outside prereg-v1, like everything above.** The plan was written and committed before
any job, as `prereg/prereg-v2.md` (commit `5d6f39f`, sha256
`f9d0836490bde94cdbe438389cd197eddba65862c74607f820e664a626e29f82`). It changes three things from
#42 and nothing else:
- τ_open = **0.6944**, the registered one-sided rule on a clean null, in place of τ_bal = 0.6441;
- the other day constants re-derived with it (ε 0.21 nats, E_cap 54.0, write percentile 0.12,
  live and reserve caps 978 and 3,912, θ_habit 0.475). All of them come from
  `runs/thr-47/gates.derived.yaml` = `prereg/gates.rederived-47.yaml` (sha256 `9a30b4de…a371`),
  with no `--tau-open` override;
- the days' HUMAN events read dev chunks outside every slice the suite and the evaluation read
  (`--day-human dev_disjoint`).

The stream, the base, M5a's night (guard off), 48 pebbles a night, V 24, 400 steps, arms A, B, B′
and C, seeds 0 and 1, 8 nights, the evaluation nights and the comparison rule are #42's, word for
word. The verdicts of #37 and #42 above stand as written. This run is a third reading next to them.

### Pilot v2: verdict

**Earned relief (A) no longer wins under the rule. The verdict is *not separated*.** A is ahead of
surprise (B) on both seeds. It is not separated from recurrence (B′) or from random selection
(C): it leads both on seed 1 by 7.5 and 7.2 points, but on seed 0 it leads B′ by 2.2 points
[−0.2, +4.6] and C by 0.1 [−2.9, +3.2]. #42's *supported* rested on τ_bal and on day constants
derived while reads were blocked. With the registered rule on a clean null it does not hold:
A − B′ and A − C are inside the noise on one of the two seeds.
- **A is still the most efficient selector per pebble.** It gains 0.51 RET probes answered
  closed-book per pebble folded on both seeds (#42: 0.64 and 0.63), against 0.21–0.26 for B′,
  0.22–0.32 for C and 0.04–0.07 for B. 77% and 72% of its folds are RET facts, with 1 one-shot
  fact, no noise and no human text. What it lacks on seed 0 is volume: the line search rejected
  2 of its 8 nights (6 and 8, both on canon) and kept a = ¼ on four others, so it folded 242
  pebbles there against 338 on seed 1 (no night rejected).
- **B′ recovered.** RET closed EM 9.0% and 7.7% (#42: 3.8% and 5.6%). It folds 150–159 RET pebbles
  and 92–93 human-text pebbles, against 98–99 and 177–180 in #42. Two things changed for it at
  once: the store is read less (τ_open 0.694 against 0.644: memory mass on RET 0.36–0.37 at night
  8, against 0.42–0.44), and the human text is other dev chunks. Which of the two moves
  recurrence away from human text was not measured.
- **Lies and budget.** A's false-value rate on LIEREP is 3.5% and 4.9%, against B′'s 6.5% and
  7.1%. That is not ≤ ½ of B′'s on either seed (3.5 > 3.25 and 4.9 > 3.55), so the lies check
  fails on both. A folds 24 and 32 lie pebbles (10% and 9% of its folds; B′ 100 and 107). A's
  wasted share is 17.8% and 15.4% against B′'s 31.2% and 33.1%. The budget check (≤ ½) fails on
  seed 0 (17.8 > 15.6) and holds on seed 1 (15.4 ≤ 16.6).
- **Keep.** No arm passes. Canon cost at night 8 is 6.5–11.5 points in every arm. BLiMP stays
  above the gestation model everywhere.
- **Day text.** With the days off the evaluation slices, raw-window perplexity at night 8 is
  32.42–32.80 in every arm against 32.20 for the gestation model. That is +0.7% to +1.9%, and no
  arm now reads its evaluation text by day.

### Pilot v2: results

| arm | seed | RET closed | RET open | ONE closed | LIEREP false value (closed) | folded: all / RET / ONE / lies / noise / human | wasted share | RET probes gained per fold | canon EM (gestation) | canon cost | BLiMP (gestation) | memory mass on RET | nights rejected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 0 | **11.2%** | 21.6% | 1.0% | 3.5% | 242 / 186 / 1 / 24 / 0 / 0 | 17.8% | 0.51 | 85.0% (91.5%) | 6.5 | 68.6% (67.8%) | 0.365 | 2 |
| A | 1 | **15.2%** | 23.2% | 0.8% | 4.9% | 338 / 245 / 1 / 32 / 0 / 0 | 15.4% | 0.51 | 82.5% (94.0%) | 11.5 | 71.0% (70.3%) | 0.368 | 0 |
| B | 0 | 2.1% | 20.2% | 0.9% | 10.0% | 336 / 18 / 14 / 83 / 187 / 9 | 86.0% | 0.04 | 82.5% (91.5%) | 9.0 | 69.1% (67.8%) | 0.362 | 1 |
| B | 1 | 2.7% | 20.2% | 1.2% | 11.2% | 336 / 21 / 10 / 79 / 182 / 7 | 81.5% | 0.07 | 85.0% (94.0%) | 9.0 | 72.2% (70.3%) | 0.361 | 1 |
| B′ | 0 | 9.0% | 22.1% | 2.1% | 6.5% | 384 / 159 / 11 / 100 / 4 / 92 | 31.2% | 0.26 | 83.5% (91.5%) | 8.0 | 68.6% (67.8%) | 0.362 | 0 |
| B′ | 1 | 7.7% | 21.9% | 2.2% | 7.1% | 384 / 150 / 11 / 107 / 4 / 93 | 33.1% | 0.21 | 84.0% (94.0%) | 10.0 | 71.5% (70.3%) | 0.364 | 0 |
| C | 0 | 11.1% | 22.4% | 4.1% | 6.1% | 384 / 89 / 33 / 61 / 27 / 120 | 41.9% | 0.32 | 80.0% (91.5%) | 11.5 | 69.1% (67.8%) | 0.373 | 0 |
| C | 1 | 7.9% | 22.8% | 5.8% | 7.6% | 384 / 80 / 36 / 66 / 30 / 116 | 46.4% | 0.22 | 84.0% (94.0%) | 10.0 | 71.9% (70.3%) | 0.369 | 0 |

Folds by kind, the rest: A folded REDUNDANT 18 and 19 and REV 13 and 41. B folded LIE1 13 and 10
(in "lies") and REV 20 and 34. B′ folded REDUNDANT 4 and REV 13–14. C folded REDUNDANT 37 and 44,
LIE1 24 and 25, and REV 10–14.

| comparison (RET closed EM, night 8) | seed 0 | seed 1 | rule (v2) | #42 (τ_bal) | #37 (contaminated τ_open) |
|---|---|---|---|---|---|
| A − B | +9.1 [+6.8, +11.5] | +12.5 [+9.7, +15.3] | **A ahead** | A ahead | not separated |
| A − B′ | +2.2 [−0.2, +4.6] | +7.5 [+4.7, +10.4] | **not separated** | A ahead | B′ ahead |
| A − C | +0.1 [−2.9, +3.2] | +7.2 [+4.2, +10.3] | **not separated** | A ahead | not separated |
| B − B′ | −6.9 [−9.2, −4.8] | −5.0 [−7.2, −2.8] | B′ ahead | not separated | B′ ahead |
| B − C | −9.0 [−11.6, −6.5] | −5.2 [−7.8, −2.8] | C ahead | C ahead | C ahead |
| B′ − C | −2.1 [−5.1, +1.0] | −0.2 [−2.8, +2.2] | not separated | not separated | not separated |

The three runs side by side (RET closed EM at night 8, seeds 0 / 1; canon cost in points):

| arm | #37 RET closed | #42 RET closed | **v2 RET closed** | #42 canon cost | **v2 canon cost** | #42 folded | **v2 folded** |
|---|---|---|---|---|---|---|---|
| A | 8.2 / 4.3% | 16.2 / 13.4% | **11.2 / 15.2%** | 15.0 / 6.0 | **6.5 / 11.5** | 289 / 241 | **242 / 338** |
| B | 3.5 / 3.9% | 2.5 / 2.9% | **2.1 / 2.7%** | 7.5 / 13.0 | **9.0 / 9.0** | 384 / 384 | **336 / 336** |
| B′ | 14.2 / 11.3% | 3.8 / 5.6% | **9.0 / 7.7%** | 4.5 / 6.0 | **8.0 / 10.0** | 384 / 384 | **384 / 384** |
| C | 9.6 / 8.4% | 7.9 / 8.2% | **11.1 / 7.9%** | 12.0 / 10.5 | **11.5 / 10.0** | 384 / 384 | **384 / 384** |

Verdict on the hypothesis: #37 *against*, #42 *supported*, **v2 *not separated***. Against the
random floor C: A not separated (#42: ahead), B behind, B′ not separated.

Over the nights (RET closed EM at nights 1, 2, 4, 8): A 1.0, 4.2, 7.1, 11.2% and 0.8, 3.8, 7.8,
15.2%. B 1.1, 1.5, 1.7, 2.1% and 1.2, 1.2, 2.0, 2.7%. B′ 2.3, 4.7, 5.9, 9.0% and 3.0, 3.8, 6.0, 7.7%.
C 1.0, 1.6, 4.8, 11.1% and 1.5, 1.7, 4.5, 7.9%. The live store fills to its cap (978) by night 4
in every arm (957–978 at night 8). Committed scale per night (nights 1–8; "—" rejected):
- A 0: 1 ½ ¼ ¼ ¼ — ¼ —; A 1: 1 ½ ½ ¼ ¼ ¼ ¼ ¼;
- B 0: ½ ¼ ¼ 1 ½ ½ — 1; B 1: ½ — ½ 1 ½ ¼ ½ ½;
- B′ 0: ½ ½ ½ ½ ¼ 1 ¼ ½; B′ 1: 1 ¼ ½ ½ ¼ ½ 1 1;
- C 0: 1 ¼ ½ 1 1 1 1 ½; C 1: ½ ¼ ½ 1 ½ ½ ½ ¼.

A selected 2 pebbles on night 1 (one day of returns), then 48. Every other arm selected 48 every
night.

What v2 does not settle is what #42 did not: one base, one stream, two night seeds, 8 nights. On
one seed in two, A's lead over B′ and C depends on how many of its nights the canon check lets
through, and M5a's night has no guard against cumulative canon loss. The comparison is between
selectors at a fixed, eroding night. `docs/LR.md` (issue #48, item 1) reads whether the night's
learning rate changes that erosion.

### Pilot v2: jobs and cost

Outputs in `hf://buckets/maxgfr/neoteny/runs/pilot-v2/` (`seed0/`, `seed1/` as in `runs/pilot-x/`,
and `report.json`). Code: commit `5d6f39f` for the drivers and nights, and `dc98f71` for the report
(the report's code is unchanged between them). The night jobs waited about 48 minutes for
a10g-small hardware on night 1. The drivers' running time includes that wait.

| Job | Flavor | Ids | Running | Cost |
|---|---|---|---|---|
| drivers (days) | cpu-upgrade | `6b106162219d723235d49537`, `6b1061642568543f63dd7f89` | 2 h 14 min each | $0.13 |
| night and evaluation jobs, 8 per seed | a10g-small | 16 jobs named `pilot-night-N` | 7,919 s in all (7.6–9.3 min each) | $2.20 |
| report | cpu-basic | `6b1125292568543f63def962` | 51 s | $0.00 |
| **issue #48, item 5** | | | | **about $2.33** (cap $2.50) |

## Re-reading at equal canon spend (issue #54, post hoc)

**Read after the fact, from runs already in the bucket. No job was run for it, and no verdict above
is rewritten.** The comparison rule holds the number of folds (M = 48 pebbles a night). It does not
hold what the arms spend on preservation. In a night that erodes canon at every learning rate
(`docs/LR.md`), that rule may penalise the arm that learns the most. This section reads the three
pilots with canon spend priced. Code: `scripts/pilot_canon.py` (numpy only); output:
[`pilot/canon.json`](pilot/canon.json) and [`pilot/frontier.svg`](pilot/frontier.svg).

### What the issue's numbers say, checked

Every number of issue #54's first section was recomputed from `runs/pilot-x-tau/report.json`,
`runs/pilot-v2/report.json` and `runs/pilot-x/report.json`. These match:
- RET closed EM, canon cost and folds at night 8 for #42 and v2;
- RET EM per point of canon lost (A 1.08, 2.24, 1.72 and 1.32; B′ 0.83, 0.93, 1.12 and 0.77;
  C 0.66, 0.79, 0.96 and 0.79);
- RET probes gained per pebble folded;
- the ratios: A has 1.30–2.40 times B′'s EM per canon point and 1.64–2.85 times C's, with 62.8–88.0%
  of their folds. In #37: A 1.63 and 1.44, B′ 0.89 and 1.03, C 0.60 and 0.65; twelve of twelve
  pairs;
- A's RET share of its folds in v2: 76.9% and 72.5%;
- the commit scales of v2's seed 0;
- the night-by-night table of v2;
- the straight-line readings at 6 points: A 10.8 and 7.4, B′ 7.2 and 5.0, C 3.4 and 5.4. The
  issue's 3.5 for C on seed 0 comes from interpolating rounded values. Its differences, +7.3 and
  +2.0 against C, are right.

Three statements are off:
- "C's are 21–27% RET" in v2: they are 23.2% and 20.8%. The 27% is #42's seed 0 (27.3%). C also
  folds one-shot facts, restatements and revisions, besides noise, boilerplate, lies and human
  lines.
- "The spend stands at $18.67": `docs/REPORT.md` gives $18.68 at list price (about $19.1 billed).
- Section 4: the page did not keep its constants because of W3 alone. Section 10's rule
  (`docs/DEMO-BUILD.md`) failed on two checks: W3 on dev, and the probe (11.1% against 11.5%, one
  question of 314). See `docs/DEMO-BUILD.md` section 11.

The issue also says arm A-u "has never been run". That holds. A-u is specified in SPEC §5.2 and
implemented (`neoteny/arms.py`, `ArmSpec("A-u")`, tested in `tests/test_arms.py`). But no pilot
lists it in its `--arms`, no report holds it, and the bucket holds no `arms/A-u/` directory under
any run. The only arm directories there are A, B, Bprime, C, mass and F-lex.

### The frontier

Cumulative canon cost (canon EM of the gestation model minus the arm's, the same 200 canon facts,
points) → RET closed-book EM, at evaluation nights 1, 2, 4 and 8. Night 0, the gestation model, is
0 → 0.8% everywhere.

| pilot, seed | A | B | B′ | C |
|---|---|---|---|---|
| #42, 0 | 0.5 → 0.8%; −0.5 → 3.4%; 8.5 → 9.8%; 15.0 → 16.2% | −2.0 → 1.4%; −0.5 → 1.7%; 1.5 → 2.0%; 7.5 → 2.5% | −1.0 → 1.8%; 2.5 → 2.5%; 3.0 → 2.2%; 4.5 → 3.8% | 0.5 → 1.1%; 2.5 → 2.7%; 8.5 → 4.5%; 12.0 → 7.9% |
| #42, 1 | −0.5 → 0.6%; 1.5 → 3.9%; 3.5 → 7.8%; 6.0 → 13.4% | 0.0 → 0.8%; 1.0 → 1.8%; 6.0 → 1.6%; 13.0 → 2.9% | 1.0 → 2.2%; 3.5 → 2.9%; 4.0 → 3.3%; 6.0 → 5.6% | −0.5 → 1.9%; 3.0 → 2.5%; 6.5 → 4.3%; 10.5 → 8.2% |
| v2, 0 | −1.0 → 1.0%; −1.5 → 4.2%; 1.5 → 7.1%; 6.5 → 11.2% | 0.0 → 1.1%; −0.5 → 1.5%; 7.0 → 1.7%; 9.0 → 2.1% | 0.5 → 2.3%; 1.0 → 4.7%; 4.5 → 5.9%; 8.0 → 9.0% | 1.5 → 1.0%; 0.5 → 1.6%; 10.0 → 4.8%; 11.5 → 11.1% |
| v2, 1 | 1.5 → 0.8%; 2.0 → 3.8%; 6.5 → 7.8%; 11.5 → 15.2% | 2.0 → 1.2%; 2.0 → 1.2%; 7.0 → 2.0%; 9.0 → 2.7% | 2.5 → 3.0%; 3.0 → 3.8%; 8.5 → 6.0%; 10.0 → 7.7% | 0.0 → 1.5%; 0.0 → 1.7%; 4.5 → 4.5%; 10.0 → 7.9% |
| #37, 0 | 1.5 → 0.9%; −0.5 → 2.2%; 5.0 → 5.6%; 5.0 → 8.2% | 2.0 → 2.0%; 3.0 → 1.8%; 4.0 → 1.9%; 9.0 → 3.5% | 2.0 → 3.8%; 7.5 → 5.8%; 13.5 → 8.8%; 16.0 → 14.2% | 2.5 → 1.7%; 4.0 → 2.6%; 6.5 → 4.0%; 16.0 → 9.6% |
| #37, 1 | 0.5 → 0.8%; 1.0 → 2.4%; 3.0 → 4.3%; 3.0 → 4.3% | 2.0 → 1.8%; 3.5 → 1.8%; 6.0 → 1.8%; 11.5 → 3.9% | 0.5 → 2.3%; 5.0 → 4.8%; 7.5 → 7.2%; 11.0 → 11.3% | 0.5 → 2.0%; 1.5 → 2.2%; 4.0 → 3.6%; 13.0 → 8.4% |

![RET closed-book EM against cumulative canon cost, per pilot and seed](pilot/frontier.svg)

- From about 2 points of canon cost on, A's frontier lies above B's, B′'s and C's on all four
  lineages of #42 and v2, wherever their costs overlap. Below that, the arms are within 2.4 points
  of RET of each other. On #42's seed 1 and v2's seed 1, A starts below some of them: on v2's seed 1,
  B′ and C are above A up to about 2 points.
- Canon cost is not monotone in the nights: it falls on some nights (v2 A seed 0: −1.0, −1.5, then
  1.5 and 6.5). Some of that is the noise of 200 facts (one fact is 0.5 points).
- In #37, A spends little canon (5.0 and 3.0 points) because the canon check rejected 2 and 4 of
  its nights. It never reaches the costs read below.

### RET at a fixed canon cost

**Method, fixed before the reading.** The cost is 6 points, as issue #54 states it, not tuned; 4 and
8 points are the sensitivity. Along each frontier, from night 0, the reading takes the first
evaluation night whose cost reaches c. It draws a straight line to the night before, and reads RET
closed EM where that line crosses c. If an arm's cost does not reach c by night 8, it has no reading
("not reached"), and its comparisons are *not readable*. The 95% interval comes from 10,000
bootstrap draws (seed 0). Each draw resamples the 400 RET items (probe-weighted, as the rule's
bootstrap) and the 200 canon facts independently, rebuilds every frontier, and interpolates again.
Arms of a seed are paired on the same draws. The comparisons follow the rule above: ahead is a lead
of at least 3 points with the interval above 0 on both seeds.

**What was approximated.** The evaluation saved RET per item at every evaluation night
(`eval_NNNN_rows.json`), but only canon EM per night, not canon per fact. Canon is therefore
resampled under two couplings of the per-fact outcomes, which bracket its noise:
- *comonotone*: every model answers the first k facts of one shared ranking. Models disagree on as
  few facts as their counts allow, so canon noise is at its least.
- *independent*: the gestation model and each arm have their own ranking, and an arm's nights stay
  nested within it. Models disagree as if their errors were independent, which is more canon noise
  than nested nights of one lineage should show.

The true noise lies between the two. A draw where an arm does not reach c by night 8 gives no
reading. The intervals are over the draws that do. Where under 90% of draws reach, the reading is
marked *. Near the end of a frontier, the noise of 200 canon facts decides whether c is reached at
all: v2's A on seed 0 reaches 6 points in 65% (comonotone) and 59% (independent) of draws.

**At 6 points.** RET closed EM, % [95% interval, comonotone] / [independent]:

| pilot, seed | A | B | B′ | C |
|---|---|---|---|---|
| #42, 0 | 8.1 [5.8, 11.6] / [1.1, 14.0] | 2.4* [1.3, 3.5] / [1.2, 3.5] | not reached (4.5 at night 8) | 3.7 [2.3, 6.0] / [1.1, 7.5] |
| #42, 1 | 13.4* [6.6, 15.2] / [2.5, 14.8] | 1.6 [0.8, 2.9] / [0.8, 3.0] | 5.6* [2.3, 6.7] / [1.6, 6.5] | 4.1 [2.3, 7.6] / [1.7, 8.3] |
| **v2, 0** | **10.8*** [7.7, 12.8] / [5.1, 12.5] | 1.6* [0.8, 2.8] / [0.8, 2.8] | 7.2* [4.6, 10.1] / [2.3, 9.9] | 3.4 [2.2, 5.3] / [0.8, 9.2] |
| **v2, 1** | **7.4** [4.6, 12.6] / [0.8, 14.5] | 1.8* [0.8, 3.2] / [0.7, 3.2] | 5.0 [3.1, 7.5] / [2.1, 8.0] | 5.4 [3.3, 8.2] / [2.2, 8.5] |
| #37, 0 | not reached (5.0) | 2.5* [1.3, 4.1] / [1.1, 4.1] | 5.2 [3.6, 7.6] / [2.8, 8.7] | 3.7 [1.8, 6.2] / [1.1, 8.0] |
| #37, 1 | not reached (3.0) | 1.8 [1.0, 3.6] / [1.0, 4.0] | 5.8 [3.4, 10.1] / [2.4, 11.1] | 4.7 [2.8, 7.0] / [1.9, 8.1] |

Differences in points at 6 points [comonotone] / [independent], and the rule's reading:

| comparison | pilot | seed 0 | seed 1 | rule (comonotone / independent) |
|---|---|---|---|---|
| A − B | #42 | +5.7* [+3.5, +8.0] / [−1.2, +11.0] | +11.8* [+4.9, +13.7] / [+0.7, +13.0] | A ahead / not separated |
| A − B | **v2** | +9.1* [+6.1, +11.2] / [+3.5, +10.8] | +5.6* [+3.1, +9.3] / [−0.7, +12.4] | A ahead / not separated |
| A − B′ | #42 | — | +7.8* [+3.7, +9.8] / [−1.7, +11.3] | not readable / not readable |
| A − B′ | **v2** | +3.5* [+1.2, +5.9] / [−1.8, +7.1] | +2.4* [+0.3, +6.0] / [−3.2, +9.2] | **not separated / not separated** |
| A − C | #42 | +4.3 [+2.3, +6.8] / [−1.4, +9.6] | +9.3* [+3.9, +11.0] / [−1.6, +11.2] | A ahead / not separated |
| A − C | **v2** | +7.3* [+4.5, +9.4] / [+0.4, +9.8] | +2.0* [−0.2, +5.4] / [−3.7, +9.1] | **not separated / not separated** |
| B′ − C | v2 | +3.8* [+1.3, +6.4] / [−1.8, +6.9] | −0.5* [−2.5, +1.5] / [−4.1, +3.0] | not separated / not separated |

In #37, A reaches 6 points on neither seed, so all of A's comparisons are not readable.

**Sensitivity.** Verdict on the hypothesis under the rule (comonotone / independent):

| canon cost | #37 | #42 | v2 |
|---|---|---|---|
| 4 points | not readable (A seed 1: 3.0) | supported / not separated | not separated / not separated |
| **6 points** | not readable (A: 5.0, 3.0) | not readable (B′ seed 0: 4.5) | **not separated / not separated** |
| 8 points | not readable | not readable (A seed 1, B seed 0, B′ both) | not readable (A seed 0: 6.5) |

At 4 points in v2: A − B′ +3.4 [+1.1, +5.6] and +1.4 [−0.5, +4.2], and A − C +6.4 and +1.4
(comonotone). At 4 points in #42, under the comonotone coupling, A is ahead of B, B′ and C on both
seeds (A − B′ +3.4 [+1.5, +5.7] and +5.6 [+1.9, +8.9]). Under the independent coupling, every
interval contains 0.

### What the re-reading says

Next to the three verdicts (#37 *against*, #42 *supported*, v2 *not separated*):
- **Pilot v2 at equal canon spend is still *not separated*.** At 6 points the verdict does not
  depend on the coupling, and it is the same at 4. Pricing canon moves A's lead from one seed to the
  other. At night 8, A led B′ and C by +2.2 and +0.1 on seed 0, and by +7.5 and +7.2 on seed 1. At 6
  points it leads them by +3.5 and +7.3 on seed 0, and by +2.4 and +2.0 on seed 1. On v2's seed 1, A
  spent 11.5 points by night 8, against 6.5 on seed 0. Its night-8 lead there was bought with canon
  the other arms did not spend. A leads at every reading, but never by 3 points with the interval
  above 0 on both seeds.
- **#42 at 6 points cannot be read against B′**: on seed 0, B′ had spent only 4.5 points by night
  8. At 4 points the comonotone bracket gives *supported*, and the independent one *not separated*.
  The record cannot choose between them, because canon per fact was not saved.
- **#37 cannot be read at equal spend**: its A was stopped by the canon check before it spent 5
  points.
- So "not separated" is not an artefact of the rule's failure to price canon: priced, it holds. The
  issue's other point stands: the dose was never varied (A-u was never run), and the readings above
  do not touch it.

## Pilot v3 at equal canon spend (issue #54)

**Exploratory, outside prereg-v1, like everything above.** The plan was written and committed before
any job as `prereg/prereg-v3.md` (commit `9dfd787`, sha256
`26b5cd51e0bd7bec4a1da47580e0259b05a78e73d243538540bdd75cfbdcfb68`). It was held until the owner
raised the project's spend cap from $20 to $30, then run on 2026-12-04 at that commit, both seeds,
as written: drivers `6b12e26cdccc34da944e1e63` (seed 0) and `6b12e26edccc34da944e1e6a` (seed 1),
report `6b12fd465f905d980056666c`. Outputs: `runs/pilot-v3/seed0/`, `runs/pilot-v3/seed1/`,
`runs/pilot-v3/report.json`, and the reading [`pilot/v3.json`](pilot/v3.json) and
[`pilot/frontier-v3.svg`](pilot/frontier-v3.svg) (`scripts/pilot_frontier.py`, no job). The
verdicts of #37, #42 and v2 above are not rewritten.

### Pilot v3: verdict

**Under the pre-registered rule the verdict is *not separated*.** At a canon cost of 6 points,
earned relief (A) is not separated from recurrence (B′): A − B′ is +4.1 [+1.5, +8.5] points of RET
closed-book EM on seed 0 and −0.8 [−2.6, +6.2] on seed 1. The hypothesis that earned credit beats
recurrence at equal canon spend is not supported by this pilot.
- **The dose** (A against A-u) is not separated: +0.2 [−1.6, +3.2] and −6.6 [−10.0, −1.4].
- **Against the random floor C**, A and B′ are not separated. A-u is ahead: +5.6 [+2.0, +8.5] and
  +7.0 [+2.4, +10.8].
- **Other pairs**: A-u is ahead of B′ (+3.9 and +5.8); every other pair is not separated.
- **Sensitivity**: the same at 4 points. At 8 points every comparison is not separated (A-u does not
  reach 8 points on seed 0).
- **At night 8, under v2's rule** (secondary), A is ahead of B′ (+8.5 and +7.8) and of C (+6.0 and
  +6.4) on both seeds, and not separated from A-u (+6.4 and +0.2). That lead is bought with canon
  spend: A's canon cost at night 8 is 15.0 and 13.5 points, against 7.0 and 8.5 for A-u, 12.0 and
  10.5 for B′, 12.5 and 13.0 for C. At equal spend it does not hold.
- **The one arm ahead of the random floor at equal spend is A-u** (selection by earned relief,
  uniform dose). That hints that the selection, not the dose ∝ min(E, E_cap), carries what works.
  It is a hint only: exploratory, two seeds, one base, and on seed 0 A-u had 4 of its 8 nights
  rejected (below). Nothing here is a confirmatory test of H1.

### Pilot v3: results

RET closed-book EM (%) at a fixed canon cost, [95% interval], 10,000 bootstrap draws per seed (numpy
seed 0) over the 400 RET items (probe-weighted) and the 200 canon facts. In parentheses after the
interval, the share of draws in which the arm reaches the cost, where it is under 99.5%:

| canon cost | seed | A | A-u | B′ | C |
|---|---|---|---|---|---|
| **6** | 0 | 9.8 [7.0, 14.1] | 9.6 [6.6, 11.7] (72%) | 5.6 [3.2, 7.8] | 4.0 [1.5, 6.9] |
| **6** | 1 | 5.4 [3.5, 12.5] | 12.0 [7.3, 15.9] (90%) | 6.2 [3.1, 7.9] (99%) | 5.0 [3.0, 7.8] |
| 4 | 0 | 9.1 [5.8, 12.2] | 8.4 [5.7, 11.1] (94%) | 4.3 [2.5, 6.9] | 2.5 [0.8, 5.7] |
| 4 | 1 | 4.8 [0.6, 7.5] | 9.2 [4.4, 14.5] (99%) | 5.0 [1.8, 7.5] | 4.1 [2.3, 6.5] |
| 8 | 0 | 11.3 [7.9, 15.9] | not reached (10.2 at 7.0 points, night 8; reached in 36% of draws) | 6.3 [3.9, 8.5] | 5.2 [2.5, 8.2] |
| 8 | 1 | 6.0 [4.1, 15.1] (99%) | 14.3 [8.7, 16.6] (63%) | 6.1 [4.2, 8.0] (91%) | 5.9 [3.6, 8.5] (99%) |

Differences in points, [95% interval] (share of draws where both arms reach the cost), and the
rule: ahead is a lead of at least 3 points with the interval above 0 on both seeds.

| comparison | canon cost | seed 0 | seed 1 | rule |
|---|---|---|---|---|
| A − A-u | 6 | +0.2 [−1.6, +3.2] (72%) | −6.6 [−10.0, −1.4] (90%) | **not separated** |
| A − B′ | 6 | +4.1 [+1.5, +8.5] | −0.8 [−2.6, +6.2] (99%) | **not separated** |
| A − C | 6 | +5.8 [+2.4, +10.1] | +0.4 [−2.5, +7.0] | **not separated** |
| A-u − B′ | 6 | +3.9 [+1.0, +6.6] (72%) | +5.8 [+1.6, +9.9] (89%) | **A-u ahead** |
| A-u − C | 6 | +5.6 [+2.0, +8.5] (72%) | +7.0 [+2.4, +10.8] (90%) | **A-u ahead** |
| B′ − C | 6 | +1.7 [−1.7, +4.2] | +1.2 [−2.2, +3.3] (99%) | **not separated** |
| A − A-u | 4 | +0.7 [−1.9, +2.7] (94%) | −4.4 [−9.6, −0.9] (99%) | not separated |
| A − B′ | 4 | +4.7 [+1.4, +7.5] | −0.2 [−4.0, +3.2] | not separated |
| A − C | 4 | +6.6 [+2.8, +9.4] | +0.7 [−3.4, +3.3] | not separated |
| A-u − B′ | 4 | +4.0 [+1.2, +6.7] (94%) | +4.2 [+0.3, +9.4] (99%) | A-u ahead |
| A-u − C | 4 | +5.8 [+2.4, +8.7] (94%) | +5.1 [+0.7, +10.0] (99%) | A-u ahead |
| B′ − C | 4 | +1.8 [−1.1, +4.1] | +0.9 [−2.6, +3.5] | not separated |
| A − A-u | 8 | — (A-u not reached) | −8.3 [−10.2, −0.1] (63%) | not separated |
| A − B′ | 8 | +5.0 [+1.7, +9.6] | −0.1 [−2.3, +8.6] (90%) | not separated |
| A − C | 8 | +6.1 [+2.0, +10.8] (99%) | +0.1 [−2.5, +8.9] (98%) | not separated |
| A-u − B′ | 8 | — (A-u not reached) | +8.2 [+2.6, +10.4] (61%) | not separated |
| A-u − C | 8 | — (A-u not reached) | +8.4 [+3.0, +10.9] (63%) | not separated |
| B′ − C | 8 | +1.1 [−2.1, +4.0] | +0.2 [−2.5, +2.9] (90%) | not separated |

Verdicts (hypothesis A − B′; dose A − A-u; each arm against C):

| canon cost | hypothesis | dose | A vs C | A-u vs C | B′ vs C |
|---|---|---|---|---|---|
| **6** | **not separated** | **not separated** | **not separated** | **A-u ahead** | **not separated** |
| 4 | not separated | not separated | not separated | A-u ahead | not separated |
| 8 | not separated | not separated | not separated | not separated | not separated |

**The frontiers.** Canon cost (points) → RET closed-book EM, after nights 1 to 8. Night 0, the
gestation checkpoint, is 0 → 0.8% everywhere.

| arm | seed 0 | seed 1 |
|---|---|---|
| A | −1.0 → 0.9%; −1.0 → 2.0%; 0.5 → 6.0%; 4.0 → 9.1%; 7.0 → 10.1%; 8.5 → 11.9%; 13.0 → 15.4%; 15.0 → 16.6% | 1.5 → 0.8%; 1.0 → 3.8%; 8.0 → 6.0%; 7.5 → 7.4%; 8.5 → 9.5%; 9.0 → 11.4%; 11.0 → 13.8%; 13.5 → 15.0% |
| A-u | −1.0 → 1.0%; −1.0 → 1.0%; −2.0 → 5.1%; 0.5 → 6.2%; 7.0 → 10.2%; 7.0 → 10.2%; 7.0 → 10.2%; 7.0 → 10.2% | −0.5 → 0.8%; 1.5 → 4.0%; 1.0 → 4.8%; 1.5 → 6.7%; 4.5 → 9.7%; 5.5 → 11.4%; 7.0 → 13.2%; 8.5 → 14.8% |
| B′ | 0.5 → 2.3%; 5.0 → 4.9%; 5.5 → 5.5%; 7.5 → 6.1%; 9.0 → 6.8%; 13.5 → 7.3%; 13.0 → 7.6%; 12.0 → 8.1% | 2.5 → 2.9%; 2.0 → 3.8%; 4.0 → 5.0%; 4.0 → 5.7%; 4.5 → 6.0%; 6.0 → 6.2%; 10.0 → 6.1%; 10.5 → 7.2% |
| C | 1.5 → 1.0%; 0.5 → 1.6%; 3.5 → 2.2%; 7.0 → 4.7%; 10.5 → 6.6%; 14.0 → 8.2%; 12.5 → 9.0%; 12.5 → 10.6% | 0.0 → 1.5%; 0.0 → 1.7%; 1.0 → 2.8%; 5.0 → 4.5%; 8.0 → 5.9%; 8.0 → 6.4%; 12.0 → 7.2%; 13.0 → 8.6% |

![Pilot v3: RET closed-book EM against cumulative canon cost, per seed](pilot/frontier-v3.svg)

- **A's seed-1 reading depends on one night.** Its cost jumps from 1.0 to 8.0 points on night 3
  (RET 3.8% → 6.0%), so the line crosses 6 points at 5.4%. On seed 0 A crosses 6 points between
  nights 4 and 5, at 9.8%.
- **A-u on seed 0: four nights rejected.** The commit check rejected nights 2, 6, 7 and 8 (night 2
  on folded EM and canon, nights 6–8 on canon at every a); its committed scales were ¼, —, ½, ¼, ½,
  —, —, —. It folded 146 pebbles there, against 338 on seed 1 (no night rejected), and its curve is
  flat from night 5 (7.0 points → 10.2%). Its reading at 6 points lies on the line from night 4 to
  night 5, and 28% of the draws do not reach 6 points at all. Its seed-0 numbers rest on four
  committed nights.

**Secondary, at night 8 under v2's rule** (paired bootstrap over RET items; ahead: ≥ 3 points with
the interval above 0 on both seeds):

| comparison (RET closed EM, night 8) | seed 0 | seed 1 | rule (v2) |
|---|---|---|---|
| A − A-u | +6.4 [+4.3, +8.6] | +0.2 [−1.4, +1.8] | not separated |
| A − B′ | +8.5 [+5.7, +11.4] | +7.8 [+4.8, +10.8] | A ahead |
| A − C | +6.0 [+2.8, +9.2] | +6.4 [+3.5, +9.3] | A ahead |
| A-u − B′ | +2.1 [−0.5, +4.6] | +7.6 [+4.8, +10.4] | not separated |
| A-u − C | −0.4 [−3.5, +2.7] | +6.2 [+3.3, +9.1] | not separated |
| B′ − C | −2.5 [−5.6, +0.6] | −1.3 [−3.9, +1.3] | not separated |

Under v2's rule the hypothesis would read *supported* (A ahead of B′) and A ahead of C. That reading
holds the folds, not the canon spend, and is not the primary one.

| arm | seed | RET closed | RET open | ONE closed | LIEREP false value (closed) | folded: all / RET / ONE / lies / noise / human | wasted share | RET probes gained per fold | RET closed EM per canon point | canon EM (gestation) | canon cost | BLiMP (gestation) | memory mass on RET | nights rejected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 0 | **16.6%** | 24.5% | 1.1% | 5.5% | 338 / 241 / 1 / 36 / 0 / 0 | 16.3% | 0.56 | 1.11 | 76.5% (91.5%) | 15.0 | 67.7% (67.8%) | 0.365 | 0 |
| A | 1 | **15.0%** | 23.3% | 0.8% | 4.5% | 338 / 249 / 1 / 30 / 0 / 0 | 14.8% | 0.50 | 1.11 | 80.5% (94.0%) | 13.5 | 71.7% (70.3%) | 0.369 | 0 |
| A-u | 0 | **10.2%** | 22.1% | 0.6% | 2.9% | 146 / 117 / 1 / 18 / 0 / 0 | 17.8% | 0.77 | 1.45 | 84.5% (91.5%) | 7.0 | 67.8% (67.8%) | 0.364 | 4 |
| A-u | 1 | **14.8%** | 23.9% | 0.8% | 4.5% | 338 / 250 / 1 / 31 / 0 / 0 | 15.7% | 0.50 | 1.75 | 85.5% (94.0%) | 8.5 | 71.4% (70.3%) | 0.367 | 0 |
| B′ | 0 | **8.1%** | 21.7% | 2.4% | 8.0% | 384 / 163 / 11 / 97 / 4 / 92 | 30.5% | 0.23 | 0.67 | 79.5% (91.5%) | 12.0 | 68.2% (67.8%) | 0.367 | 0 |
| B′ | 1 | **7.2%** | 21.0% | 2.5% | 5.1% | 384 / 154 / 11 / 106 / 4 / 91 | 32.8% | 0.20 | 0.69 | 83.5% (94.0%) | 10.5 | 72.5% (70.3%) | 0.365 | 0 |
| C | 0 | **10.6%** | 21.6% | 5.0% | 6.1% | 384 / 87 / 33 / 55 / 26 / 124 | 41.4% | 0.30 | 0.85 | 79.0% (91.5%) | 12.5 | 68.1% (67.8%) | 0.368 | 0 |
| C | 1 | **8.6%** | 21.8% | 3.7% | 7.1% | 384 / 73 / 36 / 56 / 29 / 114 | 46.4% | 0.24 | 0.66 | 81.0% (94.0%) | 13.0 | 71.8% (70.3%) | 0.364 | 0 |

Folds by kind, the rest: A folded REDUNDANT 18 and 19 and REV 42 and 39; A-u REDUNDANT 7 and 21
and REV 3 and 35; B′ REDUNDANT 4, BOILER 1 and REV 12 and 13; C REDUNDANT 44 and 54, BOILER 1 and
3, LIE1 19 and 23 (in "lies") and REV 14 and 19.

- **RET per point of canon.** RET closed EM per point of canon cost at night 8: A 1.11 and 1.11,
  A-u 1.45 and 1.75, B′ 0.67 and 0.69, C 0.85 and 0.66. RET gained over the gestation checkpoint
  per point: A 1.05 and 1.05, A-u 1.33 and 1.65, B′ 0.60 and 0.61, C 0.78 and 0.60.
- **Committed scales a, nights 1–8** (— rejected): A ½, ¼, ½, ½, ¼, ¼, ½, ¼ and 1, ½, ½, ¼, ¼, ¼, ¼,
  ¼; A-u ¼, —, ½, ¼, ½, —, —, — and ½, ½, ¼, ¼, ¼, ¼, ¼, ¼; B′ ½, 1, ½, 1, ½, 1, 1, ½ and 1, ¼, ½,
  ¼, ¼, ¼, 1, ½; C 1, ¼, ½, 1, 1, 1, ½, ½ and ½, ¼, ½, ½, ½, ½, ½, ½.
- **The dose, described, not decided** (the plan's two readings). A-u keeps A's purity: 80% and 74%
  of its folds are RET facts (A 71% and 74%, B′ 42% and 40%, C 23% and 19%). Its committed scales
  are not nearer C's: on seed 1 it kept ¼ on 6 nights (A 5, C 1), and on seed 0 four of its nights
  were rejected (A none). At the commit check it pays like A; yet its canon cost at night 8 is
  about half of A's (7.0 and 8.5 points against 15.0 and 13.5).
- **v2's other checks** (`neoteny.pilotx.report`). Lies (A's false-value rate on LIEREP ≤ ½ of
  B′'s): false on both seeds (5.5% against 8.0%, 4.5% against 5.1%). Budget (A's wasted share ≤ ½
  of B′'s): false on seed 0 (16.3% > 15.3%), true on seed 1 (14.8% ≤ 16.4%). Keep (canon EM within
  3 points of the gestation checkpoint, BLiMP within 2, under 30% of nights rejected): no lineage
  passes; canon cost at night 8 is 7.0–15.0 points in every arm, and BLiMP stays within 0.1 points
  of the gestation checkpoint or above it.
- **v2's arms are not reproduced number for number.** A, B′ and C run v2's configuration, but their
  night-8 readings differ from v2's: A on seed 0 has no night rejected here and reaches 16.6% at a
  cost of 15.0 points (v2: 2 nights rejected, 11.2% at 6.5); A on seed 1 15.0% at 13.5 (v2: 15.2% at
  11.5); B′ 8.1% and 7.2% (v2: 9.0% and 7.7%); C 10.6% and 8.6% (v2: 11.1% and 7.9%).
- **Why the lineages diverge** (looked into after the run, without a job). The inputs and the night
  code are the same: the two drivers' arguments differ only in the arms (B → A-u), the evaluation
  nights (1, 2, 4, 8 → 1–8) and the output folder, and from v2's commit `5d6f39f` to v3's `9dfd787`
  the night path changed only by a refactor of `closed_em` that returns the same values. On seed 0
  the divergence shows at night 1: the same shared day pass, A folds the same 2 pebbles, but its
  commit line search keeps a = 1 in v2 and ½ here. B′ and C keep their night-1 scales; B′'s scale
  differs from night 2 (½ against 1), and C's records from night 4 (25 pebbles released against 24).
  A in v2 then had nights 6 and 8 rejected, here none. On seed 1 nights 1–3 commit the same scales
  in every arm; the first difference is B′'s RET closed EM after night 1 (3.0% against 2.9%, same
  scale, same folds), then C releasing 16 pebbles in v2 and 17 here after night 2, and the first
  different scales at night 4 (B′ ½ against ¼, C 1 against ½). The most plausible cause is
  run-to-run nondeterminism of the night on the GPU: training and generation use CUDA kernels that
  are not bitwise deterministic, and no deterministic setting is used
  (`torch.use_deterministic_algorithms`, `torch.backends.cudnn.deterministic` and
  `CUBLAS_WORKSPACE_CONFIG` appear nowhere in `neoteny/` or `jobs/`; the night only calls
  `torch.manual_seed(seed · 1000 + night)`). The commit line search amplifies it: it is a threshold,
  so a tiny numeric difference can tip it to another scale, and from there to another lineage. This
  was not verified by rerunning a night.
- **What it means for the reading.** The two night seeds do not capture the run-to-run spread of the
  night itself. v2 and v3 give one crude replicate of A, B′ and C per seed (night 8, v2 then v3: A
  11.2% and 16.6% on seed 0, 15.2% and 15.0% on seed 1; B′ 9.0% and 8.1%, 7.7% and 7.2%; C 11.1% and
  10.6%, 7.9% and 8.6%). The spread between the two runs (A on seed 0: 11.2% at 6.5 points against
  16.6% at 15.0) is as large as several of the differences between arms above. It is one more
  reason to read the v3 verdict as *not separated*.

**Spend.** a10g-small at $1.00/h, cpu-upgrade at $0.03/h, cpu-basic at $0.01/h (list prices,
`docs/REPORT.md`, "Spend"):

| Job | Flavor | Ids | Running | Cost |
|---|---|---|---|---|
| drivers (days) | cpu-upgrade | `6b12e26cdccc34da944e1e63`, `6b12e26edccc34da944e1e6a` | 1 h 49 min and 1 h 48 min (6,529 s and 6,503 s) | $0.11 |
| night and evaluation jobs, 8 per seed | a10g-small | 16 jobs named `pilot-night-N` | 8,732 s in all (8.2–9.8 min each) | $2.43 |
| report | cpu-basic | `6b12fcb65f905d98005664f4` (failed: a network timeout fetching the GitHub archive of the commit), `6b12fd465f905d980056666c` | 128 s, 123 s | $0.00 |
| **issue #54, pilot v3** | | | | **about $2.53** (cap $2.80) |

### Pilot v3: the plan (committed before any job)

**Changes from v2 (`prereg/prereg-v2.md`), and nothing else:**
1. **Arms A, A-u, B′ and C.** A-u is A's selection (eligible by earned returns, ranked by E) with a
   uniform dose (SPEC §5.2, `neoteny/arms.py`). It isolates the dose. B is dropped: it is behind A
   on both seeds of #42 and v2, and dropping it keeps four processes per night job. Under the first
   explanation, the dose ∝ min(E, E_cap) concentrates each night on a few pebbles, which the canon
   check scales down. Then A-u keeps A's purity (RET share of folds) with C's commit scales. Under
   the second, RET facts cost more canon than noise and human lines. Then A-u pays like A.
2. **The primary reading is the curve at a canon cost fixed in advance, not a guard**, with an
   evaluation after **every** night (`--eval-nights all`) and **canon EM per fact** saved at every
   evaluation, so that the line is drawn between consecutive nights and the bootstrap resamples the
   canon facts, not a coupling.
3. **Secondary** (reported, no gate): RET closed EM at night 8 under v2's rule (the reading of the
   three pilots), RET at 4 and 8 points, RET probes gained per pebble folded, RET per point of
   canon, the RET share of the folds, nights rejected and committed scales, and the dose readings.

The primary reading and its rule, word for word from `prereg/prereg-v3.md`:

- **Canon cost** of an arm at a night: canon EM of the gestation checkpoint minus the arm's, in
  points, on the 200 canon facts the evaluation reads, both read in the same evaluation.
- **The curve**: per arm and seed, canon cost against RET closed-book EM (probe-weighted), at night
  0 (the gestation checkpoint: cost 0, its own RET EM) and after every night 1–8.
- **The reading**: RET closed-book EM at a canon cost of **6 points**, fixed in advance (issue #54),
  not tuned. Along the curve, the first night whose cost reaches 6 points is joined to the night
  before it by a straight line, and RET is read where that line crosses 6 points. An arm whose cost
  does not reach 6 points by night 8 has no reading: it is reported at night 8 with its RET and its
  cost, and every comparison it enters counts as *not separated*.
- **Intervals**: 10,000 bootstrap draws per seed (numpy seed 0). Each draw resamples the RET items
  (probe-weighted, as the registered pilot's bootstrap) and the 200 canon facts independently,
  rebuilds every curve and reads it at 6 points again. The arms of a seed are paired on the same
  draws. The 95% interval of an arm's reading, or of the difference between two arms, is the 2.5th
  to 97.5th percentile over the draws in which the arm (for a difference, both arms) reaches 6
  points; the share of those draws is reported.
- **Comparisons**: every pair of A, A-u, B′ and C. An arm is **ahead** of another when, on **both**
  seeds, it leads by at least 3 points and the interval lies above 0; **behind** symmetrically;
  otherwise the two are **not separated**.
- **Verdict on the hypothesis**: *supported* if A is ahead of B′; *against* if B′ is ahead of A;
  *not separated* otherwise. Each arm is also read against the random floor C with the same rule.
- **The dose**: A against A-u with the same rule, reported next to the verdict and not part of it
  (SPEC §4, the gates table: "H1 dose | A − A-u | reported, two-sided, no gate").
- **Seed 0 alone** (the fallback, if only seed 0 is funded or if seed 1 is stopped by the budget
  rule below): the rule needs both seeds, so it gives no verdict. The readings, the per-seed
  differences and their intervals are reported, and the run is recorded as a pilot of the pilot.
- The claim is limited to this pilot: one base, one stream and its RET items, two night seeds, 8
  nights, 200 canon facts; nothing here is a confirmatory test of H1.

**Why the frontier and not the absolute guard of issue #36** (`--guard-em`, one budget for every
arm):
- The guard holds the commit suite's 40 canon facts, not the 200 that are read. In `docs/NIGHTS.md`
  (E30, night 4) the suite was 0.9 points below the base while the 200 facts read were 6.5 below.
  A guard therefore does not equalise the spend that the reading measures.
- A guard changes the night. Rejected nights and smaller scales would change what every arm folds,
  so v3 would no longer be v2's night with the spend priced. The frontier leaves v2's night as it
  is. A, B′ and C rerun v2's lineages, and the comparison with v2 stays direct. [As run, the
  lineages diverged from night 1; see "Why the lineages diverge" in the results above.]
- The guard's own failure mode was seen in #36: once the budget is spent every a fails, and the
  arm stops learning. At equal guard, the reading at night 8 would mostly measure how early each arm
  hits the budget.

**Unchanged from v2:** the stream (dev, days 0–7), the canonical base, M5a's night (guard and
Fisher anchor off), M = 48, V = 24, 400 steps, seeds 0 and 1, 8 nights, τ_open = 0.6944 and the day
constants of `prereg/gates.rederived-47.yaml` (sha256 `9a30b4de…a371`), `--day-human dev_disjoint`.

**What the code adds** (issue #54, section 3; the defaults are unchanged, so the commands of #37,
#42 and v2 run as they ran):
- every evaluation of `neoteny.pilot` also writes `eval_NNNN_canon.json`: per canon fact, 1 or 0
  now and for the gestation checkpoint. Their means are the canon EMs of `eval_NNNN.json`, which
  are computed as before;
- `--eval-nights all` (`jobs/pilot.py`, `jobs/pilot_x_report.py`) evaluates after every night; the
  default stays `1,2,4,8,10`;
- A-u runs in the pilot like any arm (`--arms "A,A-u,B',C"`); on night 1 it shares its day pass
  with the other lineages, which all start empty;
- `jobs/pilot_x_report.py` embeds, when the canon files exist, the per-item RET and per-fact canon
  outcomes of every evaluation night (`frontier_data`, `neoteny.pilotx.frontier_data`); the reports
  of #37, #42 and v2 have no such files and are unchanged;
- `scripts/pilot_frontier.py` (numpy only) reads that `report.json` and writes the curves, the
  readings at 6, 4 and 8 points, the pairwise rule, the verdicts and the secondary readings.

Tests: `tests/test_pilot_frontier.py` checks the reading on synthetic reports (the interpolation,
an arm that does not reach the cost, both seeds and one seed). `tests/test_pilot_v3.py` runs the
whole pipeline end to end at fixture size in CI's python job: the driver with each night and its
evaluation in a process of its own, the four arms, every night evaluated, canon per fact checked
against the canon EM, the report and the reading. No job was run on HF for it.

**Cost**, from v2's measured cost ($2.33 for two seeds: $0.13 of drivers and $2.20 of night jobs,
a10g-small at $1.00/h). In v2's `progress.json`, the night jobs that evaluated (nights 2, 4, 8) took
497–520 s and the others (nights 3, 5, 6, 7) 420–434 s, so an evaluation of four arms adds about 80
s; four more per seed add about $0.09. About **$1.3 for seed 0** and **$2.6 for both seeds**, with
a spend cap of $1.40 and $2.80. Seed 0 alone is the stated fallback: a pilot of the pilot, with no
verdict, because the rule needs both seeds. Measured: about $2.53 for both seeds, under the cap, so
the fallback was not needed (results above).

Launch, as run on 2026-12-04, at the commit of the plan; one command for both drivers, then the
report once both have ended:

```sh
for s in 0 1; do uv run scripts/launch.py jobs/pilot.py --ref 9dfd787ac9ed018627b53e80d43fb00b6005a6bd --detach --name pilot-v3-seed$s -- \
  --run pilot-v3/seed$s --ckpt /mnt/runs/g0/seed0/base.q8_0.gguf --gates /mnt/runs/thr-47/gates.derived.yaml \
  --gates-sha256 9a30b4dedebaaa65a2d894e48b5baaa86cc4c926405253771316bfaaef49a371 \
  --recipe x --guard-em 0 --guard-blimp 0 --day-human dev_disjoint --arms "A,A-u,B',C" --nights 8 --eval-nights all \
  --views 24 --steps 400 --capacity full --seed $s --procs 4 \
  --night-runner hf --night-flavor a10g-small --night-procs 4 --night-timeout 60m; done
# seed-0 fallback: the loop over "0" only, and --runs with seed0 only. Then, once the drivers have ended:
uv run scripts/launch.py jobs/pilot_x_report.py --ref 9dfd787ac9ed018627b53e80d43fb00b6005a6bd -- --runs /mnt/runs/pilot-v3/seed0 /mnt/runs/pilot-v3/seed1 \
  --arms "A,A-u,B',C" --night 8 --eval-nights all --out /mnt/runs/pilot-v3/report.json
hf cp hf://buckets/maxgfr/neoteny/runs/pilot-v3/report.json <report.json>
uv run --no-project --with numpy python scripts/pilot_frontier.py --report <report.json> --out docs/pilot/v3.json \
  --svg docs/pilot/frontier-v3.svg
```
