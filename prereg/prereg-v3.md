# Pilot v3 at equal canon spend: pre-registration (issue #54, section 3; exploratory, outside prereg-v1)

**What this file is.** The plan of the fourth run of the exploratory pilot of `docs/PILOT.md`
(issues #37, #42, #48), written and committed before any of its jobs. Like `prereg/prereg-v2.md`,
it is not part of the hashed record of `prereg-v1`: `prereg/HASHES`, `prereg/gates.yaml`,
`prereg/PREREG.md` and `prereg/prereg-v2.md` are not changed, and no registered verdict is
rewritten. The sha256 of this file is recorded in the pull request that adds it, in
`docs/PILOT.md` and in issue #54.

**Why a fourth run.** Pilot v2 (`prereg/prereg-v2.md`) read RET closed-book EM at night 8 for arms
that fold the same number of pebbles a night, and found *not separated*. The comparison rule holds
the folds and not what the arms spend on preservation: no lineage kept canon within 3 points, and
the arms did not spend the same canon to reach night 8. Read after the fact at a canon cost of 6
points (`docs/PILOT.md`, "Re-reading at equal canon spend"), v2 is still *not separated*, but that
re-reading had to approximate canon noise by two couplings (canon per fact was not saved), had only
nights 1, 2, 4 and 8 to draw the line between, and never ran arm A-u, so the dose was never
varied. This run reads the pilot at equal canon spend with what that re-reading lacked.

## What changes from pilot v2, and why

| | pilot v2 | **pilot v3 (this file)** | why |
|---|---|---|---|
| arms | A, B, B′, C | **A, A-u, B′, C** | A-u (SPEC §5.2: A's selection, eligible by earned returns and ranked by E, with a uniform dose) isolates the dose and was never run; B is behind A on both seeds of #42 and v2, and dropping it keeps four processes per night job |
| primary reading | RET closed EM at night 8 | **RET closed EM at a canon cost of 6 points**, along each arm's cost-against-RET curve (below) | the registered rule does not price canon spend |
| evaluation nights | 1, 2, 4, 8 | **every night, 1–8** (`--eval-nights all`) | the curve is read on a straight line between consecutive nights |
| canon outcomes saved | canon EM per night | **canon EM per fact** at every evaluation (`eval_NNNN_canon.json`) | the bootstrap resamples the canon facts themselves, not a coupling of counts |
| report | `jobs/pilot_x_report.py` | the same, which now embeds per-item RET and per-fact canon outcomes (`frontier_data`), then **`scripts/pilot_frontier.py`** on that `report.json` | the reading at a fixed canon cost |
| code | commit `5d6f39f` (drivers, nights), `dc98f71` (report) | the commit that adds this file (main after #58, `b5c7733`, plus the code of issue #54 section 3 and this file) | the pilot's night and day code paths are v2's; the evaluation adds one file and the nights to evaluate |

The canon EMs, RET readings and every other reading of an evaluation are computed as in v2: the
per-fact canon file holds the outcomes whose means are the canon EMs of `eval_NNNN.json`.

## What does not change from pilot v2

- **Stream**: the dev-world life stream of SPEC §3.1 (`data.stream("dev")`), days 0–7.
- **Base**: `runs/g0/seed0/base.q8_0.gguf` (sha256 `6ce26197…fb69`).
- **Night**: M5a's night, `--recipe x` with the guard off (`--guard-em 0 --guard-blimp 0`) and no
  Fisher anchor: full habit blocks, 400 steps, stored canon replay in the keep anchor (β_canon 0.5,
  share 0.25), M5a's fixed commit suite, the line search a ∈ {1, ½, ¼}, raw-window perplexity,
  `fold_lr` 5e-4, release by the rule of SPEC §2.6.
- **Fold budget**: at most M = **48 pebbles a night**, V = 24 pool views each, the replay of every
  pebble folded on earlier nights (capped at 16 × steps views), the same commit rule for every arm.
- **Constants**: τ_open = 0.6944 and the day constants of `runs/thr-47/gates.derived.yaml` =
  `prereg/gates.rederived-47.yaml`, sha256
  `9a30b4dedebaaa65a2d894e48b5baaa86cc4c926405253771316bfaaef49a371`, no `--tau-open` override.
- **Day text**: `--day-human dev_disjoint` (dev chunks outside every slice the suite and the
  evaluation read).
- **Seeds**: **0 and 1** (seed 0 alone as the fallback below). **Nights**: **8**.
- **Evaluation items**: the 200 canon facts read on one held-out question frame each, the RET
  probes, BLiMP, cloze and perplexity of v2, the same for every arm of a seed.
- **Layout**: `jobs/pilot.py` as a driver on cpu-upgrade per seed, each night and its evaluation
  in an a10g-small job (`--night-runner hf`, 4 processes), worker threads from the container's CPU
  quota.

## Primary reading and decision rule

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

`scripts/pilot_frontier.py` implements this reading on the pilot's `report.json`; the test
`tests/test_pilot_frontier.py` checks it on synthetic reports, and `tests/test_pilot_v3.py` runs
the whole pipeline at fixture size.

## Secondary readings (reported, no gate)

- RET closed EM at night 8 under v2's rule (`docs/PILOT.md`, "Comparison rule"; paired bootstrap
  over RET items), the reading of the three earlier pilots, for every pair of arms.
- RET closed EM at canon costs of 4 and 8 points, by the method above (sensitivity).
- Per arm and seed at night 8: RET probes gained per pebble folded; RET closed EM per point of canon
  cost (the measure of issue #54's table) and RET gained over the gestation checkpoint per point of
  canon cost; the RET share of the folds; folds by class.
- Nights rejected, and the committed scale a of every night.
- For the dose: A-u's RET share of folds and committed scales next to A's and C's. If the dose
  ∝ min(E, E_cap) is what the canon check scales down, A-u keeps A's RET share with scales nearer
  C's; if RET facts cost more canon than noise and human lines, A-u pays like A. This is described,
  not decided.
- v2's other checks, per seed (lies, budget, keep), as `neoteny.pilotx.report` gives them.

## Reporting

- A new section of `docs/PILOT.md`, "Pilot v3 at equal canon spend": the curves, the readings at 6
  (and 4 and 8) points with their intervals and shares, the pairwise rule, the verdict on the
  hypothesis, the dose, the readings against C, and the secondary readings, whichever way they go.
  The verdicts of #37, #42 and v2 are not rewritten.
- Outputs: `hf://buckets/maxgfr/neoteny/runs/pilot-v3/seed{0,1}/`,
  `runs/pilot-v3/report.json`, and `docs/pilot/v3.json` (`scripts/pilot_frontier.py`).

## Budget

**Not launched until the owner raises the project's spend cap**: the $20 budget has about $0.80
left (`docs/REPORT.md`, "Spend"), less than one seed.

Estimate from pilot v2's measured cost ($2.33 for two seeds: two drivers on cpu-upgrade $0.13,
16 night jobs on a10g-small at $1.00/h, 7,919 s, $2.20). In v2's `progress.json`, the night jobs
that evaluated (nights 2, 4, 8) took 497–520 s and those that did not (nights 3, 5, 6, 7) 420–434 s:
an evaluation of the four arms adds about 80 s. Evaluating nights 3, 5, 6 and 7 too adds about 320
s per seed, about $0.09. So about **$1.3 for seed 0** and **$2.6 for both seeds**. The report on
cpu-basic costs under $0.01, and `scripts/pilot_frontier.py` runs without a job.

Spend cap **$2.80** for both seeds (**$1.40** for seed 0 alone). If, after night 2 of both seeds,
the measured cost per night job projects the two seeds above the cap, seed 1 is stopped and the
run is read as the seed-0 fallback; nights and arms are never cut, because the reading at 6 points
needs every night of every arm. `docs/PILOT.md` says so if it happens.

No fixture dry run on HF Jobs: the pilot's whole code path (the driver, each night and its
evaluation in a process of its own, the four arms, every night evaluated, canon per fact, the
report and the reading) runs end to end at fixture size in CI's python job
(`tests/test_pilot_v3.py`).

## Commands

`<commit>` is the commit that adds this file.

```sh
for s in 0 1; do uv run scripts/launch.py jobs/pilot.py --ref <commit> --detach --name pilot-v3-seed$s -- \
  --run pilot-v3/seed$s --ckpt /mnt/runs/g0/seed0/base.q8_0.gguf --gates /mnt/runs/thr-47/gates.derived.yaml \
  --gates-sha256 9a30b4dedebaaa65a2d894e48b5baaa86cc4c926405253771316bfaaef49a371 \
  --recipe x --guard-em 0 --guard-blimp 0 --day-human dev_disjoint --arms "A,A-u,B',C" --nights 8 --eval-nights all \
  --views 24 --steps 400 --capacity full --seed $s --procs 4 \
  --night-runner hf --night-flavor a10g-small --night-procs 4 --night-timeout 60m; done
# seed-0 fallback: the loop over "0" only, and --runs with seed0 only. Then, once the drivers have ended:
uv run scripts/launch.py jobs/pilot_x_report.py --ref <commit> -- --runs /mnt/runs/pilot-v3/seed0 /mnt/runs/pilot-v3/seed1 \
  --arms "A,A-u,B',C" --night 8 --eval-nights all --out /mnt/runs/pilot-v3/report.json
hf cp hf://buckets/maxgfr/neoteny/runs/pilot-v3/report.json <report.json>
uv run --no-project --with numpy python scripts/pilot_frontier.py --report <report.json> --out docs/pilot/v3.json
```
