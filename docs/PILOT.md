# Pilot: earned credit against surprise and recurrence for choosing what the night folds (issue #37, exploratory, outside prereg-v1)

**This is exploratory work outside the pre-registration `prereg-v1`.** G1 failed as registered
(`docs/M3.md`), so the registered pilot M5 was never run and is not run here. Nothing below is
registered: not the night, not the arms run, not the rule. No file of `prereg/` was changed. The
comparison rule below was committed before any pilot job ran, and the result is reported
whichever way it goes.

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
