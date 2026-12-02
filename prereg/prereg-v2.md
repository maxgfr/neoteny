# Pilot v2: pre-registration (issue #48, item 5; exploratory, outside prereg-v1)

**What this file is.** The plan of the third run of the exploratory pilot of `docs/PILOT.md`
(issue #37, rerun in #42), written and committed before any of its jobs. It is not part of the
hashed record of `prereg-v1`: `prereg/HASHES`, `prereg/gates.yaml` and `prereg/PREREG.md` are not
changed, and no registered verdict is rewritten. The name `prereg-v2` here means "the second
pre-registration of the pilot"; it is not the tag that `prereg/PREREG.md` §0 planned after M3 (that
tag was never made, because G1 failed). The sha256 of this file is recorded in the pull request
and in `docs/PILOT.md` next to the results.

**Why a third run.** #37 read the store through τ_open = 0.879 and found recurrence (B′) ahead of
earned relief (A). #42 replaced it with τ_bal = 0.6441 (a two-sided rule, borrowed from the demo
build) and found A ahead of B, B′ and C on both seeds. Issue #47 then showed that:
1. the 0.879 came from a contaminated null sample (95 of 1,024 "no pebble" questions had a pebble
   of their own fact), not from the registered one-sided rule; on a clean null the registered rule
   gives **0.6944** (`docs/M3.md`, addendum);
2. every other day constant both pilots used (ε, E_cap, write percentile, live and reserve caps,
   θ_habit) was derived while reads were blocked, and moves on a clean null
   (`prereg/gates.rederived-47.yaml`);
3. the days of both pilots fed HUMAN events from the first dev chunks, the text the commit suite's
   and the evaluation's perplexity and cloze read (`docs/PILOT.md`, addendum).

So #42's positive verdict rests on a threshold from another rule and on constants from a
contaminated derivation. This run asks the same question with the registered rule on a clean null,
the constants derived with it, and days fed from text the evaluation does not read. Everything
else is #42's, so that the three runs can be read side by side.

## What changes from #42, and why

| | #42 (rerun) | **pilot v2 (this file)** | why |
|---|---|---|---|
| τ_open (day, night's teacher, evaluation) | 0.6441 (τ_bal, two-sided rule, `--tau-open`) | **0.6944**, from the gates file, no override | the registered one-sided rule on a clean null (#47); τ_bal is another rule whose average includes a visitor set out of distribution for the canonical base |
| ε (relief noise floor, release rule) | 2.1428 nats | **0.2082 nats** | re-derived on the clean null (#47) |
| E_cap (A's dose cap) | 32.34 | **54.00** | re-derived (#47) |
| write percentile | 0.11 | **0.12** | re-derived (#47) |
| R (returns required) | 1 | 1 | unchanged by the re-derivation |
| live cap / reserve cap | 994 / 3,976 | **978 / 3,912** | re-derived (#47) |
| θ_habit (evaluation's readout, system EM only) | 0.700 | **0.475** | re-derived (#47); does not enter the primary reading (closed-book EM) |
| τ_same, J_max, T_c, θ_memory, conflict rule | as registered | unchanged (identical on the clean null) | |
| gates file | `runs/thr/gates.derived.yaml`, sha256 `d9241346…7d` | **`runs/thr-47/gates.derived.yaml`** = `prereg/gates.rederived-47.yaml`, sha256 `9a30b4dedebaaa65a2d894e48b5baaa86cc4c926405253771316bfaaef49a371` | the constants above, in one file that `check_registered` accepts (it fills derived values only) |
| HUMAN events of the days | the first dev chunks (`--day-human dev`, then the only behaviour) | **`--day-human dev_disjoint`**: dev chunks outside every slice the commit suite and the evaluation read (perplexity tokens, cloze documents) | the days no longer feed the text that perplexity, cloze and the commit suite's perplexity check are read on (#47) |
| code | commit `20a8aff` | the commit that adds this file (main after #47, `1f3666d`, plus this file) | #47's fixes are in; the pilot's code path is otherwise #42's |

The stream's events are otherwise the same (same facts, lies, revisions, noise and boilerplate on
the same days, in the same order); only the 64 tokens each HUMAN event reads change.

## What does not change from #42

- **Stream**: the dev-world life stream of SPEC §3.1 (`data.stream("dev")`), days 0–7.
- **Base**: `runs/g0/seed0/base.q8_0.gguf` (sha256 `6ce26197…fb69`).
- **Night**: M5a's night, `--recipe x` with the guard off (`--guard-em 0 --guard-blimp 0`) and no
  Fisher anchor: full habit blocks, 400 steps, stored canon replay in the keep anchor (β_canon 0.5,
  share 0.25), M5a's fixed commit suite, the line search a ∈ {1, ½, ¼}, raw-window perplexity,
  `fold_lr` 5e-4, release by the rule of SPEC §2.6.
- **Fold budget**: at most M = **48 pebbles a night**, V = 24 pool views each, the replay of every
  pebble folded on earlier nights (capped at 16 × steps views), the same commit rule for every arm.
- **Arms**: **A, B, B′ and C** (`neoteny.arms`), unchanged.
- **Seeds**: **0 and 1**.
- **Nights**: **8**, evaluation on nights 1, 2, 4 and 8.
- **Readings**: those of `docs/PILOT.md` ("Readings"), plus #42's two added readings (canon cost,
  RET gained per pebble folded), from `jobs/pilot_x_report.py`.
- **Layout**: `jobs/pilot.py` as a driver on cpu-upgrade per seed, each night and its evaluation
  in an a10g-small job (`--night-runner hf`, 4 processes), worker threads from the container's CPU
  quota.

## Comparison rule (copied word for word from `docs/PILOT.md`)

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

## Reporting

- The result goes in a new section of `docs/PILOT.md`, "Pilot v2 under the corrected registered
  rule", next to #37 and #42: RET closed EM per arm, RET probes gained per pebble folded, canon
  cost, folds by kind, LIEREP, wasted budget, nights rejected, and the pairwise intervals, with the
  verdict the rule gives, whichever way it goes. The verdicts of #37 and #42 are not rewritten.
- Outputs: `hf://buckets/maxgfr/neoteny/runs/pilot-v2/seed{0,1}/` and
  `runs/pilot-v2/report.json`.

## Budget

Spend cap **$2.50** of HF Jobs for this run. Estimate from #42: 16 night jobs (a10g-small, about
8–9 minutes each) ≈ $2.24, two drivers on cpu-upgrade ≈ $0.10, the report on cpu-basic ≈ $0.00.
No fixture dry run on HF Jobs: the pilot's code path is #42's, the day-text change runs in the
drivers (CPU) before any GPU job, and #47's tests cover the chunk choice. If, after night 2 of both
seeds, the measured cost per night job projects the run above the cap, both seeds are cut to 4
nights alike (never by arm), the rule is read at night 4 in place of night 8, and `docs/PILOT.md`
says so.

## Commands

```sh
uv run scripts/launch.py jobs/pilot.py --ref <commit of this file> --detach --name pilot-v2-seed0 -- --run pilot-v2/seed0 \
  --ckpt /mnt/runs/g0/seed0/base.q8_0.gguf --gates /mnt/runs/thr-47/gates.derived.yaml \
  --gates-sha256 9a30b4dedebaaa65a2d894e48b5baaa86cc4c926405253771316bfaaef49a371 \
  --recipe x --guard-em 0 --guard-blimp 0 --day-human dev_disjoint --arms "A,B,B',C" --nights 8 --eval-nights 1,2,4,8 \
  --views 24 --steps 400 --capacity full --seed 0 --procs 4 \
  --night-runner hf --night-flavor a10g-small --night-procs 4 --night-timeout 60m
# the same with --name pilot-v2-seed1 --run pilot-v2/seed1 --seed 1; then
uv run scripts/launch.py jobs/pilot_x_report.py --ref <commit> -- --runs /mnt/runs/pilot-v2/seed0 /mnt/runs/pilot-v2/seed1 \
  --arms "A,B,B',C" --night 8 --eval-nights 1,2,4,8 --out /mnt/runs/pilot-v2/report.json
```
