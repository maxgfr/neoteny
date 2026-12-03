# Nights without erosion (issue #36, exploratory, outside prereg-v1)

**This is exploratory work outside the pre-registration `prereg-v1`.** Nothing here is registered:
not the methods, not the variants, not the rules below. The pre-registered G1 verdict of
`docs/M3.md` stays **failed**, whatever this file shows. No file of `prereg/` was changed, and no
registered threshold or tuned constant was written. The protocol, the selection rule and the
success criteria below were committed before any job of this issue ran.

## Verdict

**Issue #36's success criteria are not met.** No variant keeps canon within 3 points of the base
while learning each new batch to 30% on its own night; the variant run for 8 nights (E30, the
Fisher anchor at λ 16 with the absolute guard) ends with canon EM 6.5 points below the base, the
night-1 facts at 66.8%, and only four of eight nights committed (own-night EM 10.2, 14.1, 17.2 and
5.1%; nights 5–8 rejected by the suite at every a).
- **The Fisher anchor cuts the cost of a full-strength candidate fourfold, but the line search
  then wastes it.** On night 1 at a = 1, E30's candidate folds its batch to 81.6% for 6.0 points of
  canon (M5a: 88.3% for 24.0 points). The guard rejects a = 1 (suite canon −3.0 against a budget of
  1.5), and the line search's next step, a = ½, keeps only 10.2%: the anchored delta is
  concentrated, and halving it loses most of what it learned. The weaker anchor (E3, λ 1.6) keeps
  more at a = ½ (32.8%, then 41.8%) but its third night is rejected.
- **The guard holds the suite, not the canon facts read.** After E30's night 4 the suite's canon
  items are 0.9 points below the base (inside the 1.5-point budget) while the 200 canon facts read
  are 6.5 points below; from then on every a fails. The suite's 40 canon facts (338 question
  frames) are too few to stand for 200 others, and the ratio of 1.8 between the two losses seen in
  M5a did not hold.
- **Per-night modules inside a small ball (P05) do not help.** The module bound at 0.05 ‖W‖ fires on
  every step (9,232 to 10,612 rescalings a night), the a = 1 candidate still costs 10 points of
  canon (86.3% learned), and the line search again keeps a = ½ or ¼ (own-night 17.2, 23.0, 5.9%).
  The combination with the anchor (P05E10) loses 6.0 points of canon by night 3. As shown by the
  unit test, without such a bound a fresh module over the frozen sum is M5a's night itself.
- **What does hold.** Retention: replay keeps folding earlier batches after their night (E30's N1
  goes from 10.2% on its night to 66.4% after night 3; N2 from 14.1% to 53.1%), so later batches
  are learned mostly on the nights after their own. BLiMP stays within 0.5 points of the base on
  every committed night. Raw-window perplexity does not move (suite slice 50.25 → 50.29, 64k dev
  33.11 → 33.16, 64k train 35.58 → 35.65 after night 8): the M5a drop was the BOS convention.
- The stability–plasticity trade-off of M5a stands: at this size and with one dense habit, every
  night that learns 30% of 256 new facts at a = 1 costs at least 6 points of held-out canon, and the
  coarse scale steps {1, ½, ¼} turn "a little less" into "a quarter as much".
- The habit files of E30's committed nights 1–4 are on the model repository as
  `maxgfr/poucet/exploratory/nights/habit-000{1,2,3,4}.gguf`, with a manifest (base sha256) and a
  card section saying they are exploratory and that the criteria were not met.

## Why

M5a (`docs/M5a.md`) confirmed one night (55–61% of 256 new facts folded, canon within 2.5 points),
but over consecutive nights canon EM eroded by about 2 points a night (97.0% → 96.5%, 94.5%, 90.5%),
and the suite rejected nights 4 and 5. Two causes, both visible in M5a's records:
- the commit suite compares each night with the night before (SPEC §5.6), so a loss of 2 points a
  night passes every night while the habit drifts away from the base;
- the keep anchor holds what it reads (the canon replay KL ends near 0.7 nats per 247-token sequence)
  but not the canon facts it does not read: at a = 1 the 200 canon facts read lose 24 to 63 points.
  Each night's candidate costs more canon than the last, the line search keeps a smaller a, and the
  new batch is learned less (60.5%, 14.5%, 16.0% on its own night).

## What was changed (behind flags whose defaults keep M5a's night)

`neoteny/night.py` (`NightConfig`), `neoteny/habit.py`, `neoteny/anchor.py`, `jobs/m5a.py`
(`--mode fisher`, `--mode grid`). With the defaults the night, the suite and M5a's job are as
before; `tests/test_nights.py` checks the new options at fixture size.

1. **Absolute guard** (`guard_em_points`, `guard_blimp_points`; `--guard-em`, `--guard-blimp`). On top
   of the night-to-night check, every try of the line search must keep the suite's canon EM and
   cloze EM within a cumulative budget of the suite read **on the base** (before the first night),
   and BLiMP within its own budget. Budget here: **1.5 points** for canon and cloze EM, **2 points**
   for BLiMP. Why 1.5 and not 3: in M5a the 200 canon facts read lost about 1.8 times what the
   suite's canon items lost (night 2: −2.5 against −1.5; night 3: −6.5 against −3.5), so a suite
   budget of 1.5 points is about the 3-point bound on the facts read.
2. **Raw-window perplexity** (`SuiteItems.ppl_raw`; `--ppl-raw`). The suite's perplexity check (ratio
   to the gestation model ≤ 1.05, already absolute) and every perplexity reading read human text as
   raw 256-token windows, the format of gestation's human batches (docs/M5a.md, "Perplexity
   diagnostic"; docs/M2-addendum-g0t.md), not as BOS followed by mid-document text.
3. **Fisher anchor toward the base** (`ewc_lambda`; `neoteny.anchor`). The loss gains
   λ/2 · Σ_j F_j ΔW_j² over the whole habit delta ΔW (the base is ΔW = 0), where F is the diagonal
   Fisher of the gestation model's own predictive distribution, estimated once at the base on 256
   canon replay sequences (the stored replay pool: canon facts disjoint by fact id and entity from
   the 200 read and from the suite's) and 256 raw windows of human training text, with labels sampled
   from the model; F is the sum of the two sets' means. ½ΣFΔW² is then the quadratic estimate of
   the KL from the gestation model in nats per sequence, the units of the keep anchor. The canon
   replay and the human keep anchor stay as in M5a.
4. **Per-night modules** (`per_night`, `module_norm`). Each night trains a fresh dense delta on top
   of the frozen sum of the earlier nights, with replay of every earlier night's pebbles (as M5a);
   the line search scales that night's module only, and the norm anchor bounds the module, at
   `module_norm` × ‖W‖_F per matrix. For a dense delta, a fresh module over a frozen sum is the same
   function and gets the same gradients as training the previous habit further (M5a): the unit test
   checks that the two give the same habit when the anchor does not fire. What differs is what acts
   on the module itself. The variant run here bounds each night's module at **0.05** ‖W‖ during the
   fold (M5a's committed night-1 habit was 0.071 overall, 0.087 at most, and its a = 1 candidate twice
   that): the night is fitted inside a small ball instead of being fitted freely and then shrunk by
   the line search. Merging or pruning old modules is not studied.

Everything else is M5a's five-night protocol: the configuration `V24_s400_full_stored_b0.5_sh0.25`
(full habit blocks, 400 steps, V 24 pool views, stored canon replay at β_canon 0.5 on 16 sequences
per step), seed 0, draw 1 (night k folds batch Nk: the same 256 dev facts per night as M5a, so
nights 1–5 compare with M5a's table), the replay of earlier pebbles (16 views per step from 4 pool
views each), no release, the fixed commit suite of M5a with the guard and raw-window perplexity
added, the line search a ∈ {1, ½, ¼} read at every a, the canonical base `runs/g0/seed0/base.q8_0.gguf`
(sha256 `6ce26197…fb69`) and gates file `runs/thr/gates.derived.yaml` (sha256 `d9241346…7d`).

## Protocol (written before the jobs)

1. **Fisher job** (`--mode fisher`): the Fisher at the base, saved to
   `runs/nights/fisher.pt`, and the penalty P_k = ½ΣFΔW² of M5a's habits after nights 1, 2 and 3.
   No night runs in this job.
2. **λ from the calibration, by rule.** λ is set so that M5a's committed night-1 habit would cost
   c nats: λ = c / P_1, rounded to two significant figures, for c ∈ {3, 30} (a weak and a strong
   anchor; the fold loss per view ends near 1–2 nats and the keep losses near 6 and 0.7 in M5a).
   **Calibration (job `6b0ee2db54072e8b7174c2c9`, before any night):** P_1 = 1.82, P_2 = 2.27, P_3 = 2.87
   nats (trace of F 969,686, of which canon 229,647 and human 740,039, over 12,845,056 numbers).
   P_1 is close to what the keep losses predict: the night-1 candidate ended training near 6.5
   nats of keep KL per sequence (human 5.5–6.5, canon 0.6–0.7) at a = 1, and a quadratic quarters
   that at a = ½ (≈ 1.7). By the rule: **λ = 1.6 (c = 3), 5.5 (c = 10), 16 (c = 30).**
3. **Dev grid** (`--mode grid`, 3 nights each, every variant with the guard and raw-window
   perplexity):

   | variant | Fisher anchor | per-night module |
   |---|---|---|
   | `E3` | λ for c = 3 | no |
   | `E30` | λ for c = 30 | no |
   | `P05` | no | yes, module bound 0.05 |
   | `P05E10` | λ for c = 10 | yes, module bound 0.05 |

   The guard alone (M5a's night plus the guard) is not run: its first nights are M5a's (the guard
   binds only once the budget is spent), and from M5a's suite readings it would reject night 3
   (suite canon −3.6 points from the base at a = ¼). This is read from M5a's records, not measured.
4. **Selection for 8 nights.** After night 3, a variant meets
   - (C1) canon EM on the 200 canon facts read within 3 points of the base;
   - (C2) every night committed, and each night's batch at closed-book EM ≥ 30% on its own night;
   - (C3) the facts of night 1 (N1) at ≥ 50%.

   Variants are ranked by the number of criteria met, then by the smallest own-night EM of nights
   2 and 3, then by canon EM after night 3. The first is continued to 8 nights; the second too if it
   meets all three criteria and the spend so far leaves room under the cap. If no variant meets all
   three, the first is still continued, and this file says so. The 8 nights continue the dev grid's
   nights 1–3 (same seed, draw and code: a fresh run would repeat them).
5. **Success (issue #36), read after night 8:** canon EM within 3 points of the base (200 facts
   read), N1 ≥ 50%, and each of the 8 nights committed with its own batch at ≥ 30% on its own night.
   Also read and reported, without a bound: the retention matrix, BLiMP on 1,000 pairs, raw-window
   perplexity on three slices, the committed a, the habit's norm and its penalty ½ΣFΔW².
6. **The chosen variant** for the habit files: the 8-night variant that succeeds (two: higher mean
   own-night EM); if none succeeds, the one meeting more of the three criteria at night 8, then the
   higher smallest own-night EM. Its habit after each committed night goes to the model repository
   as `maxgfr/poucet/exploratory/nights/habit-00kk.gguf`, with a manifest (base sha256) saying it is
   not pre-registered, whatever the verdict.

Spend cap for the issue: $1.50 of HF Jobs (a10g-small, $1.00 an hour). Estimated: Fisher $0.03,
dev grid $0.55, continuation of one or two variants $0.30–0.60.

## What is exploratory

Everything in this file: methods chosen after G1 failed and after M5a's nights were read, one
base, one seed, one draw, nights 1–5 on M5a's facts, the variants selected on the readings they
are reported on (canon EM on 200 items, closed EM on 256: one item is 0.5 and 0.4 points), no
correction for the variants read.

## Dev grid (3 nights)

Before any night: closed EM 0.4–1.2% on N1–N3, canon EM 97.0%, BLiMP 66.6% (200 canon facts and
1,000 pairs read); the suite on the base: canon 94.1% (338 items), BLiMP 71.3%, cloze 7.8%,
perplexity 50.25 (raw windows). Own-night EM is the batch's closed-book EM right after its night.

| variant | a kept (nights 1, 2, 3) | own-night EM | N1 after night 3 | canon EM after night 3 (Δ) | BLiMP | C1 | C2 | C3 |
|---|---|---|---|---|---|---|---|---|
| E3 (λ 1.6) | ½, ½, rejected | 32.8%, 41.8%, 1.6% | 80.9% | 94.0% (−3.0) | 66.6% | yes | no | yes |
| **E30 (λ 16)** | ½, ½, ½ | 10.2%, 14.1%, 17.2% | 66.4% | 94.5% (−2.5) | 66.9% | yes | no | yes |
| P05 (module bound 0.05) | ½, ½, ¼ | 17.2%, 23.0%, 5.9% | 80.9% | 94.5% (−2.5) | 67.1% | yes | no | yes |
| P05E10 (bound 0.05, λ 5.5) | ½, ½, ½ | 15.2%, 19.1%, 22.7% | 77.0% | 91.0% (−6.0) | 66.7% | no | no | yes |
| M5a (no anchor, no guard; docs/M5a.md) | ½, ¼, ¼ | 60.5%, 14.5%, 16.0% | 84.4% | 90.5% (−6.5) | 67.0% | no | no | yes |

- Ranking by the rule: three variants meet two criteria; the smallest own-night EM of nights 2–3
  is 14.1% for E30, 5.9% for P05 and 1.6% for E3 (its night 3 was rejected). **E30 is continued**;
  no second variant meets all three criteria, so none is.
- What each night-1 candidate could have done (batch N1 / canon EM read, at a = 1, ½, ¼): E3
  87.5 / 86.0, 32.8 / 97.5, 8.6 / 98.0; E30 81.6 / 91.0, 10.2 / 97.5, 3.9 / 97.5; P05 86.3 / 87.0,
  17.2 / 97.5, 5.9 / 97.5; P05E10 84.4 / 90.0, 15.2 / 98.0, 5.5 / 97.5; M5a 88.3 / 73.0, 60.5 / 96.5,
  10.5 / 98.0. At a = 1 every candidate fails the guard (suite canon −3.0 to −9.8 points against the base).
- The anchor's penalty ½ΣFΔW² of the committed habits stays small (E30: 0.11, 0.26, 0.46 nats
  after nights 1–3; M5a's habits 1.82, 2.27, 2.87).

## Eight nights (E30)

Nights 1–3 are the dev grid's (resumed); nights 4–8 ran in job `6b0eea9354072e8b7174d9f2`.
Closed-book EM of each batch after each night (the retention matrix):

| night | a kept | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 | canon EM (Δ) | BLiMP | perplexity raw (suite / dev 64k / train 64k) | ‖ΔW‖/‖W‖ | ½ΣFΔW² |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | — | 0.4% | 1.2% | 1.2% | 1.2% | 3.1% | 1.2% | 1.2% | 2.7% | 97.0% | 66.6% | 50.25 / 33.11 / 35.58 | 0 | 0 |
| 1 | ½ | **10.2%** | | | | | | | | 97.5% (+0.5) | 66.8% | 50.26 / 33.13 / 35.60 | 0.025 | 0.11 |
| 2 | ½ | 48.0% | **14.1%** | | | | | | | 96.0% (−1.0) | 66.9% | 50.28 / 33.14 / 35.62 | 0.038 | 0.26 |
| 3 | ½ | 66.4% | 50.4% | **17.2%** | | | | | | 94.5% (−2.5) | 66.9% | 50.28 / 33.16 / 35.65 | 0.051 | 0.46 |
| 4 | ¼ | 66.8% | 53.1% | 28.5% | **5.1%** | 1.6% | 0.8% | 1.2% | 2.0% | 90.5% (−6.5) | 66.9% | 50.29 / 33.16 / 35.65 | 0.053 | 0.48 |
| 5–8 | rejected | 66.8% | 53.1% | 28.5% | 5.1% | 1.6% | 0.8% | 1.2% | 2.0% | 90.5% (−6.5) | 66.9% | 50.29 / 33.16 / 35.65 | 0.053 | 0.48 |

(Batches not yet taught are read only from night 4 on, the night the run was extended to eight;
before their night they stay at their base level.)

| night | a = 1: new batch / N1 / canon | a = ½ | a = ¼ | suite fails at a = 1, ½, ¼ |
|---|---|---|---|---|
| 4 | 75.8% / 63.3% / 69.5% | 22.3% / 65.6% / 87.5% | 5.1% / 66.8% / 90.5% | canon + guard, guard, — |
| 5 | 79.7% / 55.5% / 67.0% | 24.2% / 60.9% / 85.0% | 5.9% / 63.7% / 89.0% | canon + guard, canon + guard, guard |
| 6 | 80.1% / 55.9% / 68.5% | 25.8% / 60.2% / 84.5% | 3.9% / 65.2% / 89.0% | canon + guard, canon + guard, guard |
| 7 | 75.0% / 57.0% / 68.5% | 23.8% / 60.9% / 84.0% | 4.3% / 65.2% / 87.5% | canon + guard, canon + guard, guard |
| 8 | 77.3% / 58.2% / 69.5% | 29.3% / 61.7% / 85.5% | 7.0% / 65.2% / 90.5% | canon + guard, canon + guard, guard |

- **Success (issue #36): no.** Canon −6.5 points (bound 3): not met. N1 66.8% (bound 50%): met.
  Own-night EM ≥ 30% on every night: not met on any night.
- Read back from the habit files (Q8_0 replacement matrices), the readings are within 0.5 points
  of the in-memory ones (night 4: canon 90.0%, N1 66.4%).
- The norm anchor (0.2 ‖W‖) fired 85 to 171 times on nights 4–8, never before.

## Jobs and cost

All on HF Jobs, outputs in `hf://buckets/maxgfr/neoteny/runs/nights/` (`fisher.pt` and
`fisher.json`; one directory per variant with `setup.json`, `night-NN.json` for every night with
every a of the line search, `nights.json`, `habits/habit-NNNN.gguf`, and resume state; `grid.json`;
a README).

| Job | Id | Commit | Flavor | What | Running | Cost |
|---|---|---|---|---|---|---|
| fixture dry run | `6b0ee09b54072e8b7174be8f` | `576ebf1` | cpu-upgrade | J0 with the new steps (passed them; timed out later in the registered pilot's fixture steps) | 2,394 s | $0.02 |
| nights-fisher (failed start) | `6b0ee1cc54072e8b7174c041` | `576ebf1` | a10g-small | the arguments were passed as one word | 30 s | $0.01 |
| nights-fisher | `6b0ee2db54072e8b7174c2c9` | `576ebf1` | a10g-small | Fisher at the base, penalty of M5a's habits | 91 s | $0.03 |
| nights-grid | `6b0ee43054072e8b7174c637` | `bef06f3` | a10g-small | 4 variants × 3 nights | 1,622 s | $0.45 |
| nights-e30-8 | `6b0eea9354072e8b7174d9f2` | `bef06f3` | a10g-small | E30, nights 4–8 | 887 s | $0.25 |
| **issue #36** | | | | | | **$0.76** (cap $1.50) |

```sh
B="--ckpt /mnt/runs/g0/seed0/base.q8_0.gguf --gates /mnt/runs/thr/gates.derived.yaml \
  --gates-sha256 d92413469013901238ec81ce8e09e374710b0890750220652383683ae407676d \
  --ppl-raw --guard-em 1.5 --guard-blimp 2 --configs V24_s400_full_stored_b0.5_sh0.25 --seeds 0 --fisher /mnt/runs/nights/fisher.pt"
uv run scripts/launch.py jobs/m5a.py --ref 576ebf1 --timeout 20m --detach -- --run nights --mode fisher $B \
  --habits /mnt/runs/m5a/nights/habit_state-01.pt /mnt/runs/m5a/nights/habit_state-02.pt /mnt/runs/m5a/nights/habit_state-03.pt
uv run scripts/launch.py jobs/m5a.py --ref bef06f3 --timeout 80m --detach -- --run nights --mode grid $B --nights 3 \
  --variants E3:ewc=1.6 E30:ewc=16 P05:pn,mn=0.05 P05E10:pn,mn=0.05,ewc=5.5
uv run scripts/launch.py jobs/m5a.py --ref bef06f3 --timeout 60m --detach -- --run nights --mode grid $B --nights 8 --variants E30:ewc=16
```
(In zsh, `$B` must be split: `${=B}`.)

## Odd things

- E30's a = 1 candidate on night 1 failed only the guard (suite canon −3.0 points; the night-to-night
  check passed at −2.96). A line search with finer steps (¾) was not in the protocol and was not
  tried. Issue #48 tried it later (`docs/LR.md`, scales {1, ¾, ½, ⅜, ¼}, five learning
  rates, no guard): the finer steps are used but do not stop the cumulative canon loss.
- The suite's canon and the 200 canon facts read disagree in direction on some nights (E30 night 4:
  suite −0.9, read −6.5): the suite facts are disjoint by entity from the replay pool and the facts
  read, and 40 facts are few. The guard as designed protects the suite's items.
- Night 1's own-night EM under the anchor (10.2% at a = ½) is far below the a = 1 reading (81.6%),
  much more than for M5a (60.5% against 88.3%): the anchored candidate's gain is not linear in a.
