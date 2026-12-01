# Nights without erosion (issue #36, exploratory, outside prereg-v1)

**This is exploratory work outside the pre-registration `prereg-v1`.** Nothing here is registered:
not the methods, not the variants, not the rules below. The pre-registered G1 verdict of
`docs/M3.md` stays **failed**, whatever this file shows. No file of `prereg/` was changed, and no
registered threshold or tuned constant was written. The protocol, the selection rule and the
success criteria below were committed before any job of this issue ran.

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
