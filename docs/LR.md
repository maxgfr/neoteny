# The night's learning rate over several nights (issue #48, item 1; exploratory, outside prereg-v1)

**This is exploratory work outside the pre-registration `prereg-v1`.** Nothing here is registered:
not the method, not the grid, not the reading below. The pre-registered G1 verdict of
`docs/M3.md` stays **failed**, whatever this file shows. No file of `prereg/` was changed. The plan
below was committed before any job of this item ran, and the results are reported whichever way
they go.

## Question

The night's learning rate (`fold_lr`, declared 5e-4) was never varied in G1, M3b, M5a, #36 or the
pilots. Issue #47 varied it alone for one night on M3b's best configuration (one seed): at 5e-5
with canon replay, the candidate at a = 1 folds 39.5% of 256 facts closed-book for −3.0 points of
canon, against 55.1% for −1.5 points for 5e-4 at a = ½. On one night, then, 5e-4 with the line
search dominates. Every multi-night run so far (M5a, #36, both pilots) erodes canon night after
night at 5e-4. **The open question: do lower rates erode less over several nights?** A lower rate
moves the habit less per night, so the line search might keep a larger a night after night, or
the same cumulative canon cost might buy more cumulative closed EM.

## Plan (written before the jobs)

- **Job**: `jobs/m5a.py --mode grid` (M5a's nights, one variant after the other), with two options
  added for this item, whose defaults keep the earlier jobs: the variant key `lr` (the night's
  learning rate) and `--commit-scales` (the line search's scales, largest first).
- **Learning rates**: `fold_lr` ∈ {5e-5, 1e-4, 2e-4, 5e-4, 1e-3}, run in that order (1e-3 last).
  AdamW, cosine to 0 over the night's 400 steps, as before; only the peak changes.
- **Commit scales**: a ∈ {1, ¾, ½, ⅜, ¼}, plus 0 (the night is rejected and the habit unchanged).
  Every scale is read (`probe_all_scales`), and the night commits the largest a that passes M5a's
  fixed suite and the need check, as before.
- **The night: M5a's**, as the pilot runs it (`--recipe x` of `neoteny.pilot`): configuration
  `V24_s400_full_stored_b0.5_sh0.25` (full habit blocks, 400 steps, V = 24 pool views, stored
  canon replay in the keep anchor at β_canon 0.5 on 16 sequences per step), the replay of the
  pebbles folded on earlier nights (16 views per step, from 4 pool views each), no release, M5a's
  fixed commit suite with the suite's perplexity on raw windows (`--ppl-raw`), no absolute guard
  and no Fisher anchor.
- **Selection: M5a's fixed batches, not arm A's earned-credit selection.** Night k teaches and
  folds batch Nk, 256 new dev facts (draw 1, M5a's batches N1–N4). Arm A's selection is not reused
  because it is not cheap to reuse correctly: A's selection on night n comes from day passes that
  read through that lineage's own habit, so the pilot's day passes give the selection of the 5e-4
  lineage only. Each learning rate would need its own day passes (a driver and a GPU night job per
  night, about $0.14 a night by issue #48's estimate, about $2.80 for 5 rates × 4 nights) and a
  per-batch closed-EM reading that the pilot does not have. That does not fit the budget left
  after pilot v2.
- **Day text**: this design has no day pass and feeds no human text to a day. Each fact is taught
  once with `Day.teach` (one train-frame statement); the keep anchor reads train text. The suite's
  perplexity and cloze read dev slices that nothing in the run trains on, so the corrected day
  text of #47 holds here by construction.
- **Gates**: `runs/thr-47/gates.derived.yaml` (= `prereg/gates.rederived-47.yaml`, sha256
  `9a30b4de…a371`). The night's teacher reads through τ_open = 0.6944, where M5a and #36 read
  through 0.879. The 5e-4 row is therefore not M5a's table: it differs in τ_open, in the scale
  grid and in the perplexity convention (M5a: BOS windows; #36 and this item: raw windows).
- **Nights**: 4. **Seed**: 0 only (the budget). One base (`runs/g0/seed0/base.q8_0.gguf`), one
  draw.

## Readings, per learning rate

After each night k (1–4):
- **cumulative closed EM**: closed-book EM on every fact taught so far (N1…Nk, 256 each, held-out
  question frames), and the EM of each batch (the retention matrix, own-night EM on the diagonal);
- **cumulative canon cost**: canon EM before the first night minus canon EM after night k (200
  canon facts, held-out frames), in points;
- the **committed scale** per night, and the **nights rejected**;
- **BLiMP** on 1,000 pairs, against the base;
- for each night, what the candidate could have done at every a (new batch, N1, canon).

**How the question is read** (one seed, so a reading, not a test): after night 4, a rate *erodes
less* than 5e-4 if its cumulative canon cost is at least 3 points lower (6 of the 200 facts) with
cumulative closed EM at least as high, or its cumulative closed EM is at least 3 points higher for
a canon cost no higher. It *erodes more* symmetrically. Otherwise the two are *not separated*. The
frontier of cumulative closed EM against cumulative canon cost over the four nights is reported
for every rate.

## Budget

Spend cap: pilot v2 and this item together stop launching at **$4.00** (pilot v2 alone: $2.50).
Estimate: 20 nights in one a10g-small job ($1.00 an hour), about 140–180 s a night with five
scales read, plus setup: about $0.80–1.00. If the pace runs over, the number of nights is cut for
every rate alike, or 1e-3 is dropped first, and this file says so.

Outputs in `hf://buckets/maxgfr/neoteny/runs/lr-sweep/` (one directory per rate, with
`setup.json`, `night-NN.json` holding every a of the line search, `nights.json`, the habit files;
and `grid.json`).

```sh
uv run scripts/launch.py jobs/m5a.py --ref <commit of this plan> --timeout 120m --detach --name lr-sweep -- \
  --run lr-sweep --mode grid --ckpt /mnt/runs/g0/seed0/base.q8_0.gguf --gates /mnt/runs/thr-47/gates.derived.yaml \
  --gates-sha256 9a30b4dedebaaa65a2d894e48b5baaa86cc4c926405253771316bfaaef49a371 \
  --configs V24_s400_full_stored_b0.5_sh0.25 --seeds 0 --nights 4 --ppl-raw \
  --commit-scales 1 0.75 0.5 0.375 0.25 \
  --variants LR5e-5:lr=5e-5 LR1e-4:lr=1e-4 LR2e-4:lr=2e-4 LR5e-4:lr=5e-4 LR1e-3:lr=1e-3
```

## Results

**Run as planned:** all 5 rates × 4 nights, seed 0, in one job (`6b1061fb219d723235d49669`, commit
`dc98f71`). Nothing was cut.

Before any night: canon EM 97.0% (200 facts), BLiMP 66.6%, closed EM 0.4–1.2% on N1–N4.
Cumulative closed EM counts every batch taught so far (N1…Nk, 256 facts each), including the batch
of a rejected night. Canon cost is canon EM before the first night minus canon EM after night k.

| fold_lr | a kept (nights 1–4) | cumulative closed EM after nights 1, 2, 3, 4 | canon cost after nights 1, 2, 3, 4 | own-night EM (nights 1–4) | N1 after night 4 | BLiMP after night 4 (Δ) |
|---|---|---|---|---|---|---|
| 5e-5 | 1, ½, ½, ½ | 47.3, 48.2, 49.6, **55.4%** | 2.0, 8.5, 10.0, **14.5** | 47.3, 22.7, 19.1, 27.3% | 78.5% | 66.5% (−0.1) |
| 1e-4 | ¾, ⅜, ⅜, ⅜ | 78.9, 49.6, 49.9, **54.4%** | 1.5, 3.0, 6.0, **10.5** | 78.9, 17.2, 16.0, 18.8% | 82.4% | 66.5% (−0.1) |
| 2e-4 | ¾, ¼, ¼, ¼ | 84.0, 47.3, 40.6, **44.7%** | 1.5, 3.0, 6.0, **8.0** | 84.0, 10.2, 8.6, 10.2% | 84.0% | 66.2% (−0.4) |
| 5e-4 | ½, ¼, ¼, rejected | 60.9, 48.6, 48.6, **36.8%** | 0.5, 2.5, 7.0, **7.0** | 60.9, 14.5, 16.0, (1.6)% | 84.8% | 66.8% (+0.2) |
| 1e-3 | ⅜, ⅜, ¼, rejected | 13.7, 45.5, 49.2, **37.4%** | 3.0, 7.0, 13.5, **13.5** | 13.7, 23.8, 10.5, (2.0)% | 80.5% | 66.0% (−0.6) |

**Reading after night 4, as written before the job: no rate is separated from 5e-4.** Against
5e-4 (36.8%, 7.0 points), every rate has higher cumulative closed EM and a higher canon cost:
- 5e-5: +18.6 points of EM for +7.5 points of canon;
- 1e-4: +17.6 for +3.5;
- 2e-4: +7.9 for +1.0;
- 1e-3: +0.6 for +6.5.

None meets "at least 3 points less canon cost with EM at least as high", or its mirror image.
5e-4's night-4 figure is pulled down by its rejected night (N4 stays at 1.6%). At night 3, where
every rate had committed every night, the points are close: 5e-4 48.6% for 7.0 points, 1e-4 49.9%
for 6.0, 5e-5 49.6% for 10.0, 1e-3 49.2% for 13.5. 2e-4 is lower, at 40.6% for 6.0.

**Lower rates do not erode less over several nights.** The open question of #47 is answered in
the negative on this design:
- **Canon erodes at every rate.** The cost from the base grows every night at every rate, and
  none holds canon within 3 points past night 2 (5e-5 is at 8.5 after night 2, 1e-4 and 2e-4 at
  6.0 after night 3). The commit suite compares each night with the night before (SPEC §5.6), so
  it does not bound the cumulative loss at any rate, as M5a and #36 found at 5e-4.
- **A lower rate changes the scale the line search keeps, not the trade.** At 5e-5 and 1e-4 the
  search keeps a = ½ or ⅜ and commits all four nights, where 5e-4 drops to ¼ and is rejected on
  night 4. But the larger committed share buys canon loss in proportion. After night 4, the
  cumulative closed EM per point of canon cost is 3.8 (5e-5), 5.2 (1e-4), 5.6 (2e-4), 5.3 (5e-4)
  and 2.8 (1e-3). The three middle rates trade at about the same rate; the lowest and highest
  trade worse. 5e-5 ends with the most canon lost (14.5 points).
- **The finer scale grid is used.** ¾ and ⅜ were committed on 7 of the 20 nights (1e-4 on nights
  1–4, 2e-4 on night 1, 1e-3 on nights 1–2). They make each night's step smaller, not the
  cumulative loss smaller.
- **1e-3 is past the norm anchor's bound.** The anchor (0.2 ‖W‖) fired on every night at 1e-3
  (3,454 to 6,469 rescalings) and never at the other rates.
- **BLiMP** stays within 0.6 points of the base at every rate and night.
- **Retention** holds at every rate. N1 is at 78.5–84.8% after night 4, kept by the replay of
  earlier pebbles, as in M5a.

**Consistency checks.** The 5e-4 row reproduces M5a's nights 1–3 (`docs/M5a.md`). The night-1
candidate at a = 1 reads 88.3% / canon 73.0% in both. At a = ½ it reads 60.9% / 96.5% (M5a: 60.5%
/ 96.5%). The kept scales are ½, ¼, ¼, and canon is 90.0% after night 3 (M5a: 90.5%). The only
differences are the teacher's τ_open (0.6944 against 0.879), raw-window perplexity in the suite,
and the finer scale grid, which 5e-4 did not use. #47's one-night point for 5e-5 at a = 1
(39.5% for −3.0 canon, on M3b's facts with generative replay) reads 47.3% for −2.0 here on M5a's
N1 with stored replay. Read back from the habit files, canon is within 1.5 points of the
in-memory reading on every night.

What each night's candidate could have done at every a, for the two rates that committed every
night (new batch / N1 / canon EM; "x" means the suite failed, every time on its canon check):

| rate, night | a = 1 | ¾ | ½ | ⅜ | ¼ |
|---|---|---|---|---|---|
| 5e-5, 2 | 74.6 / 78.1 / 81.0 x | 60.5 / 78.5 / 86.5 x | 22.7 / 73.8 / 88.5 | 10.5 / 67.6 / 91.0 | 5.9 / 62.5 / 91.5 |
| 5e-5, 4 | 76.6 / 77.3 / 69.5 x | 64.5 / 78.9 / 77.0 x | 27.3 / 78.5 / 82.5 | 12.9 / 78.5 / 84.5 | 6.2 / 77.7 / 86.5 |
| 1e-4, 2 | 80.1 / 84.0 / 76.5 x | 73.4 / 84.4 / 86.5 x | 34.8 / 83.2 / 91.5 x | 17.2 / 82.0 / 94.0 | 7.0 / 80.9 / 95.5 |
| 1e-4, 4 | 80.5 / 82.0 / 63.5 x | 74.6 / 82.0 / 75.5 x | 40.2 / 82.8 / 82.5 x | 18.8 / 82.4 / 86.5 | 7.4 / 82.4 / 88.0 |

At a = 1 each night still folds its new batch to 80–89% at every rate from 1e-4 up. What a later
night costs in canon at a = 1 grows night after night at every rate: 1e-4 88.5, 76.5, 70.0,
63.5%; 5e-4 73.0, 59.0, 43.5, 38.0%. This is M5a's stability–plasticity trade-off. In this range
the learning rate moves along it and does not move away from it.

**For issue #48:** the multi-night erosion stays, as the issue put it, "left negative for the
idea". Item 1 does not say otherwise. This is one seed, one draw, and M5a's fixed batches rather
than arm A's selection.

## Jobs and cost

| Job | Id | Commit | Flavor | What | Running | Cost |
|---|---|---|---|---|---|---|
| lr-sweep | `6b1061fb219d723235d49669` | `dc98f71` | a10g-small | 5 rates × 4 nights, every a read | 4,575 s | $1.27 |

Pilot v2 (`docs/PILOT.md`) cost about $2.33, so items 5 and 1 together cost about **$3.61**
(cap $4.00). The job waited about 48 minutes for hardware before it started, unbilled. Outputs
are in `hf://buckets/maxgfr/neoteny/runs/lr-sweep/` (`LR5e-5/` … `LR1e-3/`, `grid.json`).
