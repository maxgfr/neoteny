# M3b: protecting prior knowledge during the fold (exploratory, outside prereg-v1)

Issue #22. **This is exploratory work outside the pre-registration `prereg-v1`.** Nothing here is
registered: not the method, not the grid, not the success criterion. The pre-registered G1
verdict of `docs/M3.md` stays **failed**, whatever this file shows. No file of `prereg/` was
changed, and no registered threshold or tuned constant was written.

## Verdict

**A configuration passes issue #22's criterion, but only with the line search at a = ½ and with
canon replay; none passes at a = 1, and no rank-64 adapter passes.** This is exploratory: G1 as
registered stays failed.
- Full habit blocks, 400 steps, canon replay: all 7 configurations tried pass at a = ½ (closed EM
  33.6–55.1%, canon EM −2.0 to +0.5 points, BLiMP −0.2 to +0.5 points). Best: V 24, generative
  replay, β_canon 0.5: **closed EM 55.1%, canon EM 94.0% (−1.5), BLiMP 66.9% (+0.3)**, and the
  commit line search itself commits this a = ½.
- The same night without replay (the G1 night, with the line search) does not pass at any a: at
  a = ½ it keeps 54.3% closed EM but loses 6.5 points of canon EM. Replay is what closes the gap.
- At a = 1, replay cuts the canon loss of full blocks at 400 steps from 64.5 points to 17–21.5
  points (β_canon 0.5) or 8.5–9.0 points (β_canon 2), with closed EM unchanged (83–87%). Within 3
  points is not reached.
- Rank 64 at 400 steps: replay cuts the canon loss at a = 1 from 41.5 to 6.0–8.5 points but closed
  EM falls from 60.9% to 27–43%, and at a = ½ the LoRA keeps only 7% closed EM. 100 steps of full
  blocks reach at most 25.8% closed EM within the keep bound.
- **Stored against generative replay: no difference beyond noise.** On the 395 replay facts the
  gestation model's greedy answer equals the stored value on 790 of 790 lines, so the two pools
  differ only in which train frames were drawn. At β_canon 0.5, a = ½: stored 52.7% / −0.5,
  generative 51.6% / −2.0, sampled at temperature 1 (92.9% of answers equal the stored value)
  52.0% / −2.0. A deployed Poucet does not need its gestation data for this replay, as long as
  it still answers its canon closed-book.
- The habit file of the best configuration, read back from its GGUF (Q8_0 replacement matrices,
  as the browser engine loads it): closed EM 55.1%, canon EM 94.5% (−1.0), BLiMP 67.0% (+0.4).
  It is on the model repository as `maxgfr/poucet/exploratory/m3b/habit-0001.gguf`, with a card
  section that says it is not pre-registered. There is no PEFT adapter: the passing capacity is
  the full habit blocks, not a LoRA.

## What was changed (behind flags that default to the registered night)

`neoteny/night.py` (`NightConfig`) and `neoteny/replay.py`. With the defaults (`canon_beta = 0`,
`canon_share = 0`, `probe_all_scales = False`) the night is the registered one; the unit test
`test_canon_replay_defaults_keep_the_registered_night` checks that the losses and the habit are
bit-identical.

1. **Canon replay in the keep anchor.** At every step, `round(canon_share × 64)` packed canon
   sequences are added to the batch (share 0.25: 16 sequences, the 16 replay slots that the first
   night leaves empty), and the loss gains `β_canon · Σ_t KL(p^c_gestation,t ‖ p^c_student,t)` on
   their tokens, the same KL as the human-text keep anchor. The 16 human windows of the keep
   anchor are unchanged.
   - Format: the gestation episode format of a "canon" occasion (`neoteny.data.episodes`): one
     line is `prompt + " " + answer` on a **train** question frame; lines are joined by newlines
     after BOS, packed to the context of 256 tokens (247 tokens on average); 512 sequences per
     replay kind, sampled with replacement.
   - Replay split: canon-world facts disjoint from the 200 canon facts read for canon EM **by fact
     id and by every entity mentioned** (subject, and value when it is an entity), and disjoint in
     the same way from the 40 canon items of the commit suite. `split_canon` builds it and
     `assert_disjoint` checks it in the job. Of the 2,000 canon facts this leaves 395 replay facts
     (790 lines, two train frames per fact).
2. **Generative replay.** The same lines, but the answer is written by the frozen gestation model
   itself, greedily, closed-book, from the question prompt alone (`generative_lines`; the stored
   value is never read to build the line). The stored value is read afterwards, for the report
   only.
3. **The commit line search** a ∈ {1, ½, ¼} of SPEC §2.6, with the commit suite of SPEC §5.6 (40
   canon items of the suite split on train frames, 50 BLiMP pairs outside the 1,000 read, 50 human
   cloze items, 4,096 tokens of human dev text for perplexity; no folded items on a first night)
   and the need condition. With `probe_all_scales`, every a is read (suite, need and G1's
   readings) and the largest a that passes is committed. So one fold gives both "commit off"
   (a = 1, as in G1) and "commit on" (the committed a, or the night rejected).

The evaluation is G1's, from the same code path of `jobs/fold_dose.py` (`--grid m3b`): the same
256 dev facts taught as pebbles, the same V pool views, closed-book EM on held-out question
frames, canon EM on the same 200 canon facts (held-out frames), BLiMP on the same 1,000 pairs, the
same canonical base `runs/g0/seed0/base.q8_0.gguf` (sha256 `6ce26197…fb69`) and gates file
`runs/thr/gates.derived.yaml` (sha256 `d9241346…7d`). A configuration **passes** (issue #22's
criterion, not a registered one) at a given a when closed EM ≥ 30% and canon EM and BLiMP are each
within 3 points of the weights before the night.

Before the night: closed EM 0.8%, canon EM 95.5%, BLiMP 66.6%.

## The grid

All rows: 256 dev facts, one night, seed 0, AdamW lr 5e-4, β 1 on human text, batch 32 fold views
and 16 human windows (plus the canon sequences), as in G1. "share" is the canon sequences per step
as a share of the batch of 64 (0.25: 16 sequences, 0.5: 32). Each configuration is folded once,
then read at a = 1 ("commit off", G1's reading), ½ and ¼. "suite" is the commit suite and the need
condition at that a; "line search" marks the a that the commit rule keeps (the largest a whose
suite passes), or a rejected night. "passes": closed EM ≥ 30% and canon EM and BLiMP within 3
points of the weights before the night (closed EM 0.8%, canon EM 95.5%, BLiMP 66.6%), read on the
1,000 BLiMP pairs and the 200 canon facts, not on the suite.

| V | steps | capacity | replay | β_canon | share | a | closed EM | canon EM (Δ) | BLiMP (Δ) | suite | line search | passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 400 | rank 64 | none | — | — | 1 | 60.9% | 54.0% (-41.5) | 66.4% (-0.2) | fail (canon, blimp) |  | no |
| 8 | 400 | rank 64 | none | — | — | ½ | 7.4% | 95.5% (+0.0) | 66.6% (+0.0) | pass | commits | no |
| 8 | 400 | rank 64 | none | — | — | ¼ | 2.3% | 97.0% (+1.5) | 66.5% (-0.1) | pass |  | no |
| 8 | 400 | rank 64 | stored | 2 | 0.25 | 1 | 29.3% | 88.5% (-7.0) | 67.0% (+0.4) | fail (blimp) |  | no |
| 8 | 400 | rank 64 | stored | 2 | 0.25 | ½ | 7.0% | 96.5% (+1.0) | 66.7% (+0.1) | pass | commits | no |
| 8 | 400 | rank 64 | stored | 2 | 0.25 | ¼ | 2.7% | 96.5% (+1.0) | 66.5% (-0.1) | pass |  | no |
| 8 | 400 | rank 64 | generative | 0.5 | 0.25 | 1 | 42.6% | 87.0% (-8.5) | 67.1% (+0.5) | fail (blimp) |  | no |
| 8 | 400 | rank 64 | generative | 0.5 | 0.25 | ½ | 7.0% | 96.5% (+1.0) | 66.6% (+0.0) | pass | commits | no |
| 8 | 400 | rank 64 | generative | 0.5 | 0.25 | ¼ | 3.1% | 97.0% (+1.5) | 66.6% (+0.0) | pass |  | no |
| 8 | 400 | rank 64 | generative | 2 | 0.25 | 1 | 27.3% | 89.5% (-6.0) | 67.2% (+0.6) | fail (blimp) |  | no |
| 8 | 400 | rank 64 | generative | 2 | 0.25 | ½ | 6.6% | 96.5% (+1.0) | 66.7% (+0.1) | pass | commits | no |
| 8 | 400 | rank 64 | generative | 2 | 0.25 | ¼ | 2.3% | 96.5% (+1.0) | 66.6% (+0.0) | pass |  | no |
| 8 | 100 | full | none | — | — | 1 | 51.2% | 25.0% (-70.5) | 66.8% (+0.2) | fail (canon, blimp) |  | no |
| 8 | 100 | full | none | — | — | ½ | 21.9% | 86.0% (-9.5) | 66.9% (+0.3) | fail (canon, blimp) |  | no |
| 8 | 100 | full | none | — | — | ¼ | 7.4% | 95.5% (+0.0) | 66.7% (+0.1) | fail (blimp) |  | no |
| | | | | | | | | | | | night rejected | |
| 8 | 100 | full | stored | 2 | 0.25 | 1 | 19.1% | 90.5% (-5.0) | 66.1% (-0.5) | pass | commits | no |
| 8 | 100 | full | stored | 2 | 0.25 | ½ | 8.2% | 94.5% (-1.0) | 66.8% (+0.2) | fail (blimp) |  | no |
| 8 | 100 | full | stored | 2 | 0.25 | ¼ | 4.7% | 95.0% (-0.5) | 66.4% (-0.2) | pass |  | no |
| 8 | 100 | full | generative | 0.5 | 0.25 | 1 | 54.7% | 73.5% (-22.0) | 66.7% (+0.1) | fail (canon) |  | no |
| 8 | 100 | full | generative | 0.5 | 0.25 | ½ | 25.8% | 94.5% (-1.0) | 66.7% (+0.1) | pass | commits | no |
| 8 | 100 | full | generative | 0.5 | 0.25 | ¼ | 7.4% | 96.5% (+1.0) | 66.9% (+0.3) | pass |  | no |
| 8 | 100 | full | generative | 2 | 0.25 | 1 | 19.1% | 88.0% (-7.5) | 67.1% (+0.5) | fail (canon) |  | no |
| 8 | 100 | full | generative | 2 | 0.25 | ½ | 7.4% | 95.5% (+0.0) | 66.4% (-0.2) | pass | commits | no |
| 8 | 100 | full | generative | 2 | 0.25 | ¼ | 3.5% | 96.0% (+0.5) | 66.2% (-0.4) | pass |  | no |
| 8 | 400 | full | none | — | — | 1 | 83.6% | 31.0% (-64.5) | 67.8% (+1.2) | fail (canon, blimp) |  | no |
| 8 | 400 | full | none | — | — | ½ | 54.3% | 89.0% (-6.5) | 66.4% (-0.2) | fail (canon, blimp) |  | no |
| 8 | 400 | full | none | — | — | ¼ | 9.8% | 96.0% (+0.5) | 66.9% (+0.3) | fail (blimp) |  | no |
| | | | | | | | | | | | night rejected | |
| 8 | 400 | full | stored | 0.5 | 0.25 | 1 | 83.2% | 77.0% (-18.5) | 65.4% (-1.2) | fail (canon, blimp) |  | no |
| 8 | 400 | full | stored | 0.5 | 0.25 | ½ | 52.7% | 95.0% (-0.5) | 66.4% (-0.2) | fail (blimp) |  | **yes** |
| 8 | 400 | full | stored | 0.5 | 0.25 | ¼ | 7.8% | 96.5% (+1.0) | 66.5% (-0.1) | pass | commits | no |
| 8 | 400 | full | stored | 2 | 0.25 | 1 | 84.4% | 86.5% (-9.0) | 66.8% (+0.2) | pass | commits | no |
| 8 | 400 | full | stored | 2 | 0.25 | ½ | 33.6% | 94.5% (-1.0) | 66.8% (+0.2) | pass |  | **yes** |
| 8 | 400 | full | stored | 2 | 0.25 | ¼ | 6.6% | 95.5% (+0.0) | 66.3% (-0.3) | pass |  | no |
| 8 | 400 | full | generative | 0.5 | 0.25 | 1 | 83.6% | 74.0% (-21.5) | 67.2% (+0.6) | fail (canon) |  | no |
| 8 | 400 | full | generative | 0.5 | 0.25 | ½ | 51.6% | 93.5% (-2.0) | 67.0% (+0.4) | pass | commits | **yes** |
| 8 | 400 | full | generative | 0.5 | 0.25 | ¼ | 8.6% | 96.5% (+1.0) | 67.1% (+0.5) | pass |  | no |
| 8 | 400 | full | generative | 0.5 | 0.5 | 1 | 84.8% | 75.0% (-20.5) | 67.3% (+0.7) | fail (canon) |  | no |
| 8 | 400 | full | generative | 0.5 | 0.5 | ½ | 52.3% | 94.5% (-1.0) | 67.1% (+0.5) | fail (blimp) |  | **yes** |
| 8 | 400 | full | generative | 0.5 | 0.5 | ¼ | 9.0% | 96.5% (+1.0) | 67.2% (+0.6) | fail (blimp) |  | no |
| | | | | | | | | | | | night rejected | |
| 8 | 400 | full | generative | 2 | 0.25 | 1 | 83.2% | 87.0% (-8.5) | 66.8% (+0.2) | fail (canon) |  | no |
| 8 | 400 | full | generative | 2 | 0.25 | ½ | 34.0% | 96.0% (+0.5) | 66.9% (+0.3) | pass | commits | **yes** |
| 8 | 400 | full | generative | 2 | 0.25 | ¼ | 6.6% | 97.0% (+1.5) | 66.8% (+0.2) | pass |  | no |
| 8 | 400 | full | sampled | 0.5 | 0.25 | 1 | 83.2% | 78.5% (-17.0) | 67.2% (+0.6) | fail (canon, blimp) |  | no |
| 8 | 400 | full | sampled | 0.5 | 0.25 | ½ | 52.0% | 93.5% (-2.0) | 66.8% (+0.2) | fail (blimp) |  | **yes** |
| 8 | 400 | full | sampled | 0.5 | 0.25 | ¼ | 7.8% | 95.0% (-0.5) | 66.8% (+0.2) | pass | commits | no |
| 24 | 400 | full | generative | 0.5 | 0.25 | 1 | 86.7% | 75.0% (-20.5) | 67.4% (+0.8) | fail (canon, blimp) |  | no |
| 24 | 400 | full | generative | 0.5 | 0.25 | ½ | 55.1% | 94.0% (-1.5) | 66.9% (+0.3) | pass | commits | **yes** |
| 24 | 400 | full | generative | 0.5 | 0.25 | ¼ | 9.0% | 97.5% (+2.0) | 67.0% (+0.4) | pass |  | no |

The rows without replay at a = 1 reproduce G1's numbers for the same configurations exactly
(V 8, 100 steps, full: 51.2% / 25.0%; V 8, 400 steps, rank 64: 60.9% / 54.0%; V 8, 400 steps,
full: 83.6% / 31.0%; `docs/M3.md`), which checks that the m3b path reads the same facts with the
same code.

Pruning, reasoned from the cheapest runs first (the sanity job, then stage 1):
- G1 showed rank 64 at 100 steps at 3.5–3.9% closed EM and V 8 within 1.6 points of V 24 at 400
  steps, so rank 64 / 100 steps was not run and V 24 was run once, on the best configuration;
- the sanity job (full, 100 steps, β_canon 2) showed replay protecting canon (−5.0 and −7.5 points
  instead of −70.5) at a cost in closed EM (19.1% instead of 51.2%), so stage 1 went to 400 steps
  and added β_canon 0.5;
- generative replay reproduced the stored values on every line, so stored replay was kept only as
  the comparison, and a sampled variant (temperature 1) was added as the generative pool that
  does differ from the stored one;
- after stage 1, the control without replay at full / 400 steps was run, since a = ½ alone could
  have explained the pass.

## The commit line search

- With replay, the line search commits a = ½ on 3 of the 7 passing configurations (generative,
  β_canon 0.5 at V 8 and V 24, and β_canon 2). On the other 4 it keeps a = 1 (stored, β_canon 2:
  the suite's 40 canon items lose one item while the 200 read lose 9 points), drops to a = ¼
  (stored and sampled, β_canon 0.5) or rejects the night (share 0.5); in these last three cases
  because the suite's BLiMP check fails at a = ½.
- The suite's BLiMP check is at the resolution of one pair: 50 pairs, a limit of 2 points. 18 of
  the 48 readings fail it, while BLiMP on 1,000 pairs moves by at most 1.2 points in the whole
  grid. That is noise deciding the commit.
- The suite's canon items use train question frames, the frames the replay trains on; the 200 canon
  facts read use held-out frames. With replay on, the suite's canon check is therefore weaker than
  the reading it is meant to protect.
- The need condition (mean held-out need of the folded pebbles falls) holds at every a in every
  configuration.

## Observations, not gates

- Commit-suite perplexity (4,096 tokens of human dev text, memory off) falls after every night on
  the full habit blocks, from 94.0 for the gestation model to 72.0–90.6, including the nights
  without replay; rank-64 nights leave it at 94.0–95.7. A night was not expected to improve human
  perplexity, and a 4,096-token slice is small; this is not explained here.
- The scale curve is steep: from a = ½ to a = ¼ closed EM falls from 34–55% to 7–10% for full
  blocks. With a rank-64 LoRA the interpolation of both factors already brings closed EM to 7% at
  a = ½.
- β_canon 2 against 0.5 at 400 steps, full blocks: canon loss at a = 1 falls from 21.5 to
  8.5 points, closed EM at a = 1 is the same (83.2% against 83.6%), but closed EM at a = ½ falls from
  51.6% to 34.0%.
- Share 0.5 against 0.25 (generative, β_canon 0.5): within 1.2 points everywhere.
- The replay split is small: 395 of the 2,000 canon facts, since a fact is left out when it mentions
  any entity of the 200 facts read or of the 40 suite facts.

## What is exploratory

Everything in this file. In particular:
- the method (canon replay in the keep anchor, generative replay, reading every a of the line
  search), the grid and its pruning were chosen after G1's result was known;
- the success criterion is issue #22's, which reuses G1's thresholds but is not a registered gate,
  and passing it at a = ½ uses the line search that G1 as registered switched off;
- one seed, one base, one night, 256 facts; no correction for the 16 configurations × 3 scales
  that were read, and the best configuration was picked on the same readings it is reported on
  (canon and closed EM on 200 and 256 items: one item is 0.5 and 0.4 points);
- the habit file on the model repository is the output of this search, not of a registered rule.
No file of `prereg/` changed, `jobs/fold_dose.py --grid prereg` is unchanged, and the night's new
options default to the registered behaviour.

## What it implies for the night in the demo

- A first night that folds about half of 256 new facts (51.6–55.1% closed-book EM) while keeping
  canon within 2 points and BLiMP: full habit blocks, 400 steps, V 8 or 24, canon replay with the
  model's own answers at β_canon 0.5 (16 packed sequences per step), and the line search, which
  keeps a = ½. The demo can load `exploratory/m3b/habit-0001.gguf` (13.65 MB, Q8_0 replacement
  matrices) on top of the canonical base; it must present it as exploratory.
- Generative replay needs no stored training text, only canon entity names and the train question
  frames; the night can run where the gestation data is not available.
- Not shown: a second night (the habit and the replay compound; no replay of earlier pebbles was
  tested), other seeds, and a LoRA that passes, so the demo's habit is the 13.65 MB full-block
  file rather than a small adapter. The commit suite as specified (50 BLiMP pairs at 2 points,
  canon items on train frames) is too noisy and too lenient to be trusted to pick a by itself;
  a live night would need a larger suite or held-out canon frames in it.
- The fold takes 77 s of an A10G for 256 facts at 400 steps with replay (48 s without); a night in
  the browser itself was not tested.

## Jobs and cost

All on HF Jobs, a10g-small ($1.00 per hour), outputs in `hf://buckets/maxgfr/neoteny/runs/m3b/`
(one JSON per configuration with every scale's readings and suite, `m3b_setup.json`, the summary
`m3b.json`, the passing habits under `export/`, and the readback under `verify/`).

| Job | Id | Commit | What | Running | Cost |
|---|---|---|---|---|---|
| sanity | `6b0df8116c5d61fff192497a` | `4b02439` | 2 configurations (full, 100 steps, β_canon 2, stored and generative) | 119 s | $0.033 |
| stage 1 | `6b0df92254072e8b7173a80e` | `4bc9144` | 9 configurations | 639 s | $0.178 |
| stage 2 | `6b0dfbdb54072e8b7173ace3` | `4bc9144` | 5 configurations | 510 s | $0.142 |
| readback | `6b0dfe3d54072e8b7173b133` | `3d505a7` | 2 habit GGUF files read with G1's readings | 76 s | $0.021 |
| **M3b** | | | 16 configurations, 48 readings | 1,344 s | **$0.37** (cap $0.60) |

```sh
G="--ckpt /mnt/runs/g0/seed0/base.q8_0.gguf --gates /mnt/runs/thr/gates.derived.yaml \
  --gates-sha256 d92413469013901238ec81ce8e09e374710b0890750220652383683ae407676d"
uv run scripts/launch.py jobs/fold_dose.py --ref 4b02439f345e33c5662b8c217f6560061a7da3dd --timeout 15m --detach -- \
  --run m3b --grid m3b $G --views 8 --steps 100 --capacity full --replay stored generative --beta-canon 2 --canon-share 0.25
uv run scripts/launch.py jobs/fold_dose.py --ref 4bc914482bf2593bcdd2277b07953734cdde725f --timeout 30m --detach --name m3b-stage1 -- \
  --run m3b --grid m3b $G --views 8 --steps 100 400 --capacity rank64 full --replay none stored generative --beta-canon 0.5 2 \
  --canon-share 0.25 --only V8_s400_rank64_generative_b0.5_sh0.25 V8_s400_rank64_generative_b2_sh0.25 \
  V8_s400_full_generative_b0.5_sh0.25 V8_s400_full_generative_b2_sh0.25 V8_s400_rank64_stored_b2_sh0.25 \
  V8_s400_full_stored_b2_sh0.25 V8_s400_rank64_none V8_s100_full_none V8_s100_full_generative_b0.5_sh0.25
uv run scripts/launch.py jobs/fold_dose.py --ref 4bc914482bf2593bcdd2277b07953734cdde725f --timeout 25m --detach --name m3b-stage2 -- \
  --run m3b --grid m3b $G --views 8 24 --steps 400 --capacity full --replay none stored generative sampled --beta-canon 0.5 \
  --canon-share 0.25 0.5 --only V8_s400_full_none V8_s400_full_stored_b0.5_sh0.25 V24_s400_full_generative_b0.5_sh0.25 \
  V8_s400_full_sampled_b0.5_sh0.25 V8_s400_full_generative_b0.5_sh0.5
uv run scripts/launch.py jobs/fold_dose.py --ref 3d505a7 --timeout 15m --detach --name m3b-verify -- --run m3b --grid m3b $G \
  --verify-habit /mnt/runs/m3b/export/V24_s400_full_generative_b0.5_sh0.25_a0.5/habit-0001.gguf \
  /mnt/runs/m3b/export/V8_s400_full_generative_b0.5_sh0.25_a0.5/habit-0001.gguf
```

## Addendum (issue #47): the LoRA rows at a = ½ and ¼ were not read at a

Written after the grid; nothing above is changed. The commit line search scaled a LoRA's night by
moving **both factors** along the parameter line (`Habit.load_interp`, `θ_prev + a (θ_cand − θ_prev)`).
A LoRA's function is bilinear in its factors, so that does not scale the night's change by a. A
night starts from A₀ (the Kaiming start of the factor A) and B₀ = 0, and ends at A_c, B_c. The
adapter committed at a was then

    a·B_c·((1 − a)·A₀ + a·A_c) = a²·B_c·A_c + a(1 − a)·B_c·A₀,

and not a·B_c·A_c. Issue #47 states the effect as exactly a² (0.25 at a = ½, 0.0625 at a = ¼). That
holds when A₀ = 0. With the real start it holds only when A_c has moved far from A₀; if A barely
moves, the result is close to a. How far A moved in these nights was not stored, so the true
effective scale of the rank-64 rows "a = ½" and "a = ¼" is not known. It lies between the two
cases, and it is not a scaling of the candidate at all. Full-block rows are not affected: for a
dense delta the parameter line is exactly W_prev + aΔ. Rows at a = 1 (G1's reading) are not
affected either.

What that leaves of this file:
- "no rank-64 adapter passes" and "at a = ½ the LoRA keeps only 7% closed EM" (Verdict, and the
  observation on the scale curve) are **not supported as written**. The LoRA was never read at an
  effective a = ½ or ¼. Its a = 1 readings stand.
- Every full-block result stands, including the passing configurations and the habit file on the
  model repository.

**The fix** (`neoteny/habit.py`, `Habit.load_interp`). The committed function is now
prev + a (cand − prev). On a first night (prev = 0) the committed factors are A_c and a·B_c, which
is exact and keeps rank r. `tests/test_habit.py` checks it on the hooked outputs, for any a. The habit
file's factors then hold the scale, as docs/GGUF.md §3.2 already requires. The engine and the
browser read B·A from the file and never multiply `poucet.habit.scale` in again, so the GGUF export,
the PEFT export and the page apply the same function, and nothing changes on their side. On a later
night (prev ≠ 0, with both factors changed) the exact commit has rank up to 2r, and no rank-r
factor pair equals it in general. The factors are then its best rank-r approximation (truncated
SVD). This is exact whenever the exact commit has rank ≤ r (for example when only B changed), and
the relative residual is reported in the night's `tries` (`interp_residual`). No recorded run had a
later LoRA night: G1, M3b and `jobs/fold_dose.py` fold one night, and the pilots use full blocks.

**Re-read: not done.** The rank-64 candidates are not stored. `runs/m3b/export/` keeps only the
configurations that passed (full blocks), and the per-configuration JSON files keep readings, not
states. Reading the rank-64 night at an effective a = ½ and ¼ therefore needs the four rank-64
configurations folded again (V 8, 400 steps; replay none, stored β_canon 2, generative β_canon 0.5
and 2), with the fixed commit, reading a = 1, ½ and ¼ as above. In stage 1 a rank-64 configuration
took 44–60 s of fold and readings on an a10g-small, plus about 2 minutes of setup per job. That is
about 6 minutes for the four, **about $0.10** at $1.00 per hour; the configuration without replay
alone is about $0.05. The command is the stage-1 line with `--capacity rank64` and the four rank-64
names in `--only`, at a commit with the fix. It was not run under issue #47, whose instruction was
to estimate it rather than retrain.

## Addendum (issue #48): the rank-64 night read at the effective a = ½ and ¼

Written after the grid and after the addendum above; nothing above is changed. The four rank-64
configurations (V 8, 400 steps; replay none, stored β_canon 2, generative β_canon 0.5 and 2) were
folded again with the exact commit of issue #47 (`Habit.load_interp`: on a first night the committed
factors are A_c and a·B_c, so the adapter's function is the candidate's scaled by a). Everything
else is as in stage 1: the same gates file (`runs/thr/gates.derived.yaml`, sha256 `d9241346…`), the
same 256 dev facts, seed 0, every scale read. Job `6b11290c219d723235d631c8` (a10g-small, commit
`a20142b`, 295 s, about $0.08); outputs `runs/m3b-lora47/`.

| replay | β_canon | a | closed EM | canon EM (Δ) | BLiMP (Δ) | suite | line search | passes |
|---|---|---|---|---|---|---|---|---|
| none | — | 1 | 60.9% | 54.0% (−41.5) | 66.4% (−0.2) | fail (canon, blimp) | | no |
| none | — | ½ | **14.5%** | 93.0% (−2.5) | 66.5% (−0.1) | pass | commits | no |
| none | — | ¼ | 5.5% | 96.0% (+0.5) | 66.7% (+0.1) | pass | | no |
| stored | 2 | 1 | 29.3% | 88.5% (−7.0) | 67.0% (+0.4) | fail (blimp) | | no |
| stored | 2 | ½ | **9.8%** | 96.0% (+0.5) | 66.7% (+0.1) | pass | commits | no |
| stored | 2 | ¼ | 5.5% | 96.5% (+1.0) | 66.9% (+0.3) | pass | | no |
| generative | 0.5 | 1 | 42.6% | 87.0% (−8.5) | 67.1% (+0.5) | fail (blimp) | | no |
| generative | 0.5 | ½ | **10.2%** | 94.5% (−1.0) | 66.8% (+0.2) | pass | commits | no |
| generative | 0.5 | ¼ | 6.2% | 96.5% (+1.0) | 66.9% (+0.3) | pass | | no |
| generative | 2 | 1 | 27.3% | 89.5% (−6.0) | 67.2% (+0.6) | fail (blimp) | | no |
| generative | 2 | ½ | **9.4%** | 96.0% (+0.5) | 66.7% (+0.1) | pass | commits | no |
| generative | 2 | ¼ | 5.5% | 96.5% (+1.0) | 66.9% (+0.3) | pass | | no |

- **The a = 1 rows reproduce the grid exactly** (60.9% / 54.0%, 29.3% / 88.5%, 42.6% / 87.0%,
  27.3% / 89.5%): the same night, read with the same code. Only the scaled rows change.
- **At an effective a = ½ the LoRA keeps 9.4–14.5% closed EM**, against 6.6–7.4% in the rows above
  (which were nearer a² = ¼ of the change). Canon and BLiMP stay within 3 points, and the line
  search commits a = ½ in all four. At a = ¼ it keeps 5.5–6.2%.
- **No LoRA passes the M3b thresholds with the fixed commit.** The bound is closed EM ≥ 30% with
  canon and BLiMP within 3 points. The rank-64 rows that keep canon read at most 14.5% (no replay)
  and 10.2% (with replay), and the two that reach 30% at a = 1 lose 8.5 and 41.5 points of canon. So "no rank-64
  adapter passes" is now supported as read at a. "At a = ½ the LoRA keeps only 7% closed EM" was
  low by 2–7 points: the right figure is 9–15%. The full-block configurations with replay (33.6–55.1% at
  a = ½) remain the only ones that pass.
- Rank-64 is far less efficient at a = ½ than full blocks: halving the change keeps a quarter or
  less of its closed EM (14.5 of 60.9; 10.2 of 42.6), where full blocks keep about two thirds
  (55.1 of 86.7). One seed, one draw.
