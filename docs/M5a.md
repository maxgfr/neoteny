# M5a: the M3b night on fresh facts, and five nights in a row (exploratory, outside prereg-v1)

Issue #26. **This is exploratory work outside the pre-registration `prereg-v1`.** Nothing here is
registered: not the method, not the configurations, not the rules below. The pre-registered G1
verdict of `docs/M3.md` stays **failed**, whatever this file shows. No file of `prereg/` was
changed, and no registered threshold or tuned constant was written. The confirmation rule and the
five-night protocol were committed (`375a914`) before any M5a job ran.

## Verdict

**The M3b night is confirmed as a first night; several nights are not sustainable as configured.**
- **Confirmation: all four configurations confirm** on a new draw of 256 dev facts (disjoint from
  M3b's by fact id and entity) and on two seeds, under the rule written before the jobs. With the
  fixed commit suite the line search keeps a = ½ on all 8 nights (M3b: on 3 of 7): closed-book EM
  54.3–60.9%, canon EM −2.5 to +1.5 points, BLiMP −0.1 to +1.2 points. Stored and generative replay,
  and V 8 and 24, stay within the noise of each other (mean closed EM 54.9–58.8%).
- **Five nights** (V 24, stored replay, the best by the pre-written choice rule, 0.2 points ahead of
  V 24 generative): the facts of earlier nights are kept and gain from replay (night-1 facts: 60.5%,
  then 82.0%, then 84.4%), but each night's candidate costs more canon than the last, so the line
  search keeps a smaller a (½, ¼, ¼), each new batch is learned less on its own night (60.5%, 14.5%,
  16.0%), and canon EM erodes night after night (96.5%, 94.5%, 90.5% against 97.0% before) until the
  suite rejects every a on nights 4 and 5. **After night 5** (= the habit of night 3): night-1 facts
  84.4%, canon EM 90.5% (**−6.5 points**, outside the 3-point bound), BLiMP 67.0% (+0.4).
- This is a stability–plasticity trade-off, not a capacity limit: at a = 1 every night still folds
  its own batch to 80.9–88.3% and keeps the earlier batches at 75–86%, but loses canon (73.0% after
  night 1, 34.0% for night 5's candidate). The canon replay slows the loss without stopping it,
  and the suite, which compares each night with the night before, lets about 2 points of canon go
  per night: the bound is crossed against the base after night 3 without any night failing it.
- **Human perplexity: the drop is an artefact of how perplexity is measured, not a gain.** The
  suite (and M2) read human text as BOS followed by 255 tokens taken mid-document; gestation never
  saw BOS before human text (its human batches are raw windows; BOS opens an episode), so these
  windows are out of distribution for the base (94.0 against 50.2 on the same slice read as raw
  windows). The fold views are BOS followed by a natural sentence, which moves the BOS context
  toward human text: the perplexity of BOS windows falls (94.0 → 80.2 after night 1, 75.9 after
  night 3) at every position of the window, while the perplexity of raw windows does not move
  (50.25 → 50.42 and 50.35; +0.2 to +0.7% on all three slices). The norm anchor never fired
  before night 5, so it is not the cause.
- Habit files of nights 1–3 (the committed nights) are on the model repository as
  `maxgfr/poucet/exploratory/m5a/habit-000{1,2,3}.gguf`, with a manifest (base sha256) and a card
  section saying they are not pre-registered; read back from the files, every reading is within 0.4
  points of the in-memory one. The demo page offers them, nights in order, next to M3b's habit.

## Confirmation

Before the night (draw 1): closed EM 2.3% (most-frequent-value baseline 1.2%), canon EM 97.0%,
BLiMP 66.6%. Rule: closed EM ≥ 30%, canon EM within 3 points, BLiMP not more than 3 points below,
read on the night the line search commits, on both seeds.

| Configuration | seed | a kept | closed EM | canon EM (Δ) | BLiMP (Δ) | rule |
|---|---|---|---|---|---|---|
| V 8, stored | 0 | ½ | 55.5% | 98.0% (+1.0) | 66.5% (−0.1) | pass |
| V 8, stored | 1 | ½ | 54.3% | 94.5% (−2.5) | 67.4% (+0.8) | pass |
| V 8, generative | 0 | ½ | 58.6% | 96.0% (−1.0) | 66.8% (+0.2) | pass |
| V 8, generative | 1 | ½ | 56.2% | 95.5% (−1.5) | 67.5% (+0.9) | pass |
| V 24, generative | 0 | ½ | 59.0% | 97.5% (+0.5) | 67.5% (+0.9) | pass |
| V 24, generative | 1 | ½ | 58.2% | 95.0% (−2.0) | 67.4% (+0.8) | pass |
| V 24, stored | 0 | ½ | 60.9% | 98.5% (+1.5) | 66.9% (+0.3) | pass |
| V 24, stored | 1 | ½ | 56.6% | 96.5% (−0.5) | 67.8% (+1.2) | pass |

All rows: full habit blocks, 400 steps, β_canon 0.5, share 0.25. Mean closed EM over the two
seeds: V 24 stored 58.8%, V 24 generative 58.6%, V 8 generative 57.4%, V 8 stored 54.9%.

The line search, read at every a (canon Δ on the 200 read; suite Δ against the suite before the
night):

| | a = 1 | a = ½ | a = ¼ |
|---|---|---|---|
| closed EM | 81.6–87.5% | 54.3–60.9% | 9.4–12.1% |
| canon EM Δ (200 read) | −19.0 to −28.5 | −2.5 to +1.5 | −0.5 to +1.0 |
| suite canon Δ (338 held-out items) | −11.8 to −21.6 | −2.7 to −0.6 | −0.0 to +1.2 |
| suite BLiMP Δ (1,000 pairs, ± s.e.) | −0.5 to +0.6 (± 0.7–0.8) | 0.0 to +1.1 (± 0.5–0.6) | −0.2 to +0.7 (± 0.3–0.4) |
| suite verdict | canon fails (8 of 8) | pass (8 of 8) | pass (8 of 8) |

- The fixed suite decides the way the readings do: it fails a = 1 on canon every time and passes
  a = ½ every time. No night failed on BLiMP: the largest paired change on 1,000 pairs is +1.1
  points (21 pairs gained, 10 lost), against 18 of 48 failures on 50 pairs in M3b. The suite takes
  1.4–2.2 s.
- V 8 with stored replay, which M3b's suite pushed to a = ¼ on one BLiMP pair, keeps a = ½ here.

## Five nights

V 24, stored canon replay, seed 0, 256 new facts per night (N1 to N5), replay of the earlier
nights' pebbles (4 views each, 16 per step), no release. Closed EM of each batch after each night
(the retention matrix), on a held-out question frame not used by the suite:

| night | a kept | N1 | N2 | N3 | N4 | N5 | canon EM (Δ) | BLiMP (Δ) | perplexity, BOS / raw (suite slice) | ‖ΔW‖/‖W‖ all / max | anchor hits | suite at a = 1 / ½ / ¼ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| before | — | 0.4% | 1.2% | 1.2% | 1.2% | 3.1% | 97.0% | 66.6% | 94.0 / 50.2 | 0 | — | — |
| 1 | ½ | 60.5% | 1.6% | 1.2% | 0.4% | 2.3% | 96.5% (−0.5) | 67.2% (+0.6) | 80.2 / 50.4 | 0.071 / 0.087 | 0 | canon / pass / pass |
| 2 | ¼ | 82.0% | 14.5% | 1.2% | 0.8% | 2.0% | 94.5% (−2.5) | 67.1% (+0.5) | 78.8 / — | 0.080 / 0.095 | 0 | canon / canon / pass |
| 3 | ¼ | 84.4% | 44.9% | 16.0% | 1.2% | 2.7% | 90.5% (−6.5) | 67.0% (+0.4) | 75.9 / 50.4 | 0.089 / 0.106 | 0 | canon / canon / pass |
| 4 | rejected | 84.4% | 44.9% | 16.0% | 1.2% | 2.7% | 90.5% (−6.5) | 67.0% (+0.4) | 75.9 / 50.4 | 0.089 / 0.106 | 0 | canon / canon / canon |
| 5 | rejected | 84.4% | 44.9% | 16.0% | 1.2% | 2.7% | 90.5% (−6.5) | 67.0% (+0.4) | 75.9 / 50.4 | 0.089 / 0.106 | 74 | canon / canon / canon |

The raw-window perplexity was read for the habits of nights 1 and 3 only (`--mode ppl`). On the
larger slices (BOS): 64k dev tokens 99.6 → 83.1 → 81.1 → 77.6, 64k training tokens 81.9 → 69.3 →
67.8 → 64.9. The readings from the habit files read back differ by at most 0.4 points.

What each night's candidate could have done, read at every a of the line search (N*k* is the batch
folded that night; canon on the 200 read):

| night | a = 1: new batch / N1 / canon | a = ½: new batch / N1 / canon | a = ¼: new batch / N1 / canon |
|---|---|---|---|
| 1 | 88.3% / — / 73.0% | 60.5% / — / 96.5% | 10.5% / — / 98.0% |
| 2 | 82.8% / 85.9% / 59.5% | 61.3% / 84.4% / 88.5% | 14.5% / 82.0% / 94.5% |
| 3 | 86.7% / 85.2% / 43.5% | 64.1% / 84.8% / 79.0% | 16.0% / 84.4% / 90.5% |
| 4 | 80.9% / 83.2% / 38.5% | 62.9% / 84.4% / 70.5% | 14.1% / 84.8% / 84.5% |
| 5 | 85.9% / 82.4% / 34.0% | 62.9% / 84.0% / 69.5% | 12.1% / 85.2% / 82.5% |

- **Retention.** Folded facts are not forgotten: N1 rises from 60.5% to 84.4% and N2 from 14.5% to
  44.9% while later batches are folded, because the replay of earlier pebbles keeps folding them
  (with their pebble open in the teacher) and each committed night adds a fraction of a candidate
  that knows them at 75–86%.
- **Plasticity falls with the committed scale, not with the fold.** At a = 1 each night folds its
  batch to 81–87%, as on the first night. What shrinks is a: from night 2 on, a = ½ costs 8.5 to
  27.5 points of canon from the base, and the suite keeps ¼, where a new batch reaches only
  12–16% on its night.
- **Canon erodes cumulatively.** The suite compares each night with the night before (SPEC §5.6:
  "within 3 points of its value before the night"). On nights 2 and 3 the committed a = ¼ cost 2.4
  and 2.1 points of suite canon, each within the bound; together with night 1 the 200 canon facts
  read lost 6.5 points against the base. On night 4 even a = ¼ costs 4.7 points of suite canon, and
  nights 4 and 5 are rejected: their batches N4 and N5 stay at 1–3%.
- The suite's folded-facts check never failed (earlier nights' facts rose on every committed
  night), nor did BLiMP (paired changes within ±0.9 points), cloze or perplexity.

## Perplexity diagnostic

Job `m5a-ppl` read the habits of nights 1 and 3 against the gestation model, per token, on three
slices, in two formats: BOS + 255 tokens (the suite's and M2's `perplexity`), and raw 256-token
windows whose first token is context only (the format of gestation's human batches and of the keep
anchor).

| slice | gestation BOS / raw | night 1 BOS / raw | night 3 BOS / raw |
|---|---|---|---|
| suite (first 4,096 dev tokens) | 94.0 / 50.2 | 80.2 / 50.4 | 75.9 / 50.4 |
| next 65,535 dev tokens | 99.6 / 33.1 | 83.1 / 33.3 | 77.6 / 33.3 |
| first 65,535 training tokens | 81.9 / 35.6 | 69.3 / 35.8 | 64.9 / 35.9 |

- With BOS, gestation's NLL is higher at every position of the window (late positions, 64+: 4.48
  nats against 3.83 on the suite slice): BOS tells the base that an episode follows. The night's
  drop is spread over all positions (about 80% of it from positions 64 and later, which hold 75% of the tokens), not only the first
  tokens.
- By token class, newline tokens fall most per token (dev slice 8.47 → 7.23 nats after night 1),
  as expected from fold views that end a sentence with a newline, but they carry 11–46% of the
  drop; the first token of a line does not move; the rest of the drop is ordinary tokens.
- Raw windows do not move (+0.002 to +0.007 nats per token): the keep anchor holds human text where
  it is applied. So M3b's "perplexity improvement" is the night teaching the BOS context to expect
  human-like sentences, and the suite's perplexity check, as measured, cannot detect a loss of
  human-text modelling smaller than that gain.
- The norm anchor fired only on night 5's candidate (74 rescalings), after M3b's and M5a's drops
  had appeared; it is not the cause.

## Odd things

- The perplexity convention: every perplexity of the project so far (M2, G0t, the commit suite)
  puts BOS before mid-document human text, which the base never saw in gestation. This may matter
  for G0t (whose twin was also trained on raw windows); it was not investigated here.
- Night 5 had 74 norm-anchor rescalings and night 4 none, although both started from night 3's
  habit with the same replay; night 5's batch is different. Not investigated.
- N5 reads 3.1% before any night (8 of 256 facts answered closed-book by the base; its
  most-frequent-value baseline is 0.4%); the other batches 0.4–1.2%. Not investigated.
- Generative replay reproduced the stored canon value on every line again (374 facts, 748 lines),
  so stored and generative pools differ only in the frames drawn.
- The replay split has 374 facts (M3b: 395): it depends on the 200 canon facts read, which are
  drawn anew for M5a.

## The fixed commit suite

M3b's commit suite (SPEC §5.6 as specified: 40 canon items, 50 BLiMP pairs, 50 cloze items, a
4,096-token perplexity slice) was too noisy and too lenient to pick the commit scale (docs/M3b.md):
one BLiMP pair is 2 points against a 2-point limit, and its canon items used train question
frames, the frames the canon replay trains on. M5a's suite keeps the registered limits (each EM
within 3 points of its value before the night, BLiMP within 2, perplexity ratio to gestation
≤ 1.05) and changes only what is read:

| Part | M3b | M5a |
|---|---|---|
| canon | 40 facts, one train question frame each | the same 40-fact split (disjoint by fact id and entity from the replay pool and from the 200 canon facts read), every held-out question frame of each fact (about 340 items) |
| BLiMP | 50 pairs (one pair = 2 points) | 1,000 pairs outside the 1,000 read (one pair = 0.1 points); the paired change (pairs gained and lost, standard error from the discordant pairs) is recorded at every scale |
| cloze | 50 items | 500 items |
| folded facts (later nights) | none (first night) | every fact folded on an earlier night, on a held-out question frame other than the one read |
| perplexity | 4,096 tokens of human dev text | unchanged |

Code: `neoteny/suite.py`, `SuiteItems.record_bits` in `neoteny/night.py`, and `jobs/m5a.py`. The
registered suite and the pilot are unchanged (`record_bits` is off by default), and
`jobs/fold_dose.py --grid m3b` keeps M3b's suite unless `--suite-canon-frames heldout` is passed.

## Confirmation rule (written before the jobs, commit `375a914`)

- Configurations: full habit blocks, 400 steps, canon replay β_canon 0.5 at share 0.25, the commit
  line search a ∈ {1, ½, ¼} with the fixed suite; V ∈ {8, 24} × replay ∈ {stored, generative}.
  These are `V8_s400_full_stored_b0.5_sh0.25`, `V8_s400_full_generative_b0.5_sh0.25`,
  `V24_s400_full_generative_b0.5_sh0.25` (the three of M3b's passing configurations named in the
  issue) and `V24_s400_full_stored_b0.5_sh0.25` (not run in M3b; it completes the 2 × 2).
- Facts: a new draw of 256 dev facts (`--draw 1`), disjoint by fact id and by entity from the 256
  facts of M3b (`jobs/fold_dose.py --seed 0`, reconstructed and excluded by the job). Canon EM is
  read on 200 canon facts of the same draw (held-out question frames), BLiMP on M3b's 1,000 pairs.
- Seeds: night seeds 0 and 1 (seed 1 is the second seed; seed 0 on the new draw separates the
  change of facts from the change of seed).
- A configuration **confirms** when, on each of the two seeds, the night that the line search
  commits has closed-book EM ≥ 30% on the 256 new facts (held-out question frames), canon EM within
  3 points of the weights before the night (either direction), and BLiMP not more than 3 points
  below them. A night that the line search rejects fails the rule. The readings at every a,
  including a = ½ whatever the line search commits, are reported but do not decide.
- Choice for the five nights: the confirmed configuration with the highest closed-book EM averaged
  over the two seeds (ties: fewer views). If none confirms, the configuration that passes on the
  most seeds, then the highest mean closed-book EM, is used, and this file says so.

## Five nights (protocol written before the jobs, commit `375a914`)

- The chosen configuration, seed 0, draw 1. Night k teaches and folds batch k: 256 new dev facts,
  disjoint from the confirmation's 256 and from each other (1,280 facts in all).
- From night 2 on, `L_replay` (SPEC §2.6) replays the pebbles folded on earlier nights: 16 replay
  views per step, drawn from 4 pool views per earlier pebble, with that pebble forced open in the
  teacher (the habit of the previous night). The canon replay continues as on the first night. No
  pebble is released (`release_mode none`). A night the line search rejects leaves the habit
  unchanged and its batch unfolded; the next night goes on with its own batch.
- Read after each night: closed-book EM on every batch (the retention matrix), canon EM on the 200
  held-out canon facts, BLiMP on 1,000 pairs, human perplexity (the suite slice and two larger
  slices), the committed a, the habit's norm (‖ΔW‖_F / ‖W‖_F), and the same readings from the
  habit GGUF file read back. There is no pass or fail for the five nights: the result is the table.

## Perplexity diagnostic (planned)

M3b saw the suite slice's perplexity fall from 94.0 to 72–91 after full-block nights, with or
without replay. One cheap diagnostic, in the same jobs: the per-token NLL change against the
gestation model, split into newline tokens, first tokens of a line and the rest, on the suite slice
(the first 4,096 tokens of the human dev split), on the next 65,536 dev tokens, and on 65,536
tokens of the human training text that the keep anchor reads. If the drop is in the newline and
line-start tokens and on the suite slice only, it is the fold views' format (one sentence, then a
newline) matching a slice made of one-sentence lines; the norm anchor is checked by its hit count.

## What is exploratory

Everything in this file. The configurations come from M3b, which was itself selected after G1
failed; the fixed suite, the rules and the five-night protocol are this issue's, written before
its jobs but not registered. One base, one draw, two seeds for the first night, one seed for the
five nights; canon and closed EM on 200 and 256 items (one item is 0.5 and 0.4 points). No file
of `prereg/` changed; `jobs/fold_dose.py --grid prereg` and the pilot are unchanged.

## Jobs and cost

All on HF Jobs, a10g-small ($1.00 per hour), outputs in `hf://buckets/maxgfr/neoteny/runs/m5a/`
(`confirm/`, `nights/` with the habit file of every night, `ppl/`, and a README).

| Job | Id | Commit | What | Running | Cost |
|---|---|---|---|---|---|
| m5a-confirm | `6b0e03756c5d61fff1925d74` | `375a914` | 4 configurations × 2 seeds, one night each | 1,129 s | $0.31 |
| m5a-nights | `6b0e088b54072e8b7173c50d` | `375a914` | 5 nights, V 24 stored | 1,051 s | $0.29 |
| m5a-ppl | `6b0ea69454072e8b717479d0` | `fd24aa2` | perplexity diagnostic, habits of nights 1 and 3 | 52 s | $0.01 |
| **M5a** | | | | 2,232 s | **$0.62** (cap $1.50) |

```sh
G="--ckpt /mnt/runs/g0/seed0/base.q8_0.gguf --gates /mnt/runs/thr/gates.derived.yaml \
  --gates-sha256 d92413469013901238ec81ce8e09e374710b0890750220652383683ae407676d"
uv run scripts/launch.py jobs/m5a.py --ref 375a91471c23544de6b7b58097171cd7aa4d78f7 --timeout 45m --detach --name m5a-confirm -- \
  --run m5a/confirm --mode confirm $G --configs V8_s400_full_stored_b0.5_sh0.25 V8_s400_full_generative_b0.5_sh0.25 \
  V24_s400_full_generative_b0.5_sh0.25 V24_s400_full_stored_b0.5_sh0.25 --seeds 0 1
uv run scripts/launch.py jobs/m5a.py --ref 375a91471c23544de6b7b58097171cd7aa4d78f7 --timeout 60m --detach --name m5a-nights -- \
  --run m5a/nights --mode nights $G --configs V24_s400_full_stored_b0.5_sh0.25 --seeds 0 --nights 5 --batch 256
uv run scripts/launch.py jobs/m5a.py --ref fd24aa2e9926dd9369ae8a53ea82189063c352a5 --timeout 20m --detach --name m5a-ppl -- \
  --run m5a/ppl --mode ppl $G --habits /mnt/runs/m5a/nights/habit_state-01.pt /mnt/runs/m5a/nights/habit_state-03.pt
```
