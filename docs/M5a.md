# M5a: the M3b night on fresh facts, and five nights in a row (exploratory, outside prereg-v1)

Issue #26. **This is exploratory work outside the pre-registration `prereg-v1`.** Nothing here is
registered: not the method, not the configurations, not the rules below. The pre-registered G1
verdict of `docs/M3.md` stays **failed**, whatever this file shows. No file of `prereg/` was
changed, and no registered threshold or tuned constant was written.

## Status

The rules of this section were written and committed before any M5a job ran; the results are
added below them in a later commit.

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

## Confirmation rule (written before the jobs)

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

## Five nights (protocol written before the jobs)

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

## Budget

Under $1.50 of HF Jobs (a10g-small, $1.00 per hour), all jobs through `scripts/launch.py`. Outputs
in `hf://buckets/maxgfr/neoteny/runs/m5a/`.
