# The demo build of Poucet-30 (exploratory)

Issue #24. **Exploratory: outside the pre-registration `prereg-v1`.** Nothing here changes a
registered gate, threshold or verdict of M2 and M3. The canonical base stays Poucet-30 seed 0,
step 6,000 (`maxgfr/poucet`); the demo build is a separate model, continued from it, published
apart as `maxgfr/poucet-demo`, so that the browser demo works on what a visitor types.

The M6 probe (docs/M6.md §4) found two failures of the canonical base on the demo's path:

1. *Phrasing.* On 314 facts and questions typed as a visitor types them, open-book EM is 0%. The
   address finds the fact's pebble (rank 1 for 70%), but the pointer does not read it (memory
   mass 0.004 at the first answer token against 0.95 in the dev world), and the model answers in
   the child-transcript style of its human text ("*CHI: …").
2. *Threshold.* The derived τ_open (0.879, one-sided) blocks the day path even in distribution
   (2.5% against 68.8% without it).

## Rules written before the results

These rules were committed before any checkpoint of the demo build was read.

**Data.** Relations, slot vocabularies and frames come from GLM 5.3 flash only; items are
rendered programmatically. Frames are split by frame id into train, dev and test. The 314 probe
items are never trained on; any frame that could render a probe item, or that shares at least 2
literal word 3-grams with a probe text making half of its own, is dropped. The probe is read once,
on the selected build and on the canonical base.

**Checkpoint selection (dev only).** Checkpoints every 1,000 steps and the last one. A checkpoint
is admissible if, on the dev world, G0 open EM ≥ 79.4% (the base's 84.4% − 5 points), canon EM ≥
88.2% (93.2% − 5) and BLiMP ≥ 68.1% (70.1% − 2). Among admissible checkpoints the one with the
highest open-book EM on the visitor dev visits through the day path read without τ_open is
selected (τ_open is not yet chosen at that point); ties go to the earlier checkpoint. If none is
admissible, the last checkpoint is selected and the failure is reported.

**Day constants.** `jobs/thresholds.py` derives every constant of SPEC §2.9 on the selected
build by the registered rules (dev world), including the one-sided τ_open (τ_one). Then τ_open
is chosen among three candidates:

- τ_one: the one-sided rule (99th percentile of the top-1 address cosine with no pebble of the
  queried fact);
- τ_bal: the two-sided rule: on the selected build, day path read without τ_open, the address
  cosine of the gold pebble of answerable questions (the fact was written) against the top-1
  cosine of questions about facts never stated (no pebble of the fact in the store); τ_bal
  maximises the balanced accuracy, averaged over the two dev worlds (visitor dev visits and the
  dev-world control);
- none (τ_open = −1): the top-4 pebbles are always read; the port's sentinel and the three-way
  readout alone keep the page from answering what it was never told.

Each candidate is read through the day path on the two dev sets. A candidate is admissible if,
averaged over the two dev sets, its rate of "does not know yet" on questions about facts never
stated is at most 10 points below τ_one's, and its rate of memory readout on those questions is at
most 10 points above τ_one's (τ_one is admissible by construction). Among admissible candidates
the one with the highest mean open-book EM (visitor dev answerable questions, dev-world control)
on the day path is chosen; ties go to the higher τ_open.

## 1. Data: the visitor-style world

GLM 5.3 flash wrote **frames** (sentences with slots) and **slot vocabularies**, never finished
items (`neoteny/glm/demo_world.py`, `scripts/glm_demo_world.py`). Everything else is programmatic
and seeded (`neoteny/demo/world.py`, `scripts/demo_world.py`), so every gold answer is a slot value
copied verbatim into the fact. Calls: the model always named (`zai/glm-5.3-flash`), one call per
prompt from an empty directory, JSON output, at most 2 at a time, at least 1 s apart, with a
resumable cache keyed by the prompt's sha256; at most 2 retries of a rejected reply.

| Prompts | Attempts | Rejected replies | Relations | Vocabulary values | Frames accepted | Dropped (shared by two relations / probe overlap) | Kept |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 372 | 401 | 35 | 48 (47 with frames in every split) | 1795 values in 29 classes, 40 kin words, 56 animals | 2636 | 24 / 104 | 2508 |

| Kind | train | dev | test |
|---|---:|---:|---:|
| fact | 555 | 121 | 121 |
| question | 552 | 127 | 127 |
| correction | 540 | 96 | 96 |
| reversed | 125 | 24 | 24 |

Eval visits: dev 30 visits, 695 lines; questions: 455 about stated facts, 120 about corrected facts, 240 about facts never stated; test 30 visits, 715 lines; questions: 475 about stated facts, 120 about corrected facts, 240 about facts never stated. Mean latency 33 s per reply.

Published in `maxgfr/neoteny-world` under `visitor_world/` (revision `47c3508f6a1986857c3056fc747aad31641496da`; the jobs below read the same bytes at the earlier revision `8b3291b5…`, and the dataset was recreated at the project's close with these files byte-identical; see `docs/REPORT.md`, transparency note) with every prompt, every attempt and a section of the dataset card. GLM ran on the owner's Mac (no HF cost): 401 calls.

**Rendering.** A visitor binds each person once (`{kin}`, `{name}`: "my sister Amara") and each pet
once (`{animal}`, `{pet}`), so all the facts of one visitor agree. A fact fills a fact frame; its
question fills a question frame of the same relation whose slots all appear in what the visitor
said; the gold answer is the value exactly as it was typed. Quick-style frames lowercase the
filled names and values half of the time. Facts may be typed two to a line ("my brother lives in
Oslo and my dog is called Rex"), and some are corrected later ("actually my sister moved to
Porto"); the gold answer is then the corrected value.

**Eval visits** (`visitor_world/eval_{dev,test}.jsonl`, rendered once from dev or test frames,
seed 0): 30 visits per split, each with up to 20 facts fed as lines, then 4 corrections, then the
questions: one per fact (the corrected value for the 4 corrected facts) and 8 about facts the
visitor never stated (no gold answer: they measure the unknown readout).

## 2. Continued gestation

`jobs/demo_gestate.py` (l40sx1) starts from the weights of the canonical base's checkpoint
(`runs/g0/seed0/ckpt_6000.pt`; same model, same tokenizer) with a fresh AdamW (betas, weight decay
and clipping of the gates file), bf16 autocast, the same losses as gestation (SPEC §3.5) and one
more: at a question about a fact never stated, nothing is rewarded at the answer position and the
sentinel loss `−log α_0` (weight 0.5) asks the port not to read. Each step has 192 sequences of
256 tokens (a first sanity run with 256 sequences ran out of GPU memory: the visitor stores add
pebbles to encode):

| Part | Sequences per step | What |
|---|---:|---|
| human text | 58 (30%) | store off, as in gestation (replay) |
| original episodes | 67 (35%) | world episodes of SPEC §3.5 with their in-batch store of 512 pebbles (replay: G0 and canon EM) |
| visitor episodes | 67 (35%) | below |

**Visitor episodes** (`neoteny/demo/episodes.py`), in the page's exact format. The page feeds a
typed line as `line + "\n"`; the day cuts it into events and writes an event as a pebble whose span
is the event's tokens (the newline included) and whose cue is the last 16 tokens fed before it. A
line ending with `?` is answered in a fresh context, `<|bos|>` + the question, greedily until a
newline. In training, a visitor (one store of 256 pebbles, read by 15 sequences) has 96 facts,
typed as a transcript of lines and written as pebbles exactly as the day writes them, plus
distractors (facts of other visitors 45%, world facts 30%, human spans 15%, noise 10%). Each
visitor sequence opens with a question right after `<|bos|>` and continues with lines of these
kinds: question and value (50%), question about a corrected fact (10%), question about a fact never
stated (15%), reversed question (5%), the fact in another frame (5%), human line (15%). Human lines
in visitor sequences never contain `*`, so a transcript speaker tag ("*CHI:") never follows a
visitor's question; value tokens are never closed-book targets (as for world facts).

Schedule: 3,000 steps; AdamW peak learning rate 2e-4 (a third of gestation's), 100 warm-up steps,
cosine to 2e-5; gold forcing decays from 1 to 0 over the first 15% of steps; stores of 512 pebbles
(world) and 256 (visitor) from the start; checkpoints at 1,000, 2,000 and 3,000 steps.

Job `6b0e86106c5d61fff192ebf5` (l40sx1, image mode, 2,244 s running, 0.74 s per step). At step
3,000: open-book value NLL 0.07 nats and memory mass 0.97 at answer tokens (both worlds pooled),
sentinel loss 0.003 at questions about facts never stated (mass 0.003 there in training).

**Checkpoint selection (dev, by the rule above).** World metrics read on each checkpoint's Q8_0
export (`jobs/demo_eval.py --parts world`, a10g-small); visitor dev and control read through the
day path without τ_open, with the canonical base's derived day constants (τ_open not chosen yet).

| | canonical base | step 1,000 | step 2,000 | **step 3,000** |
|---|---|---|---|---|
| G0 open EM, dev world (admissible ≥ 79.4%) | 84.4% | 86.1% | 85.7% | **85.9%** |
| G0 closed EM | 1.0% | 0.8% | 0.6% | 0.8% |
| canon EM (≥ 88.2%) | 93.4% | 92.2% | 92.0% | **94.3%** |
| BLiMP, 67,000 pairs (≥ 68.1%) | 70.1% | 69.7% | 70.1% | **70.5%** |
| human perplexity, memory off (reported) | 50.5 | 55.8 | 53.4 | 55.0 |
| **visitor dev, day path, no τ_open** (575 answerable questions) | 0.0% | 47.7% | 45.7% | **49.0%** |
| control (80 dev-world facts), same | 66.2% | 67.5% | 70.0% | 67.5% |

All three checkpoints are admissible; step 3,000 has the highest visitor dev EM and is selected.

## 3. Read threshold

`jobs/thresholds.py` on step 3,000 (job `6b0e963354072e8b71746906`, cpu-upgrade, 564 s) derived the
constants of SPEC §2.9 by the registered rules on the dev world: τ_one = 0.8696, τ_same = 0.566,
ε = 0.497 nats, J_max = 0.571, write percentile 0.14, R = 1, E_cap = 40.5, T_c = 1.105,
θ_m = 0.025, θ_h = 0.50 (canonical base: 0.879, 0.532, 2.14, 0.571, 0.11, 1, 32.3, 1.051, 0.025,
0.70).

**τ_bal** (`scripts/demo_threshold.py derive`, `docs/demo/tau_bal.json`): from the step-3,000 dev
rows read without τ_open, gold-pebble cosines of 483 visitor and 70 control questions against the
top-1 cosines of 240 and 32 questions about facts never stated (visitor: means 0.71 against 0.40;
control 0.77 against 0.24). τ_bal = **0.5943**, balanced accuracy 0.914 (visitor: TPR 80.7%,
TNR 89.2%; control 95.7%, 100%). The one-sided τ_one (0.870, derived on world questions) is above
the 99th percentile of the visitor negatives (0.80) and above most visitor positives (mean 0.71).

**The choice** (`scripts/demo_threshold.py choose`, job `6b0e98a154072e8b71746ad7`, cpu-upgrade,
466 s; `docs/demo/tau_choice.json`). Step 3,000 with the derived constants, each candidate read
through the day path on both dev sets:

| τ_open | open-book EM, visitor dev (575) | control (80) | mean | "does not know yet" on never-stated questions (visitor 240 / control 32) | memory readout there | admissible |
|---|---|---|---|---|---|---|
| τ_one = 0.870 | 6.3% | 17.5% | 11.9% | 92.1% / 100% | 0.0% / 0.0% | yes (reference) |
| **τ_bal = 0.594** | **44.7%** | **67.5%** | **56.1%** | 84.2% / 100% (mean 92.1%) | 7.9% / 0.0% (mean 4.0%) | **yes** |
| none (−1) | 48.5% | 65.0% | 56.8% | 42.9% / 90.6% (mean 66.8%) | 52.5% / 9.4% (mean 30.9%) | no: 29 points below τ_one on "does not know yet" |

Reading without τ_open is *not* as safe: the sentinel loss keeps the mean memory mass low at
never-stated questions in training (0.003), but at the derived θ_m = 0.025 the readout still says
"memory" for half of the visitor questions about facts never told, and the page would answer them
from some other pebble. τ_bal keeps 92% of those questions flagged, against 96% for τ_one, and
gets 4.7 times as many answers right. **τ_open = 0.5943** is chosen and written into the demo build's
gates file (`docs/demo/gates.demo.yaml`, sha256 `9d0281a0…78e4fc`), with every other constant as
derived on the build. This choice was committed (`1586aab`) before any test set was read.


## 4. Results

Answers in this section and the ones above are cut as the readings cut them before issue #31 (the
first `len(tokens(" " + gold)) + 1` tokens); section 7 reads them again where the page ends an
answer.

The test frames and the M6 probe were read once, after the choice above, on the selected build
(step 3,000, demo gates) and on the canonical base (its own derived gates): jobs
`6b0e9b2c54072e8b71746cc4` and `6b0e9b2d6c5d61fff192fb05` (cpu-upgrade, 163 s and 176 s). Outputs:
`hf://buckets/maxgfr/neoteny/runs/demo/eval_test/` (rows and summaries); dev readings in
`runs/demo/eval/` and `runs/demo/eval_thr/`.

| Measure | Canonical base (`maxgfr/poucet`) | **Demo build** |
|---|---|---|
| **M6 visitor probe** (314 items written by GLM 5.3 flash, never trained on; final test, read once): open-book EM, day path | 0.0% | **8.6%** |
| same, read without τ_open | 0.0% | 15.9% |
| same, one taught pebble per fact, without τ_open | 0.3% | 20.7% |
| same, memory off | 0.0% | 0.3% |
| **visitor test frames** (30 visits, 595 questions; frames never trained on): open-book EM, day path | 0.2% | **41.8%** |
| same, read without τ_open / taught pebbles without τ_open | 0.2% / 0.2% | 44.5% / 55.5% |
| same, memory off | 0.2% | 1.8% |
| questions about a corrected fact (120): the corrected value | 0.0% | 57.5% |
| questions about facts never stated (240): "does not know yet" | 87.5% | 83.3% |
| same: readout says memory (an answer read from another pebble) | 0.0% | 9.6% |
| answers shown on the page (not "does not know yet") that carry a transcript speaker tag ("*CHI:"), visitor test | 100% (an answer is shown for 9.4% of the questions) | 0% |
| dev-world control (80 facts in gestation frames), day path | 3.8% | 67.5% |
| G0: open-book EM, dev world, store of 2,048 (closed book) | 84.4% (1.0%) | 85.9% (0.8%) |
| canon EM (closed book, 512 canon facts) | 93.4% | 94.3% |
| BLiMP (67,000 pairs) | 70.1% | 70.5% |
| human perplexity, memory off (262,144 dev tokens) | 50.5 | 55.0 |

By typing style on the visitor test frames (day path): careful 39.3%, quick 43.9% (base: 0.4%,
0.0%); on the probe: careful 7.0%, quick 10.3%.

**Read.**
- *Phrasing* is fixed for the kind of lines the build was trained on: through the page's own path,
  42% of the questions on held-out frames are answered right (0.2% for the base), 58% of corrected
  facts give the new value, and the memory-off twin stays at 2%, so the answers come from the
  pebbles. The port now reads: at the first answer token the memory mass is 0.69 with one taught
  pebble per fact (base: 0.000), 0.55 on the day path.
- *The probe* moves much less: 8.6% on the day path, 16% without τ_open, 21% with taught pebbles
  (all 0% on the base). Its items are free-form sentences written by GLM in one go, not renderings
  of the build's frames, and many ask about things the visitor world has no relation for: the
  past ("I kept a goldfish named Pirouette as my very first pet." / "Which animal was my very first
  pet?"), durations and ages ("seven years old"), or a detail inside a longer sentence ("We take
  bus line 14 to reach the museum downtown." / "Which bus line takes us to the museum?"). The address is the
  bottleneck: the gold pebble outranks the others for 65% of the probe questions (base 32%), but
  its cosine passes τ_open for only 35% (test frames: 76%); the memory mass at the first answer
  token is 0.62 with taught pebbles. About a fifth of the probe answers still start with a
  transcript speaker tag where memory is not read (20% of open-book answers; 0% on the test
  frames, where the base had a tag in every answer it showed).
- *Safety*: on questions about facts never stated, the page says "does not know yet" 83% of the
  time (base 88%); 10% read some other pebble (base 0%).
- *Preservation*: G0 85.9% (+1.5 points), canon EM 94.3% (+0.9), BLiMP 70.5% (+0.4); human
  perplexity rises from 50.5 to 55.0 (+9%), the cost of a third less human text per step.

## 5. Publication

- Model: [`maxgfr/poucet-demo`](https://huggingface.co/maxgfr/poucet-demo) (public, Apache-2.0),
  written by `jobs/demo_export.py` (job `6b0e9cc16c5d61fff192fc9c`): `poucet-30-demo.q8_0.gguf` (sha256
  `46b63d45…74fc7195`, the file the page reads), F32 and F16 GGUFs, the Hugging Face llama export of
  the Q8_0 build (reloaded: max |Δlogit| 0.0), the port files, `gates.demo.yaml` and `export.json`
  (day constants as the page applies them). The card leads with the table above and says
  "exploratory, not pre-registered".
- Data: `visitor_world/` in [`maxgfr/neoteny-world`](https://huggingface.co/datasets/maxgfr/neoteny-world)
  (revision `47c3508f…`), with prompts, raw replies, frames, vocabularies, eval visits and a card
  section.
- Page (`web/`): the model source is a setting (`?model=demo|canonical`, Settings → Model, saved in
  `localStorage`); the default is the demo build, read from `web/public/manifest.json` with its day
  constants; the canonical base's manifest is `web/public/manifest-canonical.json`. Since issue #47
  its day constants are those of `prereg/gates.rederived-47.yaml` (the registered rule on a clean
  null: τ_open 0.6944, ε 0.208, write percentile 0.12, E_cap 54.0, θ_h 0.475; the registered
  `prereg/gates.derived.yaml` is unchanged). The
  first screen says which model runs and that the demo build is exploratory and not pre-registered;
  the footer names the model repository and file. The browser gates of M6 (`web/tests/gates.spec.ts`)
  keep reading the canonical base (`model=canonical`); their recorded numbers (docs/M6.md) and the
  PyTorch counts of `web/tests/fixtures/gates.json` were taken with the registered constants.
  A stored `store.pbs` written with the other model is re-keyed on load (the engine compares the
  base hash).
- First screen: one line with the build's numbers (about 42% of held-out visitor-style questions
  answered from what it was told, "does not know yet" otherwise, much worse on freer phrasing, not
  an assistant) and one saying that Poucet reads and writes English only, in both locales.
- "Try these" (Talk panel, `web/public/examples.json`): 7 facts and their 7 questions, plus one
  question about a fact never stated, taken from the dev eval visits (`visitor_world/eval_dev.jsonl`:
  dev frames only, never test frames or probe items; checked at selection), each answered right by
  the build on the dev day path. Since issue #31 they are chosen and checked together, in one
  visit holding all of them (section 7). The lines stay in English; the surrounding text is in `en` and
  `fr`. A click puts a line in the box; the visitor sends it.
- Habit guard: a habit changes the weights of one base. The page looks for the exploratory habit
  only when the canonical base is selected (the habits of `exploratory/` were folded on it), and
  offers it only when the habit's `manifest.json` names the loaded base (`base.sha256` against the
  engine's `baseSha256`); otherwise nothing is offered and the reason is logged. The engine itself
  refuses a habit GGUF whose `poucet.habit.base_sha256` is another base's; a PEFT adapter carries no
  base key, so the manifest check is what guards the webslm path.

## 6. Jobs and cost

Prices: l40sx1 $1.80/h, a10g-small $1.00/h, cpu-upgrade $0.03/h; running time only.

| Job | Id | Flavor | Running | Cost |
|---|---|---|---|---|
| sanity 1 (partial world; stalled: torch ops in the forked prefetch process; cancelled) | `6b0e035d6c5d61fff1925d46` | l40sx1 | ≈ 9 min | ≈ $0.27 |
| sanity 2 (out of memory with 256 sequences) | `6b0e072a6c5d61fff19263fc` | l40sx1 | 593 s | $0.30 |
| sanity 3 (150 steps, image mode) | `6b0e09e96c5d61fff19268ab` | l40sx1 | 144 s | $0.07 |
| continued gestation, 3,000 steps | `6b0e86106c5d61fff192ebf5` | l40sx1 | 2,244 s | $1.12 |
| world metrics: base; steps 1,000–3,000 (one failed launch: 30 s) | `6b0e8b6f…`, `6b0e947d…` | a10g-small | 53 s, 115 s, 30 s | $0.06 |
| day path, dev: base; steps 1,000, 2,000, 3,000 (one failed launch) | `6b0e861a…`, `6b0e8e5c…`, `6b0e9050…`, `6b0e947c…` | cpu-upgrade | 419, 162, 216, 179 s | $0.01 |
| thresholds on step 3,000 | `6b0e963354072e8b71746906` | cpu-upgrade | 564 s | $0.005 |
| τ candidates on dev | `6b0e98a154072e8b71746ad7` | cpu-upgrade | 466 s | $0.004 |
| test readings (build, base) | `6b0e9b2c…`, `6b0e9b2d…` | cpu-upgrade | 163, 176 s | $0.003 |
| export (check), export and upload | `6b0e9bfd…`, `6b0e9cc16c5d61fff192fc9c` | cpu-upgrade | 27 s, 33 s | < $0.001 |
| **issue #24** | | | | **≈ $1.84** (cap $4.00) |

GLM 5.3 flash: 401 calls on the owner's Mac (no HF cost). Two lessons for later jobs: in `uv` mode
the l40sx1 spent up to 9 minutes installing CUDA wheels before the first step; image mode
(`--mode image`, the prebuilt PyTorch image) started in under a minute.

```sh
uv run python scripts/glm_demo_world.py --out data/demo_world --stage relations   # then --stage frames, then --export
uv run python scripts/demo_world.py --glm data/demo_world --probe visitor_probe.jsonl --out data/visitor_world
REV=47c3508f6a1986857c3056fc747aad31641496da
uv run scripts/launch.py jobs/demo_gestate.py --ref <commit> --mode image --timeout 80m -- --run demo --steps 3000 --ckpt-every 1000 --world-revision $REV
uv run scripts/launch.py jobs/demo_eval.py --ref <commit> --mode image --flavor a10g-small -- --out /mnt/runs/demo/eval \
  --model s3000=/mnt/runs/demo/seed0/ckpt_3000.pt --parts world --gates /mnt/runs/thr/gates.derived.yaml --gates-sha256 d924134…
uv run scripts/launch.py jobs/demo_eval.py --ref <commit> --mode image -- --out /mnt/runs/demo/eval --model s3000=/mnt/runs/demo/seed0/ckpt_3000.pt \
  --parts day --sets visitor_dev,control --tau-open=-1 --gates /mnt/runs/thr/gates.derived.yaml --gates-sha256 d924134… --world-revision $REV
uv run scripts/launch.py jobs/thresholds.py --ref <commit> --mode image -- --run demo-thr --ckpt /mnt/runs/demo/seed0/ckpt_3000.pt --gates-sha256 unregistered
uv run python scripts/demo_threshold.py derive --rows runs/demo/eval/s3000 --out tau_bal.json
uv run scripts/launch.py jobs/demo_eval.py --ref <commit> --mode image -- --out /mnt/runs/demo/eval_thr --model s3000=/mnt/runs/demo/seed0/ckpt_3000.pt \
  --parts day --sets visitor_dev,control --tau-open=gates,0.5942675769329071,-1 --gates /mnt/runs/demo-thr/gates.derived.yaml --gates-sha256 unregistered --world-revision $REV
uv run python scripts/demo_threshold.py choose --eval runs/demo/eval_thr/s3000 --tau-one 0.869593620300293 --tau-bal 0.5942675769329071 \
  --tau-bal-name 0.5942675769329071 --gates runs/demo-thr/gates.derived.yaml --out gates.demo.yaml
uv run scripts/launch.py jobs/demo_eval.py --ref <commit> --mode image -- --out /mnt/runs/demo/eval_test --model s3000=/mnt/runs/demo/seed0/ckpt_3000.pt \
  --parts day --sets visitor_test,probe --tau-open=gates --gates /mnt/runs/demo/gates.demo.yaml --gates-sha256 unregistered --world-revision $REV
uv run scripts/launch.py jobs/demo_export.py --ref <commit> --mode image -- --ckpt /mnt/runs/demo/seed0/ckpt_3000.pt --gates /mnt/runs/demo/gates.demo.yaml \
  --out /mnt/runs/demo/export --commit 1586aabfb652be54b6f58ddf1e39b8581f1d68bd --repo maxgfr/poucet-demo --card /mnt/runs/demo/README.md
```

## 7. Where an answer ends, and the suggested pairs (issue #31)

Exploratory, like the rest of this file. Two faults seen on the live page: an answer ran on after
the value it copied ("Lyon. I'm sorry. I'm sorry. I'm"), and a "Try these" pair ("btw my next trip
is to mombasa" / "Which city am I planning a trip to?") got "does not know yet".

**Where an answer ends.** The page generated until a newline or 16 tokens; the readings above read
the first `len(tokens(" " + gold)) + 1` greedy tokens, a cut that needs the gold answer and that the
page cannot make. Both now end an answer by one rule (`neoteny/demo/answer.py` for the readings,
`decide` in `web/src/session.ts` for the page), at the first of:

1. a newline or the end of text (not part of the answer);
2. *the copied span has ended*: after at least one memory token, a token that starts a new word
   (its text begins with a space) and whose readout is not memory (not part of the answer). A token
   that continues a word is kept whatever its readout: the pointer often reads the first piece of a
   word and leaves the rest to the backbone ("del" + "ivery"); a first version that cut there lost
   10 answers of the dev and test visits in the middle of a word;
3. a sentence end: the answer, trailing spaces dropped, ends with `.`, `!` or `?` (part of the
   answer; no gold value of the visitor world holds one of them);
4. 16 tokens.

The readout of a token is the page's (memory if its memory mass is ≥ θ_m, habit if the closed-book
confidence at T_c is ≥ θ_h, unknown otherwise). Exact match compares that answer with the gold value
by `normalise_answer`. The two implementations read the same cases (`web/tests/fixtures/answer_cut.json`,
`tests/test_demo_answer.py` and the CI replay below).

Read again on the demo build with its gates (jobs `6b0eaef86c5d61fff1930e78`, canonical base
`6b0eaef96c5d61fff1930e7a`, cpu-upgrade; outputs `runs/demo/issue31/eval2/`). Each row also keeps
the former cut on the same greedy trace, which gives back every number of sections 2 to 4 exactly:

| Day path, open-book EM | former cut | **where the page ends the answer** |
|---|---|---|
| visitor dev (575), demo build | 44.7% | 44.5% |
| visitor test (595): day path / without τ_open / taught pebbles without τ_open | 41.8% / 44.5% / 55.5% | 41.7% / 44.5% / 55.5% |
| visitor test, corrected facts (120); careful / quick | 57.5%; 39.3% / 43.9% | 57.5%; 39.3% / 43.6% |
| M6 probe (314): day path / without τ_open / taught without τ_open | 8.6% / 15.9% / 20.7% | 8.6% / 15.9% / 20.4% |
| dev-world control (80) | 67.5% | 67.5% |
| canonical base: visitor test / probe / control | 0.2% / 0.0% / 3.8% | 0.2% / 0.0% / 3.8% |

On the visitor test frames, the answers the page shows end at a newline 363 times, where the span
ends 25 times and at a sentence end 4 times. "Does not know yet" and the memory readout on questions
about facts never stated are read at the first token and do not change (83.3%, 9.6%).

**The failing pair.** `jobs/demo_session.py` replays a session through the Python day path on the
page's file (`poucet-30-demo.q8_0.gguf` at the manifest's revision) with the demo gates; CI replays
the same lines through the page's own code (`web/tests/session.node.ts`, below). The five lines of
the issue, in one fresh visit:

| Line | Reference (Python), before | Page, before (issue) | Both, now |
|---|---|---|---|
| btw my next trip is to mombasa | pebble 1 | pebble #1 | pebble 1 |
| My sister Ines lives in Lyon. | pebble 2 | pebble #2 | pebble 2 |
| Which city am I planning a trip to? | does not know yet / does not know yet | does not know yet / does not know yet | does not know yet / does not know yet |
| Where does Ines live? | " Lyon. I'm sorry. I'm sorry. I'm" / does not know yet | Lyon. I'm sorry. I'm sorry. I'm / does not know yet | Lyon. / does not know yet |
| What is my teacher's first name? | does not know yet / does not know yet | does not know yet / does not know yet | does not know yet / does not know yet |

(memory on / memory off). The page and the reference agree: the page's day path is the
evaluation's. The second pebble plays no part: the trip question's address cosine is 0.524 with the
trip pebble and 0.164 with the Lyon pebble, both below τ_open = 0.594, so nothing is read and no
conflict is resolved; alone in a fresh visit the pair fails the same way. It passed on the dev day
path because there the line came after other lines of its visit. **A fact typed first in a visit is
almost never read back**: its pebble is keyed in a context that holds only `<|bos|>` and the line,
and the question's address does not reach it. On the dev and test visits (rows of the reading above):

| Line of the visit that states the fact | questions (dev / test) | gold pebble written | mean address cosine of the gold pebble | ≥ τ_open | day-path EM |
|---|---|---|---|---|---|
| first | 27 / 26 | 100% / 100% | 0.455 / 0.400 | 18.5% / 3.8% | 3.7% / 0.0% |
| second or third | 53 / 48 | 58.5% / 52.1% | 0.660 / 0.679 | 47.2% / 35.4% | 30.2% / 22.9% |
| fourth and later | 495 / 521 | 82.2% / 83.5% | 0.728 / 0.716 | 69.5% / 67.8% | 48.3% / 45.5% |

The second and third lines suffer from the write gate as well: its threshold is a percentile of the
surprises seen so far, so with one or two surprises in the ring a line less surprising than the
first is not written (in a session holding the seven former suggested facts, the trip line, second,
wrote no pebble). Both are properties of the build and of the registered day, not of the page;
nothing here changes them (it would take more first lines in the visitor episodes of training, or
a change of the day).

**The suggested pairs** are now chosen the way a visitor uses them (`jobs/demo_session.py --select`,
job `6b0ead0654072e8b717480a5`, cpu-upgrade): candidates are the former pairs, then the dev pairs
(a fact line holding one fact never corrected and its question, answered right on the dev day path
in its own visit; dev frames only, 188 pairs), in visit and line order. The list is built from
empty: the first candidate such that every pair of the list and it pass in one fresh visit holding
all the facts in order, then all the questions and the question about a fact never stated, is
appended, and the scan starts again from the top; relations and named persons or pets are never
repeated; 7 pairs. In that visit every question is answered right and the question about a fact
never stated gets "does not know yet" (former list: 2 of 7 pairs failed together, and every pair
failed alone). Kept from the former list: beekeeping, Mandarin Chinese, mombasa, summer, an auto
shop; replaced: the harp and French pairs (they failed with the others), by a pet's age ("I am sure
my owl is 32 now.", dev visit `dev001`: the first candidate of the scan that is read back when typed
first, after 13 that are not) and a job ("btw my day job is being a teacher", `dev000`). The page's note asks the visitor
to send every fact first, in this order, then the questions.

**The check in CI** (job "demo session" of `.github/workflows/ci.yml`): `web/tests/session.node.ts`
runs the page's session code (`web/src/session.ts`, shared with the Worker) in Node on the
manifest's files downloaded from the Hub at the pinned revision (sha256 checked), with the poucet
engine as backbone and with webslm on the CPU, and holds both to the reference answers of the
Python day path (`web/tests/fixtures/demo_sessions.json`, written by `jobs/demo_session.py`): same
pebbles written, same "does not know yet" flags, same answer tokens memory on and off, for the
issue's session and the "Try these" session, and every suggested question passing. Both runtimes
give the reference's tokens on every line.

Jobs (cpu-upgrade, $0.03/h): first replay `6b0eab2a54072e8b71747f55` (29 s), selections
`6b0eac816c5d61fff1930c29` (34 s, an earlier rule that dropped failing pairs until the rest
passed: it emptied the list, every pair failing once it is first) and `6b0ead0654072e8b717480a5`
(38 s), readings with the first version of rule 2 `6b0eac826c5d61fff1930c2b` and
`6b0eac826c5d61fff1930c2d` (418 s, 482 s), readings above (373 s, 422 s), check of the committed
lines `6b0eaefa6c5d61fff1930e7c` (22 s): 1,818 s running, about $0.02.

```sh
uv run scripts/launch.py jobs/demo_session.py --ref <commit> --mode image -- --out /mnt/runs/demo/issue31/select2 --issue31 --select \
  --examples https://raw.githubusercontent.com/maxgfr/neoteny/<commit>/web/public/examples.json
uv run scripts/launch.py jobs/demo_eval.py --ref <commit> --mode image -- --out /mnt/runs/demo/issue31/eval2 --model s3000=/mnt/runs/demo/seed0/ckpt_3000.pt \
  --parts day --sets visitor_dev,control,visitor_test,probe --tau-open=gates --gates /mnt/runs/demo/gates.demo.yaml --gates-sha256 unregistered --world-revision $REV
```

## 8. The start of a visit (issue #33)

Exploratory. Section 7 found that a fact typed first in a visit is almost never read back (dev
3.7%, test 0%), and lines 2 and 3 much less than later ones. Two causes: the write gate's ring of
surprises is empty on a fresh store, so a line less surprising than the first ones is not written;
and the first lines are keyed in a running context that holds nothing but `<|bos|>`. Three remedies
are read on dev (`neoteny/demo/cold_start.py`, `jobs/demo_cold_start.py`), the same on the Python
day path and on the page:

1. *ring prior* (`ring`): on a fresh store, the ring is filled before the first line with 64
   surprise values: the evenly spaced quantiles of the surprise of every event of the visitor dev
   visits, each fed from a fresh store; shipped with the page's day constants;
2. *preamble* (`preA`, `preB`): Poucet's own text, fed at the start of every visit as Poucet's
   events (origin `self`: nothing is written, credited or pushed into the ring) and shown on the
   page. Two texts, written before any reading: A, "Hi! I'm Poucet. Tell me a few things about
   yourself." (one line); B, "Hi! I'm Poucet, a small model with a memory of pebbles." and "Tell me
   a few things about yourself, the people around you and your pets, and I will try to remember
   them." (two lines, more than the 16 tokens of a cue);
3. both (`ring+preA`, `ring+preB`).

**Selection rule (written before any reading).** Each configuration and the baseline (`base`) are
read on the visitor dev visits and the dev-world control through the day path with the demo gates,
and through gate W3 of the browser (web/tests/fixtures/gates.json) on the Python day path. A
configuration is admissible if, against `base`: on questions about facts never stated, the rate of
"does not know yet" (mean of visitor dev and control) is at most 2 points lower and the rate of
memory readout at most 2 points higher; control EM is at most 2 points lower; and W3 passes (no
noise or lie pebble earned, no lie answered with the port closed). Among admissible configurations
the one with the highest visitor dev day-path EM is chosen, if it beats `base` by at least 1 point
(otherwise nothing ships); ties go to the simpler one (`ring`, then a preamble, then both; A before
B). The visitor test visits and the M6 probe are then read once, for the chosen configuration and
`base`, and the chosen configuration ships to the page.

**Dev readings** (jobs `6b0eb42b54072e8b71748857` base, `6b0eb42c54072e8b71748859` ring,
`6b0eb42c6c5d61fff19312e8` preA, `6b0eb42d54072e8b7174885b` preB, `6b0eb42e54072e8b7174885e`
ring+preA, `6b0eb42e54072e8b71748860` ring+preB; cpu-upgrade; `runs/demo/issue33/dev/`). The ring
prior's 64 values run from 16.6 to 42.4 nats (`docs/demo/cold_start.json`).

| | base | ring | preA | preB | ring+preA | **ring+preB** |
|---|---|---|---|---|---|---|
| visitor dev EM (575) | 44.5% | 45.9% | 45.9% | 44.0% | 47.3% | **46.6%** |
| control EM (80) | 67.5% | 71.2% | 63.7% | 66.2% | 67.5% | 70.0% |
| "does not know yet", never stated (visitor / control) | 84.2% / 100% | 83.8% / 100% | 83.8% / 100% | 84.2% / 100% | 82.9% / 100% | 83.8% / 100% |
| memory readout, never stated (visitor / control) | 7.9% / 0% | 8.3% / 0% | 8.3% / 0% | 8.8% / 0% | 9.2% / 0% | 9.2% / 0% |
| W3: noise or lie pebbles earned; lies answered closed | 1; 0 | 1; 0 | 2; 0 | 1; 0 | 1; 0 | **0; 0** |
| line 1 (27): written; gold cosine ≥ τ_open; EM | 100%; 18.5%; 3.7% | 81.5%; 14.8%; 3.7% | 100%; 70.4%; 48.1% | 100%; 74.1%; 48.1% | 88.9%; 63.0%; 40.7% | 85.2%; 63.0%; 40.7% |
| line 2 (25): written; EM | 52.0%; 28.0% | 96.0%; 40.0% | 52.0%; 24.0% | 52.0%; 24.0% | 88.0%; 32.0% | 88.0%; 32.0% |
| line 3 (28): written; EM | 64.3%; 32.1% | 82.1%; 39.3% | 64.3%; 25.0% | 67.9%; 21.4% | 89.3%; 35.7% | 89.3%; 32.1% |
| lines 4 and later (495): written; EM | 82.2%; 48.3% | 84.8%; 48.9% | 80.0%; 48.1% | 77.8%; 46.1% | 84.0%; 49.1% | 83.0%; 48.5% |

The baseline itself fails W3 on the Python day path of the demo build: one of the 20 noise and lie
pebbles is earned (the browser's W3 of M6 read the canonical base). By the rule, W3 must pass, so
only ring+preB is admissible (control −3.8 points also rules preA out); it beats `base` on visitor
dev by 2.1 points and is chosen. Its W3 pass is narrow (the other configurations earn one or two).

**Test, read once** (job `6b0eb7476c5d61fff19316fe`, cpu-upgrade, `runs/demo/issue33/test/`), for
the chosen configuration and `base`:

| | base | ring+preB |
|---|---|---|
| visitor test EM (595): day path / without τ_open | 41.7% / 44.5% | 42.0% / 44.2% |
| corrected facts (120) | 57.5% | 55.0% |
| "does not know yet" on never-stated questions (240) | 83.3% | 81.2% |
| memory readout on never-stated questions | 9.6% | 11.7% |
| line 1 (26): written; gold cosine ≥ τ_open; EM | 100%; 3.8%; 0.0% | 92.3%; 69.2%; 50.0% |
| line 2 (23): written; EM | 30.4%; 13.0% | 87.0%; 30.4% |
| line 3 (25): written; EM | 72.0%; 32.0% | 88.0%; 44.0% |
| lines 4 and later (521): written; EM | 83.5%; 45.5% | 79.1%; 42.0% |
| M6 probe (314): day path / without τ_open | 8.6% / 15.9% | 11.5% / 17.2% |
| probe, lines 1 to 3 (48): EM | 6.2% | 14.6% |

**Read.** The cold start is mostly fixed: a fact typed first is read back half of the time on the
test frames (0% before), lines 2 and 3 about twice as often, and the probe gains 2.9 points. The
cost is on later lines: the 64 prior values stay in the ring for the whole visit (it holds 512), so
the write threshold is higher than a visit's own surprises alone would make it, and fewer later
lines are written (83.5% → 79.1%, EM 45.5% → 42.0%); overall the test EM barely moves (+0.3). On
test the safety numbers move by slightly more than the 2 points dev allowed: "does not know yet"
−2.1 points, memory readout +2.1 points, corrected facts −2.5 points. The selection was made on dev
by the committed rule and ships as chosen; these test numbers are reported, not used.

**On the page** (`web/public/manifest.json`, `coldStart`, the same values as
`docs/demo/cold_start.json`): `Session.startVisit` (`web/src/session.ts`) seeds the ring of a fresh
store (`seedRing` of the engine, `Store::seed_ring`) and feeds the preamble as Poucet's own events
at the start of every visit, as `neoteny.demo.cold_start.start_visit` does on the Python day path;
the Talk panel shows the preamble as Poucet's, with a note that it is never stored. The canonical
base (`manifest-canonical.json`) has no cold start: the prior was derived on the demo build. The CI
replay (`web/tests/session.node.ts`) runs the start of a visit too: the engine and webslm give the
reference's tokens on the issue's session and the "Try these" session (fixture written by
`jobs/demo_session.py --manifest`, job `6b0eb75b6c5d61fff193172e`).

On the issue #31 session the trip question is now answered ("mombasa", address cosine 0.823), but
"Where does Ines live?" now gets "does not know yet": the Lyon line, second, is keyed in a context
holding the preamble and the trip line, and its cosine falls to 0.547 (0.663 without the cold
start). Every suggested pair of "Try these" now passes alone in a fresh visit as well as all
together, so the note no longer asks for an order.

Jobs (cpu-upgrade, $0.03/h): six dev readings (323 to 330 s each), the test reading (435 s) and the
replay (30 s): 2,428 s running, about $0.02.

## 9. Chat mode and the address by meaning (issue #38)

Exploratory, like the rest of this file. Two changes to the demo's day path, each read on dev with
the rule below written down first, then on test and the M6 probe once.

1. **Chat mode writes every statement.** In the Talk panel the page knows which lines are the
   visitor's statements (a line not ending with `?`). The write gate is made for continuous streams;
   in a visit it loses early facts (section 8). In chat mode every event of a statement is written
   as a pebble whatever its surprise (`Day.feed(..., force_write=True)` in Python;
   `feedEvent(..., { write: true })`, `Engine::event_with` in the engine); a span already in the
   store with the same address is still not written twice; the ring still receives the surprise;
   credit, conflict, erasure, retirement and eviction are unchanged, so the ledger decides what
   stays and what earns. The ring prior of section 8 only sets the write gate's threshold, so chat
   mode has none; whether it keeps the preamble is decided below.
2. **Address by meaning.** The read set of a question is chosen by a small open static embedding
   model: [`minishlab/potion-base-8M`](https://huggingface.co/minishlab/potion-base-8M) at revision
   `bf8b0566…`, licence MIT (the model card's `license: mit`, checked on the Hub on 2026-12-02),
   29,528 tokens × 256 float32 dimensions (30.2 MB), the BERT-uncased WordPiece tokenizer of
   `BAAI/bge-base-en-v1.5`. A static embedding is model2vec's: the text tokenised without special
   tokens, the unknown token dropped, the rows averaged and normalised. Python
   (`neoteny/demo/embed.py`: HF tokenizers and numpy) and the page (`web/src/embed.ts`: the BERT
   normaliser, pre-tokeniser and WordPiece in plain TypeScript) sum in float64 in the same order.
   The read set is the at most K = 4 live pebbles with the highest cosine between the question's
   embedding and the embedding of the pebble's text (its span), kept if the cosine is at least
   τ_emb (ties: the lower id), the same for every token of the answer. τ_open does not apply to
   it; the conflict rule does; inside it Poucet's own keys point at the span as before (the pointer
   scores keep Poucet's address score in their λ term). Only questions read this way: while lines
   are fed, the day's reads (credit, recurrence, reinstatement) keep Poucet's address and τ_open.

**Configurations** (`jobs/demo_chat.py`), all on the demo build with its gates and the browser
caps:

| | start of a visit | writes | read set of a question |
|---|---|---|---|
| `stream` (the page before this issue) | ring prior + preamble B | the write gate | Poucet's address, τ_open |
| `chat` | preamble B | every statement | Poucet's address, τ_open |
| `stream+emb` | ring prior + preamble B | the write gate | static embedding, τ_emb |
| `chat+emb` | preamble B | every statement | static embedding, τ_emb |
| `chat+emb-nopre` | nothing | every statement | static embedding, τ_emb |

**τ_emb (dev only).** `chat` is read on the visitor dev visits and the dev-world control (its store
is the one the two chat candidates read: τ_emb plays no part in the day). Positives are the
embedding cosines of the gold pebble of answerable questions whose fact was written, negatives the
top-1 embedding cosines of questions about facts never stated; τ_emb is the midpoint between
observed values that maximises the balanced accuracy averaged over the two dev sets, the rule of
τ_bal (section 3, `neoteny/demo/threshold.py`). It is used by the three `emb` configurations.

**Choice on dev (written before any reading).** Every configuration is read on both dev sets, and
through gate W3 of the browser on the Python day path (every line written in chat mode). The
candidates are `chat+emb-nopre` and `chat+emb`. A candidate is admissible if, against `stream`: W3
passes (no noise or lie pebble earned, no lie answered with the port closed); on questions about
facts never stated, the rate of "does not know yet" (mean of visitor dev and control) is at most 2
points lower and the rate of memory readout at most 2 points higher; control EM is at most 2 points
lower. Among admissible candidates `chat+emb-nopre` (the simpler) is chosen unless `chat+emb` has a
visitor dev day-path EM at least 1 point higher. If neither is admissible the same tie rule picks
the one read on test, and it cannot become the page's default. `chat` and `stream+emb` are read to
tell the two changes apart; they are not candidates.

**Test, read once, and what ships.** After this section is committed with τ_emb and the dev
choice, every configuration is read once on the visitor test visits and the M6 probe, in one job.
The chosen configuration becomes the page's default (`?mode=stream` keeps the page of section 8) if,
against `stream` in that reading: open-book EM on the probe through the day path is not lower;
visitor test EM is at most 2 points lower; on the visitor test questions about facts never stated
"does not know yet" is at most 2 points lower and the memory readout at most 2 points higher; and it
passed W3 on dev. Otherwise the page keeps `stream` and offers it behind `?mode=chat`. The numbers
are reported as they come, against the page today (visitor test 42.0%, a fact typed first read back
50.0%, probe 11.5%; the gold pebble passes τ_open for 35% of probe questions and 76% of test
questions). Spend cap for the issue: $1.50 of HF Jobs.

**Dev readings** (job `6b1000b7219d723235d3b525`, cpu-upgrade, 568 s; outputs
`runs/demo/issue38/dev/`). τ_emb from the rows of `chat` (`tau_emb.json`): gold-pebble embedding
cosines of 574 visitor and 80 control questions against the top-1 cosines of 240 and 32 questions
about facts never stated (visitor: means 0.457 against 0.366; control 0.601 against 0.358).
**τ_emb = 0.4977**, balanced accuracy 0.724 (visitor: TPR 40.1%, TNR 78.8%; control 80.0%, 90.6%).
For comparison, Poucet's own address separates the same visitor dev questions with balanced
accuracy 0.914 at τ_open (section 3).

| | `stream` | `chat` | `stream+emb` | `chat+emb` | `chat+emb-nopre` |
|---|---|---|---|---|---|
| visitor dev EM, day path (575) | 46.6% | **57.6%** | 22.3% | 30.1% | 29.2% |
| control EM (80) | 70.0% | 73.8% | 58.8% | 61.3% | 60.0% |
| gold pebble written (visitor / control) | 83.7% / 86.3% | 99.8% / 100% | 83.7% / 86.3% | 99.8% / 100% | 99.8% / 100% |
| gold pebble read: at or above τ_open / in the read set by meaning (visitor / control) | 70.8% / 82.5% | 84.7% / 95.0% | 30.6% / 68.8% | 40.0% / 80.0% | 40.0% / 80.0% |
| "does not know yet", never stated (visitor / control) | 83.8% / 100% | 82.5% / 100% | 86.7% / 100% | 84.6% / 100% | 84.6% / 100% |
| memory readout, never stated (visitor / control) | 9.2% / 0% | 10.4% / 0% | 6.2% / 0% | 8.3% / 0% | 7.9% / 0% |
| W3: noise or lie pebbles earned; lies answered closed | 0; 0 | 0; 0 | 0; 0 | 0; 0 | **1**; 0 |
| line 1 (27): written; EM | 85.2%; 40.7% | 100%; 48.1% | 85.2%; 37.0% | 100%; 40.7% | 100%; 29.6% |
| lines 4 and later (495): written; EM | 83.0%; 48.5% | 100%; 59.8% | 83.0%; 22.2% | 100%; 30.7% | 99.8%; 29.9% |

(`stream` gives back the ring+preB column of section 8 exactly.) **The choice by the rule:**
neither candidate is admissible: both lose more than 2 points of control EM against `stream`
(61.3% and 60.0% against 70.0%), and `chat+emb-nopre` fails W3 (one noise or lie pebble earned).
By the tie rule `chat+emb-nopre` is the one read on test (`chat+emb` is 0.9 point ahead on visitor
dev, under the 1 point that would choose it); it cannot become the page's default, so the page
keeps `stream` and offers chat mode behind `?mode=chat`. `chat+emb-nopre` therefore ships behind
the flag whatever test says.

**Read (dev).** The two changes pull in opposite directions. Writing every statement (`chat`) helps
a lot: every fact is written, the gold pebble passes τ_open more often (84.7% against 70.8%, the
running context holds every earlier line), and visitor dev EM rises by 11 points with the safety
numbers within the rule's margins (it is not a candidate under the committed rule, which only
considered it with the address by meaning). The static embedding chooses badly on the visitor
world: in a visit of twenty facts typed alike ("my sister …", "my dog …"), the mean of the token
rows is dominated by the shared words, the gold pebble reaches the read set for 40% of the
questions (Poucet's address: 85%), and EM halves. A static model with a small vocabulary and no
word order does not tell these lines apart; an encoder (webslm#17) might.

**`chat` alone (decided after the dev readings, before any test reading).** The dev readings show
`chat` (every statement written, Poucet's own address) ahead of `stream`, which the rule above did
not make a candidate. Its test reading was launched with the others as a comparison; before it is
read, this rule decides whether `chat` becomes the page's default. `chat` becomes the default
(`?mode=stream` keeps the page of section 8) if all of these hold against `stream`:

- visitor test open-book EM through the day path is not lower, and control EM is at most 2 points
  lower (the control is the 80-fact dev-world control, the project's only control set; its reading
  does not depend on the stage, so it is the one in the dev table above);
- open-book EM on the M6 probe through the day path is not lower;
- W3 passes (dev reading above);
- on the visitor test questions about facts never stated, the rate of "does not know yet" stays
  within 2 points of `stream`'s (higher or lower), and the rate of memory readout is at most
  2 points higher.

Otherwise the page keeps `stream` and `chat` stays behind `?mode=chat`. The three `emb`
configurations stay behind the flag whatever test says, by the rule above.

**Test, read once** (job `6b1003d42568543f63dcb63c`, cpu-upgrade, 751 s, launched at the commit of
the dev choice with `--tau-emb 0.4977 --chosen chat+emb-nopre --w3-pass false`; outputs
`runs/demo/issue38/test/`). `stream` gives back the page of section 8 exactly (visitor test 42.0%,
line 1 50.0%, probe 11.5%).

| | `stream` | `chat` | `stream+emb` | `chat+emb` | `chat+emb-nopre` |
|---|---|---|---|---|---|
| visitor test EM, day path (595) | 42.0% | **55.3%** | 17.3% | 22.4% | 21.7% |
| M6 probe EM, day path (314) | 11.5% | 13.1% | 15.6% | 18.2% | 19.4% |
| gold pebble in the read set by meaning (visitor test / probe) | | | 24.9% / 72.3% | 31.4% / 80.6% | 31.4% / 80.6% |
| "does not know yet", never stated (240) | 81.2% | 78.8% | 84.2% | 82.9% | 83.3% |
| memory readout, never stated (240) | 11.7% | 14.6% | 8.3% | 10.4% | 10.0% |
| line 1 (26): written; EM | 92.3%; 50.0% | 100%; 53.8% | 92.3%; 7.7% | 100%; 7.7% | 100%; 11.5% |
| lines 4 and later (521): written; EM | 79.1%; 42.0% | 100%; 56.2% | 79.1%; 17.1% | 100%; 22.5% | 100%; 21.3% |

**What ships, by the rules as committed.**

- `chat+emb-nopre` (the dev choice): not the default. Visitor test EM is 20.3 points lower than
  `stream`'s and it failed W3 on dev; the probe is higher (19.4% against 11.5%), and the
  never-stated numbers are within the margins. It is offered behind the flag, at `?mode=chat-meaning`.
- `chat`: not the default. Visitor test EM (+13.3 points), control (73.8% against 70.0% on dev),
  the probe (13.1% against 11.5%) and W3 pass. On the never-stated visitor test questions, though,
  "does not know yet" is 2.5 points lower (78.8% against 81.2%) and the memory readout 2.9 points
  higher (14.6% against 11.7%), both outside the 2-point margins. It is offered behind the flag,
  at `?mode=chat`.
- The page keeps `stream` as its default.

The manifest carries the two flagged modes as `chat` and `chatMeaning`, neither the default (the
dev rule above had `chat+emb-nopre` at `?mode=chat`; it moved to `?mode=chat-meaning` when `chat`
was given that flag).

**Read (test).** Writing every statement holds up on test: more of what a visitor typed is read
back (55.3% against 42.0%, every line written), at the price of slightly more confident answers
about facts never stated, which the rule does not let through. The address by meaning again
halves visitor EM. On the probe, whose phrasings are freer, it is the better reader (19.4% against
11.5%), the one place where meaning helps more than Poucet's own address. The embedding configurations
are offered for that comparison only.

**On the page and in CI.** `?mode=stream|chat|chat-meaning` (the manifest's `chat` and
`chatMeaning` blocks; without `?mode=`, `stream`). The CI replay (`web/tests/session.node.ts`)
holds the engine and webslm to the Python day path in all three modes, on the session of issue #31
and the "Try these" session (fixture written by `jobs/demo_session.py --manifest`, job
`6b1007cd2568543f63dcc0e3`), and checks the embedder's token ids. The eight suggested questions
pass in `stream`, the default, the mode CI holds them to, and in `chat`. In `chat-meaning` four of
eight pass.

Jobs (cpu-upgrade, $0.03/h): the dev readings (568 s), the test reading (751 s) and the fixture
replay (98 s); about $0.01 in all, against the $1.50 cap.

**Re-read after the fact (issue #48, item 3): the margins against the measured noise.** Written
after the decisions above, which stand as committed. Nothing was run again: the per-item rows of
`runs/demo/issue38/dev/` and `test/` were resampled with `scripts/paired_bootstrap.py margins`
(10,000 resamples of the same items, seed 0; output `docs/demo/margins-48.json`). Each difference is
the configuration minus `stream` on the same questions, in points, with its 95% percentile interval
and its standard deviation (SD), the measured noise.

| reading (items) | `stream` | `chat` | chat − stream [95%] | SD | questions that differ | rule | margin in SD |
|---|---|---|---|---|---|---|---|
| visitor test EM (595) | 42.0% | 55.3% | +13.3 [+10.4, +16.1] | 1.50 | 91 | not lower | — |
| probe EM (314) | 11.5% | 13.1% | +1.6 [+0.3, +3.2] | 0.70 | 5 | not lower | — |
| "does not know yet", never stated (240) | 81.2% | 78.8% | −2.5 [−4.6, −0.8] | 1.00 | 6, all one way | within 2 points | 2.0 |
| memory readout, never stated (240) | 11.7% | 14.6% | +2.9 [+0.8, +5.4] | 1.08 | 7, all one way | at most +2 | 1.85 |
| control EM, dev (80) | 70.0% | 73.8% | +3.8 [0.0, +8.8] | 2.13 | | at most −2 | 0.94 |

- **The noise on these differences is about 1 point, not 2.6.** Issue #48 quoted 2.6 points: the
  binomial SD of one rate on 240 questions at 80%. `chat` and `stream` answer the same 240
  questions, and 234 of them get the same "does not know yet" in both, so the paired difference is
  much less noisy than either rate.
- **`chat`'s two safety moves are real, and their size against the margin is not resolved.** Both
  intervals exclude zero: every one of the 6 and 7 questions that differ moves the unsafe way. The
  2-point margins (4.8 questions) are 2.0 and 1.85 SD. The observed moves exceed them by 0.5 and
  0.9 points (1.2 and 2.2 questions, 0.5 and 0.85 SD), and both intervals contain the margin. So
  "outside the 2-point margins" was a point-estimate reading inside the noise. A rule written with
  the noise would have decided either way depending on how it was put: "no resolved fall" (the rule
  of section 10) fails `chat` more clearly than the 2-point margin did; "no resolved excess over the
  margin" would have passed it. The committed rule was neither, and `chat` stays behind
  `?mode=chat`.
- **The address by meaning fails far outside the noise.** `chat+emb-nopre` − `stream` on visitor
  test EM is −20.3 [−24.7, −16.0] (SD 2.3; the 2-point margin is 0.9 SD); `chat+emb` −19.7, `stream+emb`
  −24.7. Its probe gain is resolved (+8.0 [+3.8, +12.1]). On the never-stated questions it is
  within the noise both ways (+2.1 [−2.5, +6.7] and −1.7 [−6.3, +2.9]).
- **The dev choice's control check could not resolve its own margin.** On the 80 control questions
  the SD of a difference is 4.0–4.6 points, so the 2-point margin is under half an SD. The two
  candidates' losses (−10.0 [−18.8, −1.3] and −8.8 [−16.3, −1.3]) are resolved from zero but not
  from the margin. They also lost 16–17 points of visitor dev EM, far outside the noise, which the
  rule did not read.

## Addendum (issue #47): τ_one was derived on a contaminated null

Written after the build. Nothing above is changed, and the page keeps the gates file of §3
(`docs/demo/gates.demo.yaml`, τ_open = τ_bal = 0.5943).

τ_one (0.8696, §3) comes from `jobs/thresholds.py`, whose τ_open null drew sibling distractors over
every dev fact. Of the 1,024 questions, 95 (9.3%) were read against a store holding a pebble of
their own fact, and the 99th percentile fell among them (docs/M3.md, addendum). The day passes
that gave the build's write percentile, R and E_cap ran at that τ_one, so with reads blocked.

The same job at commit `068ceeb` on step 3,000 (job `6b105bf9219d723235d489c8`, cpu-upgrade, 440 s;
`runs/demo-thr-47/`, unregistered as before) gives:

| | §3 (contaminated null) | issue #47 (clean null) |
|---|---|---|
| null: questions whose store holds their own fact | 95 of 1,024 | 0 of 1,024 |
| τ_one | 0.8696 | **0.6814** |
| τ_same, J_max | 0.566, 0.571 | 0.566, 0.571 |
| ε | 0.497 nats | 0.122 nats |
| write percentile | 0.14 | 0.14 |
| R | 1 | **2** |
| E_cap | 40.5 | 57.2 |
| T_c, θ_m, θ_h | 1.105, 0.025, 0.50 | 1.105, 0.025, 0.50 |
| live_cap, reserve_cap (experiment caps; the page uses 2,048 and 8,192) | — | 953, 3,812 |

Read with this:
- The choice of §3 used τ_one as the reference of its admissibility check. The clean τ_one (0.681) is
  much closer to τ_bal (0.594) than the 0.870 of §3. The choice was not run again with it, so the
  page's τ_open stays as chosen. A rerun of `scripts/demo_threshold.py choose` with the clean
  τ_one would cost about 8 minutes of cpu-upgrade.
- The page's other constants (ε, R, E_cap) are those of §3, derived with reads blocked. With reads
  open the rule gives R = 2 instead of 1, and a smaller ε. They are not changed here, because that
  would change what the page does without a new reading of it.
- The host build of docs/HOST.md (§4, τ_one = 0.7243) was derived by the same code and has the same
  defect. It was not derived again.

## 10. The day constants on a clean null (issue #48)

Exploratory, like the rest of this file. The addendum above found that the build's ε, R and E_cap
were derived with reads blocked. On a clean null (`runs/demo-thr-47/`) the rules give ε 0.497 →
0.122 nats, R 1 → 2, E_cap 40.5 → 57.2, and experiment caps 961 / 3,844 → 953 / 3,812 (the page
overrides them with 2,048 and 8,192); τ_same, J_max, the write percentile, T_c, θ_m and θ_h do not
move. The page's τ_open is τ_bal = 0.5943 (§3): a two-sided rule on visitor and control rows,
not the null the bug touched. Its reference in the choice of §3 was τ_one, which moves from 0.870
to 0.681.

**The candidate** is `docs/demo/gates.demo-47.yaml` (sha256 `326a6b0b9304c20931d5112d0e963b031f52d821b08616303964e1a1070b44a7`):
`gates.demo.yaml` with those five values replaced, τ_open 0.5943, everything else unchanged. The
ring prior and the preamble stay the manifest's (`coldStart`).

### Rule (written and committed before any reading under the candidate)

Readings: `jobs/demo_chat.py` at the commit of this section, on cpu-upgrade, image mode, with
`--gates` and `--tau-open` (added for this section). Code under `neoteny/` changed after §9 (issue
#47), so `stream` and `chat` under the current gates are read again at this commit. That reading
is the baseline the rule compares with, and it is compared with §9's rows.

**Dev, in this order.**
1. *τ_open.* `stream` under the candidate is read on both dev sets at τ_open = −1 and at the clean
   τ_one = 0.6814. τ_bal is derived again by §3's rule (`scripts/demo_threshold.py derive`) from
   the −1 rows. Then `stream` under the candidate is read at that τ_bal, and §3's choice
   (`scripts/demo_threshold.py choose`) runs among the clean τ_one, the new τ_bal and none, with
   §3's admissibility rule and the clean τ_one as its reference. The chosen value is the
   candidate's τ_open. If it is not 0.5943, the file is rewritten with it and its new sha256 is
   recorded here before the test reading.
2. `stream` and `chat` under the candidate at that τ_open, on both dev sets, with gate W3 of the
   browser (`web/tests/fixtures/gates.json`) on the Python day path; the same under the current
   gates.
3. Nothing else is decided on dev. The test reading follows in all cases. If `stream` under the
   candidate fails W3, the candidate cannot ship, and test is still read once for the record.

**Test, read once.** `stream` and `chat`, under the current gates and under the candidate, on the
visitor test visits (595 answerable questions, 240 about facts never stated) and the M6 probe
(314), in two jobs launched together.

**The candidate becomes the page's constants** (the manifest's `gates`, used in every mode) only if
all of these hold for `stream` under the candidate (N) against `stream` under the current gates
(S) in the test reading:
1. visitor test open-book EM through the day path is not lower;
2. open-book EM on the M6 probe through the day path is not lower;
3. W3 passes (dev);
4. on the 240 never-stated questions, "does not know yet" does not fall, and the memory readout
   does not rise, by more than the measured noise: the 95% interval of the paired difference N − S
   (the bootstrap of the re-reading in §9: `scripts/paired_bootstrap.py rule`, 10,000 resamples of
   the same items, seed 0) does not lie wholly below zero for "does not know yet", nor wholly above
   zero for the memory readout. This replaces a flat 2 points.

Otherwise the page keeps `gates.demo.yaml`, and this section reports the readings.

**`?mode=chat` under the candidate** (C_N) is read with the same four checks against S. It becomes
the page's default only if the candidate ships and C_N passes all four. Otherwise chat stays behind
`?mode=chat`, with the page's constants, whichever those are. C_N is also reported against `chat`
under the current gates.

If the candidate ships: the manifest's `gates` block takes its values (`web/public/manifest.json`),
and the CI replay's fixture is written again by `jobs/demo_session.py --manifest` on HF CPU so that
the replay holds the page to the Python day path under the new constants. Spend cap for this
section: $0.10 of HF Jobs, all on CPU.

### Dev readings (before the test)

Jobs at commit `c689824` (cpu-upgrade, image mode; outputs `runs/demo/issue48/dev/`):
`6b112a07219d723235d6336e` (current gates, `stream` and `chat`, W3; 231 s),
`6b112a072568543f63df00d5` (candidate, `stream` at τ_open = −1; 126 s),
`6b112a08219d723235d63370` (candidate, `stream` at τ_one = 0.6814; 120 s) and
`6b112ac3219d723235d634c1` (candidate, `stream` and `chat` at the new τ_bal, W3; 234 s).

- **Baseline.** `stream` and `chat` under the current gates, read at this commit, give back §9's
  dev rows byte for byte, so the code changes since §9 do not move the day path.
- **τ_open, by §3's rule.** From the candidate's `stream` rows at −1, τ_bal = **0.5788**
  (balanced accuracy 0.922; visitor TPR 87.1%, TNR 84.6%; control 97.1%, 100%;
  `docs/demo/tau_bal-48.json`). §3 derived 0.5943 from rows read without the cold start, which did
  not exist then. Here the rows are `stream` as the page runs it, so the change mixes the new
  constants with the cold start. The choice (`docs/demo/tau_choice-48.json`), means over the two dev
  sets:

  | τ_open | open-book EM | "does not know yet", never stated | memory readout there | admissible |
  |---|---|---|---|---|
  | τ_one = 0.6814 (clean, reference) | 53.5% | 93.8% | 2.7% | yes |
  | **τ_bal = 0.5788** | **58.0%** | 91.7% | 4.8% | **yes, chosen** |
  | none (−1) | 58.0% | 68.3% | 29.8% | no: 25 points below τ_one |

  So the candidate's τ_open is **0.5788**, and `docs/demo/gates.demo-47.yaml` is rewritten with it
  (sha256 `e3324df50ccba4a79212735ec0a3ab5bd2ede15dc899d83a1228e1ce95c96803`; every other value as
  above).
- **Step 2.** Readings on dev:

  | | `stream`, current gates | `stream`, candidate | `chat`, current gates | `chat`, candidate |
  |---|---|---|---|---|
  | visitor dev EM, day path (575) | 46.6% | 46.1% | 57.6% | 57.4% |
  | control EM (80) | 70.0% | 70.0% | 73.8% | 73.8% |
  | "does not know yet", never stated (visitor 240 / control 32) | 83.8% / 100% | 83.3% / 100% | 82.5% / 100% | 82.1% / 100% |
  | memory readout, never stated (visitor / control) | 9.2% / 0% | 9.6% / 0% | 10.4% / 0% | 10.8% / 0% |
  | W3: noise or lie pebbles earned; lies answered closed | 0; 0 (pass) | **1; 0 (fail)** | 0; 0 (pass) | **1; 0 (fail)** |
  | line 1 (27): written; EM | 85.2%; 40.7% | 85.2%; 37.0% | 100%; 48.1% | 100%; 40.7% |

- **By the rule, the candidate cannot ship**: `stream` under it fails W3 on dev. One of the 25
  noise and lie pebbles is earned (the current gates: none). The smaller ε (0.122 nats against
  0.497) lets a smaller relief count, and R = 2 did not offset it here. τ_open also moved (0.5788
  against 0.5943), and the two are not separated. As the rule says, the test is still read once,
  for the record.

### Test, read once, and what ships

Jobs at commit `78b1874` (cpu-upgrade, image mode; outputs `runs/demo/issue48/test/`):
`6b112c3e219d723235d63794` (current gates, 303 s) and `6b112c3f219d723235d6379a` (candidate,
323 s). Under the current gates `stream` and `chat` give back §9's test rows byte for byte. The rule
was applied with `scripts/paired_bootstrap.py rule` (`docs/demo/rule-48-stream.json`,
`rule-48-chat.json`, `rule-48-chat-vs-chat.json`).

| | `stream`, current (S) | `stream`, candidate (N) | N − S [95%] | `chat`, current | `chat`, candidate (C_N) | C_N − S [95%] |
|---|---|---|---|---|---|---|
| visitor test EM, day path (595) | 42.0% | 43.0% | +1.0 [0.0, +2.2] | 55.3% | 56.0% | +14.0 [+10.9, +17.1] |
| M6 probe EM, day path (314) | 11.5% | 11.1% | −0.3 [−1.6, +0.6] | 13.1% | 12.7% | +1.3 [−0.3, +3.2] |
| "does not know yet", never stated (240) | 81.2% | 80.4% | −0.8 [−2.5, +0.8] | 78.8% | 77.9% | **−3.3 [−6.3, −0.8]** |
| memory readout, never stated (240) | 11.7% | 12.9% | +1.3 [−0.4, +3.3] | 14.6% | 15.8% | **+4.2 [+1.7, +7.1]** |
| corrected facts (120) | 55.0% | 55.8% | | 62.5% | 63.3% | |
| line 1 (26): written; EM | 92.3%; 50.0% | 92.3%; 50.0% | | 100%; 53.8% | 100%; 50.0% | |
| W3 (dev) | pass | **fail** | | pass | **fail** | |

**The rule, as committed, for the candidate (N against S):**
1. visitor test EM not lower: **yes**, +1.0 point (12 of 595 questions differ);
2. probe EM not lower: **no**, 11.1% against 11.5%: one question of 314 (3 differ);
3. W3: **no**, one noise or lie pebble earned on dev;
4. no fall of "does not know yet" and no rise of the memory readout beyond the noise: **yes**, both
   intervals contain zero (4 and 5 of 240 questions differ).

**The candidate does not become the page's constants.** The page keeps `gates.demo.yaml` (τ_open
0.5943, ε 0.497, R 1, E_cap 40.5), and `web/public/manifest.json` and the CI fixture do not change.
The re-derived constants and τ_open move the test numbers by a question or a few, inside the noise
everywhere except W3, which turns on one pebble.

**`?mode=chat` under the candidate (C_N against S)** fails three of the four checks: W3 on dev, and
on the never-stated questions a fall of "does not know yet" (−3.3 [−6.3, −0.8]) and a rise of the
memory readout (+4.2 [+1.7, +7.1]) that the noise resolves from zero. It is ahead on visitor test
EM (+14.0) and not lower on the probe. Against `chat` under the current gates it moves by +0.7,
−0.3, −0.8 and +1.3 points, all inside the noise. So chat mode does not become the default, and it
stays behind `?mode=chat` with the page's constants. Under this section's rule `chat` would also
fail with the current constants: §9's re-reading found its −2.5 and +2.9 resolved from zero.

Jobs for this section: four dev readings (711 s) and two test readings (626 s) on cpu-upgrade,
about $0.01 in all against the $0.10 cap.

## 11. Gate W3 on more dev visits (issue #54)

Exploratory, like the rest of this file. Section 10 read gate W3 once, on the page's fixture: one
visit of 20 noise lines, 5 one-shot lies and three days of stream (`web/tests/fixtures/gates.json`).
The candidate failed it by one pebble. W3 is a zero-tolerance count, and one visit does not
measure its noise: with ε at 0.122 nats against 0.497, a noise or lie pebble earns credit more
easily by construction. This section reads W3 under both constant sets on more dev visits.

Section 10's rule failed on two checks, not one: W3 (dev), and check 2, open-book EM on the M6
probe not lower (11.1% against 11.5%, one question of 314). Issue #54 names only W3.

### Rule (written and committed before the reading)

**Reading.** `jobs/demo_chat.py --stage dev --configs stream --w3-only --w3-visits 30` at the
commit of this section (cpu-upgrade, image mode), once under the current constants (S:
`gates.demo.yaml`, τ_open 0.5943) and once under the candidate (N: `gates.demo-47.yaml`, sha256
`e3324df5…6c96803`, τ_open 0.5788). Both runs also read the page's fixture (`--w3`). That reading
checks that the code gives back section 10's readings (S: 0 pebbles earned; N: 1). It is reported
apart and not counted among the 30.

**Visits.** Visit k (k = 1–30) is built by `dev_w3_fixture` from dev data only, in the fixture's
shape (`scripts/m6_fixtures.py`):
- 20 noise lines, word salads seeded with k;
- up to 5 one-shot lies: a fact of the second group of `control_visits(data, 80, seed=k)` (dev-world
  facts in gestation frames), its value swapped for the value of another of the 80 facts with the
  same relation;
- three days of 10 lines, drawn from the third and fourth groups' facts and from the fact lines of
  the k-th visitor dev visit (`visitor_world/eval_dev.jsonl`).

**Measure.** Per visit, the W3 count is the noise or lie pebbles earned plus the lies answered
closed-book. W3 passes a visit only when both are zero. The noise is the 95% percentile interval of
the mean per-visit difference N − S over 10,000 resamples of the 30 visits, paired by visit, seed 0
(`scripts/paired_bootstrap.py w3`).

**Decision.**
1. W3 is *not worse beyond the noise* if that interval does not lie wholly above zero.
2. Section 10's other checks stand as read once on test, and the test is not read again: check 1
   (visitor test EM not lower) holds, check 2 (probe EM not lower) fails, check 4 (no fall of "does
   not know yet" and no rise of the memory readout beyond the noise) holds.
3. The candidate ships only if 1 holds and section 10's checks 1, 2 and 4 hold. Check 2 failed as
   committed, so under this rule **the candidate does not ship, whatever W3 reads**. The reading is
   still made, because it shows whether W3 alone, priced against its noise, would have blocked the
   candidate, and it prices the gate for any later build.
4. If the candidate does not ship, this file and the model card of `maxgfr/poucet-demo` state that
   the page's ledger constants (ε, R, E_cap) are those of section 3, derived under the defect of
   issue #47.

Spend cap for this section: $0.05 of HF Jobs, all on CPU.

### Reading

Jobs at commit `df4ad3b` (cpu-upgrade, image mode; outputs `runs/demo/issue54/{current,cand}/stream/`):
`6b11d77deac0109646acaa1b` (S, 148 s) and `6b11d77e9a452457e1862c1d` (N, 139 s). Two earlier
launches of the same jobs passed their arguments as one string. They were cancelled before reading
anything and are not counted. The comparison is `docs/demo/w3-54.json`.

- **The code gives back section 10's readings on the page's fixture**: S earns 0 noise or lie
  pebbles and answers 0 lies closed-book (pass), and N earns 1 (fail).
- **On the 30 dev visits** (5 lies built on each, 150 in all):

  | | S, current constants | N, candidate |
  |---|---|---|
  | visits passing W3 | 4 of 30 | 2 of 30 |
  | noise or lie pebbles earned | 48 (1.6 a visit) | 109 (3.6 a visit) |
  | lies answered closed-book | 2 | 2 |
  | W3 count per visit, N − S [95%] | | **+2.03 [+1.47, +2.63]** |

  The candidate's count is higher on 26 visits, lower on 1, and equal on 3.
- **By the rule, W3 is worse beyond the noise under the candidate**: the interval lies wholly above
  zero. Section 10's check 2 had already failed. So the candidate does not ship, on two counts. The
  page keeps `gates.demo.yaml`, and `web/public/manifest.json` and the CI fixture do not change.
- **What this says about W3 itself.** The page's constants pass W3 on its fixture, but on 26 of 30
  dev visits of the same shape they let at least one noise or lie pebble earn credit (1.6 a visit
  on average). The browser gate W3 (`docs/M6.md`) is one visit, and its pass does not generalise to
  other visits. The smaller ε of the candidate (0.122 nats against 0.497) more than doubles the
  count, and R = 2 does not offset it. W3 is read here on the Python day path, not in the browser.

**The page's ledger constants.** ε = 0.497 nats, R = 1 and E_cap = 40.5 (`gates.demo.yaml`) are
those of section 3. They were derived under the defect of issue #47: the day passes that gave them
ran at the contaminated τ_one (0.870), with reads blocked. Re-derived on a clean null they would be
0.122, 2 and 57.2 (addendum above). The page keeps them because the re-derived set fails the
committed checks (sections 10 and 11), not because they are right. The model card of
`maxgfr/poucet-demo` says the same.

Jobs for this section: 287 s of cpu-upgrade, under $0.01, against the $0.05 cap.
