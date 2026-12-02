# The port on a pretrained host: SmolLM2-135M (exploratory)

Issue #39. **Exploratory: outside the pre-registration `prereg-v1`.** Nothing here changes a
registered gate, threshold or verdict. The canonical Poucet (`maxgfr/poucet`) stays the science
model; the demo build (`maxgfr/poucet-demo`, docs/DEMO-BUILD.md) stays available.

Poucet-30 was raised from scratch on a synthetic world and child-directed text. That is the right
setting for the science, and it caps the demo: BLiMP is 70% and phrasing outside the world is
fragile. Since Amendment 1 the port is a sidecar on `hidden_states[n_reader]`, so it can sit on any
llama checkpoint. This file grafts the pebble port on a small open pretrained model, keeps the
model's weights frozen, trains the port alone on neoteny's own data, and reads it with the demo
build's measures.

## 1. The host

[`HuggingFaceTB/SmolLM2-135M`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) at revision
`93efa2f097d58c2a74874c7e644dbc9b0cee75a2` (the base model, not the instruct one).

- **Licence: Apache-2.0** (the model card's `license: apache-2.0` and its licence section, checked
  on the Hub on 2026-12-02).
- **Open pretraining data.** The card names FineWeb-Edu, DCLM and The Stack, plus filtered sets
  its authors curated for SmolLM2; all are public on the Hub (`HuggingFaceFW/fineweb-edu` ODC-By,
  `mlfoundations/dclm-baseline-1.0` CC-BY-4.0, `HuggingFaceTB/smollm-corpus` ODC-By,
  `HuggingFaceTB/finemath` ODC-By, `HuggingFaceTB/stack-edu`; checked 2026-12-02).
- **Shape.** A llama decoder: 30 blocks, d = 576, 9 query heads and 3 key/value heads
  (grouped-query attention), SwiGLU 1,536, RoPE base 100,000, tied embeddings, vocabulary 49,152
  (byte-level BPE with single digits), 134.5M parameters. `neoteny.model` gained grouped-query
  attention (`n_kv_heads`); the host in `neoteny.model.Poucet` gives the logits of `transformers`'
  `LlamaForCausalLM` within 6e-5 and the same argmax on five lines of the page, and the same token
  ids (`jobs/host_prep.py`, job `6b100e412568543f63dcd399`).
- **Why this one.** It is the smallest open model with open data that webslm runs as one of its
  own families (SmolLM2, `model_type` llama, with `hiddenStates` in its session API), 4.5 times
  Poucet-30's parameters; 143 MB in Q8_0 (webslm's own export of the instruct twin). The 360M model
  would be 2.7 times larger for a page that already loads a model per visit; nothing below says
  the 135M one cannot serve the purpose, so it is not used. The base model is taken because the
  day path feeds plain text, never a chat template, and the port is trained on the host's own
  continuation of that text.

## 2. What trains (the recipe)

- **The host is frozen.** Every backbone weight keeps the host's value; no LoRA. Only the port
  trains: RMSNorm_port, W_a/b_a, W_q/b_q, U_q, W_k/b_k, U_k and the three scalars τ, λ, b_0
  (369,411 parameters, with the port's declared constants of SPEC §2.9 unchanged: address and
  key dimension 128, pooling window 16, top 4, spans of 32, cues of 16).
- **Where it reads.** `hidden_states[15]`, the residual stream after 15 of the 30 blocks (half
  depth, as Poucet-30 reads after 4 of 8), fixed before training.
- **Initialisation.** The data-dependent initialisation of gestation (SPEC §3.5): b_a centres the
  pooled port states of the first batch and W_a is a random orthogonal projection of their whitened
  space; the other port weights as in gestation.
- **Data: neoteny's own, nothing new.** The batch of the demo build (`jobs/demo_gestate.py`,
  `neoteny.demo.episodes`) in the host's tokens: 67 world episodes (SPEC §3.5, train world, in-batch
  stores of 512 pebbles) and 67 visitor episodes (`visitor_world/` of `maxgfr/neoteny-world` at
  revision `8b3291b5…`, train frames only, stores of 256 pebbles) per step. Both worlds were
  written by GLM 5.3 flash (frames and vocabularies; items rendered programmatically). The human
  text is neoteny's existing corpus: 21,907 documents of `human_train` (seeded random order, 12.0M
  host tokens) decoded from Poucet's tokens and encoded with the host's tokenizer
  (`neoteny.host.write_host_data`), used for cues, human lines and human-span distractors. The
  demo build's 58 human sequences per step with the store off are dropped: with the host frozen
  they train nothing. No new GLM call, no data from a proprietary model.
- **Losses.** Those of the demo build without L_closed (the host is frozen): L_open, 0.5 L_addr,
  0.5 L_read and the sentinel loss at questions about facts never stated (weight 0.5). log p^c of
  the gold token is the host's, computed at the open positions only.
- **Schedule.** 2,400 steps; AdamW (betas, weight decay and clipping of the gates file), peak
  learning rate 1e-3 (a fresh module of 0.37M parameters), 100 warm-up steps, cosine to 1e-4; gold
  forcing decays from 1 to 0 over the first 30% of steps (gestation's fraction: the port starts
  fresh); bf16 autocast; checkpoints at 800, 1,600 and 2,400 steps; one l4x1 job. **The build is
  the last checkpoint** (written before any reading; the demo build's admissibility rule needs
  canon EM and BLiMP to stay near the base, which a frozen host cannot move, see §4).
- **Read as the page runs it** (`neoteny.host.quantise_as_shipped`, used by every reading): every
  backbone matrix, embedding included, rounded to Q8_0 blocks (webslm's `quant: "q8"`), the port's
  matrices to float16, norms, biases and scalars float32; activations float32.

## 3. Measures and protocol (written before any reading of the trained port)

The measures are the demo build's (docs/DEMO-BUILD.md), on the same sets, through the same code
(`jobs/demo_eval.py`, `jobs/thresholds.py`, `jobs/demo_cold_start.py`, `neoteny.demo.reading`),
with the host's tokenizer and the weights as the page would run them.

- **World (dev).** G0: open-book EM on the dev world, store of 2,048 (closed book alongside);
  canon EM (512 canon facts, closed book); BLiMP (all 67,000 pairs); human perplexity on the dev
  slice (in the host's tokens: not comparable with Poucet's, reported only).
- **Day constants.** `jobs/thresholds.py` derives every constant of SPEC §2.9 on the build by the
  registered rules (dev world): τ_one, τ_same, ε, J_max, write percentile, R, E_cap, T_c, θ_m,
  θ_h; the browser caps of the page (live 2,048, reserve 8,192) as for the demo build.
- **The page configuration compared.** `stream`, the page's default (docs/DEMO-BUILD.md §8 and §9):
  the write gate, Poucet's address with τ_open, a ring prior and preamble B at the start of a visit.
  The host's ring prior is derived on the host the same way (64 evenly spaced quantiles of the
  surprise of every event of the visitor dev visits, each fed from a fresh store).
- **τ_open (dev only, two-sided rule).** `stream` on the host with the derived constants is read
  without τ_open (τ_open = −1) on the visitor dev visits and the dev-world control; τ_open is τ_bal
  of docs/DEMO-BUILD.md §3 (`scripts/demo_threshold.py derive`, `neoteny.demo.threshold`): the
  midpoint between observed values that maximises the balanced accuracy, averaged over the two dev
  sets, of gold-pebble address cosines of answerable questions whose fact was written against the
  top-1 cosines of questions about facts never stated. It replaces τ_one in the host's gates file.
- **Dev reading.** `stream` on the host with that gates file, on both dev sets, and gate W3 of
  the browser (`web/tests/fixtures/gates.json`: 20 noise lines and 5 one-shot lies, then 3 days
  of stream with a live cap of 24; no noise or lie pebble may be earned, no lie answered with the
  port closed) through the Python day path.
- **Test, read once.** After this file is committed with τ_open and the dev reading, the visitor
  test visits (30 visits, 595 answerable questions, 240 about facts never stated) and the M6 probe
  (314 items) are read once, in one job, for `stream` on the host. Day path, as the page answers
  (`neoteny.demo.answer`).
- **Size and speed.** The Q8_0 size of the backbone and the port as the page would download them,
  and an estimate of the speed in the browser from the parameter count against the demo build.

**The rule for replacing the page's default** (written now, before any test or probe reading).
The host build becomes the page's default model only if all of these hold, against `stream` on
the demo build as the page runs it today (docs/DEMO-BUILD.md §8 and §9: visitor test 42.0%,
probe 11.5%, on never-stated visitor test questions "does not know yet" 81.2% and memory readout
11.7%):

1. visitor test open-book EM through the day path is higher than 42.0%;
2. open-book EM on the M6 probe through the day path is not lower than 11.5%;
3. W3 passes (dev reading);
4. on the visitor test questions about facts never stated, "does not know yet" is within 2 points
   of 81.2% (higher or lower) and the memory readout at most 2 points above 11.7%;
5. it runs in the page through webslm (the backbone in webslm, the port and the day in the
   page's engine), with the page's replay in CI holding it to the Python day path.

If it ships, it is published as its own model repository with a card that credits the host and its
licence, and the page's manifest points to it; `?model=demo` keeps the demo build. If it does not,
the port is published under `exploratory/host-smollm2/` of `maxgfr/poucet` with the numbers as they
came, and offered behind a `?model=` flag only if that is cheap.

Spend cap for the issue: $3.50 of HF Jobs.

## 4. Training and dev readings (before any test or probe reading)

**Training** (job `6b10100f2568543f63dcd91e`, l4x1, image mode, 5,615 s running, 2.33 s per step;
a sanity run of 60 steps first, job `6b100ef32568543f63dcd582`). At step 2,400 (both worlds
pooled, the last 50 steps): open-book value NLL 1.5 nats and memory mass 0.69 at answer tokens
(the demo build: 0.07 and 0.97), the gold pebble in the read set for 90% of them, address
accuracy against the in-batch store 0.40, sentinel loss 0.015 at questions about facts never
stated. Most of it was learnt by step 1,000; the curves are flat after.

**World (dev)** on step 2,400 as the page would run it (job `6b10290c219d723235d432bc`,
cpu-upgrade, 1,756 s):

| | canonical base | demo build | **host build** |
|---|---|---|---|
| G0 open EM, dev world, store of 2,048 (closed book) | 84.4% (1.0%) | 85.9% (0.8%) | **28.7%** (0.0%) |
| canon EM (closed book, 512 canon facts) | 93.4% | 94.3% | **0.0%** |
| BLiMP (67,000 pairs) | 70.1% | 70.5% | **80.6%** |
| human perplexity, memory off (dev slice) | 50.5 | 55.0 | 18.0 (host tokens; not comparable) |

BLiMP is the host's own (its weights are frozen). Canon EM is the synthetic world's canon learnt
in gestation, which a frozen host has never seen. G0 reads dev-world facts in the gestation frames
from a store of 2,048: the port trained on 2,400 steps reads them far less well than Poucet's,
whose whole backbone was raised on that world.

**Day constants** (`jobs/thresholds.py` on step 2,400, job `6b102614219d723235d42ea0`,
cpu-upgrade, 1,140 s; `runs/host/thr/`): τ_one = 0.7243, τ_same = 0.5266, ε = 9.84 nats, J_max =
0.583, write percentile 0.12, R = 1, E_cap = 87.5, T_c = 1.821, θ_m = 0.025, θ_h = 0.125,
conflict enabled (G0k AUC 0.997); readout macro-F1 0.515. The page's caps (live 2,048, reserve
8,192) as for the demo build. The host's ring prior: 64 values from 15.4 to 34.5 nats.

**τ_open, two-sided** (`stream` on the host read without τ_open, job `6b102b77219d723235d4397e`,
cpu-upgrade, 444 s; `runs/host/dev_any/`; `scripts/demo_threshold.py derive`): gold-pebble cosines
of 504 visitor and 80 control questions against the top-1 cosines of 240 and 32 questions about
facts never stated (visitor: means 0.589 against 0.419; control 0.545 against 0.326).
**τ_open = 0.4765**, balanced accuracy 0.820 (visitor: TPR 86.1%, TNR 73.8%; control 77.5%,
90.6%); the demo build's was 0.914. Written into the host's gates file (`runs/host/gates.host.yaml`,
sha256 `42daeae3…311b8f95`), every other constant as derived.

**Dev reading** of `stream` on the host with that file (job `6b102df9219d723235d43cc5`,
cpu-upgrade, 593 s; `runs/host/dev/`), against `stream` on the demo build (docs/DEMO-BUILD.md §9):

| | demo build, `stream` | **host build, `stream`** |
|---|---|---|
| visitor dev EM, day path (575) | 46.6% | **42.6%** |
| same, read without τ_open | | 45.9% |
| control EM (80) | 70.0% | **21.3%** |
| "does not know yet", never stated (visitor 240 / control 32) | 83.8% / 100% | **88.3% / 100%** |
| memory readout, never stated (visitor / control) | 9.2% / 0% | **20.8% / 9.4%** |
| W3: noise or lie pebbles earned; lies answered closed | 0; 0 | **0; 0 (pass)** |
| line 1 (27): written; EM | 85.2%; 40.7% | 100%; 48.1% |
| lines 4 and later (495): written; EM | 83.0%; 48.5% | 86.9%; 42.8% |

**Read (dev).** On the visitor lines the port on the frozen host comes within 4 points of the
demo build, and the first line of a visit is read back better; on the control (dev-world facts
in the gestation frames) it is far behind, as in G0. Its address separates facts told from facts
never told less well (balanced accuracy 0.82 against 0.91), so at τ_open more never-stated
questions read some other pebble (20.8% against 9.2%). On dev it already falls short of rules 1 and 4 of
§3; the test reading below decides, as committed.

**Size and speed.** The page would download the host's backbone in Q8_0, about 143 MB (webslm's
own Q8_0 export of SmolLM2-135M; 134.5M parameters), plus the port (0.37M parameters, under 1 MB
in float16), against 32.7 MB for the demo build's Q8_0 file. webslm's README measures SmolLM2-135M
in Q8_0 at 263–286 tokens/s prefill and 165–176 tokens/s decode in WebAssembly (relaxed SIMD, one
thread, Node 24 on an Apple M5); the demo build's engine reads Poucet-30 at about 250–300 tokens/s
of generation on one thread (docs/M0-engine.md). So the page would be roughly 1.5 to 2 times
slower per token and 4.4 times larger to download; still well above the 30 tokens/s of gate W4.
