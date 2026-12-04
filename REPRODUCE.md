# Reproducing neoteny from zero

How to redo every step of the project, from the raw corpora to the page. Results are in
[`docs/REPORT.md`](docs/REPORT.md); each step's write-up holds the full table of its jobs. Every
heavy step ran on Hugging Face Jobs; the owner's Mac only ran unit tests, the synthetic-data calls
and fixture-size dry runs.

## 1. What is pinned

| What | Where | Revision or hash |
|---|---|---|
| Code | [github.com/maxgfr/neoteny](https://github.com/maxgfr/neoteny) | the commit of each job, in section 6; pre-registration tag `prereg-v1` = `9f506c59e7fcb3c44f8f84be1ef4980e287644ee` |
| Pre-registered gates | `prereg/gates.yaml` | sha256 `6c6bebd7805495ab9b155a573245a209c18e3ecb51aae39f59c7d8b947c2d2cf` |
| Derived day constants (M3) | `prereg/gates.derived.yaml`, `runs/thr/gates.derived.yaml` | sha256 `d92413469013901238ec81ce8e09e374710b0890750220652383683ae407676d` |
| Generated data | dataset [`maxgfr/neoteny-world`](https://huggingface.co/datasets/maxgfr/neoteny-world) | `47c3508f6a1986857c3056fc747aad31641496da` (see [the dataset revision](#the-dataset-revision)) |
| Canonical base | model [`maxgfr/poucet`](https://huggingface.co/maxgfr/poucet) | files `f1a132c5afd9679da8ffb57fe2a92bb00de01e84`; the page loads `485880dfc13fd911489dcff3d704b7717360df2a` (same files); `poucet-30.q8_0.gguf` sha256 `6ce261973265aec6feda1bae9b9d5f2b49fd287b1b8d8658f91aab4407a8fb69` |
| Exploratory habits and port | `maxgfr/poucet`, `exploratory/` | `m3b/` at `6649c0330c276e2bdd89b2c1e12c3082000aee29`, `m5a/` at `df2b21dfd4afb1def0ffce63e851ef2ebc6eb961`, `nights/` at `20b6073c7b221845586bb20428f52ec454ed2d59`, `host-smollm2/` at `c1bb7d4a4cf94afdcb4e4a6644e4dfd4c0069885` |
| Demo build | model [`maxgfr/poucet-demo`](https://huggingface.co/maxgfr/poucet-demo) | `fbc1c5b4663844970923a83eccb2e2b7b69a8181` (`web/public/manifest.json`); `poucet-30-demo.q8_0.gguf` sha256 in the manifest |
| Run outputs | bucket `hf://buckets/maxgfr/neoteny/` (public) | paths in section 6 |
| Human text | `BabyLM-community/BabyLM-2026-Strict`; `wikimedia/wikipedia` (`20231101.simple`); `nyu-mll/blimp` | `9e57baaaa91ac3c638746be14d1d5fa6c789f4cf`; `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`; `877fba0801ffb7cbd8c39c1ff314a46f053f6036` (file sha256 in [`docs/DATA.md`](docs/DATA.md)) |
| Host of issue #39 | `HuggingFaceTB/SmolLM2-135M` | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` |
| Embedding of chat by meaning | `minishlab/potion-base-8M` | `bf8b056651a2c21b8d2565580b8569da283cab23` |
| Job image (`--mode image`) | `pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime` | torch 2.15.0+cu132 |
| webslm | npm `webslm` | 0.19.1 (`web/package-lock.json`) |
| Python and JS dependencies | `uv.lock`, `web/package-lock.json` | as committed |

## 2. Environment

- Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/): `uv sync --frozen` installs the locked
  environment (torch, tokenizers, huggingface_hub, …; `transformers` and `peft` for the tests).
- Rust stable with the `wasm32-unknown-unknown` target, `wasm-bindgen-cli` 0.2.128 (the pin of the
  root `Cargo.toml`) and binaryen 123 (`wasm-opt`); Node 22.
- A Hugging Face account with Jobs, logged in with a write token (`hf auth login`), and a bucket.
  The job headers mount `hf://buckets/maxgfr/neoteny` at `/mnt`; to run under another account,
  change the `volumes` line of the job headers and the repository names passed to the export jobs.

## 3. Running a job on HF Jobs: `scripts/launch.py`

Every job of `jobs/` carries a PEP 723 header whose `[tool.hf-jobs]` table sets its flavor, timeout,
volume and secret. `scripts/launch.py` launches it:

```sh
uv run scripts/launch.py jobs/<job>.py --ref <commit> [--mode image] [--flavor F] [--timeout T] [--detach] [--name N] -- <job arguments>
```

- `--ref` pins the code: the package is installed from the archive of that commit, and in image
  mode the job script itself is fetched at that commit. Jobs that install `neoteny` refuse to start
  without it.
- `--mode image` runs on the pinned PyTorch image (fast start); the default `uv` mode resolves the
  header's dependencies. `--flavor` and `--timeout` override the header for one launch.
- Arguments after `--` go to the job; in uv mode they travel as JSON in `NEOTENY_ARGV`.
- `--dry-run` prints the `hf jobs` command without submitting it. Follow a job with
  `hf jobs logs <id>`, `hf jobs inspect <id>`.

## 4. The synthetic data: GLM 5.3 flash

All generated text comes from **GLM 5.3 flash** (`glm-5.3-flash`), an open-weights model under the
MIT licence; no training, validation or test item comes from a proprietary model. The model writes
schemas, sentence frames, paraphrases and slot vocabularies; every item (fact, question, gold
answer) is rendered from them by a seeded program, so every gold answer is exact.

- The calls go through `neoteny/glm/client.py`: one call per prompt from an empty temporary
  directory, JSON output, at most 2 at a time and 1 s apart, a resumable cache keyed by the sha256
  of the prompt, every reply validated, at most 2 retries of a rejected reply, rate-limit failures
  retried apart. The client shells out to a command-line client that serves `glm-5.3-flash`; point
  `GLMClient.command` (or `call_raw`) at whichever client serves that model for you.
- The scripts, the prompts they build (`neoteny/glm/tasks.py`, `neoteny/glm/demo_world.py`) and the
  validators (`neoteny/glm/validate.py`) are in the repository; the exact prompts are also in the
  dataset (`visitor_probe/prompts.jsonl`, `visitor_world/glm_prompts.jsonl`, the `prompt` field of
  every cached attempt in `glm/` and `visitor_world/glm_raw.jsonl`).

| Task | Script | Output | Calls |
|---|---|---|---|
| rate-limit probe | `scripts/glm_ratelimit.py --levels 4 8` | `glm/ratelimit.json` | 40 |
| T0 schema | `scripts/glm_schema.py --concurrency 8` | `neoteny/world/assets/{relations,classes}.json` | 11 |
| T1 frames | `scripts/glm_frames.py --concurrency 8` | `neoteny/world/assets/frames.json` | 335 |
| T2 paraphrases, dev | `scripts/glm_paraphrases.py --world data/world --stream dev --concurrency 2` | `t2/dev_paraphrases.jsonl` | 1,511 |
| M6 visitor probe | `scripts/glm_visitor.py --out data/visitor` (then `--export`) | `visitor_probe/` | 32 |
| visitor-style world (issue #24) | `scripts/glm_demo_world.py --out data/demo_world --stage relations`, `--stage frames`, `--export`; then `scripts/demo_world.py --glm data/demo_world --probe visitor_probe.jsonl --out data/visitor_world` | `visitor_world/` | 401 |

To rebuild without calling the model, put `glm/t0.jsonl`, `glm/t1.jsonl` and `glm/t2_dev.jsonl`
of the dataset in `data/glm/`: the client finds every prompt in the cache and replays the reply.
Reject rates and counts: [`docs/DATA.md`](docs/DATA.md), [`docs/M6.md`](docs/M6.md) §4,
[`docs/DEMO-BUILD.md`](docs/DEMO-BUILD.md) §1.

## 5. Corpus, tokenizer, world and memmaps

On a laptop (minutes, no GPU) or as a job; the job writes `data/` to the bucket and publishes the
tokenizers to the dataset.

```sh
uv run python -c "from neoteny.data.corpus import download; download('data/raw')"
uv run python scripts/gen_world.py --out data/world
uv run python scripts/build_tokenizer.py --no-length-check
uv run python scripts/gen_world.py --out data/world --tokenizer data/tokenizer/tokenizer.json --seed 20261130
uv run python scripts/build_memmaps.py
uv run python scripts/build_tokenizer.py --vocab 512 --out data/tokenizer-fixture --human-fraction 0.05 --world-repeat 1 --no-length-check
# or, on HF Jobs (cpu-upgrade, about 4 min, < $0.01); the pre-registered data is k0c/data-a3 (Amendment 3 tokenizer):
uv run scripts/launch.py jobs/build_data.py --ref 4302957c6b75d5ea3b2457dc83f751ed3880fd0e --detach -- --out /mnt/k0c/data-a3 --no-publish
```

Checks: tokenizer sha256 `f724c456…c5b5f` (v1) and the counts of `docs/DATA.md`; the world's
sha256 in `data/world/manifest.json` and `prereg/PREREG.md` §8.

## 6. The jobs, in order

Running time and cost at list price (`hf jobs ps -a`); outputs under `hf://buckets/maxgfr/neoteny/`.
Variables used below:

```sh
SHA=6c6bebd7805495ab9b155a573245a209c18e3ecb51aae39f59c7d8b947c2d2cf     # prereg/gates.yaml
DER=d92413469013901238ec81ce8e09e374710b0890750220652383683ae407676d     # runs/thr/gates.derived.yaml
G="--ckpt /mnt/runs/g0/seed0/base.q8_0.gguf --gates /mnt/runs/thr/gates.derived.yaml --gates-sha256 $DER"
WORLD=47c3508f6a1986857c3056fc747aad31641496da                          # maxgfr/neoteny-world
L="uv run scripts/launch.py"                                              # in zsh, expand $G as ${=G}
```

| # | Step | Job | Commit | Flavor | Running | Cost | Outputs |
|---|---|---|---|---|---|---|---|
| 1 | data (M0) | `build_data.py` | `4302957` | cpu-upgrade | 4.5 min | < $0.01 | `k0c/data-a3/` |
| 2 | K0c, J0, G1-mini (M0 smoke) | `k0c.py`, `j0.py`, `g1_mini.py` | `4302957`, `d61ce5d`, `8c1c8c3`, `1cbbfe8` | t4-small, cpu-basic | 15–23 min each | $1.78 in all | `k0c/`, `j0/`, `g1mini/` |
| 3 | M1 smoke runs | `smoke.py` | `1cbbfe8` … `cbf7bf1` | a10g-small, l40sx1 | 1.5–8 min each | $0.83 | `m1/` |
| 4 | gestation (M2) | `gestate.py` | `9f506c5` | l40sx1 | 75 min | $2.26 | `runs/g0/seed0/ckpt_*.pt` |
| 5 | G0, K0b, G0c, G0k, Q8_0 base | `eval_g0.py` | `b22d9b0` | a10g-small | 3 min | $0.05 | `runs/g0/seed0/` (`base.q8_0.gguf`, readings) |
| 6 | no-store twin, G0t | `twin.py` | `9f506c5` | l40sx1 | 8 min | $0.25 | `runs/twin/` |
| 7 | publish the base | `export_base.py` | `b22d9b0` | cpu-upgrade | 1 min | < $0.01 | `maxgfr/poucet` @ `f1a132c5` |
| 8 | derived constants (M3) | `thresholds.py` | `9f506c5` | cpu-upgrade | 7 min | < $0.01 | `runs/thr/` |
| 9 | G1 grid (M3) | `fold_dose.py --grid prereg` | `9f506c5` | a10g-small | 13 min | $0.22 | `runs/g1/` |
| 10 | M6 visitor probe | `visitor_probe.py` | `85377b1` | cpu-upgrade | 1.5 min | < $0.01 | `runs/m6/visitor_probe_v3/` |
| 11 | M3b (4 jobs) | `fold_dose.py --grid m3b` | `4b02439`, `4bc9144`, `3d505a7` | a10g-small | 22 min | $0.37 | `runs/m3b/`; `poucet` `exploratory/m3b/` |
| 12 | demo build: continued gestation | `demo_gestate.py` | `c924521` | l40sx1 | 37 min | $1.12 | `runs/demo/seed0/` |
| 13 | demo build: readings, thresholds, τ, test, export | `demo_eval.py`, `thresholds.py`, `demo_export.py` | `c924521`, `fd46465`, `1586aab` | cpu-upgrade, a10g-small | 1–9 min each | < $0.10 | `runs/demo/`; `maxgfr/poucet-demo` @ `fbc1c5b4` |
| 14 | M5a (3 jobs) | `m5a.py` | `375a914`, `fd24aa2` | a10g-small | 37 min | $0.62 | `runs/m5a/`; `poucet` `exploratory/m5a/` |
| 15 | answers' end, suggested pairs (#31) | `demo_session.py`, `demo_eval.py` | `145e024`, `f06749c` | cpu-upgrade | 30 min | $0.02 | `runs/demo/issue31/`; `web/public/examples.json` |
| 16 | start of a visit (#33) | `demo_cold_start.py`, `demo_session.py` | `c880102`, `014751a`, `36a0334` | cpu-upgrade | 40 min | $0.02 | `runs/demo/issue33/`; `docs/demo/cold_start.json` |
| 17 | G0t with raw windows | `g0t_raw.py` | `2acb2f8` | cpu-upgrade | 3.5 min | < $0.01 | `runs/twin/g0t_raw/` |
| 18 | nights without erosion (#36) | `m5a.py --mode fisher/grid` | `576ebf1`, `bef06f3` | a10g-small | 44 min | $0.75 | `runs/nights/`; `poucet` `exploratory/nights/` |
| 19 | pilot, one-sided τ_open (#37) | `pilot.py` (drivers), `pilot_x_report.py` | `4351727`, `1f2161d` | cpu-upgrade + 16 a10g-small night jobs | 2.5 h | $2.53 | `runs/pilot-x/` |
| 20 | pilot, two-sided τ_open (#42) | `pilot.py`, `pilot_x_report.py` | `5190333` (τ), `20a8aff` | cpu-upgrade + 16 a10g-small night jobs | 1.9 h | $2.34 | `runs/pilot-tau/`, `runs/pilot-x-tau/` |
| 21 | chat mode, address by meaning (#38) | `demo_chat.py`, `demo_session.py` | `7196bc5`, `68be8f1`, `431afa0` | cpu-upgrade | 24 min | $0.01 | `runs/demo/issue38/` |
| 22 | SmolLM2 host (#39) | `host_prep.py`, `demo_gestate.py`, `demo_eval.py`, `thresholds.py`, `demo_cold_start.py`, `host_export.py` | `b03227a`, `910d45a`, `f06b6b4`, `2206abd` | l4x1, cpu-upgrade | 96 min on l4x1 | $1.33 | `runs/host*/`; `poucet` `exploratory/host-smollm2/` |
| 23 | dataset backup and recreation (#3) | `world_recreate.py` | this closure | cpu-basic | < 1 min | < $0.01 | a private backup (the maintainer's); `maxgfr/neoteny-world` @ `47c3508f` |
| 24 | three bugs (#47): τ_open and the day constants on a clean null (canonical base, demo build), G0 through the day path | `thresholds.py`, `g0_day.py` | `068ceeb` | cpu-upgrade | 441 s, 440 s, 118 s | < $0.01 | `runs/thr-47/` (= `prereg/gates.rederived-47.yaml`), `runs/demo-thr-47/`, `runs/g0-day-47/` |
| 25 | pilot v2 (#48, item 5; `prereg/prereg-v2.md`) and the night's learning rate over 4 nights (#48, item 1) | `pilot.py`, `pilot_x_report.py`, `m5a.py` | `5d6f39f`, `dc98f71` | cpu-upgrade + 16 a10g-small night jobs; a10g-small | 2.2 h; 4,575 s | $2.33; $1.27 | `runs/pilot-v2/`, `runs/lr-sweep/` |
| 26 | #48, final pass: the rank-64 night of M3b with the exact LoRA commit; the demo constants on a clean null (dev, then test once) | `fold_dose.py`, `demo_chat.py` | `a20142b`; `c689824`, `78b1874` | a10g-small; cpu-upgrade | 295 s; 711 s (4 dev), 626 s (2 test) | $0.08; < $0.01 | `runs/m3b-lora47/`, `runs/demo/issue48/` |
| 27 | #12: attention mass against exact relief over pilot v2's day passes; eviction by mass against the ledger, no night; seed checks (`docs/KV.md`) | `kv_mass.py` | `69257ff`; `81c88cb`, `7e9bf98` | cpu-upgrade; cpu-basic | 37 s, 18 min 43 s; 28 s, 27 s | about $0.01 | `runs/kv-mass/` |
| 28 | #54: gate W3 on 30 dev visits under the demo's two constant sets; the pilots re-read at equal canon spend (no job: `scripts/pilot_canon.py` on the reports and rows) | `demo_chat.py` | `df4ad3b` | cpu-upgrade | 148 s, 139 s | < $0.01 | `runs/demo/issue54/`; `docs/pilot/canon.json`, `docs/demo/w3-54.json` |
| 29 | #5: the parent's losses on every event of pilot v2's days (`LiquidAI/LFM3-1.7B-Base` at `52affabf…a0`, float32), then the write gates raw, parent-relative and parent-relative × first-return relief, day level, seed 0 (`docs/PARENT.md`) | `parent_stats.py`, `parent_gate.py` | `1139441` | t4-small; cpu-upgrade | 17 min 25 s; 19 min 35 s | $0.12; $0.01 | `runs/parent/`, `runs/parent-gate/`; `docs/parent/report.json` |
| 30 | #54: pilot v3 at equal canon spend (`prereg/prereg-v3.md`): arms A, A-u, B′, C, every night evaluated, read at a canon cost of 6 points (`scripts/pilot_frontier.py` on the report); **run: not separated** at 6 points (A − B′ +4.1 and −0.8; only A-u ahead of C) | `pilot.py` (drivers), `pilot_x_report.py` | `9dfd787` | cpu-upgrade + 16 a10g-small night jobs, cpu-basic | 1.8 h per driver; 8,732 s of night jobs | $2.53 | `runs/pilot-v3/`; `docs/pilot/v3.json`, `docs/pilot/frontier-v3.svg` |

Commands. Steps 1–9 as run (full commits):

```sh
$L jobs/k0c.py --ref 4302957c6b75d5ea3b2457dc83f751ed3880fd0e --detach -- --run k0c-a3 --seeds 0 --max-minutes 45 --data /mnt/k0c/data-a3   # seeds 0, 1, 2
$L jobs/j0.py --ref 8c1c8c3ada1307cf860aa0a727e2bb30de9becf9 --detach
$L jobs/g1_mini.py --ref 1cbbfe8139e1447607d609107053389eeaab69ac --detach -- --run g1mini-a3 --seeds 0 1 2
$L jobs/gestate.py --ref 9f506c59e7fcb3c44f8f84be1ef4980e287644ee --timeout 100m --detach -- --run g0 --seed 0 --gates-sha256 $SHA
$L jobs/eval_g0.py --ref b22d9b01fa8bf319148e7176e2498a89e3074ef3 --timeout 30m --detach -- --run g0 --seed 0 --gates-sha256 $SHA
$L jobs/twin.py --ref 9f506c59e7fcb3c44f8f84be1ef4980e287644ee --timeout 30m --detach -- --run twin --human-tokens-matched \
  --gates-sha256 $SHA --main-ckpt /mnt/runs/g0/seed0/ckpt_1500.pt
$L jobs/export_base.py --ref b22d9b01fa8bf319148e7176e2498a89e3074ef3 --timeout 20m --detach -- --ckpt /mnt/runs/g0/seed0/ckpt_6000.pt \
  --base /mnt/runs/g0/seed0/base.q8_0.gguf --out /mnt/runs/g0/seed0/export --repo maxgfr/poucet --card /mnt/runs/g0/seed0/README.md
$L jobs/thresholds.py --ref 9f506c59e7fcb3c44f8f84be1ef4980e287644ee --timeout 45m --detach -- --run thr \
  --ckpt /mnt/runs/g0/seed0/base.q8_0.gguf --gates-sha256 $SHA
$L jobs/fold_dose.py --ref 9f506c59e7fcb3c44f8f84be1ef4980e287644ee --timeout 50m --detach -- --run g1 --grid prereg $G
```

The M1 smoke commands are in [`docs/M1.md`](docs/M1.md); M3b's four launches in
[`docs/M3b.md`](docs/M3b.md), M5a's three in [`docs/M5a.md`](docs/M5a.md) and #36's in
[`docs/NIGHTS.md`](docs/NIGHTS.md), each with its full commit. Steps 10 and 12–22:

```sh
# 10. M6 visitor probe
$L jobs/visitor_probe.py --ref 85377b1f5713ddec4c17bb09fb2992eda9c43bfa --detach -- --gates-sha256 $DER --revision $WORLD --out /mnt/runs/m6/visitor_probe_v3
# 12-13. demo build (docs/DEMO-BUILD.md sections 2-5)
$L jobs/demo_gestate.py --ref c924521715f4052d44f6ac6ae1f27bccc6c5e02b --mode image --timeout 80m --detach -- --run demo --steps 3000 --ckpt-every 1000 --world-revision $WORLD
$L jobs/demo_eval.py --ref fd46465c1fa755b5113eb27e43954e4427e932f6 --mode image --flavor a10g-small -- --out /mnt/runs/demo/eval \
  --model s1000=/mnt/runs/demo/seed0/ckpt_1000.pt --model s2000=/mnt/runs/demo/seed0/ckpt_2000.pt --model s3000=/mnt/runs/demo/seed0/ckpt_3000.pt \
  --parts world --gates /mnt/runs/thr/gates.derived.yaml --gates-sha256 $DER
$L jobs/demo_eval.py --ref fd46465c1fa755b5113eb27e43954e4427e932f6 --mode image -- --out /mnt/runs/demo/eval --model s3000=/mnt/runs/demo/seed0/ckpt_3000.pt \
  --parts day --sets visitor_dev,control --tau-open=-1 --gates /mnt/runs/thr/gates.derived.yaml --gates-sha256 $DER --world-revision $WORLD
$L jobs/thresholds.py --ref fd46465c1fa755b5113eb27e43954e4427e932f6 --mode image -- --run demo-thr --ckpt /mnt/runs/demo/seed0/ckpt_3000.pt --gates-sha256 unregistered
uv run python scripts/demo_threshold.py derive --rows runs/demo/eval/s3000 --out tau_bal.json
$L jobs/demo_eval.py --ref fd46465c1fa755b5113eb27e43954e4427e932f6 --mode image -- --out /mnt/runs/demo/eval_thr --model s3000=/mnt/runs/demo/seed0/ckpt_3000.pt \
  --parts day --sets visitor_dev,control --tau-open=gates,0.5942675769329071,-1 --gates /mnt/runs/demo-thr/gates.derived.yaml --gates-sha256 unregistered --world-revision $WORLD
uv run python scripts/demo_threshold.py choose --eval runs/demo/eval_thr/s3000 --tau-one 0.869593620300293 --tau-bal 0.5942675769329071 \
  --tau-bal-name 0.5942675769329071 --gates runs/demo-thr/gates.derived.yaml --out gates.demo.yaml
$L jobs/demo_eval.py --ref 1586aabfb652be54b6f58ddf1e39b8581f1d68bd --mode image -- --out /mnt/runs/demo/eval_test --model s3000=/mnt/runs/demo/seed0/ckpt_3000.pt \
  --parts day --sets visitor_test,probe --tau-open=gates --gates /mnt/runs/demo/gates.demo.yaml --gates-sha256 unregistered --world-revision $WORLD \
  --probe-revision $WORLD
$L jobs/demo_export.py --ref 1586aabfb652be54b6f58ddf1e39b8581f1d68bd --mode image -- --ckpt /mnt/runs/demo/seed0/ckpt_3000.pt --gates /mnt/runs/demo/gates.demo.yaml \
  --out /mnt/runs/demo/export --commit 1586aabfb652be54b6f58ddf1e39b8581f1d68bd --repo maxgfr/poucet-demo --card /mnt/runs/demo/README.md
# 15. issue #31
$L jobs/demo_session.py --ref 145e0249251ef66812804226cb0981a00c93f0d4 --mode image -- --out /mnt/runs/demo/issue31/select2 --issue31 --select \
  --examples https://raw.githubusercontent.com/maxgfr/neoteny/145e0249251ef66812804226cb0981a00c93f0d4/web/public/examples.json --world-revision $WORLD
$L jobs/demo_eval.py --ref f06749c6110d0d7602918e0d480593cb4685acca --mode image -- --out /mnt/runs/demo/issue31/eval2 --model s3000=/mnt/runs/demo/seed0/ckpt_3000.pt \
  --parts day --sets visitor_dev,control,visitor_test,probe --tau-open=gates --gates /mnt/runs/demo/gates.demo.yaml --gates-sha256 unregistered --world-revision $WORLD \
  --probe-revision $WORLD
# 16. issue #33 (dev: one job per configuration base, ring, preA, preB, ring+preA, ring+preB; then test once)
$L jobs/demo_cold_start.py --ref c8801027becb792f8b0b4c45c312684316d6d3e3 --mode image -- --stage dev --configs ring+preB --out /mnt/runs/demo/issue33/dev \
  --world-revision $WORLD --w3 https://raw.githubusercontent.com/maxgfr/neoteny/c8801027becb792f8b0b4c45c312684316d6d3e3/web/tests/fixtures/gates.json
$L jobs/demo_cold_start.py --ref <closure commit> --mode image -- --stage test --configs base,ring+preB --out /mnt/runs/demo/issue33/test
# 17. G0t with raw windows
$L jobs/g0t_raw.py --ref 2acb2f829518462f686e7f9895dfa293744e8572 --mode image -- --out /mnt/runs/twin/g0t_raw
# 19. pilot #37 (one driver per seed; each driver launches its 8 night jobs); then the report
$L jobs/pilot.py --ref 4351727ac0c41d7002f07e07a7b1e4f484e42c28 --detach --name pilot-x-seed0 -- --run pilot-x/seed0 $G \
  --recipe x --guard-em 0 --guard-blimp 0 --arms "A,B,B',C" --nights 8 --eval-nights 1,2,4,8 --views 24 --steps 400 --capacity full \
  --seed 0 --procs 4 --night-runner hf --night-flavor a10g-small --night-procs 4 --night-timeout 60m          # and seed 1
$L jobs/pilot_x_report.py --ref 1f2161d5f4bfb173f482d35b8b6b5ed007d1bc3e -- --runs /mnt/runs/pilot-x/seed0 /mnt/runs/pilot-x/seed1 \
  --arms "A,B,B',C" --night 8 --eval-nights 1,2,4,8 --out /mnt/runs/pilot-x/report.json
# 20. pilot #42: τ_open by the two-sided rule (scripts/demo_threshold.py derive on runs/demo/eval/base rows), then the same pilot
$L jobs/pilot.py --ref 20a8affd2278274e790e35195691747167dac8ba --detach --name pilot-tau-seed0 -- --run pilot-x-tau/seed0 $G \
  --recipe x --guard-em 0 --guard-blimp 0 --tau-open 0.6441469490528107 --arms "A,B,B',C" --nights 8 --eval-nights 1,2,4,8 --views 24 \
  --steps 400 --capacity full --seed 0 --procs 4 --night-runner hf --night-flavor a10g-small --night-procs 4 --night-timeout 60m   # and seed 1
$L jobs/pilot_x_report.py --ref 20a8affd2278274e790e35195691747167dac8ba -- --runs /mnt/runs/pilot-x-tau/seed0 /mnt/runs/pilot-x-tau/seed1 \
  --arms "A,B,B',C" --night 8 --eval-nights 1,2,4,8 --out /mnt/runs/pilot-x-tau/report.json
# 21. issue #38 (dev, then test once with the dev choice)
$L jobs/demo_chat.py --ref 7196bc56e1df5878c5a662c8fbf021748e86f805 --mode image -- --stage dev --out /mnt/runs/demo/issue38/dev --world-revision $WORLD \
  --manifest https://raw.githubusercontent.com/maxgfr/neoteny/7196bc56e1df5878c5a662c8fbf021748e86f805/web/public/manifest.json \
  --w3 https://raw.githubusercontent.com/maxgfr/neoteny/7196bc56e1df5878c5a662c8fbf021748e86f805/web/tests/fixtures/gates.json
$L jobs/demo_chat.py --ref <closure commit> --mode image -- --stage test --out /mnt/runs/demo/issue38/test \
  --manifest https://raw.githubusercontent.com/maxgfr/neoteny/68be8f14f8b85d4795005a26deeedf52a45b45af/web/public/manifest.json \
  --tau-emb 0.4977132932001571 --chosen chat+emb-nopre --w3-pass false
# 22. issue #39: the commands of docs/HOST.md section 6, at the commits of the table above
# 23. issue #3: back up, scan, recreate (section 7)
# 24. issue #47
$L jobs/thresholds.py --ref 068ceeb1996e880e8ffb7915f67c1b62b73edd16 --timeout 45m --detach -- --run thr-47 \
  --ckpt /mnt/runs/g0/seed0/base.q8_0.gguf --gates-sha256 $SHA
$L jobs/thresholds.py --ref 068ceeb1996e880e8ffb7915f67c1b62b73edd16 --timeout 45m --detach -- --run demo-thr-47 \
  --ckpt /mnt/runs/demo/seed0/ckpt_3000.pt --gates-sha256 unregistered
$L jobs/g0_day.py --ref 068ceeb1996e880e8ffb7915f67c1b62b73edd16 --detach -- --gates /mnt/runs/thr-47/gates.derived.yaml \
  --gates-sha256 9a30b4dedebaaa65a2d894e48b5baaa86cc4c926405253771316bfaaef49a371 \
  --tau-open derived 0.6441469490528107 0.878724992275238 -1 --out /mnt/runs/g0-day-47
# 25. issue #48, items 5 and 1 (G47 = the gates file of step 24)
G47="--ckpt /mnt/runs/g0/seed0/base.q8_0.gguf --gates /mnt/runs/thr-47/gates.derived.yaml \
  --gates-sha256 9a30b4dedebaaa65a2d894e48b5baaa86cc4c926405253771316bfaaef49a371"
$L jobs/pilot.py --ref 5d6f39fae1c909c1e009558e43d21f79b0673f1c --detach --name pilot-v2-seed0 -- --run pilot-v2/seed0 $G47 \
  --recipe x --guard-em 0 --guard-blimp 0 --day-human dev_disjoint --arms "A,B,B',C" --nights 8 --eval-nights 1,2,4,8 --views 24 \
  --steps 400 --capacity full --seed 0 --procs 4 --night-runner hf --night-flavor a10g-small --night-procs 4 --night-timeout 60m   # and seed 1
$L jobs/pilot_x_report.py --ref dc98f713c198c7e33f62dccbc16fe7cc7e9c86fc -- --runs /mnt/runs/pilot-v2/seed0 /mnt/runs/pilot-v2/seed1 \
  --arms "A,B,B',C" --night 8 --eval-nights 1,2,4,8 --out /mnt/runs/pilot-v2/report.json
$L jobs/m5a.py --ref dc98f713c198c7e33f62dccbc16fe7cc7e9c86fc --timeout 120m --detach --name lr-sweep -- --run lr-sweep --mode grid $G47 \
  --configs V24_s400_full_stored_b0.5_sh0.25 --seeds 0 --nights 4 --ppl-raw --commit-scales 1 0.75 0.5 0.375 0.25 \
  --variants LR5e-5:lr=5e-5 LR1e-4:lr=1e-4 LR2e-4:lr=2e-4 LR5e-4:lr=5e-4 LR1e-3:lr=1e-3
# 26. issue #48, final pass (the paired bootstrap of item 3 runs on the rows, without a job:
#     scripts/paired_bootstrap.py margins / rule, docs/DEMO-BUILD.md sections 9 and 10)
$L jobs/fold_dose.py --ref a20142b214d1b9f85e5a7ece264ff09e83ec72aa --mode image --timeout 12m --detach -- --run m3b-lora47 --grid m3b \
  --ckpt /mnt/runs/g0/seed0/base.q8_0.gguf --gates /mnt/runs/thr/gates.derived.yaml --gates-sha256 $DER --views 8 --steps 400 \
  --capacity rank64 --replay none stored generative --beta-canon 0.5 2 --canon-share 0.25 --only V8_s400_rank64_none \
  V8_s400_rank64_stored_b2_sh0.25 V8_s400_rank64_generative_b0.5_sh0.25 V8_s400_rank64_generative_b2_sh0.25
R=c689824dbf2debae1f821f426375b0f0fced746c; RAW=https://raw.githubusercontent.com/maxgfr/neoteny/$R
C="--gates $RAW/docs/demo/gates.demo-47.yaml --gates-sha256 326a6b0b9304c20931d5112d0e963b031f52d821b08616303964e1a1070b44a7"
M="--manifest $RAW/web/public/manifest.json --tau-emb 0.4977132932001571"
$L jobs/demo_chat.py --ref $R --mode image -- --stage dev --configs stream,chat --out /mnt/runs/demo/issue48/dev/current $M \
  --w3 $RAW/web/tests/fixtures/gates.json
$L jobs/demo_chat.py --ref $R --mode image -- --stage dev --configs stream --out /mnt/runs/demo/issue48/dev/cand-any $M $C --tau-open=-1
$L jobs/demo_chat.py --ref $R --mode image -- --stage dev --configs stream --out /mnt/runs/demo/issue48/dev/cand-one $M $C \
  --tau-open=0.6813702583312988
$L jobs/demo_chat.py --ref $R --mode image -- --stage dev --configs stream,chat --out /mnt/runs/demo/issue48/dev/cand $M $C \
  --tau-open=0.5788248479366302 --w3 $RAW/web/tests/fixtures/gates.json
R=78b187428938a1098185c64b4461d3a0c372b0f5; RAW=https://raw.githubusercontent.com/maxgfr/neoteny/$R
$L jobs/demo_chat.py --ref $R --mode image -- --stage test --configs stream,chat --out /mnt/runs/demo/issue48/test/current \
  --manifest $RAW/web/public/manifest.json
$L jobs/demo_chat.py --ref $R --mode image -- --stage test --configs stream,chat --out /mnt/runs/demo/issue48/test/cand \
  --manifest $RAW/web/public/manifest.json --gates $RAW/docs/demo/gates.demo-47.yaml \
  --gates-sha256 e3324df50ccba4a79212735ec0a3ab5bd2ede15dc899d83a1228e1ce95c96803
# 27. issue #12 (docs/KV.md): credit readings over pilot v2, day-only eviction (ledger, mass), seed check
$L jobs/kv_mass.py --ref 69257fff0157d188ad2ddb5110b85b4fda25e386 --detach -- --mode credit \
  --runs /mnt/runs/pilot-v2/seed0 /mnt/runs/pilot-v2/seed1 --arms "A,B,B',C" --night 8 --out /mnt/runs/kv-mass/credit_pilot_v2.json
$L jobs/kv_mass.py --ref 69257fff0157d188ad2ddb5110b85b4fda25e386 --detach -- --mode evict \
  --pilot-args /mnt/runs/pilot-v2/seed0/args.json --seeds 0 1 --days 8 --out /mnt/runs/kv-mass/evict
$L jobs/kv_mass.py --ref 7e9bf98d316839fa3a62eba51fc268350077806b --flavor cpu-basic --timeout 30m -- --mode seeds \
  --pilot-args /mnt/runs/pilot-v2/seed0/args.json --seeds 0 1 --out /mnt/runs/kv-mass/seed_check.json
# 28. issue #54 (docs/DEMO-BUILD.md section 11, docs/PILOT.md): W3 on 30 dev visits, then the paired
#     bootstrap on the two summaries; the re-reading of the pilots needs no job
R=df4ad3b603f6d0f587344d614566e7b8ad52e2b8; RAW=https://raw.githubusercontent.com/maxgfr/neoteny/$R
M="--manifest $RAW/web/public/manifest.json --tau-emb 0.4977132932001571 --w3 $RAW/web/tests/fixtures/gates.json"
$L jobs/demo_chat.py --ref $R --mode image --timeout 30m -- --stage dev --configs stream --w3-only --w3-visits 30 \
  --out /mnt/runs/demo/issue54/current $M
$L jobs/demo_chat.py --ref $R --mode image --timeout 30m -- --stage dev --configs stream --w3-only --w3-visits 30 \
  --out /mnt/runs/demo/issue54/cand $M --gates $RAW/docs/demo/gates.demo-47.yaml \
  --gates-sha256 e3324df50ccba4a79212735ec0a3ab5bd2ede15dc899d83a1228e1ce95c96803
uv run --no-project --with numpy python scripts/paired_bootstrap.py w3 --ref <runs/demo/issue54/current/stream/summary.json> \
  --new <runs/demo/issue54/cand/stream/summary.json> --out docs/demo/w3-54.json
uv run --no-project --with numpy python scripts/pilot_canon.py --root <a copy of the bucket: runs/pilot-x*, runs/pilot-v2> \
  --out docs/pilot/canon.json --svg docs/pilot/frontier.svg
# 29. issue #5 (docs/PARENT.md): the parent's statistics once (t4-small), then the three write-gate arms and the
#     report (cpu-upgrade); arm (a) is checked against the ledger arm of step 27
R=1139441631c4a73896b7d3d0889f3eb8d9a915cd
$L jobs/parent_stats.py --ref $R --mode image -- --pilot-args /mnt/runs/pilot-v2/seed0/args.json --days 8 --out /mnt/runs/parent
$L jobs/parent_gate.py --ref $R --mode image -- --pilot-args /mnt/runs/pilot-v2/seed0/args.json --parent /mnt/runs/parent \
  --arms a,b,c --days 8 --kv-ref /mnt/runs/kv-mass/evict/seed0/ledger --out /mnt/runs/parent-gate
# 30. issue #54, pilot v3 (prereg/prereg-v3.md, docs/PILOT.md), run on 2026-12-04 for both seeds ($2.53):
#     not separated at a canon cost of 6 points (A - B' +4.1 and -0.8 points; only A-u ahead of random C).
#     G47 as in step 25. Both drivers, then the report once they have ended, then the reading (no job).
#     Seed-0 fallback (not needed): the loop over "0" only and the report's --runs with seed0 only
R=9dfd787ac9ed018627b53e80d43fb00b6005a6bd
for s in 0 1; do $L jobs/pilot.py --ref $R --detach --name pilot-v3-seed$s -- --run pilot-v3/seed$s $G47 \
  --recipe x --guard-em 0 --guard-blimp 0 --day-human dev_disjoint --arms "A,A-u,B',C" --nights 8 --eval-nights all --views 24 \
  --steps 400 --capacity full --seed $s --procs 4 --night-runner hf --night-flavor a10g-small --night-procs 4 --night-timeout 60m; done
$L jobs/pilot_x_report.py --ref $R -- --runs /mnt/runs/pilot-v3/seed0 /mnt/runs/pilot-v3/seed1 \
  --arms "A,A-u,B',C" --night 8 --eval-nights all --out /mnt/runs/pilot-v3/report.json
hf cp hf://buckets/maxgfr/neoteny/runs/pilot-v3/report.json <report.json>
uv run --no-project --with numpy python scripts/pilot_frontier.py --report <report.json> --out docs/pilot/v3.json \
  --svg docs/pilot/frontier-v3.svg
```

`<closure commit>`: the merge of issue #3 into `main`. The jobs of steps 10–22 read the dataset at a
revision that no longer resolves (section 7). Pass `--world-revision $WORLD` (or `--revision`,
`--probe-revision`) where the job has the option, as above. The test stages of
`demo_cold_start.py` and `demo_chat.py` read the visitor probe at a revision fixed in the code: run
them at the closure commit, whose constants name `$WORLD`.

## 7. The dataset revision

The dataset `maxgfr/neoteny-world` was recreated on 2026-12-02 (issue #3) to drop raw error text
from the synthetic-data tooling that an early commit of its history held. The repository was
deleted and created again under the same name, public, with the same 31 files in one commit:
**`47c3508f6a1986857c3056fc747aad31641496da`**. The earlier revisions `db04188cb9c20a26d20b77d4a74c2590fe519958`,
`e61421693da02c318934cea1b47ae9b5bebc4b44` and `8b3291b57b374e900be1231a4a78f4cc1d7a8154` no
longer resolve; every pin of this repository names the new one.

- **Same bytes for every file a job reads.** 21 of the 31 files are byte-identical to
  `8b3291b5…`, among them every input of a job: `assets/{relations,classes,frames}.json`,
  `t2/dev_paraphrases.jsonl`, `tokenizer*/`, `visitor_probe/visitor_probe.jsonl` (sha256
  `87903990b2b3210ee35ca41c76722edb65a94fb078692a47b1ce5317ca04138a`, the `items_sha256` of
  `docs/m6/visitor_probe_summary.json`), `visitor_world/eval_dev.jsonl` (`6ff1e873…e40a`),
  `visitor_world/eval_test.jsonl` (`aaeb7e33…cbf1`), `visitor_world/frames.jsonl` (`81c5d11e…6781`).
  Every file of `db04188c…` and `e6142169…` but the card is identical to its copy in `8b3291b5…`.
- **What changed** (10 files): the card (tags, links, a revision history, the generator's
  description); in the GLM caches and statistics the model id is written `glm-5.3-flash`; in
  `glm/t2_dev.jsonl` each reply envelope keeps only `type`, `is_error` and `result`, and the 48
  rate-limit errors that quoted the client read `rate limit (HTTP 429)`. Prompts, replies, parsed
  values, validation errors and timings are unchanged, and the caches still replay.
- **Backup.** A backup of the pre-recreation dataset is kept privately by the maintainer.
- The scan searched every file, case ignored, for the names of the synthetic-data tooling and of
  its vendors (`WORDS` of the job and `--words`), `login`, `Launching` and local paths; it found the
  model's provider prefix, the client's name in 48 error strings and its invocation, all cleaned,
  and no vendor name, login text or local path. Left as data: "the launching of the ship" (a T1 frame, 12 hits) and the first name "Zainab" (two
  visitor-probe items, 16 hits); there is no local path.

```sh
B="<backup directory>"                                       # the backup is kept privately by the maintainer
$L jobs/world_recreate.py -- --mode backup --revision 8b3291b57b374e900be1231a4a78f4cc1d7a8154 --backup $B \
  --old-revisions db04188cb9c20a26d20b77d4a74c2590fe519958 e61421693da02c318934cea1b47ae9b5bebc4b44 8b3291b57b374e900be1231a4a78f4cc1d7a8154
W="--words <vendor names>"                                   # when the jobs ran, these words were in the script itself
$L jobs/world_recreate.py -- --mode scan --backup $B $W
$L jobs/world_recreate.py -- --mode recreate --revision 8b3291b57b374e900be1231a4a78f4cc1d7a8154 --backup $B $W   # dry run
$L jobs/world_recreate.py -- --mode recreate --revision 8b3291b57b374e900be1231a4a78f4cc1d7a8154 --backup $B $W --confirm-delete
```

Jobs (cpu-basic): `6b1038ed2568543f63dd3c2a` (backup, 9 s), `6b1039082568543f63dd3c36` (scan),
`6b1039ed219d723235d44c59` (dry run), `6b103a2f2568543f63dd3d9a` (recreate, 12 s).

## 8. The page, locally, and the CI checks

```sh
scripts/build_wasm.sh                                  # poucet-web (WebAssembly) into target/wasm-pkg
cd web && npm ci && npm run build && npm run preview   # http://127.0.0.1:4173/ ; ?model=canonical, ?mode=chat, ?mode=chat-meaning
npm test                                               # browser gates W1, W3, W4, W5 (Playwright, real model from the Hub)
```

The page reads its models at the revisions of `web/public/manifest.json` (demo build) and
`web/public/manifest-canonical.json` (canonical base), with the sha256 of every file. Hosting: the
`pages` workflow (on every push to main, or by hand) builds `web/` and deploys GitHub Pages; the Space `maxgfr/poucet`
receives the same `web/dist` with `web/space/README.md` as its card (`scripts/deploy_space.sh`).

CI (`.github/workflows/ci.yml`, on every push and pull request), and the same checks by hand:

| Job | Command |
|---|---|
| rust | `cargo fmt --all --check`; `cargo clippy --workspace --all-targets -- -D warnings`; `cargo test --workspace`; `cargo test -p poucet-core -p poucet-engine --features scalar-reference` |
| wasm | `cargo test --release --target wasm32-unknown-unknown -p poucet-core -p poucet-engine -p poucet-web`; `scripts/build_wasm.sh --with-relaxed` |
| python | `uv sync --frozen && uv run --frozen pytest` |
| web | `scripts/build_wasm.sh`; `cd web && npm ci && npm run build` (artifact `web-dist`) |
| parity | `scripts/parity.sh --type f32` and `--type q8_0` with `--wasm-pkg target/wasm-pkg --webslm target/webslm` (gate PW); the Q8_0-weights run is reported, not gating |
| demo session | `node --experimental-transform-types web/tests/session.node.ts --pkg target/wasm-pkg/node --webslm target/webslm --models target/models` on the manifest's files at the pinned revision |

The fixture-scale dry run of every job (gate J0) is `bash scripts/dry_run_all.sh` (about a minute).
