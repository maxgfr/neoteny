# Data provenance

Everything here is reproducible from pinned sources and seeds. Large files live under `data/`
(gitignored); only the small, validated GLM artefacts are committed (`neoteny/world/assets/`).

## Human corpus (SPEC §3.2)

| Source | Hub repository (dataset) | Revision | File | Bytes | sha256 |
|---|---|---|---|---|---|
| BabyLM 2026 strict, 100M | `BabyLM-community/BabyLM-2026-Strict` | `9e57baaaa91ac3c638746be14d1d5fa6c789f4cf` | `bnc_spoken.train.txt` | 39,534,314 | `4f6cc76f656d5666941852196e35fb5f060bcbb8abebb0b70fe17c3802428a0c` |
| | | | `childes.train.txt` | 152,297,628 | `d6c0e39e2c283bfa5489cde80031a4fb9237ca8065a8301580df10e3b6843a98` |
| | | | `gutenberg.train.txt` | 141,116,557 | `ee404a84c2f42e0cd52bdaa0366cf398328be1b038ede33d07851f69ea1c2837` |
| | | | `open_subtitles.train.txt` | 121,187,495 | `9aa48a9448ce6450238868537e4aab43065cca5dae94c948a189e5b802911929` |
| | | | `simple_wiki.train.txt` | 87,947,184 | `b7cd8fd945d3986c673bf92fa28df44bf8e4ea655c37c2cacd97cdd8a9146cf2` |
| | | | `switchboard.train.txt` | 1,219,017 | `2cb1ed1b47300893b29254081830899c80ac174278b1c1abcade2887821265b1` |
| Simple English Wikipedia | `wikimedia/wikipedia`, config `20231101.simple` | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | `20231101.simple/train-00000-of-00001.parquet` | 156,885,218 | `31bded16768a47c286becd292079122f5d7d4397a17b87d4250a00ccd581e6f0` |
| BLiMP (evaluation only, not downloaded yet) | `nyu-mll/blimp` | `877fba0801ffb7cbd8c39c1ff314a46f053f6036` | | | |

- `BabyLM-community/BabyLM-2026-Strict` is the official BabyLM 2026 strict-track training set
  (MIT; 100M words per its card, the detoxified 2026 release). It contains the six sources of
  §3.2 (CHILDES, BNC spoken, Gutenberg, OpenSubtitles, Simple English Wikipedia, Switchboard).
- Wikipedia (CC BY-SA 3.0 / GFDL) is de-duplicated against BabyLM: every Wikipedia paragraph
  whose normalised text (lower case, collapsed whitespace) appears as a line of BabyLM's
  `simple_wiki.train.txt` is removed, and an article left empty is dropped.
- Documents: BabyLM runs of non-empty lines cut at blank lines and every 64 lines; one Wikipedia
  article per document. Text is NFC-normalised, tabs become spaces.
- Splits: 1% of documents by hash for dev, 1% for test (sha256 of the document text, mod 100).

Built on the Mac (`data/memmap/meta.json`):

| Split | Documents | Words | Tokens (8,192 BPE, EOS after each document) |
|---|---:|---:|---:|
| train | 413,800 | 131,215,558 | 209,051,847 |
| dev | 4,154 | 1,301,002 | 2,076,836 |
| test | 4,136 | 1,295,493 | 2,070,398 |

By source (all splits, tokens): CHILDES 41.5M, Wikipedia (after de-duplication) 61.8M,
Gutenberg 37.9M, OpenSubtitles 36.3M, BabyLM simple_wiki 25.0M, BNC spoken 10.5M,
Switchboard 0.3M. Tokenising everything took 65 s. Memmap sha256: `human_train.bin`
`fb84979ed1627dc7aace7cbdf767715e51cc898a7fe9c871ab28d1f7d880db0c`, `human_dev.bin`
`60a74a7c5b3f0cc127eba14e2d68d62a664e0e425c5d7043340c37e73527a934`, `human_test.bin`
`b2ab875c29ba3cfd13b51ac267b1f3c266cd60af7dcc18954051aa532ba8465e`.

## Tokenizer (SPEC §3.4)

- `data/tokenizer/tokenizer.json`, 8,192 tokens, sha256
  `f724c456eaf63215dd155bbc1a85017cea0a2a8852922250463aeffe76ec5b5f`. Trained in 22 s on a
  hash-selected 35% of the train-split human documents (144,522 documents, 255M characters) plus
  the rendered train and canon world text and the name lists, seen 4 times (808,016 lines).
- `data/tokenizer-fixture/tokenizer.json`, 512 tokens for the 0.25M fixture, sha256
  `feed553ecf4bdba71dbb5b7fd1c2450176d9cbdc83e783ef873b1d0d143041bc` (5% of the documents, world
  text once).

On HF Jobs, `jobs/build_data.py` (job `6b0d73b46c5d61fff191571e`, cpu-upgrade, 4 min 9 s) runs
the same pipeline at a pinned commit and writes `data/` to `hf://buckets/maxgfr/neoteny/data/`;
its tokenizer is byte-identical to the Mac build (same sha256) and the memmaps have the same token
counts. The tokenizers are published in the dataset `maxgfr/neoteny-world` (`tokenizer/`,
`tokenizer-fixture/`), next to the GLM artefacts (`assets/`, `glm/`) and a dataset card.

Commands:

```sh
uv run python -c "from neoteny.data.corpus import download; download('data/raw')"
uv run python scripts/gen_world.py --out data/world                       # provisional world (tokenizer material)
uv run python scripts/build_tokenizer.py --no-length-check                  # data/tokenizer/tokenizer.json
uv run python scripts/gen_world.py --out data/world --tokenizer data/tokenizer/tokenizer.json   # final world
uv run python scripts/build_memmaps.py                                      # data/memmap/human_{train,dev,test}.{bin,idx}
uv run python scripts/build_tokenizer.py --vocab 512 --out data/tokenizer-fixture --human-fraction 0.05 --world-repeat 1 --no-length-check
```

## GLM 5.3 flash (SPEC §3.3)

Called from an empty temporary directory as `ccs with zai/glm-5.3-flash -p "<prompt>" < /dev/null`
(T0, T1) and `ccs with zai/glm-5.3-flash -p "<prompt>" --output-format json < /dev/null` (T2; the
reply text is the `result` field of the JSON envelope). Since T2, calls run at most 2 at a time,
under `nice -n 15` and 1 s apart: each call is a full CLI process, and 8-12 at once overloaded the
machine. Caches: `data/glm/t0.jsonl`, `data/glm/t1.jsonl`, `data/glm/t2_dev.jsonl` (every attempt,
raw output, reply text, parsed JSON, validation errors, latency), keyed by the prompt's sha256. Committed outputs: `neoteny/world/assets/relations.json`,
`classes.json`, `frames.json`, and `glm_provenance.json` (call counts and reject rates).

| Task | Prompts | Attempts | Rejected attempts | Reject rate | Output | Wall-clock (concurrency 8) |
|---|---:|---:|---:|---:|---|---|
| rate-limit probe | 40 | 40 | 0 | 0 | 37 calls/min at 4, 49 calls/min at 8 | 57 s |
| T0 schema | 11 | 11 | 0 | 0% | 40 relations; 12 colours, 12 months, 40 crafts | 146 s |
| T1 frames | 320 | 335 | 15 | 4.5% | 3,086 frames kept (1 invalid frame and 113 duplicates dropped, 3.6%) | 29 min |
| T2 paraphrases, dev | 1,296 | 1,511 | 215 (213 transport failures, 2 rejected replies) | 0.15% of replies | 1,296 of 1,296 items: RET 400, ONE 400, LIE1 200, LIEREP 170, REV 126 | 36 min at concurrency 2 (after a first pass at 12 hit the rate limit) |

Frames per kind: 1,154 statements, 1,132 questions, 400 reversed questions, 400 usage sentences
(at least 23, 25, 10 and 10 per relation). Mean latency per call: 63 s (T0), 41 s (T1).

T2 dev (issue #19): one statement, one question and its answer per fact-asserting item of the dev
stream, the value being the one the item asserts (the false value for LIE1 and LIEREP). The 213
transport failures are HTTP 429 rate-limit errors of a first pass at concurrency 12; they are not
replies and do not count toward the two retries. Mean reply latency 5.8 s; statements 12.8 words
and questions 10.1 words on average. The output is `data/glm/t2_dev_paraphrases.jsonl`, published
with the cache in `maxgfr/neoteny-world` (`t2/dev_paraphrases.jsonl`, `glm/t2_dev.jsonl`). The
pinned view pool `dev_views.jsonl` (PREREG §8) is left unchanged; consumers join the paraphrases
to it by item id. T2 for the test world is run once, in M7 (`--m7-test-once`).

The dataset `maxgfr/neoteny-world` was recreated at the project's close (2026-12-02, revision
`47c3508f6a1986857c3056fc747aad31641496da`): every file that a job reads is byte-identical to the
earlier revisions, and the GLM caches keep their prompts, replies and parsed values; only their
provenance strings were rewritten (`docs/REPORT.md`, transparency note; `REPRODUCE.md`).

## World (SPEC §3.1)

`scripts/gen_world.py --seed 20261130 --tokenizer data/tokenizer/tokenizer.json` writes the
worlds, streams, view pools and `manifest.json` (sha256 of every file), in 4 s.

| World | Entities | Facts |
|---|---:|---:|
| train | 60,000 | 200,000 |
| canon | 600 | 2,000 |
| dev | 2,400 | 8,000 |
| test | 6,000 | 20,000 |

- Every name and value is at most 3 tokens: names are drawn by rejection (2–3 syllables from the
  192-syllable inventory, at most 3 tokens); four GLM craft words longer than 3 tokens are
  removed from the class (`embroidery`, `woodcarving`, `stonecutting`, `silversmithing`), leaving
  36 crafts (`data/world/classes_used.json`).
- Streams: dev 10 days (3,998 lines, about 460 events a day once each human chunk is cut into two
  32-token events), test 30 days (13,884 lines); control streams for both. Test items per class:
  RET 1,200 (510 attacked), ONE 1,200, LIE1 600, LIEREP 510, REV 504, REDUNDANT 510.
- The test world is generated locally like the others. Its sha256 values (`test_*.jsonl` in
  `data/world/manifest.json`) are what goes into the pre-registration; pushing it to a private
  dataset is a later step.
