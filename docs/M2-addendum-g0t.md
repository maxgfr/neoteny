# M2 addendum: G0t read with raw windows (exploratory)

**Exploratory, outside the pre-registration `prereg-v1`. The registered verdict of G0t is
unchanged: failed** (docs/M2.md: perplexity ratio 2.43, bound 1.05; BLiMP 1.5 points, bound 2).

## Why

M5a (docs/M5a.md, "Perplexity diagnostic") found that every perplexity of the project so far puts
`<|bos|>` before text cut from the middle of a document (`neoteny.eval.metrics.perplexity`: BOS,
then 255 tokens). Gestation never showed the base that: its human-text batches are raw 256-token
windows, and `<|bos|>` opens an episode. Read that way the base is out of distribution (94.0
against 50.2 on the suite's slice). G0t compared the gestating model with a no-store twin trained on
human text only, as raw windows, and read both with BOS; the twin does not depend on what `<|bos|>`
announces, the gestating model does.

## Reading

Job `6b0ebc016c5d61fff1931c31` (`jobs/g0t_raw.py`, cpu-upgrade, 209 s, about $0.002): G0t's slice
(the first 65,536 dev tokens) and G0t's 2,000 BLiMP pairs, the checkpoints as G0t read them (fp32,
CPU), store off, in two conventions of `neoteny.suite.window_nll`: `bos` (M2's and G0t's: BOS, then
255 tokens) and `raw` (gestation's human batches: 256 raw tokens, the first one context only). The
same 65,535 tokens are scored in both, shifted by one. Outputs: `runs/twin/g0t_raw/g0t_raw.json`.

| | perplexity, BOS (as registered) | perplexity, raw windows | BLiMP |
|---|---|---|---|
| main run, step 1,500 (G0t's comparison) | 102.2 | 45.8 | 60.0% |
| canonical base (seed 0, step 6,000) | 97.6 | 34.0 | 68.6% |
| no-store twin, step 902 | 42.1 | 41.2 | 61.5% |
| **ratio main 1,500 / twin** (bound 1.05) | **2.43** | **1.11** | 1.5 points below |
| ratio canonical base / twin | 2.32 | 0.82 | 7.1 points above |

The BOS readings reproduce G0t exactly (102.2, 42.1, ratio 2.43).

## Read

- Most of G0t's gap was the convention. Read the way both models were trained on human text, the
  main run at step 1,500 has a perplexity 1.11 times the twin's, not 2.43. That is still above the
  registered bound of 1.05, so G0t would fail on this convention too, narrowly. BLiMP has no such
  convention to change: it scores whole sentences, which do start a text.
- The twin hardly depends on the convention (42.1 against 41.2). The gestating models do (102.2
  against 45.8; 97.6 against 34.0): to them `<|bos|>` announces an episode, not human text.
- The canonical base, after its whole gestation, is below the twin on raw windows (34.0 against
  41.2) and 7.1 points above it on BLiMP. It has also seen about four times the twin's human tokens,
  so this is no matched comparison.
- **The twin's learning-rate schedule** (already stated in docs/M2.md and unchanged here): the
  twin ran its whole schedule, warm-up then cosine decay to 6e-5, within its 902 steps. The main
  run at step 1,500 was at 92% of its peak learning rate, with 4,500 steps of decay ahead. Even on
  raw windows, the comparison does not separate the cost of the memory from the cost of reading a
  checkpoint in mid-schedule. The remaining ratio of 1.11 is an upper bound on the cost of the
  memory at matched human tokens, not a measure of it.
- Later readings that compare perplexities across models trained differently should state the
  convention; for the base and its habits, raw windows are the format they were trained on.

```sh
uv run scripts/launch.py jobs/g0t_raw.py --ref <commit> --mode image -- --out /mnt/runs/twin/g0t_raw
```
