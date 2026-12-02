# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "cpu-upgrade"
# timeout = "60m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""Gate G0's set read through the day path (issue #47): the same 512 held-out dev-world facts and
the same store of 2,048 pebbles as G0 (`neoteny.eval.reading_gates.g0`: the gold pebbles plus
sibling and random distractors), but the store is written with `Day.teach` (keys from a fresh
context, q8, the day's duplicate rule) and every question is answered by the day's reader
(`neoteny.reading.Reader`, the read set of SPEC §2.5 with the conflict rule) under the derived day
constants, at each `--tau-open` given. G0 itself reads top-4 by address with no threshold.

No training. CPU, fp32. Outputs `<out>/g0_day.json` (one block per τ_open) and `<out>/rows.jsonl`.

    uv run scripts/launch.py jobs/g0_day.py --ref <commit> -- --gates /mnt/runs/thr-47/gates.derived.yaml \\
        --gates-sha256 <sha> --tau-open derived 0.6441469 0.8787 -1 --out /mnt/runs/g0-day-47
    # fixture dry run:
    uv run python jobs/g0_day.py --data runs/j0/data --tokenizer-name tokenizer-fixture --ckpt runs/j0/out/gest/seed0/ckpt_8.pt \\
        --gates runs/j0/out/thr/gates.derived.yaml --gates-sha256 unregistered --n-facts 16 --store-size 32 --out runs/j0/out/g0_day
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

from neoteny.data.episodes import build_eval_set, normalise_answer
from neoteny.day import Day
from neoteny.eval.reading_gates import dev_builder
from neoteny.jobsutil import Timer, day_constants, env_info, gates_for_job, load_base, load_data, write_json
from neoteny.reading import Reader, StoreTensors
from neoteny.store import Store


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/k0c/data-a3")
    ap.add_argument("--tokenizer-name", default="tokenizer")
    ap.add_argument("--ckpt", default="/mnt/runs/g0/seed0/base.q8_0.gguf", help="the canonical base (SPEC §8.1)")
    ap.add_argument("--base-quant", default="q8_0")
    ap.add_argument("--gates", required=True, help="a gates file with the derived day constants")
    ap.add_argument("--gates-sha256", required=True)
    ap.add_argument("--tau-open", nargs="+", default=["derived", "-1"],
                    help="τ_open values to read at; 'derived' is the gates file's")
    ap.add_argument("--n-facts", type=int, default=512, help="G0's")
    ap.add_argument("--store-size", type=int, default=2048, help="G0's")
    ap.add_argument("--set-seed", type=int, default=1234, help="G0's evaluation-set seed")
    ap.add_argument("--seed", type=int, default=0, help="the builder's seed (G0's)")
    ap.add_argument("--clock", type=int, default=1_767_225_600)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="/mnt/runs/g0-day")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    if a.threads:
        torch.set_num_threads(a.threads)
    t = Timer()
    g = gates_for_job(a.gates, a.gates_sha256)
    data = load_data(a.data, a.tokenizer_name)
    out = Path(a.out)
    model, base_sha, base_file = load_base(a.ckpt, data, g, a.base_quant, out)
    model = model.float().eval()
    cfg = model.cfg
    # the whole G0 store fits: the caps of the derived constants are those of a day's admissions
    consts = day_constants(g, live_cap=4 * a.store_size, reserve_cap=16 * a.store_size)
    taus = [float(consts.tau_open) if x == "derived" else float(x) for x in a.tau_open]

    builder = dev_builder(data, cfg.context, seed=a.seed)
    per_group = max(1, min(a.n_facts, a.store_size // 4))  # as reading_gates.g0
    es = build_eval_set(builder, a.n_facts, a.store_size, per_group, seed=a.set_seed)
    groups = np.asarray(es["groups"])
    ans = [normalise_answer(x) for x in es["answers"]]
    nl = data.newline
    per_tau: dict[float, list[bool]] = {x: [False] * len(ans) for x in taus}
    closed = [False] * len(ans)
    gold_cos, gold_rank, top1_cos, mass0 = ([0.0] * len(ans) for _ in range(4))
    texts: dict[float, list[str]] = {x: [""] * len(ans) for x in taus}
    n_written = 0
    dec = lambda r: normalise_answer(data.tok.decode(r["tokens"]))  # noqa: E731
    for gi in sorted(set(groups.tolist())):
        qs = [i for i in range(len(ans)) if groups[i] == gi]
        rows = [k for k in range(len(es["peb"].seqs)) if es["peb"].group[k] == gi]
        store = Store(consts.ring_size, cfg.addr_dim)
        day = Day(model, store, consts, data.tok, newline_id=nl, clock=a.clock)
        pid_of = {}
        for k in rows:
            s0, n = es["peb"].span_start[k], es["peb"].span_len[k]
            seq = es["peb"].seqs[k]
            pid_of[k] = day.teach_tokens(seq[1:s0], seq[s0 : s0 + n], "world")
        n_written += len(store.live)
        prompts = [es["prompts"][i] for i in qs]
        max_new = [es["max_new"][i] for i in qs]
        for x in taus:
            gen = Reader(model, store, dataclasses.replace(consts, tau_open=x)).generate(prompts, max_new, nl, "open")
            for j, i in enumerate(qs):
                texts[x][i] = dec(gen[j])
                per_tau[x][i] = texts[x][i] == ans[i]
                if x == taus[0]:
                    mass0[i] = gen[j]["mass0"]
        gen_c = Reader(model, store, consts).generate(prompts, max_new, nl, "closed")
        st = StoreTensors.live(store, cfg, "cpu")
        col = {pid: j for j, pid in enumerate(st.ids)}
        for j, i in enumerate(qs):
            closed[i] = dec(gen_c[j]) == ans[i]
            av = model(torch.tensor([prompts[j]]))["a"][0, -1].float()
            cos = (st.A @ av).numpy()
            gc = float(cos[col[pid_of[es["gold_peb"][i]]]])
            gold_cos[i], gold_rank[i], top1_cos[i] = gc, int((cos > gc).sum()) + 1, float(cos.max())
        print(f"group {gi}: {len(rows)} pebbles taught, {len(store.live)} live; "
              + ", ".join(f"τ {x:.4f}: {np.mean([per_tau[x][i] for i in qs]):.3f}" for x in taus), flush=True)

    gc = np.asarray(gold_cos)
    readings = []
    for x in taus:
        readings.append({"tau_open": x, "em_open": float(np.mean(per_tau[x])), "n": len(ans),
                         "gold_cos_at_or_above": float(np.mean(gc >= np.float32(x)))})
    summary = {
        "env": env_info(), "gates": a.gates, "gates_sha256": g.sha256, "gates_registered": g.registered,
        "base": str(base_file), "base_sha256": base_sha, "n_facts": len(ans), "store_size": a.store_size,
        "per_group": per_group, "set_seed": a.set_seed, "seed": a.seed, "pebbles_live": n_written,
        "consts": {k: getattr(consts, k) for k in consts.__dataclass_fields__},
        "readings": readings, "em_closed": float(np.mean(closed)),
        "gold_cos": {"mean": float(gc.mean()), "median": float(np.median(gc))},
        "gold_rank1": float(np.mean(np.asarray(gold_rank) == 1)), "gold_recall_at_4": float(np.mean(np.asarray(gold_rank) <= 4)),
        "seconds": t(),
    }
    write_json(out / "g0_day.json", summary)
    with (out / "rows.jsonl").open("w") as f:
        for i in range(len(ans)):
            f.write(json.dumps({"answer": es["answers"][i], "group": int(groups[i]), "gold_cos": gold_cos[i],
                                "gold_rank": gold_rank[i], "top1_cos": top1_cos[i], "mass0": mass0[i], "closed": closed[i],
                                **{f"open@{x:g}": texts[x][i] for x in taus},
                                **{f"em@{x:g}": per_tau[x][i] for x in taus}}, ensure_ascii=False) + "\n")
    print("SUMMARY", json.dumps({k: summary[k] for k in ("readings", "em_closed", "gold_cos", "gold_rank1",
                                                          "gold_recall_at_4", "pebbles_live", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
