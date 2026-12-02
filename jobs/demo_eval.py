# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "neoteny @ https://github.com/maxgfr/neoteny/archive/NEOTENY_COMMIT.zip",
# ]
#
# [tool.hf-jobs]
# flavor  = "cpu-upgrade"
# timeout = "90m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""Readings of the demo build (issue #24, exploratory, outside prereg-v1).

Each model (`--model label=path`; a gestation checkpoint is read as its Q8_0 export with the day
constants of `--gates` in its keys, as every step after gestation reads a base, SPEC §8.1; a GGUF
is read as is) is read in two parts:

- `world` (GPU if there is one): G0 on the dev world (512 facts, store of 2,048, held-out
  question frames, as jobs/eval_g0.py), canon EM (512 canon facts, closed book), BLiMP (all
  pairs) and human perplexity (the first 262,144 dev tokens);
- `day` (CPU, fp32): the M6 day-path procedure (neoteny.demo.reading) on the chosen sets, once per
  value of τ_open in `--tau-open` (`gates`: the gates file's own value; a number: that value; the
  rest of the day constants and the readout constants always come from `--gates`). Sets:
  `visitor_dev`, `visitor_test` (the visits of `visitor_world/eval_{dev,test}.jsonl`), `probe` (the
  314 items of `visitor_probe/visitor_probe.jsonl`, the final test), `control` (80 dev-world facts
  in gestation frames with questions about 32 dev facts never stated).

Outputs under `<out>/<label>/`: `world.json`, `day_<tau>_<set>.json` (summary) and
`day_<tau>_<set>.rows.jsonl`. A file that exists is not computed again.

    uv run scripts/launch.py jobs/demo_eval.py --ref <commit> -- --out /mnt/runs/demo/eval \\
        --model base=/mnt/runs/g0/seed0/base.q8_0.gguf --model s1000=/mnt/runs/demo/seed0/ckpt_1000.pt \\
        --parts day --sets visitor_dev,control --tau-open gates,-1 --gates /mnt/runs/thr/gates.derived.yaml \\
        --gates-sha256 d92413469013901238ec81ce8e09e374710b0890750220652383683ae407676d
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

from neoteny.demo.reading import control_visits, probe_visits, read_visits, summarise
from neoteny.jobsutil import Timer, device_auto, env_info, gates_for_job, load_base, load_data, sha256_file, write_json

PROBE_REVISION = "47c3508f6a1986857c3056fc747aad31641496da"


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/k0c/data-a3")
    ap.add_argument("--tokenizer-name", default="tokenizer")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append", required=True, help="label=path (checkpoint or GGUF)")
    ap.add_argument("--gates", default="/mnt/runs/thr/gates.derived.yaml")
    ap.add_argument("--gates-sha256", required=True)
    ap.add_argument("--parts", default="world,day")
    ap.add_argument("--sets", default="visitor_dev,control")
    ap.add_argument("--tau-open", default="gates")
    ap.add_argument("--dataset", default="maxgfr/neoteny-world")
    ap.add_argument("--world-revision", default=None)
    ap.add_argument("--probe-revision", default=PROBE_REVISION)
    ap.add_argument("--live-cap", type=int, default=2048)
    ap.add_argument("--reserve-cap", type=int, default=8192)
    ap.add_argument("--max-visits", type=int, default=0, help="first N visits of each visitor set (0: all)")
    ap.add_argument("--blimp", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    g = gates_for_job(a.gates, a.gates_sha256)
    from neoteny.jobsutil import day_constants

    consts = day_constants(g, live_cap=a.live_cap, reserve_cap=a.reserve_cap)
    readout_c = (float(g["need_temperature"]), float(g["theta_memory"]), float(g["theta_habit"]))
    data = load_data(a.data, a.tokenizer_name)
    parts = set(a.parts.split(","))
    sets = [s for s in a.sets.split(",") if s]
    out = Path(a.out)
    from huggingface_hub import hf_hub_download

    def visits_of(name: str) -> list[dict]:
        if name in ("visitor_dev", "visitor_test"):
            p = hf_hub_download(a.dataset, f"visitor_world/eval_{name.split('_')[1]}.jsonl", repo_type="dataset",
                                revision=a.world_revision)
            v = load_jsonl(Path(p))
            return v[: a.max_visits] if a.max_visits else v
        if name == "probe":
            p = hf_hub_download(a.dataset, "visitor_probe/visitor_probe.jsonl", repo_type="dataset", revision=a.probe_revision)
            return probe_visits(load_jsonl(Path(p)))
        if name == "control":
            return control_visits(data, 80, group=20, unknown=8, seed=0)
        raise SystemExit(f"unknown set {name}")

    taus = []
    for t in a.tau_open.split(","):
        taus.append(("gates", consts.tau_open) if t == "gates" else (t, float(t)))
    for spec in a.model:
        label, path = spec.split("=", 1)
        d = out / label
        d.mkdir(parents=True, exist_ok=True)
        model, base_sha, base_file = load_base(path, data, g, "q8_0", d)
        print(f"{label}: {path} -> {base_file} ({base_sha})", flush=True)
        if "world" in parts and not (d / "world.json").exists():
            from neoteny.eval.blimp import blimp_accuracy, load_blimp, sample_pairs
            from neoteny.eval.metrics import perplexity
            from neoteny.eval.reading_gates import dev_builder, g0, g0c

            t = Timer()
            dev = device_auto(a.device)
            m = model.to(dev)
            pairs = load_blimp(Path(a.data) / "blimp" / "blimp.jsonl")
            if a.blimp:
                pairs = sample_pairs(pairs, a.blimp, 0)
            r = {"label": label, "path": path, "base": str(base_file), "base_sha256": base_sha, "env": env_info()}
            r["g0"] = g0(m, dev_builder(data, m.cfg.context, seed=0), 512, 2048)
            r["g0c"] = g0c(m, data, 512)
            r["blimp"] = {k: v for k, v in blimp_accuracy(m, data.tok, pairs).items() if k != "right"}
            r["ppl"] = perplexity(m, np.asarray(data.human_tokens("dev"), dtype=np.int64)[:262144], m.cfg.context)
            r["seconds"] = t()
            write_json(d / "world.json", r)
            print("WORLD", label, json.dumps({k: r[k] for k in ("g0", "g0c", "blimp", "ppl")}), flush=True)
            model = m.cpu()
        if "day" in parts:
            model = model.cpu().float().eval()
            for tname, tval in taus:
                c = dataclasses.replace(consts, tau_open=tval)
                for s in sets:
                    dst = d / f"day_{tname}_{s}.json"
                    if dst.exists():
                        continue
                    t = Timer()
                    rows = read_visits(model, data.tok, c, visits_of(s), readout_c, set_name=s)
                    summ = {"label": label, "path": path, "base_sha256": base_sha, "set": s, "tau_open": tval,
                            "tau_name": tname, "gates_sha256": g.sha256, "readout": dict(zip(("T_c", "theta_m", "theta_h"), readout_c)),
                            "consts": dataclasses.asdict(c), "summary": summarise(rows), "seconds": t()}
                    with (d / f"day_{tname}_{s}.rows.jsonl").open("w") as f:
                        for r in rows:
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    write_json(dst, summ)
                    sm = summ["summary"]
                    print("DAY", label, tname, s, json.dumps({k: sm[k] for k in ("all", "unknown") if k in sm}), flush=True)
    write_json(out / f"done_{'_'.join(sorted(parts))}.json", {"models": a.model, "sets": sets, "taus": a.tau_open})


if __name__ == "__main__":
    main()
