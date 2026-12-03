"""Pilot v3 end to end at fixture size (issue #54, prereg/prereg-v3.md), as it is launched: the
driver runs the days and each night with its evaluation in a process of its own (`--night-runner
local`, the stand-in for the night jobs), arms A, A-u, B' and C, an evaluation after every night
(`--eval-nights all`), canon per fact; then `jobs/pilot_x_report.py` and `scripts/pilot_frontier.py`
on its report. Plumbing only: an untrained fixture model, synthetic text, and constants overridden
so that pebbles can earn (as gate J0 does); no number here means anything."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).parents[1]
ARMS = ["A", "A-u", "B'", "C"]


def _run(args: list[str], cwd: Path) -> None:
    r = subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, f"{args[0]} failed ({r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-5000:]}"


@pytest.fixture(scope="module")
def v3(tmp_path_factory):
    from neoteny.config import FIXTURE
    from neoteny.fixture import build
    from neoteny.model import Poucet

    tmp = tmp_path_factory.mktemp("v3")
    data = build(tmp / "data")
    torch.manual_seed(0)
    ckpt = tmp / "ckpt.pt"
    torch.save({"cfg": dict(FIXTURE.__dict__), "model": Poucet(FIXTURE).state_dict()}, ckpt)
    out = tmp / "out"
    run = out / "pilot-v3" / "seed0"
    # the command of prereg/prereg-v3.md at fixture size: same recipe, arms, evaluation nights, day
    # text and gates file (with the J0 overrides), a .pt base read as is, nights in local processes
    _run(["jobs/pilot.py", "--data", str(data), "--tokenizer-name", "tokenizer-fixture", "--out-root", str(out),
          "--run", "pilot-v3/seed0", "--ckpt", str(ckpt), "--base-quant", "none",
          "--gates", str(ROOT / "prereg" / "gates.rederived-47.yaml"), "--gates-sha256", "unregistered",
          "--override", "epsilon=0.001", "--override", "returns_required=1", "--override", "live_cap=24",
          "--override", "reserve_cap=48", "--override", "tau_open=0.5",
          "--recipe", "x", "--guard-em", "0", "--guard-blimp", "0", "--day-human", "dev_disjoint",
          "--arms", ",".join(ARMS), "--nights", "2", "--eval-nights", "all", "--views", "2", "--steps", "2",
          "--capacity", "full", "--seed", "0", "--procs", "1", "--M", "4", "--fixture",
          "--night-runner", "local", "--night-procs", "1"], ROOT)
    _run(["jobs/pilot_x_report.py", "--runs", str(run), "--arms", ",".join(ARMS), "--night", "2", "--eval-nights", "all",
          "--boot", "100", "--out", str(out / "pilot-v3" / "report.json")], ROOT)
    _run(["scripts/pilot_frontier.py", "--report", str(out / "pilot-v3" / "report.json"), "--boot", "200",
          "--out", str(out / "pilot-v3" / "frontier.json")], ROOT)
    return run


def test_every_arm_runs_every_night_and_is_evaluated_after_each(v3):
    prog = json.loads((v3 / "progress.json").read_text())
    assert prog["done"] == 2
    assert json.loads((v3 / "args.json").read_text())["eval_nights"] == [1, 2]
    assert json.loads((v3 / "args.json").read_text())["arms"] == ARMS
    assert len(prog["day_records"]["1"]["day_groups"]) == 1  # night 1: every lineage starts empty, one shared day
    for arm in ARMS:
        d = v3 / "arms" / arm.replace("'", "prime")
        for n in (1, 2):
            for f in (f"night_{n:04d}.json", f"habit-{n:04d}.gguf", f"eval_{n:04d}.json", f"eval_{n:04d}_rows.json",
                      f"eval_{n:04d}_canon.json"):
                assert (d / f).exists(), (arm, f)


def test_canon_per_fact_matches_the_canon_em(v3):
    for arm in ARMS:
        d = v3 / "arms" / arm.replace("'", "prime")
        for n in (1, 2):
            old = json.loads((d / f"eval_{n:04d}.json").read_text())["old_abilities"]
            rows = json.loads((d / f"eval_{n:04d}_canon.json").read_text())["rows"]
            assert rows and len({r["fact"] for r in rows}) == len(rows)  # one held-out frame per canon fact
            assert np.mean([r["now"] for r in rows]) == pytest.approx(old["now"]["canon_em"])
            assert np.mean([r["gestation"] for r in rows]) == pytest.approx(old["gestation"]["canon_em"])
            assert "canon_rows" not in old


def test_report_and_reading_at_a_fixed_canon_cost(v3):
    rep = json.loads((v3.parent / "report.json").read_text())
    assert set(rep["frontier_data"]["seed0"]) == set(ARMS)
    assert all(rep["frontier_data"]["seed0"][a]["nights"] == [1, 2] for a in ARMS)
    res = json.loads((v3.parent / "frontier.json").read_text())
    assert res["one_seed"] is True and res["cost"] == 6.0 and res["sensitivity"] == [4.0, 8.0]
    assert res["rule"]["6.0"]["hypothesis"] == "no verdict (one seed)"
    r = res["readings"]["seed0"]
    canon = json.loads((v3 / "arms" / "A" / "eval_0001_canon.json").read_text())["rows"]
    assert r["nights"] == [0, 1, 2] and r["canon_facts"] == len(canon)
    for a in ARMS:
        f = r["frontier"][a]
        assert len(f["cost"]) == 3 and f["cost"][0] == 0.0
        assert f["ret"][1] == pytest.approx(100.0 * rep["readings"]["seed0"][a]["curves"][0]["ret_closed"])
    assert set(res["secondary"]["seed0"]) == set(ARMS)


def test_defaults_keep_the_earlier_pilots():
    from neoteny.pilot import PilotArgs

    a = PilotArgs(data="d", ckpt="c", out="o")
    assert a.eval_nights == [1, 2, 4, 8, 10] and a.recipe == "registered" and a.day_human == "dev_disjoint"
