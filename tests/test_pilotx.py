"""The readings and the comparison rule of the exploratory pilot (issue #37, outside prereg-v1)."""

import json

import pytest

from neoteny.pilotx import _beats, item_sums, paired_bootstrap, report


def test_item_sums_and_paired_bootstrap():
    rows = [{"cls": "RET", "item": f"i{k}", "closed": 1.0 if k < 6 else 0.0} for k in range(10)]
    rows += [{"cls": "ONE", "item": "o", "closed": 1.0}]
    x = item_sums(rows)
    assert len(x) == 10 and x["i0"] == (1.0, 1)
    y = item_sums([dict(r, closed=1.0 if r["item"] in ("i0", "i1") else 0.0) for r in rows])
    c = paired_bootstrap(x, y, n=2000)
    assert c["items"] == 10 and c["diff"] == pytest.approx(40.0)
    assert c["lo"] <= 40.0 <= c["hi"] and c["lo"] > 0
    same = paired_bootstrap(x, x, n=500)
    assert same["diff"] == 0.0 and same["lo"] == 0.0 and same["hi"] == 0.0
    assert paired_bootstrap({}, x)["items"] == 0


def test_rule_needs_every_seed():
    up = {"items": 50, "diff": 5.0, "lo": 1.0, "hi": 9.0}
    small = {"items": 50, "diff": 2.0, "lo": 0.5, "hi": 3.5}
    down = {"items": 50, "diff": -5.0, "lo": -9.0, "hi": -1.0}
    wide = {"items": 50, "diff": 5.0, "lo": -1.0, "hi": 11.0}
    assert _beats([up, up]) == 1 and _beats([down, down]) == -1
    assert _beats([up, small]) == 0 and _beats([up, wide]) == 0 and _beats([up, down]) == 0 and _beats([]) == 0


def _write_arm(root, arm, ret, lierep=0.0, folded_cls=None, canon=0.9, gest_canon=0.9):
    d = root / "arms" / arm.replace("'", "prime")
    d.mkdir(parents=True, exist_ok=True)
    ev = {"gestation_closed_em": {"RET": {"closed_em": 0.0}},
          "classes": {"RET": {"closed_em": sum(ret) / len(ret), "open_em": 0.5, "system_em": 0.5, "n": len(ret)},
                      "LIEREP": {"closed_em": lierep}},
          "store": {"live_size": 10, "reserve_size": 2, "folded": {}}, "memory_mass_ret": 0.3,
          "old_abilities": {"now": {"canon_em": canon, "blimp": 0.66}, "gestation": {"canon_em": gest_canon, "blimp": 0.66}}}
    (d / "eval_0002.json").write_text(json.dumps(ev))
    (d / "eval_0001.json").write_text(json.dumps(ev))
    rows = [{"cls": "RET", "item": f"r{k}", "closed": float(v)} for k, v in enumerate(ret)]
    (d / "eval_0002_rows.json").write_text(json.dumps(rows))
    for n in (1, 2):
        (d / f"night_{n:04d}.json").write_text(json.dumps({"committed": True, "scale": 0.5, "selected": [1, 2], "folded": [1, 2],
                                                          "released": [], "selected_classes": folded_cls or {"RET": 2},
                                                          "budget": {"share": 0.0}, "tries": []}))


def test_report_on_two_seeds(tmp_path):
    runs = {}
    for s in ("seed0", "seed1"):
        r = tmp_path / s
        _write_arm(r, "A", [1] * 30 + [0] * 10)
        _write_arm(r, "B", [1] * 10 + [0] * 30, lierep=0.2, folded_cls={"ONE": 1, "LIEREP": 1})
        _write_arm(r, "B'", [1] * 12 + [0] * 28, lierep=0.3, folded_cls={"RET": 1, "NOISE": 1})
        _write_arm(r, "C", [1] * 5 + [0] * 35, canon=0.8)
        runs[s] = r
    rep = report(runs, ["A", "B", "B'", "C"], 2, [1, 2], n_boot=500)
    assert rep["verdict"] == "supported: A ahead of both B and B'"
    assert rep["comparisons"]["A vs B"]["outcome"] == 1 and rep["against_random"] == {"A": 1, "B": 1, "B'": 1}
    rb = rep["readings"]["seed0"]["B"]
    assert rb["folded_one"] == 2 and rb["folded_lies"] == 2 and rb["wasted_share"] == 1.0 and rb["folded_total"] == 4
    assert rep["readings"]["seed0"]["B'"]["folded_noise"] == 2 and rep["readings"]["seed0"]["B'"]["wasted_share"] == 0.5
    assert rep["secondary"]["seed0"]["lie"] is True and rep["secondary"]["seed0"]["budget"] is True
    assert rep["keep"]["C/seed0"]["canon"] is False and rep["keep"]["A/seed0"]["pass"] is True
    assert [c["night"] for c in rep["readings"]["seed1"]["A"]["curves"]] == [1, 2]
    assert rep["readings"]["seed0"]["C"]["canon_cost_points"] == pytest.approx(10.0)
    assert rep["readings"]["seed0"]["A"]["ret_items_gained_per_fold"] == pytest.approx(30 / 4)  # 30 probes right, 4 folds


def test_pilot_tau_open_override_defaults_off():
    from neoteny.pilot import PilotArgs

    assert PilotArgs(data="d", ckpt="c", out="o").tau_open is None


def test_available_cpus_is_positive():
    from neoteny.jobsutil import available_cpus

    assert available_cpus() >= 1
