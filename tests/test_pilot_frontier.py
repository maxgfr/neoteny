"""Pilot v3's reading at a fixed canon cost (issue #54, prereg/prereg-v3.md): `scripts/pilot_frontier.py`
on synthetic reports, and the frontier data `neoteny.pilotx.report` embeds when canon per fact exists."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from neoteny.pilotx import frontier_data, parse_eval_nights, report

_spec = importlib.util.spec_from_file_location("pilot_frontier", Path(__file__).parents[1] / "scripts" / "pilot_frontier.py")
pf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pf)

N_CANON, N_RET, GEST_CANON = 200, 400, 180


def _bits(k: int, n: int = N_CANON) -> str:
    return "1" * k + "0" * (n - k)


def _arm(lost: list[int], right: list[int]) -> dict:
    """Frontier data of one arm: canon facts lost and RET items answered at nights 1, 2, ...
    (one probe per item, the gestation model answers none)."""
    nights = list(range(1, len(lost) + 1))
    return {"nights": nights, "ret_items": [f"r{i:03d}" for i in range(N_RET)], "ret_probes": [1] * N_RET,
            "ret_gestation": [0.0] * N_RET, "canon_facts": list(range(N_CANON)),
            "ret": {str(n): [1.0] * k + [0.0] * (N_RET - k) for n, k in zip(nights, right)},
            "canon": {str(n): _bits(GEST_CANON - k) for n, k in zip(nights, lost)},
            "canon_gestation": {str(n): _bits(GEST_CANON) for n in nights}}


def _seed() -> dict:
    # costs (points): one canon fact is 0.5 point; A and A-u 4 then 8, B' 4 then 8, C 2 then 3
    return {"A": _arm([8, 16], [80, 160]), "A-u": _arm([8, 16], [80, 160]), "B'": _arm([8, 16], [4, 8]),
            "C": _arm([4, 6], [40, 60])}


def _readings() -> dict:
    nights = [{"night": 1, "committed": True, "a": 0.5}, {"night": 2, "committed": False, "a": None}]
    r = {"ret_closed": 0.40, "ret_gest_closed": 0.0, "canon_cost_points": 8.0, "ret_items_gained_per_fold": 2.0,
         "folded_by_class": {"RET": 60, "NOISE": 20}, "folded_total": 80, "nights_rejected": 1, "nights": nights}
    return {a: dict(r) for a in ("A", "A-u", "B'", "C")}


def _report(seeds=("seed0", "seed1")) -> dict:
    return {"night": 2, "arms": ["A", "A-u", "B'", "C"], "seeds": list(seeds),
            "frontier_data": {s: _seed() for s in seeds}, "readings": {s: _readings() for s in seeds},
            "comparisons": {"A vs B'": {"by_seed": [], "outcome": 1}}}


def test_at_cost_reads_the_first_crossing_on_a_straight_line():
    cost = np.array([[0.0, 4.0, 8.0], [0.0, 7.0, 5.0], [0.0, 2.0, 3.0]])
    ret = np.array([[0.0, 20.0, 40.0], [1.0, 8.0, 50.0], [0.0, 5.0, 9.0]])
    got = pf.at_cost(cost, ret, 6.0)
    assert got[0] == pytest.approx(30.0)
    assert got[1] == pytest.approx(1.0 + 6.0 / 7.0 * 7.0)  # the first night that reaches 6, not a later one
    assert np.isnan(got[2])  # never reaches 6 points
    assert pf.at_cost(cost[:1], ret[:1], 4.0)[0] == pytest.approx(20.0)  # reached exactly on a night


def test_rule_needs_both_seeds_and_a_reading():
    up = {"diff": 5.0, "lo": 1.0, "hi": 9.0}
    small = {"diff": 2.0, "lo": 0.5, "hi": 3.5}
    down = {"diff": -5.0, "lo": -9.0, "hi": -1.0}
    none = {"diff": None, "lo": None, "hi": None}
    assert pf.rule([up, up]) == 1 and pf.rule([down, down]) == -1
    assert pf.rule([up, small]) == 0 and pf.rule([up, none]) == 0 and pf.rule([up]) is None


def test_reading_two_seeds():
    res = pf.read_report(_report(), n_boot=400)
    r = res["readings"]["seed0"]
    assert r["nights"] == [0, 1, 2] and r["canon_facts"] == N_CANON and r["ret_items"] == N_RET
    assert r["frontier"]["A"]["cost"] == pytest.approx([0.0, 4.0, 8.0])
    assert r["frontier"]["A"]["ret"] == pytest.approx([0.0, 20.0, 40.0])
    six = r["at_cost"]["6.0"]
    assert six["arms"]["A"]["ret"] == pytest.approx(30.0) and six["arms"]["B'"]["ret"] == pytest.approx(1.5)
    assert six["arms"]["C"]["ret"] is None and six["arms"]["C"]["not_reached"] == {"night": 2, "ret": 15.0, "cost": 3.0}
    assert six["pairs"]["A - B'"]["diff"] == pytest.approx(28.5) and six["pairs"]["A - B'"]["lo"] > 3
    assert six["pairs"]["A - A-u"]["diff"] == 0.0 and six["pairs"]["A - A-u"]["lo"] == 0.0
    rule = res["rule"]["6.0"]
    assert rule["hypothesis"] == "supported: A ahead of B'"
    assert rule["dose"] == "not separated"  # identical arms
    assert rule["against_random"] == {"A": "not separated", "A-u": "not separated", "B'": "not separated"}  # C not reached
    assert res["sensitivity"] == [4.0, 8.0] and set(res["rule"]) == {"6.0", "4.0", "8.0"}
    assert res["rule"]["4.0"]["pairs"]["A - C"] == "not separated"  # C reaches 3 points only
    assert res["night"]["hypothesis"] == "supported: A ahead of B'"  # the report's comparisons at its night
    assert res["night"]["dose"] == "not run (A or A-u absent)" and res["night"]["against_random"]["A"] == "not run"
    sec = res["secondary"]["seed1"]["A"]
    assert sec["ret_em_per_canon_point"] == pytest.approx(5.0) and sec["ret_gained_per_canon_point"] == pytest.approx(5.0)
    assert sec["ret_share_of_folds"] == pytest.approx(0.75) and sec["scales"] == [0.5, None]
    assert sec["ret_probes_gained_per_fold"] == 2.0 and sec["nights_rejected"] == 1


def test_svg_draws_one_panel_per_seed_and_one_line_per_arm(tmp_path):
    res = pf.read_report(_report(), n_boot=50)
    out = tmp_path / "f.svg"
    pf.svg(res, out)
    text = out.read_text()
    assert text.startswith("<svg") and text.rstrip().endswith("</svg>")
    assert text.count("<polyline") == 2 * 4  # two seeds, four arms
    assert "seed 0" in text and "seed 1" in text and "A-u (A's selection, uniform dose)" in text


def test_one_seed_gives_no_verdict():
    res = pf.read_report(_report(("seed0",)), n_boot=200)
    assert res["one_seed"] is True
    assert res["rule"]["6.0"]["hypothesis"] == "no verdict (one seed)"
    assert res["rule"]["6.0"]["pairs"]["A - B'"] == "no verdict (one seed)"
    assert res["night"]["hypothesis"] == "no verdict (one seed)"
    assert res["readings"]["seed0"]["at_cost"]["6.0"]["pairs"]["A - B'"]["diff"] == pytest.approx(28.5)


def test_report_without_canon_per_fact_is_refused():
    rep = _report()
    del rep["frontier_data"]
    with pytest.raises(SystemExit):
        pf.read_report(rep, n_boot=10)
    rep = _report()
    rep["frontier_data"]["seed0"]["C"]["canon_facts"] = list(range(1, N_CANON + 1))
    with pytest.raises(SystemExit):
        pf.read_report(rep, n_boot=10)


def test_parse_eval_nights():
    assert parse_eval_nights("all", 8) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert parse_eval_nights("1,2,4,8", 8) == [1, 2, 4, 8]


def _write_run(root: Path, arm: str, nights=(1, 2), canon=True):
    d = root / "arms" / arm.replace("'", "prime")
    d.mkdir(parents=True, exist_ok=True)
    for n in nights:
        ev = {"gestation_closed_em": {"RET": {"closed_em": 0.0}},
              "classes": {"RET": {"closed_em": 0.5, "open_em": 0.5, "system_em": 0.5, "n": 4}},
              "store": {"live_size": 10, "reserve_size": 2, "folded": {}}, "memory_mass_ret": 0.3,
              "old_abilities": {"now": {"canon_em": 0.5, "blimp": 0.66}, "gestation": {"canon_em": 0.75, "blimp": 0.66}}}
        (d / f"eval_{n:04d}.json").write_text(json.dumps(ev))
        rows = [{"cls": "RET", "item": f"r{k}", "closed": float(k < 2), "gestation_closed": k == 0} for k in range(4)]
        rows.append({"cls": "ONE", "item": "o", "closed": 1.0, "gestation_closed": True})
        (d / f"eval_{n:04d}_rows.json").write_text(json.dumps(rows))
        if canon:
            crow = [{"fact": f"f{k}", "frame": "q", "now": int(k < 2), "gestation": int(k < 3)} for k in range(4)]
            (d / f"eval_{n:04d}_canon.json").write_text(json.dumps({"night": n, "rows": crow}))
        (d / f"night_{n:04d}.json").write_text(json.dumps({"committed": True, "scale": 1.0, "selected": [1], "folded": [1],
                                                          "released": [], "selected_classes": {"RET": 1},
                                                          "budget": {"share": 0.0}, "tries": []}))


def test_report_embeds_frontier_data_only_with_canon_per_fact(tmp_path):
    for arm in ("A", "A-u"):
        _write_run(tmp_path / "with" / "seed0", arm)
        _write_run(tmp_path / "without" / "seed0", arm, canon=False)
    fd = frontier_data(tmp_path / "with" / "seed0", "A-u", [1, 2])
    assert fd["nights"] == [1, 2] and fd["ret_items"] == ["r0", "r1", "r2", "r3"] and fd["ret_probes"] == [1, 1, 1, 1]
    assert fd["ret"]["2"] == [1.0, 1.0, 0.0, 0.0] and fd["ret_gestation"] == [1.0, 0.0, 0.0, 0.0]
    assert fd["canon"]["1"] == "1100" and fd["canon_gestation"]["1"] == "1110" and fd["canon_facts"] == ["f0", "f1", "f2", "f3"]
    rep = report({"seed0": tmp_path / "with" / "seed0"}, ["A", "A-u"], 2, [1, 2], n_boot=50)
    assert rep["frontier_data"]["seed0"]["A"]["nights"] == [1, 2]
    old = report({"seed0": tmp_path / "without" / "seed0"}, ["A", "A-u"], 2, [1, 2], n_boot=50)
    assert "frontier_data" not in old  # the reports of pilots #37, #42 and v2 are unchanged
    res = pf.read_report(json.loads(json.dumps(rep)), n_boot=100)
    assert res["readings"]["seed0"]["frontier"]["A"]["cost"] == pytest.approx([0.0, 25.0, 25.0])
    assert res["readings"]["seed0"]["frontier"]["A"]["ret"] == pytest.approx([25.0, 50.0, 50.0])
