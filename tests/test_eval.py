"""Evaluation statistics (SPEC §5.3, §5.8) and the credit-signal measurement of issue #12."""

import numpy as np
import torch

from neoteny.eval import calibration as cal
from neoteny.eval.bootstrap import holm, paired_bootstrap, ratio_rule
from neoteny.eval.credit import CreditTracker, class_group, credit_readings, measure, merge, spearman, topk_overlap
from neoteny.eval.metrics import em


def test_em_normalises():
    assert em(" Togon.", "togon") and em("  red  ", "Red") and not em("Togos", "Togon")


def test_paired_bootstrap():
    rng = np.random.default_rng(0)
    a = (rng.random(600) < 0.6).astype(float)
    b = (rng.random(600) < 0.4).astype(float)
    r = paired_bootstrap(a, b, n=2000, seed=1)
    assert r["lo"] < r["diff"] < r["hi"] and r["excludes_zero"] and abs(r["diff"] - (a.mean() - b.mean())) < 1e-12
    r0 = paired_bootstrap(a, a, n=500)
    assert r0["diff"] == 0 and not r0["excludes_zero"]


def test_ratio_rule_and_holm():
    assert ratio_rule(0.02, 0.04)["verdict"] == "inconclusive"
    assert ratio_rule(0.04, 0.10)["verdict"] == "pass" and ratio_rule(0.08, 0.10)["verdict"] == "fail"
    h = holm({"P": 0.01, "T": 0.04, "C": 0.03})
    assert h["P"]["p_holm"] == 0.03 and h["C"]["p_holm"] == 0.06 and h["T"]["p_holm"] == 0.06
    assert h["P"]["reject"] and not h["T"]["reject"]


def test_calibration_tools():
    assert cal.ece([0.9, 0.9], [1, 1]) < 0.11 and cal.ece([1.0, 1.0], [1, 1]) == 0
    assert cal.auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0 and cal.auroc([0.5, 0.5], [1, 0]) == 0.5
    assert cal.accuracy_at_coverage([0.9, 0.8, 0.1, 0.2, 0.7], [1, 1, 0, 0, 1], 0.6) == 1.0
    mass = np.array([0.9, 0.8, 0.0, 0.1, 0.0, 0.0])
    conf = np.array([0.1, 0.2, 0.9, 0.8, 0.1, 0.2])
    gold = np.array([0, 0, 1, 1, 2, 2])
    tm, th, f1 = cal.fit_readout(mass, conf, gold, grid=21)
    assert f1 == 1.0 and (cal.readout(mass, conf, tm, th) == gold).all()
    logits = torch.tensor([[4.0, 0.0], [4.0, 0.0], [4.0, 0.0], [0.0, 4.0]])
    t = cal.fit_temperature(logits, torch.tensor([0, 0, 1, 1]))
    assert t > 1.0  # one confident mistake in four: the temperature softens


def test_credit_measurement():
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12 and abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12
    assert topk_overlap([5, 4, 3, 2], [5, 4, 0, 0], 2) == 1.0 and topk_overlap([5, 4, 3, 2], [0, 0, 4, 5], 2) == 0.0

    class Rep:
        def __init__(self, wrote=None, g=0.0, mass=None, relief=None):
            self.wrote, self.surprise = wrote, g
            self.pebble_mass, self.pebble_relief = mass or {}, relief or {}

    t = CreditTracker()
    for pid in range(1, 7):
        t.update(Rep(wrote=pid, g=float(pid)), 0)
    for d in range(1, 4):
        for pid in range(1, 7):
            t.update(Rep(mass={pid: 0.1 * pid}, relief={pid: float(7 - pid)}), d)
    m = measure(t, ks=(2,), nights=[2])
    assert m["n_pebbles"] == 6
    assert m["spearman"]["mass~relief"] < -0.99 and m["spearman"]["surprise~relief"] < -0.99
    assert m["topk_overlap_with_relief"]["2"]["mass"] == 0.0
    assert m["stability"]["split_half_spearman"] > 0.99
    t2 = CreditTracker()
    merge(t2, t)
    assert t2.relief == t.relief and t2.series[1] == t.series[1]
    assert CreditTracker.from_dict(t.to_dict()).relief == t.relief


def test_credit_readings_of_issue_12():
    class Rep:
        def __init__(self, wrote=None, g=0.0, mass=None, relief=None):
            self.wrote, self.surprise = wrote, g
            self.pebble_mass, self.pebble_relief = mass or {}, relief or {}

    t = CreditTracker()
    n = 20
    for pid in range(1, n + 1):
        t.update(Rep(wrote=pid, g=float(pid)), 0)
    for d in range(5):
        # mass rises with the id; relief is +id for odd ids and -id for even ids, the same every day
        t.update(Rep(mass={p: 0.1 * p for p in range(1, n + 1)},
                     relief={p: float(p if p % 2 else -p) for p in range(1, n + 1)}), d)
    cls = {p: ("RET" if p % 2 else "LIEREP") for p in range(1, n + 1)}
    r = credit_readings(t, cls, fractions=(0.10, 0.25), n_days=5, lag=2)
    assert r["n_pebbles"] == n
    assert r["spearman"]["mass~|relief|"] > 0.99 and abs(r["spearman"]["mass~relief"]) < 0.2
    o = r["topk_overlap_with_relief"]
    assert o["10%"]["k"] == 2 and o["25%"]["k"] == 5 and abs(o["25%"]["chance"] - 0.25) < 1e-12
    assert o["10%"]["mass"] == 0.5  # top 2 by mass: 20 (relief -20) and 19 (relief +19, top by relief)
    assert r["relief_sign"]["negative_share_all"] == 0.5 and r["relief_sign"]["negative_share_top10_mass"] == 0.5
    assert r["by_class"]["RET"]["positive_share"] == 1.0 and r["by_class"]["LIE"]["positive_share"] == 0.0
    st = r["stability"]
    assert set(st["per_day"]) == {"0", "1", "2"} and st["per_day"]["0"]["n"] == n
    assert st["per_day_mean"] > 0.99 and st["cumulative"]["2"]["spearman"] > 0.99
    assert class_group("LIE1") == "LIE" and class_group("BOILER") == "other"
    assert credit_readings(CreditTracker())["n_pebbles"] == 0
