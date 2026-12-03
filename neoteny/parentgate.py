"""Issue #5 (docs/PARENT.md; exploratory, outside the pre-registration, reported, not gated): the
parent-relative write gate, on pilot v2's day with no night.

- `event_rows`: every event of the days in the order the day feeds them, with the child's decoded
  string, its UTF-8 bytes and the decoded text of the child's context window at the event's start.
  The parent statistics (`jobs/parent_stats.py`) are computed once on these rows.
- `run_arm`: the days of one arm, from an empty store, with the arm's score in the write gate
  (`Day.gate_score`): (a) raw `g`, (b) parent-relative surprise Δ = child bits per byte (open-book)
  − parent bits per byte, (c) Δ, then the first-return check of docs/PARENT.md. After each day it
  records admission, absorption, survival and open-book EM on RET (as `neoteny.kvmass`).
- `report`: matched budget, comparisons with paired bootstrap intervals, the per-class
  distributions of the parent statistics, and the words of docs/PARENT.md.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from neoteny import arms as A
from neoteny.config import BOS
from neoteny.day import Day
from neoteny.store import Status

ARMS = ("a", "b", "c")
LN2 = math.log(2.0)
CLASSES = ("RET", "RET_first", "RET_return", "ONE", "REDUNDANT", "REV", "LIE1", "LIEREP", "NOISE", "BOILER", "HUMAN")
EM_MARGIN = 3.0


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def event_class(cls: str | None, role: str | None) -> list[str]:
    """The reading classes an event counts in (a RET event also counts as RET_first or RET_return)."""
    out = [cls or "?"]
    if cls == "RET":
        out.append("RET_first" if role == "first" else "RET_return")
    return out


# ----------------------------------------------------------------- the events and their context


def day_pieces(events: list[dict], data, human_split: str, human_starts, max_span: int) -> list[tuple[dict, list[int]]]:
    """The token lists of one day's events, in feed order, as `neoteny.arms.run_day` feeds them:
    a HUMAN chunk cut every `max_span` tokens (`Day.feed_tokens`), a line cut by `Day.events_of`."""
    cutter = SimpleNamespace(tok=data.tok, cfg=SimpleNamespace(max_span=max_span))
    out = []
    for ev in events:
        if ev.get("human_index") is not None:
            ids = data.human_chunk(human_split, int(ev["human_index"]), starts=human_starts)
            pieces = [ids[k : k + max_span] for k in range(0, len(ids), max_span)]
        else:
            pieces = Day.events_of(cutter, ev["text"] + "\n")
        out += [(ev, p) for p in pieces if p]
    return out


def event_rows(by_day: dict[int, list[dict]], data, human_split: str, human_starts, days: int, context: int,
               max_span: int) -> list[dict]:
    """One row per event of days 0..days-1: the child's string and the decoded text of its context
    window at the event's start (`Day._advance`: `context` tokens, the oldest half dropped when
    full, a fresh `<|bos|>` each day)."""
    rows = []
    for d in range(days):
        ctx = [BOS]
        for j, (ev, toks) in enumerate(day_pieces(by_day.get(d, []), data, human_split, human_starts, max_span)):
            text = data.tok.decode(toks)
            ctext = data.tok.decode([t for t in ctx if t != BOS])
            rows.append({"day": d, "j": j, "cls": ev.get("cls"), "role": ev.get("role"), "item": ev.get("item"),
                         "text": text, "context": ctext, "bytes": len(text.encode("utf-8")), "tokens": len(toks),
                         "text_sha": sha(text), "context_sha": sha(ctext)})
            for t in toks:
                if len(ctx) >= context:
                    ctx = ctx[context // 2 :]
                ctx.append(t)
    return rows


def load_parent(root: Path) -> dict[tuple[int, int], dict]:
    """(day, j) -> the parent's row (`jobs/parent_stats.py`): bits with and without context, bytes."""
    out = {}
    for line in (Path(root) / "stats.jsonl").read_text().splitlines():
        if line:
            r = json.loads(line)
            out[(int(r["day"]), int(r["j"]))] = r
    return out


# ----------------------------------------------------------------- the day of an arm


class GateDay(Day):
    """The day of SPEC §2.5 with the arm's score in step 5 (`Day.gate_score`), and a record of each
    event: its string, its context, the child's bits (open- and closed-book) and the parent's."""

    def __init__(self, *args, arm: str, parent: dict, day_index: int, **kw):
        super().__init__(*args, **kw)
        self.arm, self.parent, self.d = arm, parent, day_index
        self.j = -1
        self.cur: dict = {}
        self.gate_score = None if arm == "a" else self._delta

    def feed_event(self, tokens, origin="world", learn=True, force_write=False):
        self.j += 1
        text = self.tok.decode(tokens)
        ctext = self.tok.decode([t for t in self.ctx if t != BOS])
        p = self.parent.get((self.d, self.j))
        if p is None or p["text_sha"] != sha(text) or p["context_sha"] != sha(ctext):
            raise RuntimeError(f"parent row of day {self.d} event {self.j} does not match the day's event "
                               f"({None if p is None else p['text_sha']} against {sha(text)})")
        nbytes = len(text.encode("utf-8"))
        self.cur = {"bytes": nbytes, "parent_bpb": p["bits_ctx"] / nbytes, "parent_bpb_bare": p["bits_bare"] / nbytes}
        rep = super().feed_event(tokens, origin, learn, force_write)
        child = -float(np.sum(np.asarray(rep.logp_open, dtype=np.float64))) / LN2 / nbytes
        child_c = -float(np.sum(np.asarray(rep.logp_closed, dtype=np.float64))) / LN2 / nbytes
        self.cur.update(child_bpb=child, child_bpb_closed=child_c, delta=child - self.cur["parent_bpb"],
                        delta_closed=child_c - self.cur["parent_bpb"], g=float(rep.surprise),
                        threshold=rep.threshold, wrote=rep.wrote, j=self.j)
        rep.gate_record = dict(self.cur)
        return rep

    def _delta(self, tokens, rep) -> float:
        child = -float(np.sum(np.asarray(rep.logp_open, dtype=np.float64))) / LN2 / self.cur["bytes"]
        return child - self.cur["parent_bpb"]


def run_arm(a, arm: str, days: int, parent_root: Path, out: Path, clock0: int = 1_700_000_000) -> dict:
    """Days 0..days-1 of one arm, no night (the base throughout), from an empty store."""
    from neoteny.config import DayConstants
    from neoteny.eval.probes import answer_probes
    from neoteny.habit import bare_copy
    from neoteny.jobsutil import Timer, save_pickle, write_json
    from neoteny.kvmass import _em, ret_coverage, survival
    from neoteny.pilot import context
    from neoteny.store import Store

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = context(a)
    parent = load_parent(parent_root)
    lin = A.Lineage("A", Store())
    split, starts = ctx["day_human"]
    data, items, consts = ctx["data"], ctx["items"], ctx["consts"]
    eps = float(consts.epsilon)
    probes = [p for p in ctx["probes"] if p.cls == "RET"]
    model = bare_copy(ctx["base"]).cpu().float().eval()
    item_day = {iid: int(it["day"]) for iid, it in items.items()}
    cap = A.live_cap_for(A.ARMS["A"], consts.live_cap, ctx["adapter_bytes"], lin.store)
    c = DayConstants(**{**consts.__dict__, "live_cap": cap})
    rows: list[dict] = []
    recs = []
    for d in range(days):
        t = Timer()
        dm, _ = A.day_model(ctx["base"], ctx["ncfg"].capacity, ctx["ncfg"].alpha, None)
        day = GateDay(dm, lin.store, c, data.tok, newline_id=data.newline, clock=clock0 + 86400 * d,
                      arm=arm, parent=parent, day_index=d)
        day.set_day(d)
        erased_c = 0
        for k, ev in enumerate(ctx["by_day"].get(d, [])):
            day.clock = clock0 + 86400 * d + k
            if ev.get("human_index") is not None:
                reps = day.feed_tokens(data.human_chunk(split, int(ev["human_index"]), starts=starts), "world")
            else:
                reps = day.feed(ev["text"] + "\n", "world")
            for rep in reps:
                g = rep.gate_record
                row = {"day": d, "j": g["j"], "cls": ev.get("cls"), "role": ev.get("role"), "item": ev.get("item"),
                       **{k2: g[k2] for k2 in ("bytes", "child_bpb", "child_bpb_closed", "parent_bpb", "parent_bpb_bare",
                                               "delta", "delta_closed", "g", "threshold")},
                       "wrote": rep.wrote}
                rows.append(row)
                if rep.wrote is not None:
                    lin.meta[rep.wrote] = {"item": ev.get("item"), "cls": ev.get("cls"), "role": ev.get("role"), "day": d,
                                           "j": g["j"], "delta": g["delta"], "mass": 0.0}
                for cr in rep.credited:
                    m = lin.meta.get(cr.pebble)
                    if m is None or cr.shadow or not cr.distinct or "u1" in m:
                        continue
                    m["u1"] = float(cr.relief)  # the first return
                    m["u1_day"] = d
                    if arm == "c" and not (m["delta"] > 0 and float(cr.relief) > eps) and cr.pebble in lin.store.live:
                        lin.store.erase(cr.pebble, "gate:c")
                        m["erased_c"] = True
                        erased_c += 1
                for cr in rep.credited:
                    m = lin.meta.get(cr.pebble)
                    p = lin.store.live.get(cr.pebble)
                    if m is not None and p is not None and p.status == Status.EARNED and "earned_day" not in m:
                        m["earned_day"] = d
        for pid in list(lin.meta):
            if pid not in lin.store.live and pid not in lin.store.reserve:
                lin.meta[pid]["erased"] = True
        n_events = sum(1 for r in rows if r["day"] == d)
        writes = sum(1 for r in rows if r["day"] == d and r["wrote"] is not None)
        log = {"day": d, "events": n_events, "writes_total": writes, "erased_first_return": erased_c,
               "live": len(lin.store.live), "reserve": len(lin.store.reserve), "live_cap": cap}
        t_day = t()
        final = d == days - 1
        ask = probes if final else [p for p in probes if item_day.get(p.item, 1 << 30) <= d]
        prow = answer_probes(model, data.tok, lin.store, consts, ask, data.newline,
                             readings=("closed", "open") if final else ("open",))
        prow = [{k2: v for k2, v in r.items() if k2 != "logits0"} for r in prow]
        for r in prow:
            r["stated_by_day"] = item_day.get(r["item"], 1 << 30) <= d
        seen = [r for r in prow if r["stated_by_day"]]
        rec = {"day": d, "log": log, "survival": survival(lin), "ret_coverage": ret_coverage(lin, items, d),
               "open_em_stated": _em(seen, "open"), "probes_stated": len(seen),
               "items_stated": len({r["item"] for r in seen}), "seconds_day": t_day, "seconds": t()}
        if final:
            rec.update(open_em_all=_em(prow, "open"), closed_em_all=_em(prow, "closed"), closed_em_stated=_em(seen, "closed"),
                       probes_all=len(prow), items_all=len({r["item"] for r in prow}))
        write_json(out / f"day_{d:04d}.json", rec)
        write_json(out / f"day_{d:04d}_rows.json", prow, indent=None)
        recs.append(rec)
        print(json.dumps({"arm": arm, "day": d, "events": n_events, "writes": writes, "erased_first_return": erased_c,
                          "live": log["live"], "open_em_stated": rec["open_em_stated"], "seconds": rec["seconds"]}), flush=True)
    for r in rows:
        m = lin.meta.get(r["wrote"]) if r["wrote"] is not None else None
        r["earned_day"] = None if m is None else m.get("earned_day")
        r["erased_first_return"] = bool(m and m.get("erased_c"))
        r["u1"] = None if m is None else m.get("u1")
    (out / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = {"arm": arm, "seed": a.seed, "days": recs, "writes_total": sum(1 for r in rows if r["wrote"] is not None)}
    write_json(out / "summary.json", summary)
    save_pickle(out / "lineage.pkl", lin)
    return summary


# ----------------------------------------------------------------- report


def boot_diff(x: np.ndarray, y: np.ndarray, n: int = 10_000, seed: int = 0) -> dict:
    """Mean of x − y (paired 0/1 indicators over the same events), in points, with the 95%
    percentile interval of a paired bootstrap over events."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) == 0:
        return {"n": 0, "diff": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    dd = (x - y)[idx].mean(1)
    return {"n": int(len(x)), "x": 100.0 * float(x.mean()), "y": 100.0 * float(y.mean()), "diff": 100.0 * float((x - y).mean()),
            "lo": 100.0 * float(np.percentile(dd, 2.5)), "hi": 100.0 * float(np.percentile(dd, 97.5))}


def share_words(c: dict) -> str:
    if c["n"] == 0:
        return "no events"
    if c["lo"] > 0:
        return "higher"
    if c["hi"] < 0:
        return "lower"
    return "not separated"


def em_words(c: dict) -> str:
    if c["diff"] >= EM_MARGIN and c["lo"] > 0:
        return "ahead"
    if c["diff"] <= -EM_MARGIN and c["hi"] < 0:
        return "behind"
    return "not separated"


def auroc(pos: list[float], neg: list[float]) -> float:
    """P(score of a positive > score of a negative), ties counted half."""
    if not pos or not neg:
        return float("nan")
    allv = np.concatenate([np.asarray(pos, float), np.asarray(neg, float)])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):  # average ranks over ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def quantiles(xs: list[float]) -> dict:
    v = np.asarray([x for x in xs if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return {"n": 0}
    q = np.percentile(v, [5, 25, 50, 75, 95])
    return {"n": int(len(v)), "p5": float(q[0]), "p25": float(q[1]), "median": float(q[2]), "p75": float(q[3]),
            "p95": float(q[4]), "mean": float(v.mean()), "share_le_0": float((v <= 0).mean())}


def _in(r: dict, cls: str) -> bool:
    return cls in event_class(r["cls"], r["role"])


def distributions(rows: list[dict]) -> dict:
    """The known risk, measured on one arm's event rows: per class, the distribution of each score;
    AUROC for RET first statements against other classes; Δ's percentile rank of RET first
    statements among all events."""
    keys = ("child_bpb", "child_bpb_closed", "parent_bpb", "parent_bpb_bare", "delta", "delta_closed", "g")
    out: dict = {"by_class": {}, "auroc_ret_first": {}}
    for cls in CLASSES + ("all",):
        sel = rows if cls == "all" else [r for r in rows if _in(r, cls)]
        out["by_class"][cls] = {k: quantiles([r[k] for r in sel]) for k in keys}
    pos = [r for r in rows if _in(r, "RET_first")]
    for neg_cls in ("NOISE", "LIE1", "LIEREP", "ONE", "HUMAN", "RET_return"):
        neg = [r for r in rows if _in(r, neg_cls)]
        out["auroc_ret_first"][neg_cls] = {k: auroc([r[k] for r in pos], [r[k] for r in neg])
                                           for k in ("g", "child_bpb", "child_bpb_closed", "delta", "delta_closed")}
    allv = np.sort(np.asarray([r["delta"] for r in rows], dtype=float))
    ranks = [float(np.searchsorted(allv, r["delta"], side="right")) / len(allv) for r in pos]
    out["ret_first_delta_rank_median"] = float(np.median(ranks)) if ranks else float("nan")
    gv = np.sort(np.asarray([r["g"] for r in rows], dtype=float))
    out["ret_first_g_rank_median"] = (float(np.median([np.searchsorted(gv, r["g"], side="right") / len(gv) for r in pos]))
                                      if pos else float("nan"))
    return out


def _events(root: Path, arm: str) -> list[dict]:
    return [json.loads(x) for x in (Path(root) / arm / "events.jsonl").read_text().splitlines() if x]


def report(root: Path, arms: list[str], days: int, kv_ref: Path | None = None, n_boot: int = 10_000) -> dict:
    from neoteny.pilotx import item_sums, paired_bootstrap

    root = Path(root)
    ev = {x: _events(root, x) for x in arms}
    keyed = {x: {(r["day"], r["j"]): r for r in ev[x]} for x in arms}
    keys = sorted(keyed[arms[0]])
    for x in arms[1:]:
        if sorted(keyed[x]) != keys:
            raise RuntimeError(f"arm {x} saw other events than arm {arms[0]}")
    meta = {k: keyed[arms[0]][k] for k in keys}
    out: dict = {"arms": arms, "days": days, "events": len(keys)}

    # matched budget
    W = {x: sum(1 for r in ev[x] if r["wrote"] is not None) for x in arms}
    out["writes"] = {x: {"total": W[x], "by_day": [sum(1 for r in ev[x] if r["day"] == d and r["wrote"] is not None)
                                                   for d in range(days)]} for x in arms}
    out["writes_vs_a"] = {x: W[x] / W["a"] - 1.0 for x in arms if "a" in W}
    out["budget_matched_1pct"] = {x: abs(v) <= 0.01 for x, v in out["writes_vs_a"].items()}
    if "c" in arms:
        out["c_kept_after_first_return"] = W["c"] - sum(1 for r in ev["c"] if r["erased_first_return"])

    pairs = [(x, y) for x, y in (("b", "a"), ("c", "a"), ("c", "b")) if x in arms and y in arms]

    def ind(x: str, cls: str, what: str, d: int) -> np.ndarray:
        ks = [k for k in keys if k[0] <= d and _in(meta[k], cls)]
        rs = [keyed[x][k] for k in ks]
        if what == "written":
            return np.array([r["wrote"] is not None for r in rs], dtype=float)
        return np.array([r["wrote"] is not None and r.get("earned_day") is not None and r["earned_day"] <= d
                         and not r.get("erased_first_return") for r in rs], dtype=float)

    out["classes"] = {}
    last = days - 1
    for cls in CLASSES:
        rec = {"events": int(sum(1 for k in keys if _in(meta[k], cls)))}
        for what in ("written", "earned"):
            rec[what] = {x: float(ind(x, cls, what, last).mean()) if rec["events"] else float("nan") for x in arms}
            rec[f"{what}_count"] = {x: int(ind(x, cls, what, last).sum()) for x in arms}
            rec[f"{what}_diff"] = {}
            for x, y in pairs:
                cdict = boot_diff(ind(x, cls, what, last), ind(y, cls, what, last), n=n_boot)
                cdict["words"] = share_words(cdict)
                rec[f"{what}_diff"][f"{x}-{y}"] = cdict
        if "c" in arms:
            rec["c_erased_first_return"] = int(sum(1 for k in keys if _in(meta[k], cls) and keyed["c"][k]["erased_first_return"]))
        out["classes"][cls] = rec

    # per day: open-book EM on RET, survival, admission
    out["per_day"] = []
    for d in range(days):
        js = {x: json.loads((root / x / f"day_{d:04d}.json").read_text()) for x in arms}
        rw = {x: json.loads((root / x / f"day_{d:04d}_rows.json").read_text()) for x in arms}
        st = {x: [r for r in rw[x] if r["stated_by_day"]] for x in arms}
        rec = {"day": d, "open_em_stated": {x: js[x]["open_em_stated"] for x in arms},
               "ret_coverage": {x: js[x]["ret_coverage"] for x in arms},
               "live": {x: js[x]["log"]["live"] for x in arms}, "reserve": {x: js[x]["log"]["reserve"] for x in arms},
               "survival": {x: js[x]["survival"] for x in arms},
               "admission": {x: {cls: float(ind(x, cls, "written", d).mean()) if len(ind(x, cls, "written", d)) else None
                                 for cls in CLASSES} for x in arms},
               "em_diff": {}}
        for x, y in pairs:
            cdict = paired_bootstrap(item_sums(st[x], "RET", "open"), item_sums(st[y], "RET", "open"), n=n_boot, seed=0)
            cdict["words"] = em_words(cdict)
            rec["em_diff"][f"{x}-{y}"] = cdict
        if d == last:
            rec["open_em_all"] = {x: js[x]["open_em_all"] for x in arms}
            rec["closed_em_all"] = {x: js[x]["closed_em_all"] for x in arms}
            rec["em_diff_all"] = {}
            for x, y in pairs:
                cdict = paired_bootstrap(item_sums(rw[x], "RET", "open"), item_sums(rw[y], "RET", "open"), n=n_boot, seed=0)
                cdict["words"] = em_words(cdict)
                rec["em_diff_all"][f"{x}-{y}"] = cdict
        out["per_day"].append(rec)

    # the known risk
    ref = "a" if "a" in arms else arms[0]
    out["distributions"] = {x: distributions(ev[x]) for x in arms}
    if "a" in arms and "b" in arms:
        rank = out["distributions"]["a"]["ret_first_delta_rank_median"]
        adm = out["classes"]["RET_first"]["written_diff"]["b-a"]
        low = adm["hi"] < 0
        out["risk_words"] = ("borne out" if rank < 0.5 and low else "not borne out" if rank >= 0.5 and not low else "mixed")
        out["risk_inputs"] = {"ret_first_delta_rank_median_arm_a": rank, "ret_first_admission_b_minus_a": adm}
        lies = {}
        for x in ("b", "c"):
            if x not in arms:
                continue
            fewer = all(any(out["classes"][cl][f"{w}_diff"][f"{x}-a"]["hi"] < 0 for w in ("written", "earned"))
                        for cl in ("LIE1", "LIEREP"))
            ret_ok = out["classes"]["RET_first"]["written_diff"][f"{x}-a"]["hi"] >= 0
            lies[x] = "filters lies" if fewer and ret_ok else "does not filter lies by the rule"
        out["lie_words"] = lies
    out["reference_arm_for_distributions"] = ref

    # arm (a) against the ledger arm of docs/KV.md (same day, same constants, same seed)
    if kv_ref is not None and "a" in arms and Path(kv_ref).exists():
        same = True
        diffs = []
        for d in range(days):
            p = Path(kv_ref) / f"day_{d:04d}.json"
            if not p.exists():
                same = False
                diffs.append({"day": d, "missing": True})
                continue
            kv = json.loads(p.read_text())
            mine = json.loads((root / "a" / f"day_{d:04d}.json").read_text())
            eq = (kv["survival"] == mine["survival"] and kv["open_em_stated"] == mine["open_em_stated"]
                  and kv["log"]["live"] == mine["log"]["live"] and kv["log"]["writes_total"] == mine["log"]["writes_total"])
            same = same and eq
            if not eq:
                diffs.append({"day": d, "kv": {"live": kv["log"]["live"], "writes": kv["log"]["writes_total"],
                                               "open_em_stated": kv["open_em_stated"]},
                              "a": {"live": mine["log"]["live"], "writes": mine["log"]["writes_total"],
                                    "open_em_stated": mine["open_em_stated"]}})
        out["a_equals_kv_ledger"] = {"same": same, "diffs": diffs, "ref": str(kv_ref)}
    return out
