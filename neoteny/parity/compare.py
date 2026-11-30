"""The checks of the parity gate (SPEC §10) over the dumps written by scripts/parity.sh.

    python -m neoteny.parity.compare --dir target/parity [--report report.json]

Directory layout (scripts/parity.sh):

    fixture.gguf, store.pbs          the base and the fixed store of P3 (both written by the engine)
    in/                              strings.jsonl, sequences.txt, stream-a.jsonl, stream-b.jsonl
    {torch,native,wasm}/a            P1, P2, P4, P5: the strings, the sequences, stream A from an empty store
    native/a-forced                  P5: stream A with the reference decision forced in the guard band
    {torch,native,wasm}/read         P3: the sequences against store.pbs
    {torch,native,wasm}/b            P6: stream B on the state wasm/a/state.pbs
    wasm-relaxed/{a,read}            the opt-in relaxed-SIMD build (reported by P7, not gated)
    {torch,native}/p1py              P1 with a tokenizer trained by `tokenizers` (x0/py-model.f32.gguf)
    x0/                              X0: Python rewrites of the engine's files, Python files and the
                                     engine's rewrites of them (*.rust.*)
    webslm/{a,read,b}                (optional) the browser path of Amendment 1: the backbone in webslm
                                     from the Hugging Face export, the port and the day in poucet-web
    {native,webslm}/habit            (optional) the sequences with habit/habit.gguf (engine) and
                                     habit/peft (webslm), the same random habit

Every gate prints its numbers; the exit status is 1 if a gate fails. The reference of P1-P6 is
PyTorch (`torch`); P7 compares native with WebAssembly. What binds follows SPEC §10 with
Amendment 6 (docs/AMENDMENTS.md): P4 binds on decisions and bounds E on pebbles whose keys agree,
P5's rate is reported at fixture scale (`--scale fixture`), P7 is gated on the SIMD128 build.
When `webslm/` exists, gate PW holds the browser path (webslm's hidden states and logits feeding the
port) to the same rules against PyTorch: P2's logit bound, P3's read sets and bounds, the binding
part of P4 (Amendment 6) and identical decisions after a cross-implementation restore (P6).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from neoteny.export.pbs import read_pbs

# SPEC §10 thresholds
P2_MAX_ABS = 5e-4
P2_MARGIN = 1e-2
P3_READ_SET = 0.995
P3_MAX_ABS = 5e-4
P4_KEY_FRACTION = 1e-3
P4_E_MAX_ABS = 1e-3
P5_BAND = 1e-3
P5_FRACTION = 5e-3
P7_SIMD = 1e-5
P7_RELAXED = 5e-4


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").split("\n") if line.strip()]


def _maxdiff(a, b) -> float:
    a = np.asarray([np.nan if x is None else x for x in a], dtype=np.float64)
    b = np.asarray([np.nan if x is None else x for x in b], dtype=np.float64)
    if a.shape != b.shape:
        return float("inf")
    if not len(a):
        return 0.0
    both_nan = np.isnan(a) & np.isnan(b)
    d = np.where(both_nan, 0.0, np.abs(a - b))
    return float(np.nanmax(np.where(np.isnan(d), np.inf, d)))


def _same_bytes(a: Path, b: Path) -> bool:
    return a.exists() and b.exists() and a.read_bytes() == b.read_bytes()


# ----------------------------------------------------------------------------- per-file checks


def tokens(ref: Path, cand: Path) -> dict:
    a, b = _jsonl(ref / "tokens.jsonl"), _jsonl(cand / "tokens.jsonl")
    same = sum(x["ids"] == y["ids"] for x, y in zip(a, b))
    return {"strings": len(a), "identical": same, "fraction": same / max(1, len(a)), "count_match": len(a) == len(b)}


def logits(ref: Path, cand: Path, vocab: int) -> dict:
    a = np.fromfile(ref / "logits.f32", dtype="<f4").reshape(-1, vocab).astype(np.float64)
    b = np.fromfile(cand / "logits.f32", dtype="<f4").reshape(-1, vocab).astype(np.float64)
    if a.shape != b.shape:
        return {"positions": len(a), "shape_match": False, "max_abs": float("inf"), "argmax_agree": 0.0}
    top2 = np.sort(a, axis=1)[:, -2:]
    decisive = (top2[:, 1] - top2[:, 0]) > P2_MARGIN
    agree = np.argmax(a, axis=1) == np.argmax(b, axis=1)
    return {
        "positions": int(len(a)),
        "shape_match": True,
        "max_abs": float(np.max(np.abs(a - b))),
        "decisive_positions": int(decisive.sum()),
        "argmax_disagree_decisive": int((~agree & decisive).sum()),
    }


def reads(ref: Path, cand: Path) -> dict:
    a, b = _jsonl(ref / "reads.jsonl"), _jsonl(cand / "reads.jsonl")
    if [(x["seq"], x["t"]) for x in a] != [(y["seq"], y["t"]) for y in b]:
        return {"positions": len(a), "aligned": False, "read_set_fraction": 0.0, "max_abs_log_po": float("inf"),
                "max_abs_loo": float("inf")}
    same = [x["read"] == y["read"] for x, y in zip(a, b)]
    s = [(x, y) for x, y, ok in zip(a, b, same) if ok]
    nonempty = sum(bool(x["read"]) for x in a)
    return {
        "positions": len(a),
        "aligned": True,
        "positions_with_a_read": nonempty,
        "read_set_identical": int(sum(same)),
        "read_set_fraction": sum(same) / max(1, len(a)),
        "max_abs_log_po": _maxdiff([x["log_po"] for x, _ in s], [y["log_po"] for _, y in s]),
        "max_abs_log_pc": _maxdiff([x["log_pc"] for x, _ in s], [y["log_pc"] for _, y in s]),
        "max_abs_loo": _maxdiff([v for x, _ in s for v in x["loo"]], [v for _, y in s for v in y["loo"]]),
        "max_abs_addr": _maxdiff([v for x, _ in s for v in x["addr"]], [v for _, y in s for v in y["addr"]]),
        "max_abs_mass": _maxdiff([x["mass"] for x, _ in s], [y["mass"] for _, y in s]),
    }


def _decisions(ev: dict, eps: float) -> tuple:
    def outcome(c):
        u = c["relief"]
        return "positive" if u > eps else "harm" if u < -eps else "small"

    return (
        ev["tokens"], ev["origin"], ev["learn"], ev["wrote"], ev["reinstated"],
        tuple((c["pebble"], c["distinct"], c["shadow"], outcome(c)) for c in ev["credited"]),
        tuple(ev["erased"]), tuple(ev["to_reserve"]), tuple(ev["superseded"]),
    )


def events(ref: Path, cand: Path, eps: float) -> dict:
    a, b = _jsonl(ref / "events.jsonl"), _jsonl(cand / "events.jsonl")
    n = min(len(a), len(b))
    diff = [i for i in range(n) if _decisions(a[i], eps) != _decisions(b[i], eps)]
    cr = [(x, y) for i in range(n) for x, y in zip(a[i]["credited"], b[i]["credited"]) if i not in diff]
    return {
        "events": len(a),
        "count_match": len(a) == len(b),
        "decisions_identical": n - len(diff) if len(a) == len(b) else 0,
        "first_difference": diff[0] if diff else None,
        "max_abs_surprise": _maxdiff([a[i]["surprise"] for i in range(n)], [b[i]["surprise"] for i in range(n)]),
        "max_abs_need": _maxdiff([a[i]["need"] for i in range(n)], [b[i]["need"] for i in range(n)]),
        "max_abs_threshold": _maxdiff([a[i]["threshold"] for i in range(n)], [b[i]["threshold"] for i in range(n)]),
        "max_abs_relief": _maxdiff([x["relief"] for x, _ in cr], [y["relief"] for _, y in cr]),
        "written": sum(e["wrote"] is not None for e in a),
        "credits": sum(len(e["credited"]) for e in a),
        "positions": sum(len(e.get("reads", [])) for e in a[:n]),
        "positions_read_set_identical": sum(x == y for i in range(n) for x, y in zip(a[i].get("reads", []), b[i].get("reads", []))),
        "max_abs_log_po": _maxdiff([v for i in range(n) for v in a[i].get("log_po", [])],
                                   [v for i in range(n) for v in b[i].get("log_po", [])]),
    }


def store(ref: Path, cand: Path) -> dict:
    sa, _ = read_pbs(ref / "state.pbs")
    sb, _ = read_pbs(cand / "state.pbs")
    pa = {**sa.live, **sa.reserve}
    pb = {**sb.live, **sb.reserve}
    common = sorted(set(pa) & set(pb))
    same_tokens = all(pa[i].span == pb[i].span and pa[i].cue == pb[i].cue for i in common)
    ka = np.concatenate([np.concatenate([pa[i].addr.astype(np.int16), pa[i].keys.reshape(-1).astype(np.int16)]) for i in common]) if common else np.zeros(0)
    kb = np.concatenate([np.concatenate([pb[i].addr.astype(np.int16), pb[i].keys.reshape(-1).astype(np.int16)]) for i in common]) if common else np.zeros(0)
    kd = np.abs(ka - kb)
    fields = ("r", "h", "status", "r_parent", "hits", "recur", "succ", "idle", "flags", "origin", "day", "created_unix",
              "supersedes", "last_hit_day")
    mism = {f: sum(getattr(pa[i], f) != getattr(pb[i], f) for i in common) for f in fields}
    returns = sum(
        [(r.cue, r.tokens, r.day, r.origin) for r in pa[i].returns] != [(r.cue, r.tokens, r.day, r.origin) for r in pb[i].returns]
        for i in common
    )
    earned_a = sorted(i for i, p in pa.items() if p.status == 1)
    earned_b = sorted(i for i, p in pb.items() if p.status == 1)
    return {
        "pebbles": len(pa),
        "same_ids": sorted(pa) == sorted(pb),
        "same_tokens": bool(same_tokens),
        "key_entries": int(kd.size),
        "key_entries_differing": int((kd > 0).sum()),
        "key_fraction_differing": float((kd > 0).mean()) if kd.size else 0.0,
        "key_max_unit_diff": int(kd.max()) if kd.size else 0,
        "E_max_abs": _maxdiff([float(pa[i].E) for i in common], [float(pb[i].E) for i in common]),
        "g_max_abs": _maxdiff([float(pa[i].g) for i in common], [float(pb[i].g) for i in common]),
        "field_mismatches": mism,
        "returns_mismatches": int(returns),
        "ring_max_abs": _maxdiff(sa.ring, sb.ring),
        "ring_state_match": (sa.ring_head, sa.ring_count, sa.next_id, sa.day, sa.birth_unix)
        == (sb.ring_head, sb.ring_count, sb.next_id, sb.day, sb.birth_unix),
        "earned": len(earned_a),
        "earned_identical": earned_a == earned_b,
    }


def written_keys(ref: Path, cand: Path) -> dict:
    """int8 address and keys of every pebble written during the stream (written.jsonl)."""
    a = {x["id"]: x["keys"] for x in _jsonl(ref / "written.jsonl")}
    b = {x["id"]: x["keys"] for x in _jsonl(cand / "written.jsonl")}
    common = [i for i in sorted(set(a) & set(b)) if a[i] is not None and b[i] is not None]
    da = np.concatenate([np.frombuffer(bytes.fromhex(a[i]), np.int8).astype(np.int16) for i in common]) if common else np.zeros(0)
    db = np.concatenate([np.frombuffer(bytes.fromhex(b[i]), np.int8).astype(np.int16) for i in common]) if common else np.zeros(0)
    d = np.abs(da - db) if da.shape == db.shape else np.array([999])
    bad = [i for i in common if a[i] != b[i]]
    return {"written": len(a), "same_ids": sorted(a) == sorted(b), "compared": len(common),
            "entries": int(d.size), "entries_differing": int((d > 0).sum()),
            "fraction_differing": float((d > 0).mean()) if d.size else 0.0, "max_unit_diff": int(d.max()) if d.size else 0,
            "pebbles_with_a_difference": bad}


def e_groups(ref: Path, cand: Path, wk: dict, st: dict) -> dict:
    """Amendment 6: the E bound of P4 applies to pebbles whose keys agree. A pebble is in the
    reported group if its own int8 address or keys differ (at write or at the end), or if it was
    credited in an event where a pebble with a key difference was read (its relief went through
    the same softmax)."""
    sa, _ = read_pbs(ref / "state.pbs")
    sb, _ = read_pbs(cand / "state.pbs")
    pa, pb = {**sa.live, **sa.reserve}, {**sb.live, **sb.reserve}
    common = sorted(set(pa) & set(pb))
    flipped = set(wk["pebbles_with_a_difference"])
    flipped |= {i for i in common if not (np.array_equal(pa[i].addr, pb[i].addr) and np.array_equal(pa[i].keys, pb[i].keys))}
    touched = set()
    for e in _jsonl(ref / "events.jsonl"):
        if any(set(r) & flipped for r in e.get("reads", [])):
            touched |= {c["pebble"] for c in e["credited"]}
    reported = (flipped | touched) & set(common)
    same = [i for i in common if i not in reported]
    dE = lambda ids: _maxdiff([float(pa[i].E) for i in ids], [float(pb[i].E) for i in ids])  # noqa: E731
    return {"pebbles_with_a_key_difference": sorted(flipped), "pebbles_read_with_them": sorted(touched - flipped),
            "identical_keys": len(same), "identical_E_max_abs": dE(same),
            "reported": len(reported), "reported_E_max_abs": dE(sorted(reported))}


def guard_band(ref: Path) -> dict:
    ev = _jsonl(ref / "events.jsonl")
    learn = [e for e in ev if e["learn"]]
    near = [e["event"] for e in learn if e["min_margin"] is not None and e["min_margin"] < P5_BAND]
    margins = [e["min_margin"] for e in learn if e["min_margin"] is not None]
    return {"events": len(ev), "learning_events": len(learn), "in_band": len(near), "in_band_events": near,
            "fraction": len(near) / max(1, len(ev)), "smallest_margin": min(margins) if margins else None}


# ----------------------------------------------------------------------------- gates


def run(d: Path, scale: str = "fixture") -> dict:
    vocab = json.loads((d / "native/a/manifest.json").read_text())["vocab_size"]
    eps = _eps(d / "fixture.gguf")
    g: dict[str, dict] = {}

    # X0
    x = d / "x0"
    checks = {
        "engine fixture -> Python load/export": _same_bytes(d / "fixture.gguf", x / "model.gguf"),
        "engine state -> Python read/write": _same_bytes(d / "native/a/state.pbs", x / "state.pbs"),
        "Python f32 model -> engine rewrite": _same_bytes(x / "py-model.f32.gguf", x / "py-model.f32.rust.gguf"),
        "Python q8_0 model -> engine rewrite": _same_bytes(x / "py-model.q8_0.gguf", x / "py-model.q8_0.rust.gguf"),
        "Python state -> engine restore/snapshot": _same_bytes(x / "py-state.pbs", x / "py-state.rust.pbs"),
    }
    g["X0"] = {"checks": checks, "pass": all(checks.values())}

    # P1
    p1 = {"fixture tokenizer": tokens(d / "torch/a", d / "native/a"), "trained tokenizer": tokens(d / "torch/p1py", d / "native/p1py")}
    g["P1"] = {**p1, "pass": all(v["fraction"] == 1.0 and v["count_match"] for v in p1.values())}

    # P2
    p2 = logits(d / "torch/a", d / "native/a", vocab)
    g["P2"] = {**p2, "pass": p2["shape_match"] and p2["max_abs"] <= P2_MAX_ABS and p2["argmax_disagree_decisive"] == 0}

    # P3
    p3 = reads(d / "torch/read", d / "native/read")
    g["P3"] = {**p3, "pass": p3["aligned"] and p3["read_set_fraction"] >= P3_READ_SET and p3["max_abs_log_po"] <= P3_MAX_ABS
               and p3["max_abs_loo"] <= P3_MAX_ABS}

    # P4
    ev = events(d / "torch/a", d / "native/a", eps)
    st = store(d / "torch/a", d / "native/a")
    wk = written_keys(d / "torch/a", d / "native/a")
    wrote_a = [e["wrote"] for e in _jsonl(d / "torch/a/events.jsonl")]
    wrote_b = [e["wrote"] for e in _jsonl(d / "native/a/events.jsonl")]
    mm = st["field_mismatches"]
    eg = e_groups(d / "torch/a", d / "native/a", wk, st)
    binding = {
        "writes identical (ids)": wrote_a == wrote_b and wk["same_ids"],
        "tokens identical (cue, span, returns)": st["same_ids"] and st["same_tokens"] and st["returns_mismatches"] == 0,
        "int8 keys within 1 unit in <= 0.1% of entries": wk["max_unit_diff"] <= 1 and wk["fraction_differing"] <= P4_KEY_FRACTION
        and st["key_max_unit_diff"] <= 1 and st["key_fraction_differing"] <= P4_KEY_FRACTION,
        "r, h, status identical": mm["r"] == 0 and mm["h"] == 0 and mm["status"] == 0,
        "earned set identical": st["earned_identical"],
        "E within 1e-3 on pebbles whose keys agree": eg["identical_E_max_abs"] <= P4_E_MAX_ABS,
    }
    g["P4"] = {"events": ev, "store": st, "written_keys": wk, "E_groups": eg, "binding": binding,
               "pass": all(binding.values())}

    # P5
    gb = guard_band(d / "torch/a")
    fd = d / "native/a-forced"
    fm = json.loads((fd / "manifest.json").read_text())
    fe = events(d / "torch/a", fd, eps)
    fs = store(d / "torch/a", fd)
    g["P5"] = {**gb, "earned_identical_unforced": st["earned_identical"],
               "forced_run": {"forced_events": fm.get("forced_events"), "forced_changes": fm.get("forced_changes"),
                              "decisions_identical": fe["decisions_identical"], "events": fe["events"],
                              "earned_identical": fs["earned_identical"]},
               "scale": scale,
               "rate_gated": scale == "full",
               "pass": (gb["fraction"] <= P5_FRACTION or scale == "fixture") and st["earned_identical"]
               and fs["earned_identical"] and fm.get("forced_events") == gb["in_band"] and fm.get("forced_changes") == 0
               and fe["count_match"] and fe["decisions_identical"] == fe["events"]}

    # P6
    wa = d / "wasm/a/state.pbs"
    rt = {
        "native snapshot -> restore -> snapshot (stream A state)": _same_bytes(wa, d / "native/b/restored.pbs"),
        "WebAssembly snapshot -> restore -> snapshot": _same_bytes(wa, d / "wasm/b/restored.pbs"),
        "Python read -> write of the WebAssembly state": _same_bytes(wa, d / "torch/b/restored.pbs"),
        "native and WebAssembly states after stream A": _same_bytes(wa, d / "native/a/state.pbs"),
        "store.pbs restored natively": _same_bytes(d / "store.pbs", d / "native/read/restored.pbs"),
        "store.pbs restored in WebAssembly": _same_bytes(d / "store.pbs", d / "wasm/read/restored.pbs"),
        "store.pbs read and written in Python": _same_bytes(d / "store.pbs", d / "torch/read/restored.pbs"),
        "native and WebAssembly states after stream B": _same_bytes(d / "native/b/state.pbs", d / "wasm/b/state.pbs"),
    }
    after = {"Python vs native": events(d / "torch/b", d / "native/b", eps),
             "WebAssembly vs native": events(d / "wasm/b", d / "native/b", eps)}
    g["P6"] = {"byte_identical": rt, "after_restore": after,
               "pass": all(rt.values()) and all(v["count_match"] and v["decisions_identical"] == v["events"] for v in after.values())
               and after["Python vs native"]["events"] >= 100}

    # P7: native against WebAssembly. Gated on the baseline SIMD128 build (Amendment 6); the
    # opt-in relaxed-SIMD build is reported against its SPEC bound but not gated.
    p7: dict = {}
    for name, cand, bound in (("simd128", "wasm", P7_SIMD), ("relaxed", "wasm-relaxed", P7_RELAXED)):
        c = d / cand
        if not (c / "a").exists():
            p7[name] = {"built": False}
            continue
        lg = logits(d / "native/a", c / "a", vocab)
        rd = reads(d / "native/read", c / "read")
        e = events(d / "native/a", c / "a", eps)
        wk = written_keys(d / "native/a", c / "a")
        parts = {"logits (P2 dump)": lg["max_abs"], "log p^o (P3 dump)": rd["max_abs_log_po"],
                 "leave-one-out (P3 dump)": rd["max_abs_loo"], "surprise (P4 dump)": e["max_abs_surprise"],
                 "need (P4 dump)": e["max_abs_need"], "relief (P4 dump)": e["max_abs_relief"]}
        worst = max(parts.values())
        p7[name] = {"built": True, "bound": bound, "max_abs": worst, "by_dump": parts, "read_set_fraction": rd["read_set_fraction"],
                   "events_identical": e["count_match"] and e["decisions_identical"] == e["events"],
                   "key_entries_differing": wk["entries_differing"],
                   "tokens_identical": (c / "a/tokens.jsonl").exists() and tokens(d / "native/a", c / "a")["fraction"] == 1.0,
                   "logits_bit_identical": _same_bytes(d / "native/a/logits.f32", c / "a/logits.f32"),
                   "state_bit_identical": _same_bytes(d / "native/a/state.pbs", c / "a/state.pbs"),
                   "within_bound": worst <= bound and rd["read_set_fraction"] >= P3_READ_SET}
    g["P7"] = {"simd128": p7["simd128"], "relaxed (reported, not gated)": p7["relaxed"],
               "pass": p7["simd128"].get("built", False) and p7["simd128"]["within_bound"]}
    if (d / "webslm/a").exists():
        g["PW"] = webslm_gate(d, vocab, eps)
    return g


def webslm_gate(d: Path, vocab: int, eps: float) -> dict:
    """The browser path of Amendment 1 against PyTorch, with the decision-level rules of SPEC §10
    and Amendment 6; the same numbers against the native engine are reported."""
    c = d / "webslm"
    lg = logits(d / "torch/a", c / "a", vocab)
    rd = reads(d / "torch/read", c / "read")
    ev = events(d / "torch/a", c / "a", eps)
    st = store(d / "torch/a", c / "a")
    wk = written_keys(d / "torch/a", c / "a")
    eg = e_groups(d / "torch/a", c / "a", wk, st)
    wrote_a = [e["wrote"] for e in _jsonl(d / "torch/a/events.jsonl")]
    wrote_b = [e["wrote"] for e in _jsonl(c / "a/events.jsonl")]
    mm = st["field_mismatches"]
    after = events(d / "torch/b", c / "b", eps) if (c / "b").exists() else None
    binding = {
        "P2 logits within 5e-4, same argmax where decisive": lg["shape_match"] and lg["max_abs"] <= P2_MAX_ABS
        and lg["argmax_disagree_decisive"] == 0,
        "P3 read sets >= 99.5%, log p^o and leave-one-out within 5e-4": rd["aligned"] and rd["read_set_fraction"] >= P3_READ_SET
        and rd["max_abs_log_po"] <= P3_MAX_ABS and rd["max_abs_loo"] <= P3_MAX_ABS,
        "P4 writes identical (ids)": wrote_a == wrote_b and wk["same_ids"],
        "P4 tokens identical (cue, span, returns)": st["same_ids"] and st["same_tokens"] and st["returns_mismatches"] == 0,
        "P4 int8 keys within 1 unit in <= 0.1% of entries": wk["max_unit_diff"] <= 1 and wk["fraction_differing"] <= P4_KEY_FRACTION
        and st["key_max_unit_diff"] <= 1 and st["key_fraction_differing"] <= P4_KEY_FRACTION,
        "P4 r, h, status identical": mm["r"] == 0 and mm["h"] == 0 and mm["status"] == 0,
        "P4 earned set identical": st["earned_identical"],
        "P4 E within 1e-3 on pebbles whose keys agree": eg["identical_E_max_abs"] <= P4_E_MAX_ABS,
        "P4 decisions identical at every event": ev["count_match"] and ev["decisions_identical"] == ev["events"],
        "P6 decisions identical after restoring the WebAssembly state": after is None
        or (after["count_match"] and after["decisions_identical"] == after["events"]),
    }
    hb = None
    if (c / "habit").exists():
        # a habit applied both ways: habit GGUF in the engine, PEFT LoRA in webslm
        hb = logits(d / "native/habit", c / "habit", vocab)
        binding["habit (PEFT in webslm) logits within 5e-4 of the engine's habit GGUF"] = (
            hb["shape_match"] and hb["max_abs"] <= P2_MAX_ABS and hb["argmax_disagree_decisive"] == 0)
    man = json.loads((c / "a/manifest.json").read_text())
    native = {"logits_max_abs": logits(d / "native/a", c / "a", vocab)["max_abs"],
              "events": events(d / "native/a", c / "a", eps), "keys": written_keys(d / "native/a", c / "a")}
    return {"backbone": man.get("backbone"), "logits": lg, "reads": rd, "events": ev, "store": st, "written_keys": wk,
            "E_groups": eg, "after_restore": after, "against_native": native, "habit": hb, "binding": binding,
            "pass": all(binding.values())}


def _eps(model: Path) -> float:
    from neoteny.export.gguf import parse

    return float(np.float32(parse(model.read_bytes()).get("poucet.gate.epsilon", 0.05)))


def summary(g: dict) -> str:
    def f(x):
        return f"{x:.3g}" if isinstance(x, float) else str(x)

    lines = []
    x0 = g["X0"]["checks"]
    lines.append(f"X0 {'pass' if g['X0']['pass'] else 'FAIL'}: {sum(x0.values())}/{len(x0)} byte-identical")
    for k, v in g["P1"].items():
        if isinstance(v, dict):
            lines.append(f"P1 {k}: {v['identical']}/{v['strings']} strings identical")
    p2 = g["P2"]
    lines.append(f"P2 {'pass' if p2['pass'] else 'FAIL'}: max |Δlogit| {f(p2['max_abs'])} over {p2['positions']} positions; "
                 f"argmax differs at {p2['argmax_disagree_decisive']} of {p2['decisive_positions']} decisive positions")
    p3 = g["P3"]
    lines.append(f"P3 {'pass' if p3['pass'] else 'FAIL'}: read sets {p3['read_set_identical']}/{p3['positions']} "
                 f"({100 * p3['read_set_fraction']:.2f}%), max |Δlog p^o| {f(p3['max_abs_log_po'])}, "
                 f"max |Δloo| {f(p3['max_abs_loo'])}")
    e, s, w = g["P4"]["events"], g["P4"]["store"], g["P4"]["written_keys"]
    lines.append(f"P4 {'pass' if g['P4']['pass'] else 'FAIL'}: {e['decisions_identical']}/{e['events']} events with identical "
                 f"decisions, {w['written']} pebbles written, keys of the writes differ in {w['entries_differing']}/"
                 f"{w['entries']} entries (max {w['max_unit_diff']} unit; pebbles {w['pebbles_with_a_difference']}), "
                 f"{s['pebbles']} pebbles at the end, r/h/status mismatches "
                 f"{s['field_mismatches']['r']}/{s['field_mismatches']['h']}/{s['field_mismatches']['status']}, "
                 f"earned sets identical {s['earned_identical']}; max |ΔE| {f(g['P4']['E_groups']['identical_E_max_abs'])} "
                 f"over {g['P4']['E_groups']['identical_keys']} pebbles whose keys agree (bound 1e-3), "
                 f"{f(g['P4']['E_groups']['reported_E_max_abs'])} over the {g['P4']['E_groups']['reported']} others (reported)")
    p5 = g["P5"]
    fr = p5["forced_run"]
    rate = "bound 0.5%" if p5["rate_gated"] else "reported at fixture scale"
    lines.append(f"P5 {'pass' if p5['pass'] else 'FAIL'}: {p5['in_band']}/{p5['events']} events in the 1e-3 band "
                 f"({100 * p5['fraction']:.2f}%, {rate}; smallest margin {f(p5['smallest_margin'])}); forced run: "
                 f"{fr['forced_events']} events forced, {fr['forced_changes']} decisions changed, "
                 f"{fr['decisions_identical']}/{fr['events']} identical; earned sets identical without forcing "
                 f"{p5['earned_identical_unforced']}, with forcing {fr['earned_identical']}")
    p6 = g["P6"]
    lines.append(f"P6 {'pass' if p6['pass'] else 'FAIL'}: {sum(p6['byte_identical'].values())}/{len(p6['byte_identical'])} "
                 "byte-identical snapshots; after restore: " + ", ".join(
                     f"{k} {v['decisions_identical']}/{v['events']}" for k, v in p6["after_restore"].items()))
    for k, label in (("simd128", f"P7 {'pass' if g['P7']['pass'] else 'FAIL'} (SIMD128, gated)"),
                     ("relaxed (reported, not gated)", "P7 relaxed SIMD (opt-in, reported, not gated)")):
        v = g["P7"][k]
        if not v.get("built"):
            lines.append(f"{label}: not built")
            continue
        worst = max(v["by_dump"], key=v["by_dump"].get)
        lines.append(f"{label}: max |Δ| {f(v['max_abs'])} (bound {v['bound']}, largest in "
                     f"{worst}), int8 key entries differing {v['key_entries_differing']}, logits bit-identical "
                     f"{v['logits_bit_identical']}, state bit-identical {v['state_bit_identical']}")
    if "PW" in g:
        w = g["PW"]
        e, rd, lg = w["events"], w["reads"], w["logits"]
        bb = w.get("backbone") or {}
        lines.append(f"PW {'pass' if w['pass'] else 'FAIL'} (webslm {bb.get('backend', '?')}, {bb.get('quant', '?')}, against "
                     f"PyTorch): max |Δlogit| {f(lg['max_abs'])}, argmax differs at {lg['argmax_disagree_decisive']} of "
                     f"{lg['decisive_positions']} decisive positions; read sets {100 * rd['read_set_fraction']:.2f}%, max "
                     f"|Δlog p^o| {f(rd['max_abs_log_po'])}; {e['decisions_identical']}/{e['events']} events with identical "
                     f"decisions, key entries differing {w['written_keys']['entries_differing']}, earned sets identical "
                     f"{w['store']['earned_identical']}, max |ΔE| {f(w['E_groups']['identical_E_max_abs'])} on agreeing "
                     f"keys; against native: max |Δlogit| {f(w['against_native']['logits_max_abs'])}, "
                     f"{w['against_native']['events']['decisions_identical']}/{w['against_native']['events']['events']} "
                     "events identical"
                     + (f"; with a habit (PEFT in webslm against the engine's habit GGUF): max |Δlogit| "
                        f"{f(w['habit']['max_abs'])}" if w.get("habit") else "") + ("" if w["pass"] else "; failing: " + ", ".join(k for k, v in w["binding"].items() if not v)))
    lines.append("overall: " + ("pass" if all(v["pass"] for v in g.values()) else "FAIL: " + ", ".join(k for k, v in g.items() if not v["pass"])))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m neoteny.parity.compare", description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default="target/parity")
    ap.add_argument("--report")
    ap.add_argument("--scale", choices=("fixture", "full"), default="fixture",
                    help="fixture: P5's near-threshold rate is reported only (Amendment 6); full: it is gated at 0.5%%")
    a = ap.parse_args(argv)
    g = run(Path(a.dir), a.scale)
    if a.report:
        Path(a.report).write_text(json.dumps(g, indent=2, default=str) + "\n")
    print(summary(g))
    return 0 if all(v["pass"] for v in g.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
