"""Teacher-forced diagnosis of the pointer on the K0c evaluation set (issue #10).

For every held-out fact the question is followed by its gold answer tokens and a newline; at each
position that predicts a value token (1st, 2nd, 3rd) or the final newline ("end"), the read is
recorded: memory mass, where the argmax entry of the pointer falls, the mass on the gold entry,
and the gold-token probability under p^o and p^c. The "gold entry" of the k-th value token is the
gold pebble's entry at the offset where that token sits in the pebble's span (the value's tokens
are located verbatim in the span).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from neoteny.config import PAD
from neoteny.data.episodes import EpisodeBuilder, build_eval_set, encode_eval_store, generate_answers, port_read, xattn_read

CATEGORIES = ("sentinel", "gold_entry", "gold_pebble_other_offset", "other_pebble")


def _find(seq: list[int], sub: list[int]) -> int:
    for s in range(len(seq) - len(sub) + 1):
        if seq[s : s + len(sub)] == sub:
            return s
    return -1


@torch.no_grad()
def diagnose_reading(model, builder: EpisodeBuilder, n_facts: int = 512, store_size: int = 64, per_group: int = 16,
                     sib_frac: float = 0.5, seed: int = 1234, frames: str = "heldout", batch: int = 128) -> dict:
    """Per-position read statistics, teacher-forced, plus where greedy answers first go wrong."""
    model.eval()
    dev = next(model.parameters()).device
    cfg = model.cfg
    es = build_eval_set(builder, n_facts, store_size, per_group, sib_frac, seed, frames)
    peb = es["peb"]
    store = encode_eval_store(model, builder, peb)
    nl = builder.newline
    L = cfg.max_span
    rows: list[dict] = []
    n_items = len(es["prompts"])
    for b0 in range(0, n_items, batch):
        idx = list(range(b0, min(n_items, b0 + batch)))
        seqs, targets = [], []
        for i in idx:
            vt = builder._enc(" " + es["answers"][i])[0]
            seqs.append(es["prompts"][i] + vt + [nl])
            targets.append(vt)
        T = max(len(s) for s in seqs)
        x = torch.full((len(seqs), T), PAD, dtype=torch.long)
        for r, s in enumerate(seqs):
            x[r, : len(s)] = torch.tensor(s)
        out = model(x.to(dev))
        logp = torch.log_softmax(out["logits"].float(), -1)
        # positions: (row, t, gold token, fact item, k) with k = 0.. value index, or n = end
        pr, pt, pg, pi, pk = [], [], [], [], []
        for r, i in enumerate(idx):
            P = len(es["prompts"][i])
            vt = targets[r]
            for k in range(len(vt) + 1):
                pr.append(r), pt.append(P - 1 + k), pi.append(i), pk.append(k)
                pg.append(vt[k] if k < len(vt) else nl)
        pr_t = torch.tensor(pr, device=dev)
        pt_t = torch.tensor(pt, device=dev)
        gold_tok = torch.tensor(pg, device=dev)
        lp = logp[pr_t, pt_t]
        lpc_gold = lp.gather(1, gold_tok[:, None])[:, 0]
        g = torch.tensor([es["groups"][i] for i in pi], device=dev)
        allowed = g[:, None] == store["group"][None, :]
        if cfg.port_kind == "xattn":
            # cross-attention port (Amendment 4): the "pointer" columns describe head 1's weights,
            # p^o is the output of the read-augmented blocks
            B = len(seqs)
            gb = torch.tensor([es["groups"][i] for i in idx], device=dev)
            allowed_all = (gb[:, None] == store["group"][None, :])[:, None, :].expand(B, T, -1).reshape(B * T, -1)
            xr = xattn_read(model, out["h_keep"].reshape(B * T, -1), out["a"].reshape(B * T, -1), store, allowed_all,
                            top_k=cfg.top_k)
            ol = model.open_logits(out["h_keep"], xr["inj"].reshape(B, T, -1))
            sel = pr_t * T + pt_t
            po = torch.softmax(ol.float().reshape(B * T, -1)[sel], -1)
            rd = {"alpha": xr["beta"][sel, 0], "log_alpha0": xr["log_beta0"][sel, 0], "valid": xr["valid"][sel],
                  "tok": xr["tok"][sel], "idx": xr["idx"][sel]}
            rd["logpo"] = torch.log(po.gather(1, gold_tok[:, None])[:, 0])
            alpha = torch.where(rd["valid"], rd["alpha"], torch.zeros_like(rd["alpha"]))
            alpha0 = torch.exp(rd["log_alpha0"])
        else:
            a, q = out["a"][pr_t, pt_t], out["q"][pr_t, pt_t]
            rd = port_read(model.port, a, q, store["A"], store["K"], store["mask"], store["tok"], allowed, lpc_gold, gold_tok,
                           top_k=cfg.top_k)
            alpha = torch.where(rd["valid"], rd["alpha"], torch.zeros_like(rd["alpha"]))
            alpha0 = torch.exp(rd["log_alpha0"])
            po = alpha0[:, None] * torch.exp(lp)
            po = po.scatter_add(1, rd["tok"], alpha)
        po_arg = po.argmax(1)
        pc_arg = lp.argmax(1)
        best, best_e = alpha.max(1)
        slot_of = best_e // L
        off_of = best_e % L
        peb_of = rd["idx"].gather(1, slot_of[:, None])[:, 0]
        for n in range(len(pi)):
            i, k = pi[n], pk[n]
            vt = targets[pr[n]]
            gp = es["gold_peb"][i]
            span = peb.seqs[gp][peb.span_start[gp] : peb.span_start[gp] + peb.span_len[gp]]
            v0 = _find(span, vt)
            j_gold = (v0 + k) if (v0 >= 0 and k < len(vt)) else -1  # none at the end (newline)
            slots = rd["idx"][n].tolist()
            gold_in = gp in [s for s, ok in zip(slots, rd["valid"][n].view(cfg.top_k, L).any(1).tolist()) if ok]
            gold_entry_alpha = 0.0
            gold_peb_alpha = 0.0
            if gold_in:
                sl = slots.index(gp)
                gold_peb_alpha = float(alpha[n, sl * L : (sl + 1) * L].sum())
                if j_gold >= 0:
                    gold_entry_alpha = float(alpha[n, sl * L + j_gold])
            m = float(1 - alpha0[n])
            if float(alpha0[n]) >= float(best[n]) or not bool(rd["valid"][n].any()):
                cat = "sentinel"
            elif int(peb_of[n]) == gp:
                cat = "gold_entry" if int(off_of[n]) == j_gold else "gold_pebble_other_offset"
            else:
                cat = "other_pebble"
            mem_cat = "none"
            if bool(rd["valid"][n].any()):
                if int(peb_of[n]) == gp:
                    mem_cat = "gold_entry" if int(off_of[n]) == j_gold else "gold_pebble_other_offset"
                else:
                    mem_cat = "other_pebble"
            mem_tok = int(rd["tok"][n, best_e[n]])
            rows.append({
                "item": i, "k": k, "n_value": len(vt), "end": k == len(vt),
                "m": m, "cat": cat, "mem_cat": mem_cat, "mem_tok_is_gold": mem_tok == int(gold_tok[n]),
                "offset_delta": (int(off_of[n]) - j_gold) if (mem_cat == "gold_pebble_other_offset" and j_gold >= 0) else None,
                "gold_in_read": gold_in, "value_in_span": v0 >= 0,
                "alpha_gold_entry": gold_entry_alpha, "alpha_gold_pebble": gold_peb_alpha,
                "alpha_tilde_gold_entry": gold_entry_alpha / m if m > 0 else 0.0,
                "po_gold": float(po[n, gold_tok[n]]), "pc_gold": float(torch.exp(lpc_gold[n])),
                "logpo_gold": float(rd["logpo"][n]), "logpc_gold": float(lpc_gold[n]),
                "po_argmax_ok": int(po_arg[n]) == int(gold_tok[n]), "pc_argmax_ok": int(pc_arg[n]) == int(gold_tok[n]),
                "mem_peb": int(peb_of[n]), "mem_off": int(off_of[n]),
            })
    # whether the memory argmax at position k is the successor of the one at k-1
    by_item: dict[int, dict[int, dict]] = defaultdict(dict)
    for r in rows:
        by_item[r["item"]][r["k"]] = r
    for it in by_item.values():
        for k, r in it.items():
            p = it.get(k - 1)
            r["successor_of_prev"] = None if p is None else (r["mem_peb"] == p["mem_peb"] and r["mem_off"] == p["mem_off"] + 1)
            r["same_as_prev"] = None if p is None else (r["mem_peb"] == p["mem_peb"] and r["mem_off"] == p["mem_off"])

    # greedy (free-running) answers, as in the gate: where the first wrong token falls
    gen = generate_answers(model, es["prompts"], es["max_new"], nl, store, es["groups"])
    first_err = []
    for i, gtoks in enumerate(gen):
        vt = builder._enc(" " + es["answers"][i])[0]
        want = vt + [nl]
        got = gtoks + ([nl] if len(gtoks) < es["max_new"][i] else [])
        k = next((k for k in range(len(want)) if k >= len(got) or got[k] != want[k]), None)
        first_err.append({"n_value": len(vt), "first_error": k if k is None else (k if k < len(vt) else "end")})
    errors = error_breakdown(builder, es, gen)
    summary = summarise(rows, first_err)
    summary["errors"] = errors["summary"]
    return {"rows": rows, "greedy": first_err, "errors": errors["items"], "summary": summary}


def _is_punct(text: str) -> bool:
    from neoteny.tokenizer import ASCII_PUNCT

    t = text.strip()
    return bool(t) and all(c in ASCII_PUNCT for c in t)


def error_breakdown(builder: EpisodeBuilder, es: dict, gen: list[list[int]]) -> dict:
    """Classify every greedy answer the gate counts as wrong (normalised string mismatch).

    - not_verbatim_sentence_initial: the answer's tokens are not in the gold pebble's span, and the
      value opens the span (its tokens without the leading space, as written or capitalised);
    - not_verbatim_other: not in the span for another reason;
    - over_copy: verbatim, the value is produced in full and then more tokens follow; the first
      extra token is recorded, whether it is ASCII punctuation, and whether it is the token that
      follows the value in the gold pebble (a pebble continuation);
    - early_stop: verbatim, the answer stops (newline) before the value ends;
    - wrong_token: verbatim, a token inside the value differs (its index is recorded);
    and items the gate counts right are "ok"."""
    from neoteny.data.episodes import normalise_answer

    peb, nl = es["peb"], builder.newline
    items, counts = [], defaultdict(int)
    for i, g in enumerate(gen):
        ans = es["answers"][i]
        vt = builder._enc(" " + ans)[0]
        gp = es["gold_peb"][i]
        span = peb.seqs[gp][peb.span_start[gp] : peb.span_start[gp] + peb.span_len[gp]]
        v0 = _find(span, vt)
        rec = {"item": i, "n_value": len(vt), "verbatim": v0 >= 0, "answer": ans, "output": builder.tok.decode(g)}
        heads = {tuple(builder._enc(v)[0]) for v in (ans, ans[:1].upper() + ans[1:])}
        rec["sentence_initial"] = v0 < 0 and any(tuple(span[: len(h)]) == h for h in heads)
        counts["not_verbatim_items"] += v0 < 0
        counts["not_verbatim_sentence_initial_items"] += rec["sentence_initial"]
        if normalise_answer(builder.tok.decode(g)) == normalise_answer(ans):
            cat = "ok"
        elif v0 < 0:
            cat = "not_verbatim_sentence_initial" if rec["sentence_initial"] else "not_verbatim_other"
        elif g[: len(vt)] == vt and len(g) > len(vt):
            cat = "over_copy"
            extra = g[len(vt)]
            nxt = span[v0 + len(vt)] if v0 + len(vt) < len(span) else None
            rec.update(extra=builder.tok.decode([extra]), extra_is_punct=_is_punct(builder.tok.decode([extra])),
                       extra_is_pebble_continuation=extra == nxt)
        elif len(g) < len(vt) and g == vt[: len(g)]:
            cat = "early_stop"
        else:
            cat = "wrong_token"
            rec["index"] = next(k for k in range(len(vt)) if k >= len(g) or g[k] != vt[k])
        rec["category"] = cat
        counts[cat] += 1
        if cat == "over_copy":
            counts["over_copy_punct"] += rec["extra_is_punct"]
            counts["over_copy_pebble_continuation"] += rec["extra_is_pebble_continuation"]
        if cat == "wrong_token":
            counts[f"wrong_token_at_{rec['index']}"] += 1
        items.append(rec)
    counts["n"] = len(gen)
    return {"items": items, "summary": dict(counts)}


def _agg(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    n = len(rows)
    out = {"n": n}
    out["mass_mean"] = float(np.mean([r["m"] for r in rows]))
    out["mass_median"] = float(np.median([r["m"] for r in rows]))
    for c in CATEGORIES:
        out[f"argmax_{c}"] = sum(r["cat"] == c for r in rows) / n
    for c in ("gold_entry", "gold_pebble_other_offset", "other_pebble"):
        out[f"mem_argmax_{c}"] = sum(r["mem_cat"] == c for r in rows) / n
    out["mem_argmax_token_is_gold"] = sum(r["mem_tok_is_gold"] for r in rows) / n
    out["gold_in_read"] = sum(r["gold_in_read"] for r in rows) / n
    out["value_in_span"] = sum(r["value_in_span"] for r in rows) / n
    out["alpha_gold_entry_mean"] = float(np.mean([r["alpha_gold_entry"] for r in rows]))
    out["alpha_tilde_gold_entry_mean"] = float(np.mean([r["alpha_tilde_gold_entry"] for r in rows]))
    out["alpha_gold_pebble_mean"] = float(np.mean([r["alpha_gold_pebble"] for r in rows]))
    out["po_gold_mean"] = float(np.mean([r["po_gold"] for r in rows]))
    out["pc_gold_mean"] = float(np.mean([r["pc_gold"] for r in rows]))
    out["nll_po_mean"] = float(-np.mean([r["logpo_gold"] for r in rows]))
    out["nll_pc_mean"] = float(-np.mean([r["logpc_gold"] for r in rows]))
    out["po_argmax_ok"] = sum(r["po_argmax_ok"] for r in rows) / n
    out["pc_argmax_ok"] = sum(r["pc_argmax_ok"] for r in rows) / n
    succ = [r["successor_of_prev"] for r in rows if r.get("successor_of_prev") is not None]
    same = [r["same_as_prev"] for r in rows if r.get("same_as_prev") is not None]
    if succ:
        out["mem_argmax_successor_of_prev"] = sum(succ) / len(succ)
        out["mem_argmax_same_as_prev"] = sum(same) / len(same)
    deltas = [r["offset_delta"] for r in rows if r["offset_delta"] is not None]
    if deltas:
        vals, cnt = np.unique(deltas, return_counts=True)
        out["offset_delta_hist"] = {int(v): int(c) for v, c in zip(vals, cnt)}
    return out


def _pos_name(r: dict) -> str:
    return "end" if r["end"] else ("1st", "2nd", "3rd")[min(r["k"], 2)]


def summarise(rows: list[dict], greedy: list[dict]) -> dict:
    by_pos: dict[str, list] = defaultdict(list)
    by_len_pos: dict[str, list] = defaultdict(list)
    for r in rows:
        by_pos[_pos_name(r)].append(r)
        by_len_pos[f"len{r['n_value']}/{_pos_name(r)}"].append(r)
    first = defaultdict(lambda: defaultdict(int))
    for gr in greedy:
        first[f"len{gr['n_value']}"][str(gr["first_error"])] += 1
    return {
        "by_position": {k: _agg(v) for k, v in sorted(by_pos.items())},
        "by_length_and_position": {k: _agg(v) for k, v in sorted(by_len_pos.items())},
        "greedy_first_error": {k: dict(v) for k, v in sorted(first.items())},
        "greedy_em": sum(g["first_error"] is None for g in greedy) / max(1, len(greedy)),
    }
