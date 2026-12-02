"""Batched open-book reading against a `Store` (SPEC §2.3), for the night (teacher outputs), the
evaluation (greedy probes) and the threshold derivation. The day keeps its own sequential,
engine-exact path (`neoteny.day`); this module reads the same store with the same rules:

- candidates: the K live pebbles with the highest a_t·Â_i, kept if ≥ τ_open (ties: lower id);
- the conflict rule of §2.5 step 3 (`neoteny.ledger.resolve`), when enabled;
- an optional *forced* pebble (the night's teacher, SPEC §2.6): it is always in the read set, and
  the candidates that conflict with it are dropped (docs/SPEC-NOTES.md note 58);
- an optional reserve fallback (the "system" reading of §5.1, note 68);
- an optional read set chosen outside the model (`allowed`: the demo's address by meaning, issue
  #38): the candidates of a position are then those pebbles only, at most K, by (address score
  desc, id asc), without τ_open; the conflict rule still applies.

Positions are batched on the model's device; the read set of each position is resolved in Python
(K ≤ 4), which is cheap next to the forward pass.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from neoteny.config import PAD, DayConstants
from neoteny.ledger import addr_cos, resolve
from neoteny.port import mixture
from neoteny.store import Pebble, Status, Store


@dataclass
class StoreTensors:
    """Dequantised keys of a set of pebbles, on a device."""

    ids: list[int]
    pebbles: list[Pebble]
    A: torch.Tensor  # [P, addr]
    K: torch.Tensor  # [P, L, key]
    tok: torch.Tensor  # [P, L]
    mask: torch.Tensor  # [P, L]

    @classmethod
    def build(cls, pebbles: list[Pebble], max_span: int, dim: int, device) -> "StoreTensors":
        P = len(pebbles)
        A = np.zeros((P, dim), np.float32)
        K = np.zeros((P, max_span, dim), np.float32)
        tok = np.full((P, max_span), PAD, np.int64)
        mask = np.zeros((P, max_span), bool)
        for i, p in enumerate(pebbles):
            n = len(p.span)
            A[i] = p.addr_f32()
            K[i, :n] = p.keys_f32()
            tok[i, :n] = p.span
            mask[i, :n] = True
        t = lambda x: torch.from_numpy(x).to(device)  # noqa: E731
        return cls([p.id for p in pebbles], list(pebbles), t(A), t(K), t(tok), t(mask))

    @classmethod
    def live(cls, store: Store, cfg, device) -> "StoreTensors":
        return cls.build([store.live[i] for i in sorted(store.live)], cfg.max_span, cfg.addr_dim, device)

    @classmethod
    def reserve(cls, store: Store, cfg, device) -> "StoreTensors":
        res = [store.reserve[i] for i in sorted(store.reserve) if store.reserve[i].status == Status.RESERVE]
        return cls.build(res, cfg.max_span, cfg.addr_dim, device)

    def __len__(self) -> int:
        return len(self.ids)


def read_sets(a: torch.Tensor, st: StoreTensors, c: DayConstants, top_k: int, forced: list[int | None] | None = None,
              conflict: bool = True, n_cand: int | None = None,
              allowed: list[list[int] | None] | None = None) -> tuple[list[list[int]], torch.Tensor]:
    """Read set (store row indices, candidate order) of N positions; also the score matrix [N, P].
    Only rows < n_cand can be candidates (the others can only be forced). `allowed[n]`, when not
    None, is the read set chosen outside the model for position n (store row indices): its
    candidates are those rows, at most K, by (score desc, id asc), without τ_open."""
    N = a.shape[0]
    if len(st) == 0:
        return [[] for _ in range(N)], torch.zeros(N, 0, device=a.device)
    scores = (a.detach().float() @ st.A.t()).cpu()
    sc = scores.numpy().copy()
    if n_cand is not None:
        sc[:, n_cand:] = -np.inf
    ids = np.asarray(st.ids, dtype=np.int64)
    tau = np.float32(c.tau_open)
    k_top = min(top_k, len(st))
    rows: list[list[int]] = []
    pos = {pid: j for j, pid in enumerate(st.ids)}
    # candidates: score >= tau_open, by (score desc, id asc)
    part = np.argsort(-sc, axis=1, kind="stable")[:, : max(k_top * 4, k_top)]
    for n in range(N):
        if allowed is not None and allowed[n] is not None:
            keep = sorted(allowed[n], key=lambda j: (-sc[n, j], ids[j]))[:k_top]
            if conflict and c.conflict_enabled and len(keep) > 1:
                R, _ = resolve([st.pebbles[j] for j in keep], c)
                keep = [pos[p.id] for p in R]
            rows.append(keep)
            continue
        cand = sorted(part[n], key=lambda j: (-sc[n, j], ids[j]))
        f = None if forced is None else forced[n]
        keep = [j for j in cand if sc[n, j] >= tau and j != f]
        if f is not None:
            fp = st.pebbles[f]
            if conflict and c.conflict_enabled:
                keep = [j for j in keep if not (st.pebbles[j].span != fp.span and addr_cos(st.pebbles[j].addr, fp.addr) >= np.float32(c.tau_same))]
            keep = keep[: k_top - 1]
            if conflict and c.conflict_enabled and len(keep) > 1:
                R, _ = resolve([st.pebbles[j] for j in keep], c)
                keep = [pos[p.id] for p in R]
            rows.append([f] + keep)
        else:
            keep = keep[:k_top]
            if conflict and c.conflict_enabled and len(keep) > 1:
                R, _ = resolve([st.pebbles[j] for j in keep], c)
                keep = [pos[p.id] for p in R]
            rows.append(keep)
    return rows, scores


def read_mixture(port, a: torch.Tensor, q: torch.Tensor, logits: torch.Tensor, gold: torch.Tensor, st: StoreTensors,
                 rows: list[list[int]], scores: torch.Tensor, top_k: int) -> dict:
    """The pointer mixture of N positions with the given read sets (store row indices).

    Returns log_alpha0 [N], alpha [N, M], tok [N, M], valid [N, M], logpo [N] (of `gold`),
    logpc [N], mass [N] = 1 - alpha0, slot_ids [N, K] (pebble id per slot, -1 empty)."""
    dev = logits.device
    N = a.shape[0]
    K = top_k
    L = st.K.shape[1] if len(st) else 1
    idx = torch.zeros(N, K, dtype=torch.long)
    ok = torch.zeros(N, K, dtype=torch.bool)
    addr = torch.zeros(N, K)
    slot_ids = torch.full((N, K), -1, dtype=torch.long)
    for n, r in enumerate(rows):
        for k, j in enumerate(r[:K]):
            idx[n, k], ok[n, k], addr[n, k] = j, True, scores[n, j]
            slot_ids[n, k] = st.ids[j]
    idx, ok, addr = idx.to(dev), ok.to(dev), addr.to(dev)
    logpc_all = torch.log_softmax(logits.float(), -1)
    logpc = logpc_all.gather(1, gold[:, None])[:, 0]
    if len(st) == 0:
        z = torch.zeros(N, 0, device=dev)
        return {"log_alpha0": torch.zeros(N, device=dev), "alpha": z, "tok": z.long(), "valid": z.bool(),
                "logpo": logpc, "logpc": logpc, "mass": torch.zeros(N, device=dev), "slot_ids": slot_ids,
                "slot_mass": torch.zeros(N, K, device=dev)}
    keys = st.K[idx]  # [N, K, L, d]
    s = torch.einsum("na,nkla->nkl", q.float(), keys) / port.tau + port.lam * addr[:, :, None]
    valid = st.mask[idx] & ok[:, :, None]
    tok = st.tok[idx]
    slot = torch.arange(K, device=dev).repeat_interleave(L)[None].expand(N, K * L)
    out = mixture(s.reshape(N, K * L), tok.reshape(N, K * L), valid.reshape(N, K * L), slot, port.b0.detach(),
                  logpc, gold, K, loo=False)
    return {"log_alpha0": out["log_alpha0"], "alpha": out["alpha"], "tok": tok.reshape(N, K * L),
            "valid": valid.reshape(N, K * L), "logpo": out["logpo"], "logpc": logpc,
            "mass": 1.0 - torch.exp(out["log_alpha0"]), "slot_ids": slot_ids, "slot_mass": out["mass"]}


def open_probs(logits: torch.Tensor, mix: dict) -> torch.Tensor:
    """Full p^o [N, V] from closed logits and a mixture."""
    pc = torch.softmax(logits.float(), -1)
    po = torch.exp(mix["log_alpha0"])[:, None] * pc
    if mix["alpha"].shape[1]:
        po = po.scatter_add(1, mix["tok"].clamp(min=0), mix["alpha"] * mix["valid"].float())
    return po


class Reader:
    """Open-book reading of a model against a store, batched over positions."""

    def __init__(self, model, store: Store, consts: DayConstants, device=None, conflict: bool = True) -> None:
        self.model = model
        self.cfg = model.cfg
        self.dev = device or next(model.parameters()).device
        self.c = consts
        self.store = store
        self.conflict = conflict
        self.live = StoreTensors.live(store, self.cfg, self.dev)
        self.res = StoreTensors.reserve(store, self.cfg, self.dev)

    @torch.no_grad()
    def forward(self, seqs: list[list[int]]) -> dict:
        """Right-padded batch forward: logits, a, q at every position."""
        L = max(len(s) for s in seqs)
        x = torch.full((len(seqs), L), PAD, dtype=torch.long)
        for j, s in enumerate(seqs):
            x[j, : len(s)] = torch.tensor(s)
        return self.model(x.to(self.dev))

    @torch.no_grad()
    def next_dist(self, seqs: list[list[int]], mode: str, read_ids: list[list[int] | None] | None = None) -> dict:
        """Distribution of the next token after each sequence, read `closed`, `open` (live store)
        or `system` (live store, reserve fallback). Returns probs [N, V], mass [N], conf_closed [N]
        (the closed-book max probability, for the readout), logits [N, V]. `read_ids[n]`, when not
        None, is the read set of sequence n chosen outside the model (live pebble ids; issue #38)."""
        out = self.forward(seqs)
        ar = torch.arange(len(seqs), device=self.dev)
        last = torch.tensor([len(s) - 1 for s in seqs], device=self.dev)
        logits = out["logits"][ar, last].float()
        pc = torch.softmax(logits, -1)
        res = {"logits": logits, "probs": pc, "mass": torch.zeros(len(seqs), device=self.dev)}
        if mode == "closed" or len(self.live) + (len(self.res) if mode == "system" else 0) == 0:
            return res
        a, q = out["a"][ar, last], out["q"][ar, last]
        allowed = None
        if read_ids is not None:
            col = {pid: j for j, pid in enumerate(self.live.ids)}
            allowed = [None if r is None else [col[p] for p in r if p in col] for r in read_ids]
        rows, scores = read_sets(a, self.live, self.c, self.cfg.top_k, conflict=self.conflict, allowed=allowed)
        gold = torch.zeros(len(seqs), dtype=torch.long, device=self.dev)
        mix = read_mixture(self.model.port, a, q, logits, gold, self.live, rows, scores, self.cfg.top_k)
        po = open_probs(logits, mix)
        mass = mix["mass"]
        if mode == "system" and len(self.res):
            empty = [n for n, r in enumerate(rows) if not r]
            if empty:
                e = torch.tensor(empty, device=self.dev)
                rrows, rsc = read_sets(a[e], self.res, self.c, 1, conflict=False)
                if any(rrows):
                    m2 = read_mixture(self.model.port, a[e], q[e], logits[e], gold[e], self.res, rrows, rsc, 1)
                    po[e] = open_probs(logits[e], m2)
                    mass = mass.clone()
                    mass[e] = m2["mass"]
        res.update(probs=po, mass=mass)
        return res

    @torch.no_grad()
    def generate(self, prompts: list[list[int]], max_new: list[int], newline_id: int, mode: str, eos: int = 1,
                 batch: int = 128) -> list[dict]:
        """Greedy answers (SPEC §5.1): until max_new tokens or a newline. Per prompt: tokens, the
        probability of each emitted token, the memory mass and closed-book confidence at the first
        answer position."""
        res: list[dict] = [dict(tokens=[], probs=[], mass0=0.0, conf0=0.0) for _ in prompts]
        for b0 in range(0, len(prompts), batch):
            idx = list(range(b0, min(len(prompts), b0 + batch)))
            seqs = {i: list(prompts[i]) for i in idx}
            live = list(idx)
            for step in range(max(max_new[i] for i in idx)):
                live = [i for i in live if step < max_new[i]]
                if not live:
                    break
                d = self.next_dist([seqs[i] for i in live], mode)
                nxt = d["probs"].argmax(-1)
                p = d["probs"].gather(1, nxt[:, None])[:, 0]
                done = []
                for j, i in enumerate(live):
                    t = int(nxt[j])
                    if step == 0:
                        res[i]["mass0"] = float(d["mass"][j])
                        res[i]["conf0"] = float(torch.softmax(d["logits"][j], -1).max())
                        res[i]["logits0"] = d["logits"][j].cpu()
                    if t == newline_id or t == eos:
                        res[i]["probs"].append(float(p[j]))
                        done.append(i)
                        continue
                    res[i]["tokens"].append(t)
                    res[i]["probs"].append(float(p[j]))
                    seqs[i].append(t)
                live = [i for i in live if i not in done]
        return res
