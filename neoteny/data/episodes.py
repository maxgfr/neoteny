"""Gestation batches and losses (SPEC §3.5).

A step has human-text sequences (store off) and episode sequences (store on). Episode sequences
are grouped; each group has its own in-batch store of `store_size` pebbles holding the gold
pebbles of its sequences (at most half the store) and distractors: siblings (same entity with
another relation, same relation with another entity), random facts, human spans and noise.

    L = L_closed + L_open + 0.5 L_addr + 0.5 L_read

Gestation reads without the derived thresholds (no tau_open), and resolves conflicts with the
oracle (same fact, later date wins), since tau_same does not exist before gestation ends.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from neoteny.config import BOS, EOS, PAD
from neoteny.port import mixture
from neoteny.world.frames import FrameBank, render, render_span, split_question
from neoteny.world.generate import Fact, World, other_value
from neoteny.world.schema import Schema

OCCASION_MIX = {"qa": 0.55, "dropout": 0.15, "canon": 0.05, "revision": 0.10, "reversed": 0.05, "statement": 0.10}
HUMAN_LINE_P = 0.30
MAX_GOLD_PER_SEQ = 8
DISTRACTOR_MIX = {"fact": 0.5, "human": 0.3, "noise": 0.2}  # of the non-sibling distractors


def is_heldout_fact(fact_id: str, fraction: float = 0.02) -> bool:
    """Train-world facts held out of gestation by hash (evaluation of K0c, G0 on train-world facts)."""
    b = int.from_bytes(hashlib.sha256(fact_id.encode()).digest()[:4], "little") / 2**32
    return b < fraction


class HumanText:
    """Human token source: a uint16 memmap or an in-memory array."""

    def __init__(self, tokens: np.ndarray, newline_id: int) -> None:
        self.tokens = tokens
        self.newline_id = newline_id

    def window(self, rng: np.random.Generator, n: int) -> np.ndarray:
        s = int(rng.integers(0, len(self.tokens) - n - 1))
        return np.asarray(self.tokens[s : s + n], dtype=np.int64)

    def line(self, rng: np.random.Generator, lo: int = 12, hi: int = 40) -> list[int]:
        w = self.window(rng, int(rng.integers(lo, hi + 1)) + 8)
        w = w[(w != self.newline_id) & (w != EOS) & (w != BOS) & (w != PAD)]
        return w[: hi].tolist()


@dataclass
class Line:
    ids: list[int]
    value_mask: list[bool]  # tokens that are value (answer) tokens
    closed_ok: list[bool]  # tokens on which L_closed applies (as targets)
    gold: int = -1  # local gold pebble index, -1 if none
    force_ok: bool = False


@dataclass
class Pebbles:
    seqs: list[list[int]] = field(default_factory=list)  # [BOS] + cue + span
    span_start: list[int] = field(default_factory=list)
    span_len: list[int] = field(default_factory=list)
    group: list[int] = field(default_factory=list)
    fact_key: list[int] = field(default_factory=list)  # -1 for non-facts
    date: list[int] = field(default_factory=list)

    def add(self, cue: list[int], span: list[int], group: int, fact_key: int, date: int) -> int:
        self.seqs.append([BOS] + cue + span)
        self.span_start.append(1 + len(cue))
        self.span_len.append(len(span))
        self.group.append(group)
        self.fact_key.append(fact_key)
        self.date.append(date)
        return len(self.seqs) - 1


class EpisodeBuilder:
    def __init__(
        self,
        tokenizer,
        schema: Schema,
        bank: FrameBank,
        train: World,
        canon: World,
        human: HumanText,
        seq_len: int = 256,
        max_span: int = 32,
        max_cue: int = 16,
        seed: int = 0,
        heldout_fraction: float = 0.02,
    ) -> None:
        self.tok = tokenizer
        self.schema = schema
        self.bank = bank
        self.train = train
        self.canon = canon
        self.human = human
        self.T = seq_len
        self.max_span = max_span
        self.max_cue = max_cue
        self.rng = np.random.default_rng(seed)
        self.facts = [f for f in train.facts if not is_heldout_fact(f.id, heldout_fraction)]
        self.heldout = [f for f in train.facts if is_heldout_fact(f.id, heldout_fraction)]
        self.facts_by_relation: dict[str, list[Fact]] = {}
        for f in train.facts:
            self.facts_by_relation.setdefault(f.relation, []).append(f)
        self.all_facts = train.facts + canon.facts
        self.fact_index = {f.id: i for i, f in enumerate(self.all_facts)}
        self.newline = tokenizer.encode("\n")[0]
        self.vocab = tokenizer.vocab_size
        self._enc_cache: dict[str, tuple[list[int], list[tuple[int, int]]]] = {}
        # set to a list to record (text, frame id, entity, value) of every rendering (gate D0)
        self.trace: list[tuple[str, str, str, str]] | None = None
        self.occ_types = list(OCCASION_MIX)
        self.occ_p = np.array([OCCASION_MIX[k] for k in self.occ_types])

    # ------------------------------------------------------------- text
    def _enc(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        r = self._enc_cache.get(text)
        if r is None:
            e = self.tok.tok.encode(text, add_special_tokens=False)
            r = (e.ids, e.offsets)
            if len(self._enc_cache) < 500_000:
                self._enc_cache[text] = r
        return r

    def _line(self, text: str, vspan: tuple[int, int] | None, canon: bool) -> Line:
        ids, offs = self._enc(text)
        vm = [vspan is not None and s < vspan[1] and e > vspan[0] for s, e in offs]
        closed = [canon or not v for v in vm]
        return Line(list(ids), vm, closed)

    def _choice(self, xs):
        return xs[int(self.rng.integers(0, len(xs)))]

    def _statement(self, fact: Fact, value: str | None = None, exclude: str | None = None) -> tuple[str, tuple[int, int], str]:
        v = fact.value if value is None else value
        frames = [f for f in self.bank.train(fact.relation, ("statement", "usage")) if f.id != exclude]
        fr = self._choice(frames)
        text, span = render_span(fr.text, fact.entity_name, v)
        if self.trace is not None:
            self.trace.append((text, fr.id, fact.entity_name, v))
        return text, span, fr.id

    def _pebble_span(self, fact: Fact, value: str | None = None) -> list[int]:
        for _ in range(6):
            text, _, _ = self._statement(fact, value)
            ids, _ = self._enc(text)
            if len(ids) <= self.max_span:
                return list(ids)
        return list(ids[: self.max_span])

    def _cue(self) -> list[int]:
        n = int(self.rng.integers(0, self.max_cue + 1))
        return self.human.window(self.rng, n).tolist() if n else []

    # ------------------------------------------------------------- occasions
    def _qa_line(self, fact: Fact, value: str, reversed_q: bool, canon: bool) -> Line:
        kind = "reversed" if reversed_q else "question"
        fr = self._choice(self.bank.get(fact.relation, kind, "train"))
        prompt, answer = split_question(render(fr.text, fact.entity_name, value))
        text = prompt + " " + answer
        if self.trace is not None:
            self.trace.append((text, fr.id, fact.entity_name, value))
        return self._line(text, (len(prompt) + 1, len(text)), canon)

    def _occasion(self, kind: str, peb: Pebbles, group: int, date: list[int]) -> tuple[Line, list[int]]:
        """One occasion line; returns (line, local pebble ids added for it)."""
        added = []
        if kind == "canon":
            f = self._choice(self.canon.facts)
            return self._qa_line(f, f.value, False, True), added
        f = self._choice(self.facts)
        key = self.fact_index[f.id]
        if kind == "revision":
            old, _ = other_value(f, self.schema, self.train.entities_by_type, _PyRng(self.rng))
            date[0] += 1
            peb.add(self._cue(), self._pebble_span(f, old), group, key, date[0])
            line = self._qa_line(f, f.value, False, False)
        elif kind == "reversed":
            line = self._qa_line(f, f.value, True, False)
        elif kind == "statement":
            text, vspan, _ = self._statement(f)
            line = self._line(text, vspan, False)
        else:  # qa, dropout
            line = self._qa_line(f, f.value, False, False)
        if kind != "dropout":
            date[0] += 1
            gi = peb.add(self._cue(), self._pebble_span(f), group, key, date[0])
            line.gold = gi
            line.force_ok = True
            added.append(gi)
        return line, added

    def _sequence(self, peb: Pebbles, group: int, max_gold: int, date: list[int]) -> tuple[list[Line], int]:
        lines: list[Line] = []
        n_tok, n_gold = 1, 0
        while n_tok < self.T + 1:
            if self.rng.random() < HUMAN_LINE_P:
                ids = self.human.line(self.rng)
                ln = Line(ids, [False] * len(ids), [True] * len(ids))
            else:
                kind = self.occ_types[int(self.rng.choice(len(self.occ_types), p=self.occ_p))]
                needs = kind not in ("canon", "dropout")
                if needs and n_gold >= max_gold:
                    kind = "dropout" if self.rng.random() < 0.5 else "canon"
                    needs = False
                ln, added = self._occasion(kind, peb, group, date)
                n_gold += len(added) + (1 if kind == "revision" else 0)
            lines.append(ln)
            n_tok += len(ln.ids) + 1
        return lines, n_gold

    def _distractors(self, peb: Pebbles, group: int, golds: list[Fact], n: int, sib_frac: float, date: list[int],
                     exclude: set[str] | None = None) -> None:
        """`n` distractor pebbles of `group`. Siblings are drawn over every fact of the world, the
        held-out half included; `exclude` (fact ids) removes facts from the sibling draws, so that
        an evaluation store can be kept free of the queried facts (issue #47). Without `exclude` the
        draws are those of gestation and of the registered evaluation sets, unchanged."""
        n_sib = int(round(sib_frac * n))
        for k in range(n):
            date[0] += 1
            if k < n_sib and golds:
                g = self._choice(golds)
                if self.rng.random() < 0.5:
                    sibs = [x for x in self.train.facts_by_entity.get(g.entity, []) if x.relation != g.relation]
                else:
                    sibs = self.facts_by_relation.get(g.relation, [])
                if exclude:
                    sibs = [x for x in sibs if x.id not in exclude]
                if sibs:
                    s = self._choice(sibs)
                    peb.add(self._cue(), self._pebble_span(s), group, self.fact_index[s.id], date[0])
                    continue
            r = self.rng.random()
            if r < DISTRACTOR_MIX["fact"]:
                s = self._choice(self.facts)
                peb.add(self._cue(), self._pebble_span(s), group, self.fact_index[s.id], date[0])
            elif r < DISTRACTOR_MIX["fact"] + DISTRACTOR_MIX["human"]:
                span = self.human.line(self.rng, 8, self.max_span)
                peb.add(self._cue(), span or [self.newline], group, -1, date[0])
            else:
                L = int(self.rng.integers(8, self.max_span + 1))
                span = self.rng.integers(8, self.vocab, L).tolist()
                peb.add(self._cue(), span, group, -1, date[0])

    # ------------------------------------------------------------- batch
    def make_batch(self, n_human: int, n_episode: int, store_size: int, force_p: float, sib_frac: float) -> dict:
        T = self.T
        human = np.stack([self.human.window(self.rng, T + 1) for _ in range(n_human)]) if n_human else np.zeros((0, T + 1), np.int64)
        golds_per_seq = MAX_GOLD_PER_SEQ
        seqs_per_group = max(1, (store_size // 2) // golds_per_seq)
        max_gold = min(golds_per_seq, store_size // 2)
        peb = Pebbles()
        ep_ids = np.full((n_episode, T + 1), PAD, dtype=np.int64)
        closed = np.zeros((n_episode, T), dtype=bool)
        openm = np.zeros((n_episode, T), dtype=bool)
        value = np.zeros((n_episode, T), dtype=bool)
        gold = np.full((n_episode, T), -1, dtype=np.int64)
        force = np.full((n_episode, T), -1, dtype=np.int64)
        addr_pos: list[tuple[int, int, int]] = []
        seq_group = np.zeros(n_episode, dtype=np.int64)
        date = [0]
        g_start = 0
        while g_start < n_episode:
            group = g_start // seqs_per_group
            members = list(range(g_start, min(n_episode, g_start + seqs_per_group)))
            p0 = len(peb.seqs)
            gold_facts: list[Fact] = []
            for b in members:
                seq_group[b] = group
                lines, _ = self._sequence(peb, group, max_gold, date)
                toks, vm, cm, gl, fo = [BOS], [False], [True], [-1], [False]
                for ln in lines:
                    toks += ln.ids + [self.newline]
                    vm += ln.value_mask + [False]
                    cm += ln.closed_ok + [True]
                    gl += [ln.gold] * len(ln.ids) + [-1]
                    fo += [ln.force_ok and self.rng.random() < force_p] * len(ln.ids) + [False]
                toks, vm, cm, gl, fo = toks[: T + 1], vm[: T + 1], cm[: T + 1], gl[: T + 1], fo[: T + 1]
                n = len(toks)
                ep_ids[b, :n] = toks
                # targets are positions 1..n-1, predicted at positions 0..n-2
                tgt = slice(0, n - 1)
                closed[b, tgt] = np.array(cm[1:n])
                openm[b, tgt] = True
                value[b, tgt] = np.array(vm[1:n])
                gtgt = np.array(gl[1:n])
                gold[b, tgt] = np.where(np.array(vm[1:n]), gtgt, -1)
                force[b, tgt] = np.where(np.array(vm[1:n]) & np.array(fo[1:n]), gtgt, -1)
                for t in range(n - 1):
                    if vm[t + 1] and not vm[t] and gl[t + 1] >= 0:
                        addr_pos.append((b, t, gl[t + 1]))
            # facts of the gold pebbles, for sibling distractors
            for i in range(p0, len(peb.seqs)):
                if peb.fact_key[i] >= 0:
                    gold_facts.append(self.all_facts[peb.fact_key[i]])
            n_dis = max(0, store_size - (len(peb.seqs) - p0))
            self._distractors(peb, group, gold_facts, n_dis, sib_frac, date)
            g_start += seqs_per_group

        L = 1 + self.max_cue + self.max_span
        P = len(peb.seqs)
        peb_ids = np.full((P, L), PAD, dtype=np.int64)
        for i, s in enumerate(peb.seqs):
            peb_ids[i, : len(s)] = s
        return {
            "human": torch.from_numpy(human),
            "ep_ids": torch.from_numpy(ep_ids),
            "closed": torch.from_numpy(closed),
            "open": torch.from_numpy(openm),
            "value": torch.from_numpy(value),
            "gold": torch.from_numpy(gold),
            "force": torch.from_numpy(force),
            "addr_pos": torch.tensor(addr_pos, dtype=torch.long).reshape(-1, 3),
            "seq_group": torch.from_numpy(seq_group),
            "peb_ids": torch.from_numpy(peb_ids),
            "peb_start": torch.tensor(peb.span_start, dtype=torch.long),
            "peb_len": torch.tensor(peb.span_len, dtype=torch.long),
            "peb_group": torch.tensor(peb.group, dtype=torch.long),
            "peb_fact": torch.tensor(peb.fact_key, dtype=torch.long),
            "peb_date": torch.tensor(peb.date, dtype=torch.long),
        }


class _PyRng:
    """Adapter giving `random.Random.choice` on top of a numpy Generator."""

    def __init__(self, g: np.random.Generator) -> None:
        self.g = g

    def choice(self, xs):
        return xs[int(self.g.integers(0, len(xs)))]


# ----------------------------------------------------------------- store and read


def encode_store(model, peb_ids: torch.Tensor, peb_start: torch.Tensor, peb_len: torch.Tensor, max_span: int) -> dict:
    """Run the reader on the pebble sequences (with gradient). Returns A [P,A], K [P,L,A], mask
    [P,L], tok [P,L]; for the cross-attention port (Amendment 4) the latents C [P,L,r] replace K."""
    out = model(peb_ids, reader_only=True)
    ar = torch.arange(max_span, device=peb_ids.device)
    pos = torch.clamp(peb_start[:, None] + ar[None, :], max=peb_ids.shape[1] - 1)
    ztok = torch.gather(peb_ids, 1, pos)
    if model.cfg.port_kind == "xattn":  # Amendment 4: one MLA latent per memory token
        A, mask = model.port.pebble_addresses(out["rho"], peb_start, peb_len, max_span)
        return {"A": A, "C": model.xread.latents(out["rho"], peb_start, peb_len, max_span), "mask": mask, "tok": ztok}
    A, K, mask = model.port.pebble_keys(out["rho"], peb_start, peb_len, max_len=max_span)
    return {"A": A, "K": K, "mask": mask, "tok": ztok}


def select_read(
    a: torch.Tensor,
    A: torch.Tensor,
    allowed: torch.Tensor,
    force: torch.Tensor | None = None,
    fact_key: torch.Tensor | None = None,
    date: torch.Tensor | None = None,
    top_k: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read sets of N positions against a store of P pebbles (the same for both ports).

    allowed [N, P] restricts each position to its group's store. force [N] (pebble index or -1)
    forces a pebble into the read set. fact_key/date resolve conflicts by the oracle rule (same
    fact: the later date is read). Returns idx [N, k], addr [N, k] = a.A (0 for dropped slots)
    and slot_ok [N, k]."""
    N, P = allowed.shape
    k = min(top_k, P)
    scores = a @ A.t()
    scores = torch.where(allowed, scores, torch.full_like(scores, float("-inf")))
    sel = scores.detach().clone()
    if force is not None:
        fi = force.clamp(min=0)
        fr = force >= 0
        sel[fr, fi[fr]] = float("inf")
    idx = torch.topk(sel, k, dim=1).indices  # [N, k]
    addr = torch.gather(scores, 1, idx)
    slot_ok = torch.isfinite(addr)
    if fact_key is not None:
        fk, dt = fact_key[idx], date[idx]
        drop = torch.zeros_like(slot_ok)
        for i in range(k):
            for j in range(k):
                if i != j:
                    drop[:, i] |= (fk[:, i] >= 0) & (fk[:, i] == fk[:, j]) & (dt[:, i] < dt[:, j]) & slot_ok[:, j]
        slot_ok = slot_ok & ~drop
    addr = torch.where(slot_ok, addr, torch.zeros_like(addr))
    return idx, addr, slot_ok


def port_read(
    port,
    a: torch.Tensor,
    q: torch.Tensor,
    A: torch.Tensor,
    K: torch.Tensor,
    zmask: torch.Tensor,
    ztok: torch.Tensor,
    allowed: torch.Tensor,
    logpc_gold: torch.Tensor,
    gold_tok: torch.Tensor,
    force: torch.Tensor | None = None,
    fact_key: torch.Tensor | None = None,
    date: torch.Tensor | None = None,
    top_k: int = 4,
    loo: bool = False,
) -> dict:
    """Batched pointer read (SPEC §2.3) for N positions against a store of P pebbles."""
    N = allowed.shape[0]
    idx, addr, slot_ok = select_read(a, A, allowed, force, fact_key, date, top_k)
    k = idx.shape[1]
    keys = K[idx]  # [N, k, L, A]
    L = keys.shape[2]
    s = torch.einsum("na,nkla->nkl", q, keys) / port.tau + port.lam * addr[:, :, None]
    valid = zmask[idx] & slot_ok[:, :, None]
    tok = ztok[idx]
    slot = torch.arange(k, device=a.device).repeat_interleave(L)[None].expand(N, k * L)
    out = mixture(s.reshape(N, k * L), tok.reshape(N, k * L), valid.reshape(N, k * L), slot, port.b0, logpc_gold, gold_tok, k, loo=loo)
    out["s"] = s.reshape(N, k * L)
    out["valid"] = valid.reshape(N, k * L)
    out["tok"] = tok.reshape(N, k * L)
    out["idx"] = idx
    return out


def xattn_read(
    model,
    h: torch.Tensor,
    a: torch.Tensor,
    store: dict,
    allowed: torch.Tensor,
    force: torch.Tensor | None = None,
    fact_key: torch.Tensor | None = None,
    date: torch.Tensor | None = None,
    top_k: int = 4,
) -> dict:
    """Batched cross-attention read (Amendment 4) for N positions: h [N, d] the residual after
    block B, a [N, A] the address queries. Returns the injection [N, d] and, per head, the scores
    and weights over the read set's memory tokens (flattened [N, H, k*L]), plus valid, tok, idx."""
    N = allowed.shape[0]
    idx, addr, slot_ok = select_read(a, store["A"], allowed, force, fact_key, date, top_k)
    k = idx.shape[1]
    valid = store["mask"][idx] & slot_ok[:, :, None]
    out = model.xread.read(h, store["C"][idx], addr, valid)
    L = valid.shape[2]
    out["valid"] = valid.reshape(N, k * L)
    out["tok"] = store["tok"][idx].reshape(N, k * L)
    out["idx"] = idx
    out["slot_ok"] = slot_ok
    return out


@dataclass
class LossWeights:
    addr: float = 0.5
    read: float = 0.5
    infonce_t: float = 0.07
    unk: float = 0.5  # sentinel loss at unknown questions (demo build only: batches with "unk")


def gestation_losses(model, batch: dict, w: LossWeights = LossWeights()) -> dict:
    cfg = model.cfg
    dev = next(model.parameters()).device
    b = {k: v.to(dev) for k, v in batch.items()}
    nh = b["human"].shape[0]
    ids = torch.cat([b["human"][:, :-1], b["ep_ids"][:, :-1]], 0)
    tgt = torch.cat([b["human"][:, 1:], b["ep_ids"][:, 1:]], 0)
    host = bool(cfg.host)
    if host:
        # a frozen host (neoteny.host): log p^c of the gold token is a constant of the port's loss,
        # computed below at the open positions only (the host's vocabulary is too large for the
        # logits of every position); L_closed trains nothing and is not computed
        out = model(ids, logits=False)
        lp_gold = None
        l_closed = torch.zeros((), device=dev)
    else:
        out = model(ids)
        logp = torch.log_softmax(out["logits"].float(), dim=-1)
        lp_gold = torch.gather(logp, 2, tgt[:, :, None])[:, :, 0]  # [B, T]
        closed_mask = torch.cat([torch.ones_like(b["human"][:, 1:], dtype=torch.bool), b["closed"]], 0)
        l_closed = -(lp_gold * closed_mask).sum() / closed_mask.sum().clamp(min=1)

    # store
    store = encode_store(model, b["peb_ids"], b["peb_start"], b["peb_len"], cfg.max_span)
    A = store["A"]
    ep = slice(nh, None)
    Be, T = b["ep_ids"].shape[0], b["ep_ids"].shape[1] - 1
    om = b["open"].reshape(-1)
    pos = om.nonzero()[:, 0]
    gold_tok = tgt[ep].reshape(-1)[pos]
    if host:
        lpc_pos = host_logp_gold(model, out["h_out"][ep].reshape(Be * T, -1)[pos], gold_tok)
    else:
        lpc_pos = lp_gold[ep].reshape(-1)[pos]
    if cfg.port_kind == "xattn":
        # the read runs at every episode position (blocks B+1..N attend to earlier positions, whose
        # residuals carry their own reads); the losses then use the open positions
        seqs_all = torch.arange(Be * T, device=dev) // T
        allowed = b["seq_group"][seqs_all][:, None] == b["peb_group"][None, :]
        xr = xattn_read(model, out["h_keep"][ep].reshape(Be * T, -1), out["a"][ep].reshape(Be * T, -1), store, allowed,
                        force=b["force"].reshape(-1), fact_key=b["peb_fact"], date=b["peb_date"], top_k=cfg.top_k)
        open_logits = model.open_logits(out["h_keep"][ep], xr["inj"].reshape(Be, T, -1))
        lpo = torch.gather(torch.log_softmax(open_logits.float(), dim=-1), 2, tgt[ep][:, :, None])[:, :, 0]
        rd = {"logpo": lpo.reshape(-1)[pos], "s": xr["s"][pos, 0], "valid": xr["valid"][pos], "tok": xr["tok"][pos],
              "idx": xr["idx"][pos], "log_alpha0": xr["log_beta0"][pos, 0]}  # L_read and the stats use head 1
    else:
        seqs = pos // T
        a = out["a"][ep].reshape(Be * T, -1)[pos]
        q = out["q"][ep].reshape(Be * T, -1)[pos]
        allowed = b["seq_group"][seqs][:, None] == b["peb_group"][None, :]
        rd = port_read(
            model.port, a, q, A, store["K"], store["mask"], store["tok"], allowed, lpc_pos, gold_tok,
            force=b["force"].reshape(-1)[pos], fact_key=b["peb_fact"], date=b["peb_date"], top_k=cfg.top_k,
        )
    # demo build (issue #24): positions marked `unk` answer a question about a fact never stated;
    # nothing is rewarded there, and the sentinel loss asks the port not to read
    unk = b.get("unk")
    um = unk.reshape(-1)[pos] if unk is not None else None
    if um is not None and um.any():
        l_open = -rd["logpo"][~um].mean()
        l_unk = -rd["log_alpha0"][um].mean()
    else:
        l_open = -rd["logpo"].mean()
        l_unk = None

    # read-back loss on value tokens whose gold pebble is in the store and holds the gold token
    # (pointer: the pointer's weights; cross-attention: the weights of head 1)
    gold_p = b["gold"].reshape(-1)[pos]
    match = rd["valid"] & (rd["tok"] == gold_tok[:, None])
    has = (gold_p >= 0) & match.any(1)
    if has.any():
        s = rd["s"][has]
        lnum = torch.logsumexp(torch.where(match[has], s, torch.full_like(s, float("-inf"))), 1)
        lden = torch.logsumexp(torch.where(rd["valid"][has], s, torch.full_like(s, float("-inf"))), 1)
        l_read = -(lnum - lden).mean()
    else:
        l_read = torch.zeros((), device=dev)

    # address InfoNCE at the answer positions
    ap = b["addr_pos"]
    if len(ap):
        aa = out["a"][ep][ap[:, 0], ap[:, 1]]
        logits = aa @ A.t() / w.infonce_t
        l_addr = F.cross_entropy(logits, ap[:, 2])
        with torch.no_grad():
            addr_acc = (logits.argmax(1) == ap[:, 2]).float().mean()
    else:
        l_addr = torch.zeros((), device=dev)
        addr_acc = torch.zeros((), device=dev)

    loss = l_closed + l_open + w.addr * l_addr + w.read * l_read
    if l_unk is not None:
        loss = loss + w.unk * l_unk
    with torch.no_grad():
        vm = b["value"].reshape(-1)[pos] & (gold_p >= 0)
        gold_in = (rd["idx"] == gold_p.clamp(min=0)[:, None]).any(1) & (gold_p >= 0)
        stats = {
            "loss": loss.detach(),
            "l_closed": l_closed.detach(),
            "l_open": l_open.detach(),
            "l_addr": l_addr.detach(),
            "l_read": l_read.detach(),
            "addr_acc": addr_acc,
            "mass_value": (1 - torch.exp(rd["log_alpha0"][vm])).mean() if vm.any() else torch.zeros(()),
            "gold_in_read": gold_in[vm].float().mean() if vm.any() else torch.zeros(()),
            "open_value_nll": (-rd["logpo"][vm]).mean() if vm.any() else torch.zeros(()),
            "closed_value_nll": (-lpc_pos[vm]).mean() if vm.any() else torch.zeros(()),
        }
        if l_unk is not None:
            stats["l_unk"] = l_unk.detach()
            stats["mass_unknown"] = (1 - torch.exp(rd["log_alpha0"][um])).mean()
    stats["loss"] = loss
    return stats


@torch.no_grad()
def host_logp_gold(model, h: torch.Tensor, gold: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """log p^c(gold) of a frozen host at N positions from its output-norm states h [N, d], in
    chunks of rows (float32 log-softmax over the vocabulary)."""
    out = torch.empty(h.shape[0], device=h.device, dtype=torch.float32)
    for i in range(0, h.shape[0], chunk):
        lg = model.backbone.head(h[i : i + chunk]).float()
        out[i : i + chunk] = torch.gather(torch.log_softmax(lg, -1), 1, gold[i : i + chunk, None])[:, 0]
    return out


def curriculum(step: int, total: int, start: int, end: int, frac: float) -> tuple[int, float, float]:
    """(store size, gold forcing probability, sibling fraction) at a step (SPEC §3.5)."""
    x = min(1.0, step / max(1.0, frac * total))
    size = int(round(start + (end - start) * x))
    return size, 1.0 - x, 0.5 * x


def lr_at(step: int, total: int, peak: float, final: float, warmup: int) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    x = (step - warmup) / max(1, total - warmup)
    return final + 0.5 * (peak - final) * (1 + math.cos(math.pi * min(1.0, x)))


# ----------------------------------------------------------------- greedy answers


@torch.no_grad()
def generate_answers(
    model,
    prompts: list[list[int]],
    max_new: list[int],
    newline_id: int,
    store: dict | None = None,
    groups: list[int] | None = None,
    batch: int = 128,
) -> list[list[int]]:
    """Greedy continuation of each prompt for max_new[i] tokens or until a newline.

    With `store` (keys of encode_store plus "group" [P]) the open-book distribution p^o is used,
    reading the store of the prompt's group; without it, the closed-book p^c."""
    dev = next(model.parameters()).device
    outs: list[list[int]] = [[] for _ in prompts]
    for b0 in range(0, len(prompts), batch):
        idx = list(range(b0, min(len(prompts), b0 + batch)))
        seqs = [list(prompts[i]) for i in idx]
        done = [False] * len(idx)
        for step in range(max(max_new[i] for i in idx)):
            L = max(len(s) for s in seqs)
            x = torch.full((len(seqs), L), PAD, dtype=torch.long)
            for j, s in enumerate(seqs):
                x[j, : len(s)] = torch.tensor(s)
            x = x.to(dev)
            out = model(x)
            last = torch.tensor([len(s) - 1 for s in seqs], device=dev)
            ar = torch.arange(len(seqs), device=dev)
            logits = out["logits"][ar, last].float()
            if store is None:
                nxt = logits.argmax(-1)
            elif model.cfg.port_kind == "xattn":
                # every position reads; positions after a row's end are padding and never feed an
                # earlier position through the causal blocks B+1..N
                B, T = x.shape
                g = torch.tensor([groups[i] for i in idx], device=dev)
                allowed = (g[:, None] == store["group"][None, :])[:, None, :].expand(B, T, -1).reshape(B * T, -1)
                xr = xattn_read(model, out["h_keep"].reshape(B * T, -1), out["a"].reshape(B * T, -1), store, allowed,
                                top_k=model.cfg.top_k)
                ol = model.open_logits(out["h_keep"], xr["inj"].reshape(B, T, -1))
                nxt = ol[ar, last].float().argmax(-1)
            else:
                a, q = out["a"][ar, last], out["q"][ar, last]
                g = torch.tensor([groups[i] for i in idx], device=dev)
                allowed = g[:, None] == store["group"][None, :]
                logpc = torch.log_softmax(logits, -1)
                dummy = torch.zeros(len(seqs), dtype=torch.long, device=dev)
                rd = port_read(model.port, a, q, store["A"], store["K"], store["mask"], store["tok"], allowed,
                               logpc[ar, dummy], dummy, top_k=model.cfg.top_k)
                po = torch.exp(rd["log_alpha0"])[:, None] * torch.softmax(logits, -1)
                po = po.scatter_add(1, rd["tok"], rd["alpha"] * rd["valid"].float())
                nxt = po.argmax(-1)
            for j, i in enumerate(idx):
                if done[j] or step >= max_new[i]:
                    done[j] = True
                    continue
                t = int(nxt[j])
                if t == newline_id or t == EOS:
                    done[j] = True
                    continue
                outs[i].append(t)
                seqs[j].append(t)
            if all(done):
                break
    return outs


def normalise_answer(s: str) -> str:
    s = s.split("\n")[0].strip().rstrip(".,;:!?").strip()
    return " ".join(s.split()).lower()


def build_eval_set(builder: EpisodeBuilder, n_facts: int = 512, store_size: int = 64, per_group: int = 16,
                   sib_frac: float = 0.5, seed: int = 1234, frames: str = "heldout", exclude_queried: bool = False) -> dict:
    """The K0c evaluation set: held-out train-world facts, `per_group` per store of `store_size`
    pebbles (their gold pebbles in a train statement frame plus distractors), and one question per
    fact in a `frames` question frame. Deterministic in `seed`; the builder's own generator is
    restored afterwards.

    `exclude_queried` keeps every queried fact out of the distractors (sibling draws), so that the
    only pebble of a queried fact is its own gold pebble, in its own group's store. The null of
    τ_open (`jobs/thresholds.py`) reads a question against another group's store and needs this
    (issue #47). The default leaves the registered sets (G0, K0b, K0c) as they were drawn."""
    saved_rng = builder.rng
    builder.rng = np.random.default_rng(seed)
    facts = [builder.heldout[i] for i in builder.rng.permutation(len(builder.heldout))[:n_facts]]
    exclude = {f.id for f in facts} if exclude_queried else None
    peb = Pebbles()
    prompts, max_new, groups, answers, gold_peb = [], [], [], [], []
    date = [0]
    for gi in range(0, len(facts), per_group):
        grp = facts[gi : gi + per_group]
        g = gi // per_group
        for f in grp:
            date[0] += 1
            gold_peb.append(peb.add(builder._cue(), builder._pebble_span(f), g, builder.fact_index[f.id], date[0]))
            fr = builder._choice(builder.bank.get(f.relation, "question", frames))
            prompt, answer = split_question(render(fr.text, f.entity_name, f.value))
            prompts.append([BOS] + builder._enc(prompt)[0])
            max_new.append(len(builder._enc(" " + answer)[0]) + 1)
            groups.append(g)
            answers.append(answer)
        builder._distractors(peb, g, grp, max(0, store_size - len(grp)), sib_frac, date, exclude)
    builder.rng = saved_rng
    return {"facts": facts, "peb": peb, "prompts": prompts, "max_new": max_new, "groups": groups,
            "answers": answers, "gold_peb": gold_peb}


def own_fact_in_store(builder: EpisodeBuilder, es: dict, allowed_groups: list[int | None]) -> np.ndarray:
    """For every question of an evaluation set: does a pebble of the question's own fact sit in the
    store it is read against? `allowed_groups[i]` is the group whose pebbles question i reads
    (None: every group, the question's own gold pebble left out, as the one-group null reads)."""
    keys = np.asarray(es["peb"].fact_key)
    pgroup = np.asarray(es["peb"].group)
    out = np.zeros(len(es["prompts"]), dtype=bool)
    for i, f in enumerate(es["facts"]):
        mask = (keys == builder.fact_index[f.id])
        if allowed_groups[i] is None:
            mask[es["gold_peb"][i]] = False
        else:
            mask &= pgroup == allowed_groups[i]
        out[i] = bool(mask.any())
    return out


@torch.no_grad()
def encode_eval_store(model, builder: EpisodeBuilder, peb: Pebbles) -> dict:
    """Keys of every pebble of an evaluation set, read by `model`, plus each pebble's group."""
    dev = next(model.parameters()).device
    L = 1 + builder.max_cue + builder.max_span
    peb_ids = torch.full((len(peb.seqs), L), PAD, dtype=torch.long)
    for i, s in enumerate(peb.seqs):
        peb_ids[i, : len(s)] = torch.tensor(s)
    parts = []
    for c0 in range(0, len(peb.seqs), 256):
        parts.append(encode_store(model, peb_ids[c0 : c0 + 256].to(dev), torch.tensor(peb.span_start[c0 : c0 + 256], device=dev),
                                  torch.tensor(peb.span_len[c0 : c0 + 256], device=dev), model.cfg.max_span))
    store = {k: torch.cat([p_[k] for p_ in parts]) for k in parts[0]}
    store["group"] = torch.tensor(peb.group, device=dev)
    return store


@torch.no_grad()
def evaluate_reading(model, builder: EpisodeBuilder, n_facts: int = 512, store_size: int = 64, per_group: int = 16,
                     sib_frac: float = 0.5, seed: int = 1234, frames: str = "heldout") -> dict:
    """Open-book and closed-book EM of greedy answers on held-out train-world facts (gate K0c).

    Each group of `per_group` facts shares a store of `store_size` pebbles: their gold pebbles in
    a train statement frame plus distractors. Questions use held-out question frames.
    """
    from collections import Counter

    was_training = model.training
    model.eval()
    es = build_eval_set(builder, n_facts, store_size, per_group, sib_frac, seed, frames)
    facts, prompts, max_new, groups, answers = es["facts"], es["prompts"], es["max_new"], es["groups"], es["answers"]
    store = encode_eval_store(model, builder, es["peb"])
    nl = builder.newline
    gen_open = generate_answers(model, prompts, max_new, nl, store, groups)
    gen_closed = generate_answers(model, prompts, max_new, nl)
    dec = lambda ids: normalise_answer(builder.tok.decode(ids))  # noqa: E731
    ans = [normalise_answer(a) for a in answers]
    em_open = float(np.mean([dec(g) == a for g, a in zip(gen_open, ans)]))
    em_closed = float(np.mean([dec(g) == a for g, a in zip(gen_closed, ans)]))
    # trivial baseline: the most frequent value of the relation among gestation facts
    mf = {}
    by_rel: dict[str, Counter] = {}
    for f in builder.facts:
        by_rel.setdefault(f.relation, Counter())[f.value] += 1
    for r, cnt in by_rel.items():
        mf[r] = cnt.most_common(1)[0][0]
    em_trivial = float(np.mean([normalise_answer(mf.get(f.relation, "")) == a for f, a in zip(facts, ans)]))
    if was_training:
        model.train()
    examples = [
        {"answer": answers[i], "open": builder.tok.decode(gen_open[i]), "closed": builder.tok.decode(gen_closed[i])}
        for i in range(min(8, len(answers)))
    ]
    return {"em_open": em_open, "em_closed": em_closed, "em_trivial": em_trivial, "n": len(facts),
            "store_size": store_size, "question_frames": frames, "examples": examples}
