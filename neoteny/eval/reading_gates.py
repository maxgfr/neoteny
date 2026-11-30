"""Gates of M2 that read a gestation checkpoint (SPEC §4): G0 (open-book EM on held-out question
frames of the dev world, closed-book EM against the most-frequent-value baseline), K0b (recall@4
of the gold pebble from held-out-frame cues, random addresses as control), G0c (closed-book EM on
canon facts), G0k (AUC of the address cosine, same fact against sibling fact).

The dev world is read through an `EpisodeBuilder` whose "train" world is the dev world: half of
its facts (by hash) are queried, the other half feed the distractors, so the store of each group
holds the queried facts' gold pebbles (a train statement frame with a human cue) plus siblings
and random distractors, as in K0c.
"""

from __future__ import annotations

import numpy as np
import torch

from neoteny.config import BOS
from neoteny.data.episodes import (EpisodeBuilder, HumanText, build_eval_set, encode_eval_store, evaluate_reading,
                                   generate_answers, normalise_answer)
from neoteny.eval.calibration import auroc
from neoteny.port import q8, unit
from neoteny.world.frames import render, split_question


def dev_builder(data, seq_len: int, seed: int = 0, world: str = "dev") -> EpisodeBuilder:
    human = HumanText(data.human_tokens("dev"), data.newline)
    return EpisodeBuilder(data.tok, data.schema, data.bank, data.world(world), data.world("canon"), human,
                          seq_len=seq_len, seed=seed, heldout_fraction=0.5)


@torch.no_grad()
def g0(model, builder: EpisodeBuilder, n_facts: int, store_size: int, seed: int = 1234) -> dict:
    per_group = max(1, min(n_facts, store_size // 4))
    r = evaluate_reading(model, builder, n_facts=n_facts, store_size=store_size, per_group=per_group, seed=seed)
    r.pop("examples", None)
    return r


@torch.no_grad()
def k0b(model, builder: EpisodeBuilder, n_facts: int, store_size: int, seed: int = 1234, k: int = 4) -> dict:
    per_group = max(1, min(n_facts, store_size // 4))
    es = build_eval_set(builder, n_facts, store_size, per_group, seed=seed)
    store = encode_eval_store(model, builder, es["peb"])
    dev = next(model.parameters()).device
    A = q8(store["A"])
    grp = store["group"]
    hits, hits_rand = [], []
    g = torch.Generator().manual_seed(seed)
    Arand = unit(torch.randn(A.shape, generator=g)).to(dev)
    for i, prompt in enumerate(es["prompts"]):
        out = model(torch.tensor([prompt], device=dev))
        a = out["a"][0, -1]
        allowed = grp == es["groups"][i]
        for AA, acc in ((A, hits), (Arand, hits_rand)):
            s = torch.where(allowed, AA @ a, torch.full_like(grp, -1e9, dtype=torch.float32))
            acc.append(es["gold_peb"][i] in torch.topk(s, min(k, int(allowed.sum()))).indices.tolist())
    return {"recall_at_4": float(np.mean(hits)), "random_addresses": float(np.mean(hits_rand)), "n": len(hits),
            "store_size": store_size}


@torch.no_grad()
def g0c(model, data, n: int = 512, seed: int = 0, frames: str = "heldout") -> dict:
    rng = np.random.default_rng(seed)
    facts = [data.world("canon").facts[i] for i in rng.permutation(len(data.world("canon").facts))[:n]]
    prompts, max_new, answers = [], [], []
    for f in facts:
        frs = data.bank.get(f.relation, "question", frames)
        if not frs:
            continue
        prompt, answer = split_question(render(frs[int(rng.integers(0, len(frs)))].text, f.entity_name, f.value))
        prompts.append([BOS] + data.tok.encode(prompt))
        max_new.append(len(data.tok.encode(" " + answer)) + 1)
        answers.append(answer)
    gen = generate_answers(model, prompts, max_new, data.newline)
    em = [normalise_answer(data.tok.decode(g)) == normalise_answer(a) for g, a in zip(gen, answers)]
    return {"canon_closed_em": float(np.mean(em)) if em else float("nan"), "n": len(em)}


@torch.no_grad()
def address_pairs(model, builder: EpisodeBuilder, n_pairs: int, seed: int = 0) -> dict:
    """Address cosines (dot of q8 addresses, SPEC-NOTES note 6) of two statements of the same fact
    and of a fact and its sibling (same entity, another relation)."""
    from neoteny.data.episodes import Pebbles, encode_store
    from neoteny.config import PAD

    saved = builder.rng
    builder.rng = np.random.default_rng(seed)
    facts = [f for f in builder.train.facts if len(builder.train.facts_by_entity.get(f.entity, [])) > 1]
    builder.rng.shuffle(facts)
    peb, kinds = Pebbles(), []
    for f in facts[:n_pairs]:
        sib = [x for x in builder.train.facts_by_entity[f.entity] if x.relation != f.relation]
        if not sib:
            continue
        a = builder._pebble_span(f)
        b = builder._pebble_span(f)
        for _ in range(4):
            if b != a:
                break
            b = builder._pebble_span(f)
        s = builder._pebble_span(sib[int(builder.rng.integers(0, len(sib)))])
        i = len(peb.seqs)
        for span in (a, b, s):
            peb.add(builder._cue(), span, 0, -1, 0)
        kinds.append(i)
    builder.rng = saved
    dev = next(model.parameters()).device
    L = 1 + builder.max_cue + builder.max_span
    ids = torch.full((len(peb.seqs), L), PAD, dtype=torch.long)
    for j, s_ in enumerate(peb.seqs):
        ids[j, : len(s_)] = torch.tensor(s_)
    A = []
    for c0 in range(0, len(peb.seqs), 256):
        st = encode_store(model, ids[c0 : c0 + 256].to(dev), torch.tensor(peb.span_start[c0 : c0 + 256], device=dev),
                          torch.tensor(peb.span_len[c0 : c0 + 256], device=dev), model.cfg.max_span)
        A.append(q8(st["A"]))
    A = torch.cat(A).cpu() if A else torch.zeros(0, model.cfg.addr_dim)
    same = [float(A[i] @ A[i + 1]) for i in kinds]
    sibling = [float(A[i] @ A[i + 2]) for i in kinds]
    return {"same": same, "sibling": sibling}


def g0k(pairs: dict) -> dict:
    s, b = pairs["same"], pairs["sibling"]
    return {"auc": auroc(s + b, [True] * len(s) + [False] * len(b)), "n": len(s)}
