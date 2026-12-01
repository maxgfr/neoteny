"""A Fisher-weighted anchor of the habit toward the base (issue #36, exploratory, outside prereg-v1).

M5a (docs/M5a.md) found that canon EM erodes by about 2 points a night over consecutive nights,
although the keep anchor matches the gestation model closely on the sequences it reads (the canon
replay KL ends near 0.7 nats per sequence). The anchor here is elastic weight consolidation (EWC)
on the habit's dense delta, centred on the base (ΔW = 0):

    L_ewc = λ/2 · Σ_j F_j · ΔW_j²

where ΔW is the whole habit (with per-night modules, the frozen sum of earlier nights plus the
night's own module), and F is the diagonal Fisher information of the gestation model's own
predictive distribution with respect to the habit's numbers, estimated at the base on two sets of
sequences: canon replay sequences (the packed canon lines of `neoteny.replay`) and raw windows of
human text (the format of gestation's human batches). For one sequence s,

    g_s = ∇_ΔW Σ_t log p(y_t | x_≤t),   y_t ~ p(· | x_≤t) (labels sampled from the model)

and F = Σ_sets mean_s g_s². With sampled labels the cross terms between positions vanish in
expectation, so ½ ΣF ΔW² is the quadratic estimate of the KL from the gestation model, in nats per
sequence summed over its tokens: the units of the keep anchor. λ = 1 counts that estimate once.
"""

from __future__ import annotations

import torch


def _params(habit) -> dict[str, torch.nn.Parameter]:
    if habit.kind != "full":
        raise ValueError("the Fisher anchor is defined for the full-block capacity")
    return dict(habit.D.items())


def fisher_diag(model, habit, groups: dict[str, list[list[int]]], device, seed: int = 0) -> tuple[dict, dict]:
    """The diagonal Fisher of `habit`'s numbers at its current point (the base when the habit is
    zero), one estimate per group of sequences (token id lists), summed over the groups. Returns
    (F keyed like `habit.D`, a summary per group: sequences, tokens and the trace of its F)."""
    params = _params(habit)
    names = list(params)
    req = {k: p.requires_grad for k, p in params.items()}
    for p in params.values():
        p.requires_grad_(True)
    gen = torch.Generator(device=device).manual_seed(seed)
    total = {k: torch.zeros_like(p, dtype=torch.float32) for k, p in params.items()}
    info = {}
    try:
        for gname, seqs in groups.items():
            acc = {k: torch.zeros_like(p, dtype=torch.float32) for k, p in params.items()}
            tokens = 0
            for s in seqs:
                ids = torch.tensor([list(s)], dtype=torch.long, device=device)
                with torch.no_grad():
                    h = model.backbone(ids, reader_only=True)["h_reader"]
                lp = torch.log_softmax(model.backbone.tail(h, model.cfg.n_reader).float()[0], -1)
                with torch.no_grad():
                    y = torch.multinomial(lp.exp(), 1, generator=gen)[:, 0]
                ll = lp.gather(1, y[:, None]).sum()
                grads = torch.autograd.grad(ll, [params[k] for k in names])
                for k, g in zip(names, grads):
                    acc[k] += g.float().pow(2)
                tokens += ids.shape[1]
            n = max(1, len(seqs))
            for k in names:
                acc[k] /= n
                total[k] += acc[k]
            info[gname] = {"sequences": len(seqs), "tokens": tokens, "trace": float(sum(float(v.sum()) for v in acc.values()))}
    finally:
        for k, p in params.items():
            p.requires_grad_(req[k])
    return total, info


def ewc_penalty(habit, fisher: dict[str, torch.Tensor]) -> torch.Tensor:
    """½ Σ F ΔW² over the habit's whole delta (frozen earlier nights included), differentiable in
    the trainable module."""
    params = _params(habit)
    out = None
    for k, p in params.items():
        d = p + habit.frozen[k] if k in habit.frozen else p
        term = (fisher[k] * d.float().pow(2)).sum()
        out = term if out is None else out + term
    return 0.5 * out


@torch.no_grad()
def state_penalty(fisher: dict[str, torch.Tensor], st: dict[str, torch.Tensor]) -> float:
    """½ Σ F ΔW² of a full-block habit state (as `Habit.state()` gives it), for the report."""
    tot = 0.0
    for k, v in st.items():
        name = k.split(".", 1)[1]
        f = fisher[name]
        tot += float((f * v.to(f.device, torch.float32).pow(2)).sum())
    return 0.5 * tot
