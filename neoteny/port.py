"""The port (SPEC §2.3): addresses, keys, q8, the sentinel pointer mixture p^o, memory mass, and
the exact leave-one-out p^{o,-i}. All port math is fp32.

Shapes used below: N query positions, M memory entries per position (the tokens of the read
set, flattened), K read-set slots per position (at most `top_k` pebbles).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from neoteny.config import ModelConfig
from neoteny.model import RMSNorm

NEG_INF = float("-inf")


def unit(x: torch.Tensor) -> torch.Tensor:
    """x / max(||x||_2, 1e-6) over the last dimension."""
    return x / torch.clamp(torch.linalg.vector_norm(x, dim=-1, keepdim=True), min=1e-6)


def q8_int(x: torch.Tensor) -> torch.Tensor:
    """int8 code of q8: clamp(floor(127 x + 0.5), -127, 127)."""
    return torch.clamp(torch.floor(127.0 * x.float() + 0.5), -127, 127).to(torch.int8)


def q8_dequant(code: torch.Tensor) -> torch.Tensor:
    return code.float() / 127.0


def q8(x: torch.Tensor) -> torch.Tensor:
    """q8(x) = clamp(floor(127 x + 0.5), -127, 127) / 127 (values, fp32)."""
    return q8_dequant(q8_int(x))


def pooled(rho: torch.Tensor, window: int) -> torch.Tensor:
    """c_t = mean(rho_u for u in max(0, t-window+1) .. t), rho: [B, T, d] (0-indexed positions)."""
    B, T, d = rho.shape
    cs = torch.cumsum(rho, dim=1)
    shifted = torch.zeros_like(cs)
    if T > window:
        shifted[:, window:] = cs[:, :-window]
    counts = torch.clamp(torch.arange(1, T + 1, device=rho.device, dtype=rho.dtype), max=window)
    return (cs - shifted) / counts[None, :, None]


def pooled_exact(rho: torch.Tensor, window: int) -> torch.Tensor:
    """Same as `pooled`, summing each window in index order (reference path, small inputs)."""
    B, T, d = rho.shape
    out = torch.empty_like(rho)
    for t in range(T):
        lo = max(0, t - window + 1)
        acc = rho[:, lo]
        for u in range(lo + 1, t + 1):
            acc = acc + rho[:, u]
        out[:, t] = acc / float(t - lo + 1)
    return out


class Port(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d, A = cfg.d, cfg.addr_dim
        assert cfg.key_dim == cfg.addr_dim, "the fine score mixes q.k and a.A on the same scale"
        self.norm = RMSNorm(d, cfg.rms_eps)
        self.addr = nn.Linear(d, A, bias=True)  # W_a, b_a (shared by the query and the address)
        self.q = nn.Linear(d, A, bias=True)  # W_q, b_q
        self.qc = nn.Linear(d, A, bias=False)  # U_q
        self.k = nn.Linear(d, A, bias=True)  # W_k, b_k
        self.kc = nn.Linear(d, A, bias=False)  # U_k
        self.tau_raw = nn.Parameter(torch.tensor(cfg.tau_init))
        self.lam = nn.Parameter(torch.tensor(cfg.lambda_init))
        self.b0 = nn.Parameter(torch.tensor(cfg.b0_init))
        for lin in (self.addr, self.q, self.qc, self.k, self.kc):
            nn.init.normal_(lin.weight, std=1.0 / math.sqrt(d))
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)

    @property
    def tau(self) -> torch.Tensor:
        return torch.clamp(self.tau_raw, self.cfg.tau_min, self.cfg.tau_max)

    # ------------------------------------------------------------- states
    def states(self, h_reader: torch.Tensor) -> torch.Tensor:
        """rho_t = RMSNorm_port(h^reader_t)."""
        return self.norm(h_reader.float())

    def queries(self, rho: torch.Tensor, exact: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """a_t = unit(W_a c_t + b_a), q_t = unit(W_q rho_t + U_q c_t + b_q)."""
        c = (pooled_exact if exact else pooled)(rho, self.cfg.pool_window)
        a = unit(self.addr(c))
        q = unit(self.q(rho) + self.qc(c))
        return a, q

    def pebble_keys(
        self, rho: torch.Tensor, span_start: torch.Tensor, span_len: torch.Tensor, max_len: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Keys of pebbles read in the same pass.

        rho [P, T, d]; the span of pebble p occupies positions span_start[p] .. +span_len[p]-1
        (span_start >= 1, position span_start-1 is the last token before the span).
        Returns A [P, addr_dim], K [P, L, key_dim], mask [P, L] with L = max_len or max(span_len).
        """
        P, T, d = rho.shape
        L = int(max_len or int(span_len.max()))
        ar = torch.arange(L, device=rho.device)
        mask = ar[None, :] < span_len[:, None]
        pos = torch.clamp(span_start[:, None] + ar[None, :], max=T - 1)
        prev = torch.clamp(pos - 1, min=0)
        gather = lambda idx: torch.gather(rho, 1, idx[:, :, None].expand(P, L, d))  # noqa: E731
        r_span = gather(pos) * mask[:, :, None]
        r_bar = r_span.sum(1) / span_len[:, None].to(rho.dtype)
        A = unit(self.addr(r_bar))
        K = unit(self.k(gather(prev)) + self.kc(r_bar)[:, None, :])
        K = K * mask[:, :, None]
        return A, K, mask

    # ------------------------------------------------------------- init
    @torch.no_grad()
    def data_init(self, c: torch.Tensor, seed: int = 0) -> dict:
        """Data-dependent init of the address (SPEC §3.5): b_a centres the pooled states and W_a is a
        random orthogonal projection of their ZCA-whitened space. c: [N, d] pooled states."""
        X = c.detach().double().cpu()
        mu = X.mean(0)
        Xc = X - mu
        cov = Xc.T @ Xc / max(1, X.shape[0] - 1)
        evals, evecs = torch.linalg.eigh(cov)
        evals = torch.clamp(evals, min=0.0)
        eps = 1e-5 * float(evals.mean()) + 1e-12
        zca = evecs @ torch.diag(1.0 / torch.sqrt(evals + eps)) @ evecs.T
        d, A = X.shape[1], self.cfg.addr_dim
        g = torch.Generator().manual_seed(seed)
        G = torch.randn(max(A, d), max(A, d), generator=g, dtype=torch.float64)
        Q, R = torch.linalg.qr(G)
        Q = Q * torch.sign(torch.diagonal(R))[None, :]
        Rproj = Q[:A, :d] if A <= d else Q[:A, :d]  # A x d, orthonormal rows (A<=d) or columns (A>d)
        W = Rproj @ zca
        # Keep the scale of the default init so that later gradients have the usual size.
        W = W * (math.sqrt(A) / torch.linalg.matrix_norm(W))
        self.addr.weight.copy_(W.float())
        self.addr.bias.copy_((-(W @ mu)).float())
        return {"eig_min": float(evals.min()), "eig_max": float(evals.max()), "n": X.shape[0]}


# ----------------------------------------------------------------- mixture


def mixture(
    s_mem: torch.Tensor,
    tok_mem: torch.Tensor,
    valid: torch.Tensor,
    slot: torch.Tensor,
    b0: torch.Tensor,
    logpc_gold: torch.Tensor,
    gold: torch.Tensor,
    n_slots: int,
    loo: bool = True,
) -> dict[str, torch.Tensor]:
    """Sentinel pointer mixture at the gold token, with exact leave-one-out per read-set slot.

    s_mem [N, M] fine scores, tok_mem [N, M] token of each entry, valid [N, M], slot [N, M] the
    read-set slot (0..n_slots-1) of each entry, b0 scalar, logpc_gold [N] = log p^c_t(x_{t+1}),
    gold [N] = x_{t+1}.

    Returns log_alpha0 [N], alpha [N, M], logpo [N] = log p^o_t(gold), mass [N, n_slots] (the
    alpha mass of each slot), and if loo: logpo_loo [N, n_slots] = log p^{o,-i}_t(gold), computed
    by an exact recomputation of the softmax without slot i (equal to logpo where i is empty).
    """
    N, M = s_mem.shape
    b0v = b0.reshape(1, 1).expand(N, 1).to(s_mem.dtype)
    s = torch.where(valid, s_mem, torch.full_like(s_mem, NEG_INF))
    logZ = torch.logsumexp(torch.cat([b0v, s], dim=1), dim=1)
    log_alpha0 = b0v[:, 0] - logZ
    log_alpha = s - logZ[:, None]
    alpha = torch.exp(log_alpha)
    match = valid & (tok_mem == gold[:, None])
    logpo = torch.logsumexp(
        torch.cat([(log_alpha0 + logpc_gold)[:, None], torch.where(match, log_alpha, torch.full_like(s, NEG_INF))], dim=1),
        dim=1,
    )
    onehot = (slot[:, :, None] == torch.arange(n_slots, device=slot.device)[None, None, :]) & valid[:, :, None]
    mass = (alpha[:, :, None] * onehot).sum(1)
    out = {"log_alpha0": log_alpha0, "alpha": alpha, "logpo": logpo, "mass": mass}
    if loo:
        cols = []
        for k in range(n_slots):
            keep = valid & (slot != k)
            sk = torch.where(keep, s_mem, torch.full_like(s_mem, NEG_INF))
            logZk = torch.logsumexp(torch.cat([b0v, sk], dim=1), dim=1)
            la0 = b0v[:, 0] - logZk
            mk = torch.where(keep & match, sk - logZk[:, None], torch.full_like(s, NEG_INF))
            cols.append(torch.logsumexp(torch.cat([(la0 + logpc_gold)[:, None], mk], dim=1), dim=1))
        out["logpo_loo"] = torch.stack(cols, dim=1)
    return out


def open_distribution(
    logits: torch.Tensor, alpha0: torch.Tensor, alpha: torch.Tensor, tok_mem: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    """Full p^o over the vocabulary: alpha0 * softmax(logits) + scatter of alpha onto tokens. [N, V]."""
    pc = torch.softmax(logits.float(), dim=-1)
    po = alpha0[:, None] * pc
    return po.scatter_add(1, tok_mem.clamp(min=0), alpha * valid.to(alpha.dtype))


def fine_scores(q: torch.Tensor, keys: torch.Tensor, addr_score: torch.Tensor, tau: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    """s_{i,j} = q.k_{i,j} / tau + lambda * a.A_i.  q [N, A], keys [N, K, L, A], addr_score [N, K] -> [N, K, L]."""
    qk = torch.einsum("na,nkla->nkl", q, keys)
    return qk / tau + lam * addr_score[:, :, None]
