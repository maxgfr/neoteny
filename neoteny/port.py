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
        self.pointer = cfg.port_kind == "pointer"
        lins = [self.addr]
        if self.pointer:  # the pointer's queries, keys and scalars (SPEC §2.3); Amendment 4 does not use them
            self.q = nn.Linear(d, A, bias=True)  # W_q, b_q
            self.qc = nn.Linear(d, A, bias=False)  # U_q
            self.k = nn.Linear(d, A, bias=True)  # W_k, b_k
            self.kc = nn.Linear(d, A, bias=False)  # U_k
            self.tau_raw = nn.Parameter(torch.tensor(cfg.tau_init))
            self.lam = nn.Parameter(torch.tensor(cfg.lambda_init))
            self.b0 = nn.Parameter(torch.tensor(cfg.b0_init))
            lins += [self.q, self.qc, self.k, self.kc]
        for lin in lins:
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
        q = unit(self.q(rho) + self.qc(c)) if self.pointer else None
        return a, q

    def pebble_addresses(self, rho: torch.Tensor, span_start: torch.Tensor, span_len: torch.Tensor, max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """A [P, addr_dim] = unit(W_a ρ̄_i + b_a) and the span mask [P, L] (both ports)."""
        P, T, d = rho.shape
        ar = torch.arange(max_len, device=rho.device)
        mask = ar[None, :] < span_len[:, None]
        pos = torch.clamp(span_start[:, None] + ar[None, :], max=T - 1)
        r_span = torch.gather(rho, 1, pos[:, :, None].expand(P, max_len, d)) * mask[:, :, None]
        r_bar = r_span.sum(1) / span_len[:, None].to(rho.dtype)
        return unit(self.addr(r_bar)), mask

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


# ----------------------------------------------------------------- cross-attention read (Amendment 4)


class XRead(nn.Module):
    """The fallback port of SPEC §7 risk 1 (Amendment 4): a cross-attention read over the memory
    tokens of the read set, inserted before the last two blocks, with its memory stored as one
    latent per token (Multi-head Latent Attention, DeepSeek-V2, arXiv 2405.04434).

    Memory token (i, j), j = 1..L_i, of pebble i (ρ_{i,j} the port state AT span token j):
        c_{i,j} = unit(W_dkv RMSNorm_m(ρ_{i,j} + E_pos[j]))          latent (r = 128), stored as q8
    At position t, with x_t = RMSNorm_x(h^B_t) (B = n_blocks - 2) and head h = 1..H:
        u^h_t     = unit(W^h_x x_t + b^h_x)                            (d_h)
        s^h_{i,j} = u^hᵀ W^h_uk c_{i,j} / τ_x + λ_x a_tᵀÂ_i
        β^h       = softmax over {0} ∪ {(i,j)}, s^h_0 = b_x0          (sentinel, value 0)
        o^h_t     = Σ β^h_{i,j} W^h_uv c_{i,j}                         (d_h)
        h^B_t    ← h^B_t + g_x · W_o [o^1_t; ...; o^H_t]
    and blocks B+1..N and the LM head give p^o_t. With R_t empty the injection is 0, p^o_t = p^c_t.

    Computed with the up-projections absorbed (exact, by linearity): the score is
    (W^h_ukᵀ u^h)ᵀ c and the output is Σ_h (W^h_o W^h_uv) (Σ β^h c), both in the latent space.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d, H, dh, r = cfg.d, cfg.xattn_heads, cfg.xattn_head_dim, cfg.xattn_latent
        self.pos = nn.Parameter(torch.randn(cfg.max_span, d) * cfg.init_std)  # E_pos
        self.mem_norm = RMSNorm(d, cfg.rms_eps)  # RMSNorm_m
        self.dkv = nn.Linear(d, r, bias=False)  # W_dkv
        self.norm = RMSNorm(d, cfg.rms_eps)  # RMSNorm_x
        self.q = nn.Linear(d, H * dh, bias=True)  # W_x, b_x (one block of rows per head)
        self.uk = nn.Parameter(torch.randn(H, dh, r) / math.sqrt(r))  # W_uk
        self.uv = nn.Parameter(torch.randn(H, dh, r) / math.sqrt(r))  # W_uv
        self.o = nn.Linear(H * dh, d, bias=False)  # W_o
        self.tau_raw = nn.Parameter(torch.tensor(cfg.tau_init))
        self.lam = nn.Parameter(torch.tensor(cfg.lambda_init))
        self.b0 = nn.Parameter(torch.tensor(cfg.b0_init))
        self.gate = nn.Parameter(torch.tensor(cfg.xattn_gate_init))
        for lin in (self.dkv, self.q):
            nn.init.normal_(lin.weight, std=1.0 / math.sqrt(d))
        nn.init.zeros_(self.q.bias)
        nn.init.normal_(self.o.weight, std=1.0 / math.sqrt(H * dh))

    @property
    def tau(self) -> torch.Tensor:
        return torch.clamp(self.tau_raw, self.cfg.tau_min, self.cfg.tau_max)

    def latents(self, rho: torch.Tensor, span_start: torch.Tensor, span_len: torch.Tensor, max_len: int) -> torch.Tensor:
        """c [P, L, r] from the port states of the pebble pass (rho [P, T, d]); 0 beyond the span."""
        P, T, d = rho.shape
        ar = torch.arange(max_len, device=rho.device)
        mask = ar[None, :] < span_len[:, None]
        pos = torch.clamp(span_start[:, None] + ar[None, :], max=T - 1)
        r_span = torch.gather(rho, 1, pos[:, :, None].expand(P, max_len, d))
        return unit(self.dkv(self.mem_norm(r_span + self.pos[None, :max_len]))) * mask[:, :, None]

    def absorbed(self) -> tuple[torch.Tensor, torch.Tensor]:
        """M_q [H, dh, r] = W_uk (queries map through its transpose) and M_o [H, d, r] = W_o^h W_uv^h."""
        H, dh = self.cfg.xattn_heads, self.cfg.xattn_head_dim
        Wo = self.o.weight.view(-1, H, dh).permute(1, 0, 2)  # [H, d, dh]
        return self.uk, torch.einsum("hde,her->hdr", Wo, self.uv)

    def read(self, h: torch.Tensor, lat: torch.Tensor, addr: torch.Tensor, valid: torch.Tensor) -> dict:
        """h [N, d] residual after block B; lat [N, K, L, r] latents of the read set; addr [N, K] =
        a_tᵀÂ_i; valid [N, K, L]. Returns inj [N, d], s [N, H, K*L], log_beta0 [N, H], beta [N, H, K*L]."""
        N, K, L, r = lat.shape
        H, dh = self.cfg.xattn_heads, self.cfg.xattn_head_dim
        u = unit(self.q(self.norm(h)).view(N, H, dh))
        Muk, Mo = self.absorbed()
        qlat = torch.einsum("nhe,her->nhr", u, Muk)  # absorbed query, in the latent space
        c = lat.reshape(N, K * L, r)
        s = torch.einsum("nhr,nmr->nhm", qlat, c) / self.tau + self.lam * addr.repeat_interleave(L, dim=1)[:, None, :]
        v = valid.reshape(N, 1, K * L)
        sm = torch.where(v, s, torch.full_like(s, NEG_INF))
        b0 = self.b0.reshape(1, 1, 1).expand(N, H, 1).to(s.dtype)
        logZ = torch.logsumexp(torch.cat([b0, sm], dim=2), dim=2)
        log_beta0 = b0[:, :, 0] - logZ
        beta = torch.exp(sm - logZ[:, :, None])  # 0 where invalid
        rl = torch.einsum("nhm,nmr->nhr", beta, c)  # per-head read, in the latent space
        inj = self.gate * torch.einsum("hdr,nhr->nd", Mo, rl)
        return {"inj": inj, "s": s, "log_beta0": log_beta0, "beta": beta}

    def read_unabsorbed(self, h: torch.Tensor, lat: torch.Tensor, addr: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """The same injection with explicit keys W_uk c and values W_uv c (reference for the tests)."""
        N, K, L, r = lat.shape
        H, dh = self.cfg.xattn_heads, self.cfg.xattn_head_dim
        u = unit(self.q(self.norm(h)).view(N, H, dh))
        keys = torch.einsum("her,nmr->nhme", self.uk, lat.reshape(N, K * L, r))
        vals = torch.einsum("her,nmr->nhme", self.uv, lat.reshape(N, K * L, r))
        s = torch.einsum("nhe,nhme->nhm", u, keys) / self.tau + self.lam * addr.repeat_interleave(L, dim=1)[:, None, :]
        s = torch.where(valid.reshape(N, 1, K * L), s, torch.full_like(s, NEG_INF))
        b0 = self.b0.reshape(1, 1, 1).expand(N, H, 1).to(s.dtype)
        w = torch.softmax(torch.cat([b0, s], 2), 2)[:, :, 1:]
        o = torch.einsum("nhm,nhme->nhe", w, vals)
        return self.gate * self.o(o.reshape(N, H * dh))


def xattn_loo_injection(xread: XRead, h: torch.Tensor, lat: torch.Tensor, addr: torch.Tensor, valid: torch.Tensor,
                        idx: torch.Tensor, pebble: int, rows: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
    """Injection with pebble `pebble` removed from the read set at the positions `rows` (a bool
    mask [N]); every other position keeps its factual injection `inj` (Amendment 4: the
    leave-one-out of an event re-reads its positions without the pebble, then re-runs blocks
    B+1..N; positions before the event are unchanged)."""
    drop = (idx == pebble)[:, :, None] & rows[:, None, None]
    sub = rows.nonzero()[:, 0]
    out = inj.clone()
    if len(sub):
        out[sub] = xread.read(h[sub], lat[sub], addr[sub], (valid & ~drop)[sub])["inj"]
    return out
