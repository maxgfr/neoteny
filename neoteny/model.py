"""Poucet backbone (SPEC §2.2 with Amendment 1): a plain llama decoder. Pre-norm RMSNorm (eps 1e-5),
RoPE (base 10,000, rotate_half pairing), multi-head attention without biases, SwiGLU MLP
`down(silu(gate(x)) * up(x))` without biases, tied embeddings. The port lives in port.py.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from neoteny.config import ModelConfig


class RMSNorm(nn.Module):
    """RMSNorm(x) = g * x / sqrt(mean(x^2) + eps)."""

    def __init__(self, d: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv = 1.0 / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * inv) * self.weight


def rope_tables(n: int, d_head: int, base: float, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """cos, sin of shape [n, d_head/2]; frequency i is base^(-2i/d_head), positions 0..n-1."""
    half = d_head // 2
    inv = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32, device=device) * 2.0 / d_head))
    pos = torch.arange(n, dtype=torch.float32, device=device)
    ang = pos[:, None] * inv[None, :]
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE: pairs (i, i + d_head/2). x: [B, H, T, d_head]; cos/sin: [T, d_head/2]."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv = cfg.kv_heads
        self.d_head = cfg.d_head
        self.q = nn.Linear(cfg.d, cfg.d, bias=False)
        self.k = nn.Linear(cfg.d, self.n_kv * cfg.d_head, bias=False)
        self.v = nn.Linear(cfg.d, self.n_kv * cfg.d_head, bias=False)
        self.o = nn.Linear(cfg.d, cfg.d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q = self.q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k(x).view(B, T, self.n_kv, self.d_head).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_kv, self.d_head).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.n_kv != self.n_heads:  # grouped-query attention: key/value head j serves query heads j*r .. j*r+r-1
            r = self.n_heads // self.n_kv
            k, v = k.repeat_interleave(r, dim=1), v.repeat_interleave(r, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class MLP(nn.Module):
    """llama SwiGLU: down(silu(gate(x)) * up(x))."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate = nn.Linear(cfg.d, cfg.d_mlp, bias=False)
        self.up = nn.Linear(cfg.d, cfg.d_mlp, bias=False)
        self.down = nn.Linear(cfg.d_mlp, cfg.d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d, cfg.rms_eps)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.d, cfg.rms_eps)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class Backbone(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab, cfg.d)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_blocks)])
        self.out_norm = RMSNorm(cfg.d, cfg.rms_eps)
        self._rope: dict = {}
        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = self.cfg.init_std
        nn.init.normal_(self.tok_emb.weight, std=std)
        out_std = std / math.sqrt(2 * self.cfg.n_blocks)
        for b in self.blocks:
            for lin in (b.attn.q, b.attn.k, b.attn.v, b.mlp.gate, b.mlp.up):
                nn.init.normal_(lin.weight, std=std)
            for lin in (b.attn.o, b.mlp.down):
                nn.init.normal_(lin.weight, std=out_std)

    def rope(self, T: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (T, str(device))
        if key not in self._rope:
            self._rope[key] = rope_tables(T, self.cfg.d_head, self.cfg.rope_base, device)
        return self._rope[key]

    def forward(self, ids: torch.Tensor, reader_only: bool = False, keep: int | None = None,
                logits: bool = True) -> dict[str, torch.Tensor]:
        """ids [B, T] -> {"h_reader": [B,T,d], and unless reader_only: "logits": [B,T,V]}.

        keep = b also returns "h_keep", the residual after the first b blocks (the input of the
        cross-attention read of Amendment 4). logits = False returns "h_out", the output norm's
        states [B,T,d], instead of the logits (`head` maps rows of it to logits; a host's
        vocabulary is too large for every position of a training batch)."""
        T = ids.shape[1]
        cos, sin = self.rope(T, ids.device)
        x = self.tok_emb(ids)
        out: dict[str, torch.Tensor] = {}
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin)
            if i == self.cfg.n_reader - 1:
                out["h_reader"] = x
                if reader_only:
                    return out
            if keep is not None and i == keep - 1:
                out["h_keep"] = x
        h = self.out_norm(x)
        if logits:
            out["logits"] = h @ self.tok_emb.weight.t()
        else:
            out["h_out"] = h
        return out

    def head(self, h: torch.Tensor) -> torch.Tensor:
        """Logits of output-norm states h [..., d] (the tied head)."""
        return h @ self.tok_emb.weight.t()

    def tail(self, x: torch.Tensor, start: int) -> torch.Tensor:
        """Logits of blocks start+1..N, the output norm and the tied head on a residual x [B, T, d]."""
        cos, sin = self.rope(x.shape[1], x.device)
        for blk in self.blocks[start:]:
            x = blk(x, cos, sin)
        return self.out_norm(x) @ self.tok_emb.weight.t()

    def reader_parameters(self):
        yield self.tok_emb.weight
        for b in self.blocks[: self.cfg.n_reader]:
            yield from b.parameters()

    def habit_parameters(self):
        for b in self.blocks[self.cfg.n_reader :]:
            yield from b.parameters()
        yield from self.out_norm.parameters()


class Poucet(nn.Module):
    """Backbone + port. `forward` returns the closed-book logits and the port's per-position states."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        from neoteny.port import Port, XRead  # the port imports RMSNorm from this module

        self.cfg = cfg
        self.backbone = Backbone(cfg)
        self.port = Port(cfg)
        if cfg.port_kind == "xattn":
            self.xread = XRead(cfg)
        elif cfg.port_kind != "pointer":
            raise ValueError(f"unknown port kind {cfg.port_kind!r}")

    def forward(self, ids: torch.Tensor, reader_only: bool = False, exact_pool: bool = False,
                logits: bool = True) -> dict[str, torch.Tensor]:
        keep = self.cfg.xattn_after if self.cfg.port_kind == "xattn" else None
        out = self.backbone(ids, reader_only=reader_only, keep=keep, logits=logits)
        rho = self.port.states(out["h_reader"])
        out["rho"] = rho
        if not reader_only:
            out["a"], out["q"] = self.port.queries(rho, exact=exact_pool)
        return out

    def open_logits(self, h_keep: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
        """Open-book logits of the cross-attention port: blocks B+1..N on h^B + injection [B, T, d]."""
        return self.backbone.tail(h_keep + inj, self.cfg.xattn_after)
