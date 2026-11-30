"""Habit adapters (SPEC §2.6, Amendment 1): what the night changes in the habit blocks.

Capacities (gate G1, SPEC §4 M3):
- ``rank16``, ``rank64`` (or ``rankN``): one persistent LoRA on ``mlp.gate``, ``mlp.up`` and
  ``mlp.down`` of every habit block (the llama SwiGLU MLP after Amendment 1),
  ``W' = W + (alpha / r) B A``, ``A`` [r, in] (Kaiming-uniform start, as PEFT), ``B`` [out, r]
  (zero start). Never merged into the base.
- ``full``: a dense delta on every matrix of the habit blocks (attention q, k, v, o and the MLP
  gate, up, down), ``W' = W + ΔW``, zero start.

The adapter is attached with forward hooks, so the base model, its state dict and its exports
are untouched; removing the hooks gives the gestation model back. A model copy needs its own
`Habit` (the hooks belong to one module tree); `state()` / `load_state()` move the numbers.
"""

from __future__ import annotations

import math
import re

import torch
import torch.nn as nn

LORA_TARGETS = ("mlp.gate", "mlp.up", "mlp.down")
FULL_TARGETS = ("attn.q", "attn.k", "attn.v", "attn.o", "mlp.gate", "mlp.up", "mlp.down")  # docs/GGUF.md §3.2 order
PEFT_NAMES = {"mlp.gate": "mlp.gate_proj", "mlp.up": "mlp.up_proj", "mlp.down": "mlp.down_proj",
              "attn.q": "self_attn.q_proj", "attn.k": "self_attn.k_proj", "attn.v": "self_attn.v_proj",
              "attn.o": "self_attn.o_proj"}


def parse_capacity(capacity: str) -> tuple[str, int]:
    """'rank16' -> ('lora', 16); 'full' -> ('full', 0)."""
    if capacity == "full":
        return "full", 0
    m = re.fullmatch(r"rank(\d+)", capacity)
    if not m:
        raise ValueError(f"unknown adapter capacity {capacity!r} (rankN or full)")
    return "lora", int(m.group(1))


def _module(block: nn.Module, target: str) -> nn.Linear:
    a, b = target.split(".")
    return getattr(getattr(block, a), b)


class Habit(nn.Module):
    """The adapter of the habit blocks of one `Poucet`, attached by forward hooks."""

    def __init__(self, model, capacity: str = "rank16", alpha: float | None = None, seed: int = 0) -> None:
        super().__init__()
        cfg = model.cfg
        self.capacity = capacity
        self.kind, self.rank = parse_capacity(capacity)
        self.alpha = float(alpha if alpha is not None else max(self.rank, 1))
        self.blocks = list(range(cfg.n_reader, cfg.n_blocks))
        self.targets = LORA_TARGETS if self.kind == "lora" else FULL_TARGETS
        self.enabled = True
        g = torch.Generator().manual_seed(seed)
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        self.D = nn.ParameterDict()
        bb = model.backbone
        dev = bb.tok_emb.weight.device
        for i in self.blocks:
            for t in self.targets:
                W = _module(bb.blocks[i], t).weight
                out_f, in_f = W.shape
                k = self.key(i, t)
                if self.kind == "lora":
                    a = torch.empty(self.rank, in_f)
                    bound = 1.0 / math.sqrt(in_f)  # kaiming_uniform_(a=sqrt(5)), the PEFT / nn.Linear start
                    a.uniform_(-bound, bound, generator=g)
                    self.A[k] = nn.Parameter(a.to(dev))
                    self.B[k] = nn.Parameter(torch.zeros(out_f, self.rank, device=dev))
                else:
                    self.D[k] = nn.Parameter(torch.zeros(out_f, in_f, device=dev))
        self._handles: list = []
        self._model = [model]  # not a submodule: the base is not part of the adapter's state
        self.attach()

    # ------------------------------------------------------------- naming
    @staticmethod
    def key(i: int, t: str) -> str:
        return f"blk{i}_{t.replace('.', '_')}"

    @property
    def scaling(self) -> float:
        return self.alpha / self.rank if self.kind == "lora" else 1.0

    def base_weight(self, i: int, t: str) -> torch.Tensor:
        return _module(self._model[0].backbone.blocks[i], t).weight

    # ------------------------------------------------------------- hooks
    def attach(self) -> None:
        self.detach()
        bb = self._model[0].backbone
        for i in self.blocks:
            for t in self.targets:
                mod = _module(bb.blocks[i], t)
                self._handles.append(mod.register_forward_hook(self._hook(self.key(i, t))))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def _hook(self, k: str):
        def fn(mod, inp, out):
            if not self.enabled:
                return out
            x = inp[0]
            if self.kind == "lora":
                return out + (x @ self.A[k].t().to(x.dtype)) @ self.B[k].t().to(x.dtype) * self.scaling
            return out + x @ self.D[k].t().to(x.dtype)

        return fn

    # ------------------------------------------------------------- deltas
    def delta(self, i: int, t: str) -> torch.Tensor:
        """The effective change of W: (alpha / r) B A, or ΔW."""
        k = self.key(i, t)
        if self.kind == "lora":
            return self.scaling * (self.B[k] @ self.A[k])
        return self.D[k]

    @torch.no_grad()
    def norm_anchor(self, ratio: float) -> int:
        """SPEC §2.6: if ||ΔW||_F > ratio ||W||_F for an adapted matrix, rescale B (or ΔW) onto the
        bound. Returns the number of matrices rescaled."""
        n = 0
        for i in self.blocks:
            for t in self.targets:
                lim = ratio * float(torch.linalg.matrix_norm(self.base_weight(i, t).float()))
                k = self.key(i, t)
                if self.kind == "lora":
                    # ||s B A||_F^2 = s^2 tr(B^T B A A^T), no product of the full matrix needed
                    B, A = self.B[k].float(), self.A[k].float()
                    nrm = self.scaling * math.sqrt(max(0.0, float(torch.trace((B.t() @ B) @ (A @ A.t())))))
                    if nrm > lim:
                        self.B[k].mul_(lim / nrm)
                        n += 1
                else:
                    nrm = float(torch.linalg.matrix_norm(self.D[k].float()))
                    if nrm > lim:
                        self.D[k].mul_(lim / nrm)
                        n += 1
        return n

    def norms(self) -> dict[str, float]:
        """||ΔW||_F / ||W||_F per adapted matrix (diagnostic)."""
        with torch.no_grad():
            return {self.key(i, t): float(torch.linalg.matrix_norm(self.delta(i, t).float())
                                          / torch.linalg.matrix_norm(self.base_weight(i, t).float()))
                    for i in self.blocks for t in self.targets}

    # ------------------------------------------------------------- state
    def state(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}

    @torch.no_grad()
    def load_state(self, st: dict[str, torch.Tensor]) -> None:
        own = self.state_dict()
        for k, v in st.items():
            own[k].copy_(v.to(own[k].device, own[k].dtype))

    @torch.no_grad()
    def load_interp(self, prev: dict[str, torch.Tensor], cand: dict[str, torch.Tensor], a: float) -> None:
        """Parameters prev + a (cand - prev): the commit line search of SPEC §2.6 (docs/SPEC-NOTES.md
        note 53). For a dense delta this is exactly W_prev + a Δ; for a LoRA the committed factors
        stay of rank r, so B·A of the habit file is the committed adapter."""
        own = self.state_dict()
        for k in own:
            own[k].copy_((prev[k] + a * (cand[k] - prev[k])).to(own[k].device, own[k].dtype))

    def n_numbers(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def nbytes(self) -> int:
        """Bytes of the habit file's tensors: F16 factors, or Q8_0 matrices (34 bytes per 32)."""
        if self.kind == "lora":
            return 2 * self.n_numbers()
        return self.n_numbers() // 32 * 34

    def trainable(self) -> list[nn.Parameter]:
        return list(self.parameters())


def state_sha256(st: dict[str, torch.Tensor]) -> str:
    import hashlib

    h = hashlib.sha256()
    for k in sorted(st):
        h.update(k.encode())
        h.update(st[k].detach().cpu().float().contiguous().numpy().tobytes())
    return h.hexdigest()


def bare_copy(model):
    """A deep copy of a model without any forward hook (a copy would otherwise call the hooks, and
    so the adapter, of the original)."""
    import copy

    m = copy.deepcopy(model)
    for mod in m.modules():
        mod._forward_hooks.clear()
    return m
