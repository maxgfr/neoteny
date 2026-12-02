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

Per-night modules (issue #36, exploratory, outside prereg-v1): with `set_frozen`, a full-block habit
adds a frozen dense delta (the sum of the earlier nights) to its trainable one, so that
``W' = W + ΔW_frozen + ΔW``; `delta()` and the habit files carry the sum, `state()` the trainable
module only, `merged_state()` the sum in the layout of `state()`. Without `set_frozen` nothing
changes.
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
        self.frozen: dict[str, torch.Tensor] = {}  # per-night modules (issue #36): the earlier nights' sum
        self.interp_residual = 0.0  # of the last `load_interp` (LoRA only; 0: the commit is exact)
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
            if k in self.frozen:
                return out + x @ (self.frozen[k] + self.D[k]).t().to(x.dtype)
            return out + x @ self.D[k].t().to(x.dtype)

        return fn

    # ------------------------------------------------------------- deltas
    def delta(self, i: int, t: str) -> torch.Tensor:
        """The effective change of W: (alpha / r) B A, or ΔW."""
        k = self.key(i, t)
        if self.kind == "lora":
            return self.scaling * (self.B[k] @ self.A[k])
        if k in self.frozen:
            return self.frozen[k] + self.D[k]
        return self.D[k]

    @torch.no_grad()
    def set_frozen(self, st: dict[str, torch.Tensor] | None) -> None:
        """Per-night modules (issue #36): freeze `st` (a full-block state, as `state()` gives it) as
        the earlier nights' sum; the trainable module is left as it is (zero for a fresh night)."""
        if self.kind != "full":
            raise ValueError("per-night modules need the full-block capacity")
        self.frozen = {}
        for k, v in (st or {}).items():
            name = k.split(".", 1)[1]
            self.frozen[name] = v.detach().to(self.D[name].device, self.D[name].dtype).clone()

    def merged_state(self) -> dict[str, torch.Tensor]:
        """The state of one dense delta equal to the frozen sum plus the trainable module."""
        st = self.state()
        for k, v in self.frozen.items():
            st[f"D.{k}"] = st[f"D.{k}"] + v.detach().cpu()
        return st

    @torch.no_grad()
    def norm_anchor(self, ratio: float) -> int:
        """SPEC §2.6: if ||ΔW||_F > ratio ||W||_F for an adapted matrix, rescale B (or ΔW) onto the
        bound. Returns the number of matrices rescaled. With per-night modules (`set_frozen`) the
        bound applies to the trainable module, the night's own delta."""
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
        """The commit line search of SPEC §2.6 (docs/SPEC-NOTES.md note 57): the adapted function
        becomes prev + a (cand - prev), the night's change scaled by a.

        - Dense delta: the parameter line, exact (the function is linear in ΔW).
        - LoRA (issue #47): the function is bilinear in the factors, so the parameter line gives
          (B_p + a ΔB)(A_p + a ΔA), not prev + a (cand - prev); from a zero adapter that is a² for
          the part learned in A. Per adapted matrix, the committed factors are instead:
          a = 1 or 0: the candidate's or prev's; prev zero (B or A all zero, every first night):
          A of the candidate and a·B of the candidate, exact at rank r; prev and cand sharing A (or
          B): the line in the other factor, exact. Otherwise prev + a (cand - prev) has rank up to
          2r and no rank-r factor pair equals it in general; the factors are then its best rank-r
          approximation (truncated SVD, Eckart-Young), exact when its rank is at most r, and the
          relative Frobenius residual is kept in `interp_residual` (0 when every matrix is exact).
        The habit file's B·A is the committed adapter in every case (docs/GGUF.md §3.2), so the
        engine and the browser read the scale from the factors and never multiply it in again."""
        own = self.state_dict()
        self.interp_residual = 0.0
        if self.kind != "lora":
            for k in own:
                own[k].copy_((prev[k] + a * (cand[k] - prev[k])).to(own[k].device, own[k].dtype))
            return
        a = float(a)
        for k in self.A:
            Ap, Bp, Ac, Bc = (d[f"{x}.{k}"].detach().float().cpu() for d, x in ((prev, "A"), (prev, "B"), (cand, "A"), (cand, "B")))
            if a == 1.0:
                A, B = Ac, Bc
            elif a == 0.0:
                A, B = Ap, Bp
            elif not torch.any(Bp) or not torch.any(Ap):
                A, B = Ac, a * Bc
            elif torch.equal(Ap, Ac):
                A, B = Ap, Bp + a * (Bc - Bp)
            elif torch.equal(Bp, Bc):
                A, B = Ap + a * (Ac - Ap), Bp
            else:
                T = (1.0 - a) * (Bp.double() @ Ap.double()) + a * (Bc.double() @ Ac.double())
                U, S, Vh = torch.linalg.svd(T, full_matrices=False)
                r = self.rank
                B = (U[:, :r] * S[:r].sqrt()).float()
                A = (S[:r].sqrt()[:, None] * Vh[:r]).float()
                nt = float(torch.linalg.matrix_norm(T))
                res = float(torch.linalg.matrix_norm(T - B.double() @ A.double())) / nt if nt > 0 else 0.0
                self.interp_residual = max(self.interp_residual, res)
            own[f"A.{k}"].copy_(A.to(own[f"A.{k}"].device, own[f"A.{k}"].dtype))
            own[f"B.{k}"].copy_(B.to(own[f"B.{k}"].device, own[f"B.{k}"].dtype))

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
