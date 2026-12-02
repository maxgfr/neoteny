"""Hugging Face export of Poucet (Amendment 1, docs/AMENDMENTS.md).

The backbone is written as a plain `llama` checkpoint that transformers (`LlamaForCausalLM`),
llama.cpp and webslm load as is:

    config.json          model_type llama, tied embeddings, no biases, SwiGLU (hidden_act silu)
    model.safetensors    HF llama tensor names, float32
    tokenizer.json       the byte-level BPE (when given)

The port is a sidecar:

    port.safetensors     port.norm, port.addr (W_a, b_a), port.q (W_q, b_q), port.qc (U_q),
                         port.k (W_k, b_k), port.kc (U_k), and the three learned scalars; with the
                         cross-attention port (Amendment 4) port.norm and port.addr only, and
                         xread.* (pos, mem_norm, dkv, norm, q, uk, uv, o and the scalars tau_raw,
                         lam, b0, gate) instead of the pointer tensors
    poucet_port.json     port dimensions, the reader depth (the port reads the hidden state after
                         block `reader_layers`, i.e. `hidden_states[reader_layers]` in transformers),
                         the learned scalars and the gate constants of prereg/gates.yaml
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from neoteny.config import BOS, EOS, PAD, ModelConfig, load_gates
from neoteny.model import Poucet

PORT_FORMAT = "poucet-port-v1"

_BLOCK_MAP = {
    "attn_norm.weight": "input_layernorm.weight",
    "attn.q.weight": "self_attn.q_proj.weight",
    "attn.k.weight": "self_attn.k_proj.weight",
    "attn.v.weight": "self_attn.v_proj.weight",
    "attn.o.weight": "self_attn.o_proj.weight",
    "mlp_norm.weight": "post_attention_layernorm.weight",
    "mlp.gate.weight": "mlp.gate_proj.weight",
    "mlp.up.weight": "mlp.up_proj.weight",
    "mlp.down.weight": "mlp.down_proj.weight",
}
_PORT_TENSORS = ["norm.weight", "addr.weight", "addr.bias", "q.weight", "q.bias", "qc.weight", "k.weight", "k.bias", "kc.weight"]


def hf_config(cfg: ModelConfig) -> dict:
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": cfg.d,
        "intermediate_size": cfg.d_mlp,
        "num_hidden_layers": cfg.n_blocks,
        "num_attention_heads": cfg.n_heads,
        "num_key_value_heads": cfg.kv_heads,
        "head_dim": cfg.d_head,
        "vocab_size": cfg.vocab,
        "max_position_embeddings": cfg.context,
        "rms_norm_eps": cfg.rms_eps,
        "rope_theta": cfg.rope_base,
        "rope_scaling": None,
        "tie_word_embeddings": True,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "mlp_bias": False,
        "hidden_act": "silu",
        "initializer_range": cfg.init_std,
        "bos_token_id": BOS,
        "eos_token_id": EOS,
        "pad_token_id": PAD,
        "use_cache": True,
        "torch_dtype": "float32",
    }


def backbone_state(model: Poucet) -> dict[str, torch.Tensor]:
    bb = model.backbone
    out = {"model.embed_tokens.weight": bb.tok_emb.weight, "model.norm.weight": bb.out_norm.weight}
    for i, blk in enumerate(bb.blocks):
        sd = blk.state_dict()
        for ours, theirs in _BLOCK_MAP.items():
            out[f"model.layers.{i}.{theirs}"] = sd[ours]
    return {k: v.detach().float().contiguous().cpu() for k, v in out.items()}


def port_state(model: Poucet) -> dict[str, torch.Tensor]:
    p = model.port
    sd = p.state_dict()
    out = {f"port.{k}": sd[k] for k in _PORT_TENSORS if k in sd}
    if model.cfg.port_kind == "pointer":
        out["port.tau"] = p.tau.detach().reshape(1)
        out["port.lambda"] = p.lam.detach().reshape(1)
        out["port.sentinel_bias"] = p.b0.detach().reshape(1)
    else:  # Amendment 4: the cross-attention read
        for k, v in model.xread.state_dict().items():
            out[f"xread.{k}"] = v.reshape(-1) if v.dim() == 0 else v
    return {k: v.detach().float().contiguous().cpu() for k, v in out.items()}


def _scalars(model: Poucet) -> dict:
    r = model.port if model.cfg.port_kind == "pointer" else model.xread
    return {"tau": float(r.tau.detach()), "lambda": float(r.lam.detach()), "sentinel_bias": float(r.b0.detach()),
            **({} if model.cfg.port_kind == "pointer" else {"gate": float(model.xread.gate.detach())})}


def port_manifest(model: Poucet, gates_path: str | Path | None = None) -> dict:
    cfg = model.cfg
    g = load_gates(gates_path) if gates_path else load_gates()
    gate_names = ["tau_open", "tau_same", "epsilon", "jaccard_max", "write_percentile", "returns_required",
                  "relief_cap", "conflict_enabled", "mass_floor", "succ_mass", "erase_margin", "returns_kept",
                  "ring_size", "max_event_tokens", "parent_credit", "parent_expiry_days", "live_cap_browser",
                  "reserve_cap_browser", "need_temperature", "theta_memory", "theta_habit"]
    return {
        "format": PORT_FORMAT,
        "reader_layers": cfg.n_reader,
        "hidden_size": cfg.d,
        "address_dim": cfg.addr_dim,
        "key_dim": cfg.key_dim,
        "pool_window": cfg.pool_window,
        "top_k": cfg.top_k,
        "max_span": cfg.max_span,
        "max_cue": cfg.max_cue,
        "rms_norm_eps": cfg.rms_eps,
        "tau_bounds": [cfg.tau_min, cfg.tau_max],
        **_scalars(model),
        "port_kind": cfg.port_kind,
        "gates": {n: g.get(n) for n in gate_names},
        "gates_sha256": g.sha256,
        "poucet_config": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
    }


def export_hf(model: Poucet, out_dir: str | Path, tokenizer_json: str | Path | None = None,
              gates_path: str | Path | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(hf_config(model.cfg), indent=2) + "\n")
    (out / "generation_config.json").write_text(json.dumps({"bos_token_id": BOS, "eos_token_id": EOS, "pad_token_id": PAD}, indent=2) + "\n")
    save_file(backbone_state(model), str(out / "model.safetensors"), metadata={"format": "pt"})
    save_file(port_state(model), str(out / "port.safetensors"), metadata={"format": PORT_FORMAT})
    (out / "poucet_port.json").write_text(json.dumps(port_manifest(model, gates_path), indent=2) + "\n")
    if tokenizer_json:
        shutil.copy(tokenizer_json, out / "tokenizer.json")
    return out


def load_hf(in_dir: str | Path) -> Poucet:
    """Inverse of export_hf: a Poucet with the exported backbone and port."""
    d = Path(in_dir)
    man = json.loads((d / "poucet_port.json").read_text())
    cfg = ModelConfig(**man["poucet_config"])
    model = Poucet(cfg)
    bb = load_file(str(d / "model.safetensors"))
    with torch.no_grad():
        model.backbone.tok_emb.weight.copy_(bb["model.embed_tokens.weight"])
        model.backbone.out_norm.weight.copy_(bb["model.norm.weight"])
        for i, blk in enumerate(model.backbone.blocks):
            sd = {ours: bb[f"model.layers.{i}.{theirs}"] for ours, theirs in _BLOCK_MAP.items()}
            blk.load_state_dict(sd)
        ps = load_file(str(d / "port.safetensors"))
        model.port.load_state_dict({k: ps[f"port.{k}"] for k in _PORT_TENSORS if f"port.{k}" in ps}, strict=False)
        if cfg.port_kind == "pointer":
            model.port.tau_raw.fill_(float(ps["port.tau"][0]))
            model.port.lam.fill_(float(ps["port.lambda"][0]))
            model.port.b0.fill_(float(ps["port.sentinel_bias"][0]))
        else:
            sd = model.xread.state_dict()
            model.xread.load_state_dict({k: ps[f"xread.{k}"].reshape(sd[k].shape) for k in sd})
    return model
