"""A pretrained host for the port (issue #39, exploratory, outside prereg-v1; docs/HOST.md).

Since Amendment 1 the port is a sidecar on `hidden_states[n_reader]`, so it can sit on any llama
checkpoint. A host is a small open pretrained llama model whose weights stay frozen: the Poucet
module (`neoteny.model.Poucet`) is built with the host's shape (grouped-query attention, its
vocabulary, its RoPE base), its backbone gets the host's weights, and only the port trains.

The host's tokenizer is used as it is (`tokenizer.json` of the host's repository, loaded as a
`PoucetTokenizer`). A host data directory (`write_host_data`) holds that file and the human text of
neoteny's own corpus decoded from Poucet's tokens and encoded again with the host's tokenizer:

    <dir>/tokenizer.json
    <dir>/memmap/human_{train,dev}.{bin,idx}      uint16 tokens, every document followed by id 0
    <dir>/host.json                               the host, the source and the token counts

Every job reads it with `--tokenizer-name <dir>` (an absolute path: `load_data` then finds the
tokenizer and the memmaps there, and the world under `--data` as before).

Special ids: Poucet's `<|bos|>`, `<|eos|>`, `<|pad|>` are ids 0, 1, 2 (neoteny.config). The hosts
listed here put `<|endoftext|>` at id 0 (their BOS and EOS), so `<|bos|>` + text is the host's own
start of text; ids 1 and 2 are chat-control tokens that never occur in text and only pad.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from neoteny.config import ModelConfig


@dataclass(frozen=True)
class HostSpec:
    repo: str
    revision: str
    n_reader: int  # the port reads hidden_states[n_reader]
    licence: str


# Revisions and licences checked on the Hub (docs/HOST.md).
HOSTS = {
    "smollm2-135m": HostSpec("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2", 15, "apache-2.0"),
}

HOST_FILES = ("config.json", "model.safetensors", "tokenizer.json")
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


def host_file(name: str, file: str) -> Path:
    from huggingface_hub import hf_hub_download

    h = HOSTS[name]
    return Path(hf_hub_download(h.repo, file, revision=h.revision))


def host_config(name: str, n_reader: int | None = None, context: int = 256) -> ModelConfig:
    """The Poucet configuration of a host: its shape from its config.json, the port's declared
    constants unchanged, `host` = "<repo>@<revision>"."""
    h = HOSTS[name]
    c = json.loads(host_file(name, "config.json").read_text())
    if c.get("model_type") != "llama" or not c.get("tie_word_embeddings", False):
        raise ValueError(f"{h.repo}: a llama model with tied embeddings is expected")
    if c.get("attention_bias") or c.get("mlp_bias") or c.get("rope_scaling"):
        raise ValueError(f"{h.repo}: biases or RoPE scaling are not supported")
    R = int(n_reader if n_reader is not None else h.n_reader)
    L = int(c["num_hidden_layers"])
    return ModelConfig(name=f"{name}-port", d=int(c["hidden_size"]), n_reader=R, n_habit=L - R,
                       n_heads=int(c["num_attention_heads"]), n_kv_heads=int(c["num_key_value_heads"]),
                       d_mlp=int(c["intermediate_size"]), vocab=int(c["vocab_size"]), context=context,
                       rms_eps=float(c["rms_norm_eps"]), rope_base=float(c["rope_theta"]), host=f"{h.repo}@{h.revision}")


def freeze_backbone(model) -> None:
    for p in model.backbone.parameters():
        p.requires_grad_(False)


@torch.no_grad()
def load_host_weights(model, state: dict[str, torch.Tensor]) -> None:
    """Copy the host's Hugging Face llama tensors into the backbone (float32) and freeze it."""
    bb = model.backbone
    bb.tok_emb.weight.copy_(state["model.embed_tokens.weight"].float())
    bb.out_norm.weight.copy_(state["model.norm.weight"].float())
    for i, blk in enumerate(bb.blocks):
        sd = dict(blk.named_parameters())
        for ours, theirs in _BLOCK_MAP.items():
            src = state[f"model.layers.{i}.{theirs}"]
            if tuple(src.shape) != tuple(sd[ours].shape):
                raise ValueError(f"layer {i} {theirs}: shape {tuple(src.shape)}, expected {tuple(sd[ours].shape)}")
            sd[ours].copy_(src.float())
    freeze_backbone(model)


def host_model(name: str, n_reader: int | None = None):
    """A Poucet on the host: the host's weights in the backbone (frozen), a fresh port."""
    from safetensors.torch import load_file

    from neoteny.model import Poucet

    model = Poucet(host_config(name, n_reader))
    load_host_weights(model, load_file(str(host_file(name, "model.safetensors"))))
    return model


def host_tokenizer(name: str):
    from neoteny.tokenizer import PoucetTokenizer

    return PoucetTokenizer.from_file(host_file(name, "tokenizer.json"))


# ----------------------------------------------------------------- the browser's precision


def _q8_0_roundtrip(w: torch.Tensor) -> torch.Tensor:
    from neoteny.export.gguf import T_Q8_0, decode, encode

    a = w.detach().float().cpu().contiguous().numpy()
    return torch.from_numpy(decode(T_Q8_0, encode(T_Q8_0, a), a.size).reshape(a.shape).copy())


@torch.no_grad()
def quantise_as_shipped(model) -> None:
    """The weights as the page runs them (docs/GGUF.md §2.3, webslm `quant: "q8"`): every matrix of
    the backbone (embedding included) rounded to Q8_0 blocks, the port's matrices to float16, norms,
    biases and the learned scalars float32. In place; activations stay float32."""
    bb = model.backbone
    mats = [bb.tok_emb.weight] + [p for blk in bb.blocks for n, p in blk.named_parameters() if p.dim() == 2]
    for p in mats:
        p.copy_(_q8_0_roundtrip(p))
    for n, p in model.port.named_parameters():
        if p.dim() == 2:
            p.copy_(p.half().float())


def is_host(model_or_cfg) -> bool:
    cfg = getattr(model_or_cfg, "cfg", model_or_cfg)
    return bool(getattr(cfg, "host", ""))


# ----------------------------------------------------------------- human text in the host's tokens


def unprefix_lines(text: str) -> str:
    """Undo Amendment 3 on decoded Poucet text: drop the space put at the start of the text and
    after every newline before a character other than space and newline."""
    out = []
    n = len(text)
    for i, c in enumerate(text):
        if c == " " and (i == 0 or text[i - 1] == "\n") and i + 1 < n and text[i + 1] not in " \n":
            continue
        out.append(c)
    return "".join(out)


def write_host_data(data, name: str, out_dir: str | Path, train_tokens: int = 12_000_000, dev_source_tokens: int = 262_144,
                    seed: int = 0) -> dict:
    """The host data directory (module docstring). Train: documents of Poucet's human_train drawn in
    a seeded random order until `train_tokens` host tokens. Dev: the documents that cover the first
    `dev_source_tokens` Poucet tokens of human_dev (the perplexity slice of the readings), in order."""
    from neoteny.data.memmap import MemmapWriter

    out = Path(out_dir)
    (out / "memmap").mkdir(parents=True, exist_ok=True)
    tok = host_tokenizer(name)
    (out / "tokenizer.json").write_bytes(host_file(name, "tokenizer.json").read_bytes())
    eod = 0  # <|endoftext|>

    def docs(split: str) -> tuple[np.ndarray, np.ndarray]:
        toks = data.human_tokens(split)
        idx = data.human_idx.get(split)
        if idx is None:
            raise SystemExit(f"human_{split}.idx is missing")
        return toks, idx

    def text_of(toks, idx, i) -> str:
        ids = [int(t) for t in toks[idx[i] : idx[i + 1]] if int(t) > 7]  # Poucet's special ids are 0..7
        return unprefix_lines(data.tok.decode(ids))

    rep: dict = {"host": HOSTS[name].__dict__, "seed": seed}
    toks, idx = docs("train")
    order = np.random.default_rng(seed).permutation(len(idx) - 1)
    w = MemmapWriter(out / "memmap" / "human_train.bin", out / "memmap" / "human_train.idx")
    n_docs = n_src = 0
    total = 0
    for i in order:
        ids = tok.encode(text_of(toks, idx, int(i))) + [eod]
        w.add(ids)
        total += len(ids)
        n_docs += 1
        n_src += int(idx[i + 1] - idx[i])
        if total >= train_tokens:
            break
    w.close()
    rep["train"] = {"docs": n_docs, "host_tokens": total, "poucet_tokens": n_src}
    toks, idx = docs("dev")
    w = MemmapWriter(out / "memmap" / "human_dev.bin", out / "memmap" / "human_dev.idx")
    n_docs = n_src = total = 0
    i = 0
    while i < len(idx) - 1 and n_src < dev_source_tokens:
        ids = tok.encode(text_of(toks, idx, i)) + [eod]
        w.add(ids)
        total += len(ids)
        n_src += int(idx[i + 1] - idx[i])
        n_docs += 1
        i += 1
    w.close()
    rep["dev"] = {"docs": n_docs, "host_tokens": total, "poucet_tokens": n_src}
    (out / "host.json").write_text(json.dumps(rep, indent=1) + "\n")
    return rep
