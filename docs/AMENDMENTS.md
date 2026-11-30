# Amendments to the specification

`docs/SPEC.md` stays frozen. Changes decided after it are recorded here, in order, and the code
follows them.

## Amendment 1 — the backbone is a plain llama checkpoint (2026-11-30)

Source: issue maxgfr/neoteny#7. Decided before any GPU spend for science and before the
pre-registration hash.

**Decision.** The browser runtime of the project is webslm, which loads original Hugging Face
checkpoints (`config.json`, `model.safetensors`, `tokenizer.json`). Poucet's backbone becomes a
plain `llama` checkpoint and the port becomes a sidecar. The backbone is then also loadable by
transformers (`LlamaForCausalLM`) and llama.cpp.

**Reason.** One checkpoint format for the browser, the Python reference and third-party tools;
the port is late and linear in probability space, so it separates cleanly from the backbone.

**What changes**

| Where | Before (SPEC.md) | After |
|---|---|---|
| MLP (§2.2) | `down(gelu_tanh(up(x)))` | llama SwiGLU `down(silu(gate(x)) ⊙ up(x))`, no biases |
| MLP width | 2,048 / 1,024 / 256 | `intermediate_size` 1,408 (Poucet-30), 704 (Poucet-7), 192 (fixture), multiples of 32 for Q8_0 |
| Parameters | 29.70M / 6.98M / 0.25M | 30,221,696 / 7,081,856 / 287,744 (port tensors included; the three learned scalars are file metadata), as in docs/GGUF.md |
| Export | GGUF (§8) | in addition, an HF export: `config.json` (`model_type: llama`, `LlamaForCausalLM`, tied embeddings, no biases, `hidden_act: silu`, `max_position_embeddings: 256`, `rope_theta: 10000`, `rms_norm_eps: 1e-5`), `model.safetensors` with HF llama tensor names, `tokenizer.json`; the port in `port.safetensors` + `poucet_port.json` |
| Parity | §10 | new check: the exported backbone loaded with `transformers.LlamaForCausalLM` gives the logits of `neoteny/model.py` within 1e-5 (CPU fp32); `hidden_states[n_reader]` equals the port's input |
| GGUF tensors (§8.1) | `blk.{i}.mlp.{up,down}` | `blk.{i}.mlp.{gate,up,down}.weight`; `general.architecture` stays `poucet` |
| Habit files | GGUF (§8.2) | in addition, PEFT adapters on `gate_proj/up_proj/down_proj` of layers 4–7 (night, later) |

Unchanged: pre-norm RMSNorm (eps 1e-5), RoPE base 10,000 with `rotate_half`, multi-head attention
with `num_key_value_heads = num_attention_heads` and no bias, tied embeddings,
`head_dim = d / heads`, the port, the day, the night.

**Consequences in the Python code (branch issue-1-python-core).** `neoteny/model.py` (SwiGLU,
RMSNorm as `(x · inv) · g`), `neoteny/config.py` (widths and counts), `neoteny/export/hf.py`
(export and reload), `tests/test_export_hf.py` (transformers parity: max abs diff ≤ 1e-5 at fixture
size, measured below 1e-5). K0c runs trained with the GELU MLP before this amendment are void for
the plan and were rerun with SwiGLU (docs/M0.md).

**Not in this branch.** The Python GGUF and PBS exporters (`neoteny/export/gguf.py`, `pbs.py`) are
not written yet. When they are, they must follow `docs/GGUF.md` on main for byte identity with the
engine (gate X0): `poucet.activation = "swiglu"`, MLP tensors `blk.{i}.mlp.gate.weight`,
`blk.{i}.mlp.up.weight`, `blk.{i}.mlp.down.weight` in that order within the canonical key and
tensor order, no `general.alignment` key, habit adapters `habit.blk.{i}.mlp.{gate,up,down}.{A,B}`.
`neoteny/export/hf.py` already uses the GGUF ↔ Hugging Face name mapping of docs/GGUF.md §2.3.
