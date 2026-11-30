# GGUF files of Poucet

This is the byte-level contract between the Python exporter (`neoteny/export/gguf.py`; habit files,
`neoteny/export/habit.py`, come with the night) and the Rust engine (`crates/poucet-gguf`, `crates/poucet-engine`). It
refines SPEC §8.1–8.2; where the two differ, the decisions are listed in
`docs/SPEC-NOTES-ENGINE.md`.

## 1. Container

GGUF version 3, little-endian, as written by both `poucet-gguf` and the Python `gguf` package
(`gguf.GGUFWriter`):

```
u32 magic "GGUF" (0x46554747) | u32 version = 3 | u64 n_tensors | u64 n_kv
n_kv × { string key | u32 value_type | value }
n_tensors × { string name | u32 n_dims | u64 dims[n_dims] | u32 ggml_type | u64 offset }
zero padding to a multiple of 32
tensor data, each tensor padded with zeros to a multiple of 32
```

- `string` is `u64 length | UTF-8 bytes` (no terminator). `bool` is one byte (0 or 1). An array is
  `u32 element_type | u64 count | elements`.
- `neoteny/export/gguf.py` writes this container with numpy and `struct` (not the `gguf` package
  that SPEC §8 names): every byte is pinned by the code, whatever the package version. Gate X0
  (scripts/parity.sh) checks both directions on the fixture: the engine's file loaded into PyTorch
  and exported again, and a file exported from PyTorch rewritten by the engine, are byte-identical.
- Value types: 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool, 8 string, 9 array, 10 u64,
  11 i64, 12 f64.
- Tensor types used: 0 F32, 1 F16, 2 Q4_0, 8 Q8_0 (the engine also reads 30 BF16).
- **Alignment 32, and no `general.alignment` key.** `gguf.GGUFWriter` only writes that key for a
  non-default alignment, and the Rust writer of Poucet files uses `GgufWriter::without_alignment_key()`
  to match. Offsets are packed: tensor `i+1` starts at the end of tensor `i` rounded up to 32.
- **Dimension order.** A PyTorch tensor of shape `[rows, cols]` (row-major) is stored with
  `dims = [cols, rows]` and the same bytes. `gguf.GGUFWriter.add_tensor(name, array)` does this
  reversal itself for a numpy array of shape `[rows, cols]`.
- **Byte identity (gate X0).** Two writers produce identical bytes when they write the same keys
  with the same value types **in the same order**, then the same tensors in the same order. The
  canonical orders are those of the tables below. `GgufWriter::from_gguf(&Gguf::parse(bytes))`
  rewrites any packed file byte for byte; `crates/poucet-engine/tests/engine.rs` checks it on the
  Rust fixture, and `poucet fixture --out f.gguf` writes that fixture for the Python side.
- Q8_0 blocks: 32 values, `f16 d = max|x| / 127` then 32 × `i8 q = round(x / d)` (round half away
  from zero, ggml `quantize_row_q8_0_ref`, which is also what `gguf.quants` does). The value is
  `d · q` with `d` converted from f16 to f32 exactly. Q4_0 is ggml's reference format.
- Only scalar dimension lists of 1 or 2 entries occur; every Q8_0/Q4_0 tensor has an inner
  dimension that is a multiple of 32.

## 2. Base file `poucet-<size>.<quant>.gguf`

### 2.1 Keys, in canonical order

| # | Key | Type | Value | Required by the engine |
|---|---|---|---|---|
| 1 | `general.architecture` | string | `poucet` | yes |
| 2 | `general.name` | string | e.g. `poucet-30` | no |
| 3 | `general.version` | string | | no |
| 4 | `general.license` | string | | no |
| 5 | `poucet.format_version` | u32 | 1 | default 1 |
| 6 | `poucet.vocab_size` | u32 | 8192 | yes |
| 7 | `poucet.context_length` | u32 | 256 | yes (even) |
| 8 | `poucet.embedding_length` | u32 | 512 | yes |
| 9 | `poucet.block_count` | u32 | 8 | yes |
| 10 | `poucet.reader_block_count` | u32 | 4 | yes |
| 11 | `poucet.attention.head_count` | u32 | 8 | yes |
| 12 | `poucet.feed_forward_length` | u32 | 1408 (Poucet-7: 704, fixture: 192) | yes |
| 13 | `poucet.attention.layer_norm_rms_epsilon` | f32 | 1e-5 | default 1e-5 |
| 14 | `poucet.rope.freq_base` | f32 | 10000 | default 10000 |
| 15 | `poucet.activation` | string | `swiglu` | checked if present (anything else, `gelu_tanh` included, is refused) |
| 16 | `poucet.tie_embeddings` | bool | true | must not be false |
| 17 | `poucet.port.address_dim` | u32 | 128 | default 128 |
| 18 | `poucet.port.key_dim` | u32 | 128 | default 128; must equal address_dim |
| 19 | `poucet.port.pool_window` | u32 | 16 | default 16 |
| 20 | `poucet.port.top_k` | u32 | 4 | default 4 |
| 21 | `poucet.port.max_span` | u32 | 32 | default 32 (≤ 255) |
| 22 | `poucet.port.max_cue` | u32 | 16 | default 16 (≤ 255) |
| 23 | `poucet.port.tau` | f32 | learned | yes; clamped to [0.02, 1] at load |
| 24 | `poucet.port.lambda` | f32 | learned | yes |
| 25 | `poucet.port.sentinel_bias` | f32 | learned (`b_0`) | yes |
| 26 | `poucet.gate.tau_open` | f32 | derived | default 0.5 |
| 27 | `poucet.gate.tau_same` | f32 | derived | default 0.95 |
| 28 | `poucet.gate.epsilon` | f32 | derived (`ε`, nats) | default 0.05 |
| 29 | `poucet.gate.jaccard_max` | f32 | derived (`J_max`) | default 0.5 |
| 30 | `poucet.gate.write_percentile` | f32 | derived, **a fraction in [0, 1]** | default 0.5 |
| 31 | `poucet.gate.returns_required` | u32 | derived (`R`) | default 2 |
| 32 | `poucet.gate.relief_cap` | f32 | derived (`E_cap`, used by the night) | default 10 |
| 33 | `poucet.gate.mass_floor` | f32 | 0.05 | default 0.05 |
| 34 | `poucet.gate.conflict_enabled` | bool | from G0k | default true |
| 35 | `poucet.store.live_cap` | u32 | 2048 | default 2048 |
| 36 | `poucet.store.reserve_cap` | u32 | 8192 | default 8192 |
| 37 | `poucet.store.ring_size` | u32 | 512 | must be 512 (fixed by PBS1) |
| 38 | `poucet.need.temperature` | f32 | `T_c` | default 1 |
| 39 | `poucet.need.theta_memory` | f32 | `θ_m` | default 0.5 |
| 40 | `poucet.need.theta_habit` | f32 | `θ_h` | default 0.5 |
| 41 | `poucet.parent.credit` | f32 | 0.5 | default 0.5 |
| 42 | `poucet.parent.expiry_days` | u32 | 7 | default 7 |
| 43 | `poucet.habit.targets` | string array | e.g. `["mlp.gate", "mlp.up", "mlp.down"]` | informative |
| 44 | `poucet.habit.rank` | u32 | from G1 | informative |
| 45 | `poucet.habit.alpha` | f32 | from G1 | informative |
| 46 | `tokenizer.ggml.model` | string | `gpt2` | yes |
| 47 | `tokenizer.ggml.tokens` | string array | 8192 token strings | yes |
| 48 | `tokenizer.ggml.merges` | string array | merges, rank order | yes |
| 49 | `tokenizer.ggml.token_type` | i32 array | per token | default all 1 |
| 50 | `tokenizer.ggml.bos_token_id` | u32 | 0 | default 0 |
| 51 | `tokenizer.ggml.eos_token_id` | u32 | 1 | default 1 |
| 52 | `tokenizer.ggml.padding_token_id` | u32 | 2 | default 2 |
| 53 | `poucet.tokenizer.pre` | string | `line-prefix-punct-v3` (Amendments 2–3) | required; any other value is refused |
| 54 | `neoteny.prereg_sha256` | string | hex, may be empty | no |
| 55 | `neoteny.commit` | string | may be empty | no |
| 56 | `neoteny.seed` | u32 | | no |
| 57 | `neoteny.steps` | u32 | | no |

`poucet.port.kind` is not written: a base without it (or with `pointer`) is a pointer model
(Amendment 5); the engine refuses `xattn` (the cross-attention port of Amendment 4, docs/SPEC-NOTES.md
note 51, is not implemented by the engine).

The engine reads every numeric key through a widening accessor, so a u64 or an f64 is accepted
where a u32 or an f32 is listed; byte identity of course needs the listed types.

### 2.2 Tokenizer keys

- `poucet.tokenizer.pre = line-prefix-punct-v3` names the pipeline of `neoteny/tokenizer.py`: NFC,
  the line prefix space of Amendment 3 (a space before the first character of the text and after
  every newline, when that character is neither a space nor a newline), then the pre-tokeniser
  of Amendment 2 (`Split(" ?[^ \n!-/:-@\[-`{-~]+| ?[!-/:-@\[-`{-~]+|\n| ", isolated)`: ASCII
  punctuation is its own pre-token) and `ByteLevel`. Added tokens are matched first; the
  normaliser and the pre-tokeniser then run on each segment between them, as `tokenizers` does.
- `tokenizer.ggml.tokens[i]` is the Hugging Face vocabulary string of id `i`, in the byte-level
  alphabet (GPT-2 `bytes_to_unicode`: space is `Ġ`, newline is `Ċ`). Special tokens are stored as
  their literal text (`<|bos|>`, …).
- `tokenizer.ggml.merges[r]` is `"<left> <right>"` (one ASCII space) for the merge of rank `r`,
  exactly as in `tokenizer.json` (`model.merges`; if the file stores pairs as two-element lists,
  join them with one space).
- `tokenizer.ggml.token_type[i]`: 1 normal, 3 control (the 8 special and reserved tokens), 4
  user-defined. Control and user-defined tokens are matched literally in raw text before
  pre-tokenisation (Hugging Face added-token behaviour); control tokens decode to nothing.
- The engine checks that every one of the 256 byte characters is a token and that every merge's
  two parts and their concatenation are tokens.

### 2.3 Tensors, in canonical order

`d` = embedding_length, `f` = feed_forward_length (the SwiGLU intermediate size, a multiple of 32
for Q8_0 blocks), `V` = vocab_size, `a` = address_dim. Shapes are PyTorch shapes; the GGUF `dims`
are the reverse.

| Name | PyTorch shape | GGUF dims | Type in `q8_0` files | Type in `f32` files |
|---|---|---|---|---|
| `tok_emb.weight` | [V, d] | [d, V] | Q8_0 | F32 |
| for `i` in 0..block_count: | | | | |
| `blk.{i}.attn_norm.weight` | [d] | [d] | F32 | F32 |
| `blk.{i}.attn.q.weight` | [d, d] | [d, d] | Q8_0 | F32 |
| `blk.{i}.attn.k.weight` | [d, d] | [d, d] | Q8_0 | F32 |
| `blk.{i}.attn.v.weight` | [d, d] | [d, d] | Q8_0 | F32 |
| `blk.{i}.attn.o.weight` | [d, d] | [d, d] | Q8_0 | F32 |
| `blk.{i}.mlp_norm.weight` | [d] | [d] | F32 | F32 |
| `blk.{i}.mlp.gate.weight` | [f, d] | [d, f] | Q8_0 | F32 |
| `blk.{i}.mlp.up.weight` | [f, d] | [d, f] | Q8_0 | F32 |
| `blk.{i}.mlp.down.weight` | [d, f] | [f, d] | Q8_0 | F32 |
| `out_norm.weight` | [d] | [d] | F32 | F32 |
| `port.norm.weight` | [d] | [d] | F32 | F32 |
| `port.addr.weight` (`W_a`) | [a, d] | [d, a] | F16 | F32 |
| `port.q.weight` (`W_q`) | [a, d] | [d, a] | F16 | F32 |
| `port.qc.weight` (`U_q`) | [a, d] | [d, a] | F16 | F32 |
| `port.k.weight` (`W_k`) | [a, d] | [d, a] | F16 | F32 |
| `port.kc.weight` (`U_k`) | [a, d] | [d, a] | F16 | F32 |
| `port.addr.bias` (`b_a`) | [a] | [a] | F32 | F32 |
| `port.q.bias` (`b_q`) | [a] | [a] | F32 | F32 |
| `port.k.bias` (`b_k`) | [a] | [a] | F32 | F32 |

The engine looks tensors up by name, so it does not depend on the order, and it decodes any of
F32, F16, BF16, Q8_0 and Q4_0 for any tensor. `f16` and `q4_0` files use F16 / Q4_0 for the rows
marked Q8_0 above. `blk.{0..R-1}` are the reader blocks (R = reader_block_count), `blk.{R..}` the
habit blocks; the port reads the residual stream after block `R-1`.

Matrices are used as `y = W x` with `W` row-major `[out, in]`, the `nn.Linear` convention.

Sizes (SPEC §2.2 with amendment 1): Poucet-30 `d` 512, 8 blocks, `f` 1408, 30,221,696
parameters; Poucet-7 `d` 256, 6 blocks, `f` 704, 7,081,856 parameters; the test fixture `d` 64,
4 blocks, `f` 192, 287,744 parameters (port included, `a` = 128).

The backbone is a plain llama model, so every backbone tensor has a Hugging Face `LlamaForCausalLM`
counterpart with the same PyTorch shape and values (the HF export of amendment 1 writes those
names; the port tensors have none and go to `port.safetensors`):

| GGUF (this file) | Hugging Face llama |
|---|---|
| `tok_emb.weight` | `model.embed_tokens.weight` (tied: also `lm_head`) |
| `blk.{i}.attn_norm.weight` | `model.layers.{i}.input_layernorm.weight` |
| `blk.{i}.attn.{q,k,v,o}.weight` | `model.layers.{i}.self_attn.{q,k,v,o}_proj.weight` |
| `blk.{i}.mlp_norm.weight` | `model.layers.{i}.post_attention_layernorm.weight` |
| `blk.{i}.mlp.{gate,up,down}.weight` | `model.layers.{i}.mlp.{gate,up,down}_proj.weight` |
| `out_norm.weight` | `model.norm.weight` |

### 2.4 Arithmetic the file implies

- Block: `x += o(Attn(RMSNorm_attn(x)))`, then with `z = RMSNorm_mlp(x)`,
  `x += down(silu(gate(z)) ⊙ up(z))` (llama SwiGLU, no biases), where
  `silu(t) = t / (1 + exp(−t))` is computed in f32 with the engine's deterministic `exp`, and the
  product is `silu(gate_j) · up_j` rounded once.
- RoPE, **half-split convention** (GPT-NeoX, Hugging Face `rotate_half`): for each head of size
  `hd = d / heads` and `i < hd/2`, `θ = pos · base^(−2i/hd)`,
  `h'[i] = h[i]·cos θ − h[i+hd/2]·sin θ`, `h'[i+hd/2] = h[i+hd/2]·cos θ + h[i]·sin θ`, on queries
  and keys. Positions count from 0 in the current context window.
- Attention scores `q·k / sqrt(hd)`, causal, softmax with max subtraction.
- `RMSNorm(x) = (x · 1/sqrt(mean(x²) + eps)) ⊙ g`.
- Logits `E · RMSNorm_out(h)` with `E = tok_emb.weight`.
- `ρ_t = RMSNorm_port(h^R_t)` with `port.norm.weight`; the port of SPEC §2.3 on top.

## 3. Habit file `habit-NNNN.gguf`

### 3.1 Keys, in canonical order

| Key | Type | Meaning |
|---|---|---|
| `general.architecture` | string | `poucet-habit` |
| `poucet.habit.base_sha256` | string | lower-case hex SHA-256 of the **whole base GGUF file**; the engine refuses a mismatch |
| `poucet.habit.night` | u32 | night number; becomes `habit_night` of the store |
| `poucet.habit.rank` | u32 | `r` |
| `poucet.habit.alpha` | f32 | `alpha` |
| `poucet.habit.committed` | bool | |
| `poucet.habit.scale` | f32 | the committed `a`, informative (see below) |
| `poucet.habit.folded_ids` | u64 array | pebbles folded so far: flag folded, `folded_night = night`, flag lapsed cleared |
| `poucet.habit.released_ids` | u64 array | pebbles released: live ones move to status reserve |
| `poucet.habit.prereg_sha256` | string | |

### 3.2 Tensors

For each habit block `i` (`reader_block_count ≤ i < block_count`, so `4..7` for Poucet-30) and each
adapted target `t` among `attn.q`, `attn.k`, `attn.v`, `attn.o`, `mlp.gate`, `mlp.up`,
`mlp.down` (the default habit adapter of amendment 1 targets `mlp.gate`, `mlp.up` and `mlp.down`):

| Name | PyTorch shape | Type |
|---|---|---|
| `habit.blk.{i}.{t}.A` | [r, in] | F16 |
| `habit.blk.{i}.{t}.B` | [out, r] | F16 |

e.g. for Poucet-30 at rank 16: `habit.blk.5.mlp.gate.A` [16, 512], `habit.blk.5.mlp.gate.B`
[1408, 16], `habit.blk.5.mlp.up.A` [16, 512], `habit.blk.5.mlp.up.B` [1408, 16],
`habit.blk.5.mlp.down.A` [16, 1408], `habit.blk.5.mlp.down.B` [512, 16]; 92,160 numbers per
block, 368,640 over blocks 4–7. Canonical order: blocks ascending, then targets in the order
listed above, `A` before `B`.

The same adapter as a PEFT LoRA (amendment 1, `adapter_model.safetensors`) uses the names
`base_model.model.model.layers.{i}.mlp.{gate,up,down}_proj.lora_{A,B}.weight` with the same
shapes and values (`lora_A` = `A`, `lora_B` = `B`), `r` and `lora_alpha` equal to
`poucet.habit.rank` and `poucet.habit.alpha`, and `target_modules` `gate_proj`, `up_proj`,
`down_proj` on `layers_to_transform` 4–7.

The engine computes, in fp32, `s[o][j] = Σ_k B[o][k]·A[k][j]` (k ascending) and
`W'[o][j] = W[o][j] + (alpha / r)·s[o][j]` with `alpha / r` rounded to f32 first. **The file must
already contain the committed scale**: the cumulative adapter `a·Δ` of the nights is what `B·A`
must equal; `poucet.habit.scale` is not multiplied in again.

Full-block capacity (if G1 selects it): the habit file carries the replacement matrices themselves
as `habit.blk.{i}.{t}.weight` (PyTorch shape of the base matrix, Q8_0), which the engine uses in
place of the base matrix.

A habit file is cumulative: the engine restores the base matrices before applying a new file, so
only the latest one is ever needed, and applying the same file twice is idempotent.
