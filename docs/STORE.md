# `store.pbs`: the PBS1 store file

The fast memory of Poucet and the day file sent to the night (SPEC §8.3). Written and read by
`crates/poucet-engine/src/state.rs`; to be read and written byte for byte by
`neoteny/export/pbs.py`. Everything is **little-endian and packed** (no alignment padding other
than the explicit `pad` fields). `dim` below is `poucet.port.key_dim` of the base (128).

## 1. Layout

```
header   2,120 bytes
record   × n_pebbles, in increasing id order
trailer  u32 crc32 of every preceding byte
```

### 1.1 Header (2,120 bytes)

| Offset | Size | Type | Field | Meaning |
|---|---|---|---|---|
| 0 | 4 | bytes | magic | ASCII `PBS1` |
| 4 | 4 | u32 | version | 1 |
| 8 | 32 | bytes | base_sha256 | SHA-256 of the base GGUF file the keys were computed with |
| 40 | 4 | u32 | habit_night | night of the last applied habit file, 0 if none |
| 44 | 8 | u64 | birth_unix | clock of the first `setClock` on the fresh store (0 if never set) |
| 52 | 4 | u32 | day | `floor((clock − birth_unix) / 86400)`, never decreasing |
| 56 | 8 | u64 | next_id | id the next pebble will get (ids start at 1) |
| 64 | 4 | u32 | n_pebbles | number of records (live and reserve together) |
| 68 | 2 | u16 | ring_head | next ring slot to write, in [0, 512) |
| 70 | 2 | u16 | ring_count | valid ring entries, in [0, 512] |
| 72 | 2048 | f32[512] | ring | surprise `g` of the last learning events; unused slots are 0.0 |

Ring semantics: an event writes `ring[ring_head]`, then `ring_head = (ring_head + 1) mod 512` and
`ring_count = min(ring_count + 1, 512)`. The valid entries are `ring[0..ring_count]` (before the
ring wraps they are the first `ring_count` slots; after, all 512). The write threshold is
`Q = sorted(valid)[floor(p · (n − 1))]` with `p = poucet.gate.write_percentile`, `n = ring_count`,
computed **before** the current event's `g` is pushed; with `n = 0` there is no threshold and the
gate is open.

### 1.2 Record

Fixed part, 72 bytes:

| Offset | Size | Type | Field | Meaning |
|---|---|---|---|---|
| 0 | 8 | u64 | id | > 0, strictly increasing through the file, < next_id |
| 8 | 8 | u64 | created_unix | clock at write |
| 16 | 4 | u32 | day | store day at write |
| 20 | 1 | u8 | origin | 0 world, 1 user, 2 parent, 3 self |
| 21 | 1 | u8 | status | 0 quarantine, 1 earned, 2 reserve, 3 retired |
| 22 | 2 | u16 | flags | bit 0 pinned, bit 1 lapsed, bit 2 folded, bit 3 superseded |
| 24 | 1 | u8 | n_cue | cue length, ≤ 16 |
| 25 | 1 | u8 | n_span | span length `L`, 1 ≤ L ≤ 32 |
| 26 | 1 | u8 | n_returns | ≤ 4 |
| 27 | 1 | u8 | pad | 0 |
| 28 | 4 | f32 | E | signed sum of relief earned, nats |
| 32 | 2 | u16 | r | distinct positive returns (world or user) |
| 34 | 2 | u16 | h | harms |
| 36 | 2 | u16 | r_parent | distinct positive returns from the parent |
| 38 | 2 | u16 | pad | 0 |
| 40 | 4 | u32 | hits | events in which it held mass above the floor |
| 44 | 4 | u32 | recur | distinct events whose last address passed `τ_open` for it |
| 48 | 2 | u16 | succ | events read with an all-correct open-book argmax |
| 50 | 2 | u16 | idle | consulted-but-not-needed count |
| 52 | 4 | f32 | g | surprise at write |
| 56 | 8 | u64 | supersedes | id of the pebble it superseded, 0 if none |
| 64 | 4 | u32 | last_hit_day | |
| 68 | 4 | u32 | folded_night | night of the habit file that folded it, 0 if none |

Then, in order:

| Size | Type | Field |
|---|---|---|
| 2 · n_cue | u16[n_cue] | cue: the context tokens before the span (a leading `<|bos|>` excluded) |
| 2 · L | u16[L] | span tokens |
| dim | i8[dim] | `Â`: q8 code of the address |
| L · dim | i8[L·dim] | `k̂`: q8 codes of the keys, row `j−1` is the key predicting span token `j` |
| … | return × n_returns | the kept returns, highest relief first |

Return (12 + 2·(n_cue + n_tok) bytes):

| Offset | Size | Type | Field |
|---|---|---|---|
| 0 | 4 | u32 | day |
| 4 | 4 | f32 | relief `u` (nats, before the parent factor) |
| 8 | 1 | u8 | origin |
| 9 | 1 | u8 | n_cue (≤ 16) |
| 10 | 1 | u8 | n_tok (≤ 32) |
| 11 | 1 | u8 | pad = 0 |
| 12 | 2·(n_cue+n_tok) | u16[] | the event's cue tokens, then its tokens |

A full pebble (16-token cue, 32-token span, 4 returns of 16 + 32 tokens) takes
72 + 32 + 64 + 128 + 4096 + 4 × 108 = 4,824 bytes; a full live store of 2,048 such pebbles is
9,881,676 bytes with the header and trailer.

### 1.3 Trailer

`u32` CRC-32 (IEEE 802.3, reflected, initial value and final xor `0xffffffff`: Python's
`zlib.crc32`) of all bytes from offset 0 to the end of the last record.

## 2. Semantics

- `q8(x) = clamp(floor(127·x + 0.5), −127, 127)` stored as `i8`; the value is `q / 127` (an f32
  division). Addresses and keys are unit vectors before quantisation.
- Float fields are raw IEEE-754 binary32, so a reader must copy them bit for bit (no
  re-rounding through float64 and back that could change NaN payloads; Python `struct`
  `'<f'` is exact for finite values).
- Live pebbles are those with status quarantine or earned; reserve and retired pebbles are in the
  reserve. The engine never reads reserve pebbles except for reinstatement (status reserve only).
- The reader rejects: a bad magic or version, a CRC mismatch, ids out of order or ≥ next_id, an
  empty span, ring indices out of range, unknown origin or status codes, and trailing bytes.
- A snapshot is deterministic: `snapshot → restore → snapshot` gives the same bytes
  (gate P6, tested in `crates/poucet-engine/tests/engine.rs` and `crates/poucet-web/tests/api.rs`).
  `stateHash()` is the hex SHA-256 of these bytes.
- If `base_sha256` differs from the loaded base, the engine re-keys every pebble: in a fresh
  context it runs `<|bos|>`, the cue and the span, and recomputes `Â` and `k̂` from that pass
  (`ρ_{i,0}` is the state of the last cue token, or of `<|bos|>` for an empty cue). It then writes
  the new base hash.

## 3. Keys of a pebble written by the day

For an event of `L` tokens appended at context positions `P+1 … P+L` (`P` is the position of the
last token before the event):

```
ρ_{i,j} = ρ_{P+j}, j = 0..L      (as computed when each position was appended)
ρ̄_i     = (Σ_{j=1..L} ρ_{i,j}) / L
Â_i     = q8(unit(W_a ρ̄_i + b_a))
k̂_{i,j} = q8(unit((W_k ρ_{i,j−1} + U_k ρ̄_i) + b_k)),  j = 1..L
```

The cue is the last ≤ 16 context tokens before the event, excluding a leading `<|bos|>`. `teach`
writes its keys from a fresh context holding `<|bos|>`, the cue and the text, like the re-keying
above.
