# poucet-gguf

A small, dependency-free GGUF v3 reader and writer (F32, F16, BF16, Q8_0, Q4_0, I8; metadata of
every type, string arrays included), used by the Poucet engine for its base and habit files.

## Origin and licence

This crate is `crates/sky-gguf` of [skycmd](https://github.com/maxgfr/skycmd) (same author),
vendored from commit `57993c58e7b3da78e64f674b10ed230921cd647a` under the Apache License 2.0.
Changes made here: the crate is renamed (`sky_gguf` → `poucet_gguf`), the examples of the
`gguf-set` binary are rewritten, and the writer gains `GgufWriter::without_alignment_key()` and
`GgufWriter::from_gguf()`, so that files written by the Python `gguf` package can be rewritten
byte for byte. See `NOTICE`.
