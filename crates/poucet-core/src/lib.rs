//! `poucet-core`: the arithmetic of the Poucet engine (SPEC §9.3).
//!
//! * [`kernels`]: dot and matrix products in a fixed reduction order (index order for the
//!   reference, 4 lanes for SIMD128 and native).
//! * [`math`]: deterministic `exp`, `ln`, `tanh`, `sin`, `cos` in plain f32.
//! * [`ops`]: RMSNorm, `silu` and the SwiGLU product, softmax, `unit`, `q8`, RoPE, attention over a KV cache.
//! * [`quant`]: F32 / F16 / BF16 / Q8_0 / Q4_0 decoding at load.
//! * [`sampler`]: seeded generator and token sampling.

pub mod kernels;
pub mod math;
pub mod ops;
pub mod quant;
pub mod sampler;
