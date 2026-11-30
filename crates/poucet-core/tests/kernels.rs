//! Kernel tests that also run in WebAssembly (`cargo test --target wasm32-unknown-unknown`):
//! the SIMD path (SIMD128 there, NEON natively) against the scalar index-order reference, and
//! against its own definition in plain arrays.

use poucet_core::kernels::{dot, lane4, matmul, scalar};
use poucet_core::math;
use poucet_core::ops::{gelu_tanh, rms_norm, softmax};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

fn rand_vec(n: usize, seed: &mut u64) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

#[test]
fn simd_dot_and_matmul_within_1e5_of_scalar() {
    let mut s = 5;
    for (rows, k, n) in [
        (1, 512, 64),
        (3, 512, 33),
        (8, 2048, 16),
        (1, 128, 300),
        (5, 7, 9),
    ] {
        let x = rand_vec(rows * k, &mut s);
        let w = rand_vec(n * k, &mut s);
        let mut y = vec![0.0; rows * n];
        let mut yr = vec![0.0; rows * n];
        matmul(&x, rows, k, &w, n, &mut y);
        scalar::matmul(&x, rows, k, &w, n, &mut yr);
        for (a, b) in y.iter().zip(&yr) {
            // relative to the size of the sum (inputs in [-1, 1])
            assert!(
                (a - b).abs() <= 1e-5 * (k as f32).sqrt(),
                "{rows}x{k}x{n}: {a} vs {b}"
            );
        }
        for r in 0..rows {
            for o in 0..n {
                let d = dot(&x[r * k..(r + 1) * k], &w[o * k..(o + 1) * k]);
                assert_eq!(d.to_bits(), y[r * n + o].to_bits());
                if !cfg!(any(
                    feature = "scalar-reference",
                    target_feature = "relaxed-simd"
                )) {
                    let l = lane4::dot(&x[r * k..(r + 1) * k], &w[o * k..(o + 1) * k]);
                    assert_eq!(d.to_bits(), l.to_bits(), "SIMD reproduces the 4-lane order");
                }
            }
        }
    }
}

/// Bit patterns that must be identical on every target (they are hashed in the golden replay,
/// this pins the individual functions).
const PINNED: u64 = 11743702620368222766;

#[test]
fn deterministic_math_bits() {
    let xs = [-3.7f32, -0.3, 0.0, 0.2, 1.0, 2.5, 17.25, 88.0];
    let mut acc = 0u64;
    for &x in &xs {
        for v in [
            math::exp(x),
            math::tanh(x),
            math::sin(x),
            math::cos(x),
            gelu_tanh(x),
        ] {
            acc = acc.wrapping_mul(31).wrapping_add(v.to_bits() as u64);
        }
        if x > 0.0 {
            acc = acc
                .wrapping_mul(31)
                .wrapping_add(math::ln(x).to_bits() as u64);
        }
    }
    let mut v = vec![0.5f32, -1.0, 3.0, 2.0];
    softmax(&mut v);
    let mut out = vec![0.0f32; 4];
    rms_norm(
        &[0.5, -1.0, 3.0, 2.0],
        &[1.0, 0.5, 2.0, 1.5],
        1e-5,
        &mut out,
    );
    for x in v.iter().chain(&out) {
        acc = acc.wrapping_mul(31).wrapping_add(x.to_bits() as u64);
    }
    // the same value natively and in WebAssembly
    assert_eq!(acc, PINNED, "got {acc}");
}
