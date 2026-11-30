//! fp32 dot and matrix products with a fixed reduction order (SPEC §9.3).
//!
//! Two orders exist:
//!
//! * **index order** ([`scalar`]): `s = ((a0·b0 + a1·b1) + a2·b2) + …`, the reference path.
//! * **4-lane order** (the default): four partial sums, lane `l` accumulating the products of
//!   the elements `4i + l` in increasing `i`, reduced as `(s0 + s1) + (s2 + s3)`; the `n mod 4`
//!   trailing products are then added in index order. Products and sums are separate roundings
//!   (no fused multiply-add), so the WebAssembly SIMD128 build and the native build give the same
//!   bits. The relaxed-SIMD build fuses them (`f32x4.relaxed_madd`) and is held to the looser
//!   tolerance of P7.
//!
//! The `scalar-reference` feature switches every product to index order.
//!
//! Matrices are row-major `[rows][k]` (PyTorch `nn.Linear` layout, identical to GGUF bytes):
//! `y[r][o] = dot(x[r], w[o])`. A matrix product computes each output with exactly the same
//! order as [`dot`], so a batched forward and a token-by-token forward give the same bits.

#![allow(clippy::needless_range_loop)]

/// Reference kernels summing in index order.
pub mod scalar {
    /// `Σ a[i]·b[i]` in index order.
    #[inline]
    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let mut s = 0.0f32;
        for (x, y) in a.iter().zip(b) {
            s += x * y;
        }
        s
    }

    /// `y[r*n + o] = dot(x[r], w[o])`.
    pub fn matmul(x: &[f32], rows: usize, k: usize, w: &[f32], n: usize, y: &mut [f32]) {
        for r in 0..rows {
            let xr = &x[r * k..(r + 1) * k];
            for o in 0..n {
                y[r * n + o] = dot(xr, &w[o * k..(o + 1) * k]);
            }
        }
    }
}

/// The 4-lane order written with plain arrays: the definition the SIMD paths must reproduce.
pub mod lane4 {
    /// 4-lane dot product (see the module documentation of [`crate::kernels`]).
    #[inline]
    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let n = a.len().min(b.len());
        let n4 = n / 4 * 4;
        let mut acc = [0.0f32; 4];
        for (ca, cb) in a[..n4]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(b[..n4].as_chunks::<4>().0)
        {
            for l in 0..4 {
                acc[l] += ca[l] * cb[l];
            }
        }
        let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        for j in n4..n {
            s += a[j] * b[j];
        }
        s
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod lanes {
    //! WebAssembly SIMD128: one `v128` per partial-sum vector.
    use core::arch::wasm32::*;

    pub type V = v128;

    #[inline(always)]
    pub fn zero() -> V {
        f32x4_splat(0.0)
    }

    /// Four consecutive floats (`s.len() >= 4`). Written as a lane build so that no unsafe load is
    /// needed; LLVM folds it into a single `v128.load`.
    #[inline(always)]
    pub fn load(s: &[f32]) -> V {
        let c: &[f32; 4] = s[..4].try_into().unwrap();
        load4(c)
    }

    #[inline(always)]
    pub fn load4(c: &[f32; 4]) -> V {
        f32x4(c[0], c[1], c[2], c[3])
    }

    /// `acc + a·b`, two roundings (baseline SIMD128) or one (`relaxed-simd`).
    #[cfg(not(target_feature = "relaxed-simd"))]
    #[inline(always)]
    pub fn madd(acc: V, a: V, b: V) -> V {
        f32x4_add(acc, f32x4_mul(a, b))
    }

    #[cfg(target_feature = "relaxed-simd")]
    #[inline(always)]
    pub fn madd(acc: V, a: V, b: V) -> V {
        f32x4_relaxed_madd(a, b, acc)
    }

    /// `(l0 + l1) + (l2 + l3)`.
    #[inline(always)]
    pub fn hsum(v: V) -> f32 {
        (f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v))
            + (f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v))
    }
}

#[cfg(target_arch = "aarch64")]
mod lanes {
    //! NEON: one `float32x4_t` per partial-sum vector (`fmul` then `fadd`, never `fmla`).
    //!
    //! Unsafe is used here, and only here: NEON intrinsics are `unsafe fn`s in stable Rust even
    //! though NEON is always present on aarch64. Without them LLVM leaves the 4-lane loop scalar
    //! (measured: 12 GFLOP/s against the NEON version's figure in docs/M0-engine.md). Every
    //! intrinsic below is a pure register operation on values; no pointer is dereferenced.
    #![allow(unsafe_code)]
    use core::arch::aarch64::*;

    pub type V = float32x4_t;

    #[inline(always)]
    pub fn zero() -> V {
        // SAFETY: NEON is a baseline feature of every aarch64 target.
        unsafe { vdupq_n_f32(0.0) }
    }

    #[inline(always)]
    pub fn load(s: &[f32]) -> V {
        let c: &[f32; 4] = s[..4].try_into().unwrap();
        load4(c)
    }

    #[inline(always)]
    pub fn load4(c: &[f32; 4]) -> V {
        // SAFETY: `c` is a reference to 4 initialised floats, exactly what `vld1q_f32` reads.
        unsafe { vld1q_f32(c.as_ptr()) }
    }

    #[inline(always)]
    pub fn madd(acc: V, a: V, b: V) -> V {
        // SAFETY: register arithmetic; NEON is baseline on aarch64.
        unsafe { vaddq_f32(acc, vmulq_f32(a, b)) }
    }

    #[inline(always)]
    pub fn hsum(v: V) -> f32 {
        // SAFETY: register lane reads; NEON is baseline on aarch64.
        unsafe {
            (vgetq_lane_f32::<0>(v) + vgetq_lane_f32::<1>(v))
                + (vgetq_lane_f32::<2>(v) + vgetq_lane_f32::<3>(v))
        }
    }
}

#[cfg(not(any(
    all(target_arch = "wasm32", target_feature = "simd128"),
    target_arch = "aarch64"
)))]
mod lanes {
    //! Portable lanes (x86_64 and wasm without SIMD).
    pub type V = [f32; 4];

    #[inline(always)]
    pub fn zero() -> V {
        [0.0; 4]
    }

    #[inline(always)]
    pub fn load(s: &[f32]) -> V {
        s[..4].try_into().unwrap()
    }

    #[inline(always)]
    pub fn load4(c: &[f32; 4]) -> V {
        *c
    }

    #[inline(always)]
    pub fn madd(acc: V, a: V, b: V) -> V {
        [
            acc[0] + a[0] * b[0],
            acc[1] + a[1] * b[1],
            acc[2] + a[2] * b[2],
            acc[3] + a[3] * b[3],
        ]
    }

    #[inline(always)]
    pub fn hsum(v: V) -> f32 {
        (v[0] + v[1]) + (v[2] + v[3])
    }
}

use lanes::*;

/// Dot product in the engine's order (4-lane, or index order with `scalar-reference`).
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    if cfg!(feature = "scalar-reference") {
        return scalar::dot(a, b);
    }
    let n = a.len().min(b.len());
    let n4 = n / 4 * 4;
    let mut acc = zero();
    let mut i = 0;
    while i < n4 {
        acc = madd(acc, load(&a[i..]), load(&b[i..]));
        i += 4;
    }
    let mut s = hsum(acc);
    for j in n4..n {
        s += a[j] * b[j];
    }
    s
}

/// An `R × C` tile of dot products over rows `x[r]` and weight rows `w[c]` (all of length `k`).
#[inline(always)]
fn tile<const R: usize, const C: usize>(x: [&[f32]; R], w: [&[f32]; C], k: usize) -> [[f32; C]; R] {
    let k4 = k / 4 * 4;
    let m = k4 / 4;
    // rows as arrays of 4 floats, all of length m (checked once so the loop has no bounds checks)
    let xc: [&[[f32; 4]]; R] = core::array::from_fn(|r| &x[r][..k4].as_chunks::<4>().0[..m]);
    let wc: [&[[f32; 4]]; C] = core::array::from_fn(|c| &w[c][..k4].as_chunks::<4>().0[..m]);
    let mut acc = [[zero(); C]; R];
    for j in 0..m {
        let xv: [V; R] = core::array::from_fn(|r| load4(&xc[r][j]));
        let wv: [V; C] = core::array::from_fn(|c| load4(&wc[c][j]));
        for r in 0..R {
            for c in 0..C {
                acc[r][c] = madd(acc[r][c], xv[r], wv[c]);
            }
        }
    }
    let mut out = [[0.0f32; C]; R];
    for r in 0..R {
        for c in 0..C {
            let mut s = hsum(acc[r][c]);
            for j in k4..k {
                s += x[r][j] * w[c][j];
            }
            out[r][c] = s;
        }
    }
    out
}

/// `y[r*n + o] = dot(x[r], w[o])` for `rows` rows of `x` (`[rows][k]`) and `n` rows of `w`
/// (`[n][k]`); every output has the order of [`dot`].
pub fn matmul(x: &[f32], rows: usize, k: usize, w: &[f32], n: usize, y: &mut [f32]) {
    assert!(x.len() >= rows * k && w.len() >= n * k && y.len() >= rows * n);
    if cfg!(feature = "scalar-reference") {
        return scalar::matmul(x, rows, k, w, n, y);
    }
    const C: usize = 4;
    let n_full = n / C * C;
    let wrow = |o: usize| &w[o * k..(o + 1) * k];
    let xrow = |r: usize| &x[r * k..(r + 1) * k];
    if rows == 1 {
        // matrix-vector: 8 outputs at a time for more independent accumulators
        let x0 = xrow(0);
        let n8 = n / 8 * 8;
        let mut o = 0;
        while o < n8 {
            let t = tile::<1, 8>([x0], core::array::from_fn(|c| wrow(o + c)), k);
            y[o..o + 8].copy_from_slice(&t[0]);
            o += 8;
        }
        while o < n {
            y[o] = dot(x0, wrow(o));
            o += 1;
        }
        return;
    }
    // Block over outputs so that a panel of weight rows stays in cache while rows stream by.
    let panel = (32 * 1024 / (k * 4)).clamp(4, 256) / C * C;
    let mut o0 = 0;
    while o0 < n_full {
        let o1 = (o0 + panel).min(n_full);
        let mut r = 0;
        while r + 4 <= rows {
            let mut o = o0;
            while o < o1 {
                let t = tile::<4, C>(
                    core::array::from_fn(|i| xrow(r + i)),
                    core::array::from_fn(|c| wrow(o + c)),
                    k,
                );
                for i in 0..4 {
                    y[(r + i) * n + o..(r + i) * n + o + C].copy_from_slice(&t[i]);
                }
                o += C;
            }
            r += 4;
        }
        while r < rows {
            let mut o = o0;
            while o < o1 {
                let t = tile::<1, C>([xrow(r)], core::array::from_fn(|c| wrow(o + c)), k);
                y[r * n + o..r * n + o + C].copy_from_slice(&t[0]);
                o += C;
            }
            r += 1;
        }
        o0 = o1;
    }
    for r in 0..rows {
        for o in n_full..n {
            y[r * n + o] = dot(xrow(r), wrow(o));
        }
    }
}

/// `y += a·x` element-wise (no reduction, so no order question).
#[inline]
pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

/// `Σ x[i]` in index order.
#[inline]
pub fn sum(x: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for v in x {
        s += v;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn dot_orders_agree_within_tolerance() {
        let mut s = 7;
        for n in [1, 3, 4, 5, 17, 64, 127, 512, 2048] {
            let a = rand_vec(n, &mut s);
            let b = rand_vec(n, &mut s);
            let r = scalar::dot(&a, &b);
            let l = lane4::dot(&a, &b);
            let d = dot(&a, &b);
            assert!((r - l).abs() <= 1e-5 * (n as f32).sqrt().max(1.0), "n={n}");
            if !cfg!(feature = "scalar-reference") {
                assert_eq!(
                    d.to_bits(),
                    l.to_bits(),
                    "dispatch is the 4-lane order, n={n}"
                );
            }
        }
    }

    #[test]
    fn matmul_is_dot_bit_for_bit() {
        let mut s = 11;
        for (rows, k, n) in [
            (1, 64, 512),
            (1, 13, 9),
            (5, 64, 37),
            (9, 256, 64),
            (32, 512, 130),
        ] {
            let x = rand_vec(rows * k, &mut s);
            let w = rand_vec(n * k, &mut s);
            let mut y = vec![0.0; rows * n];
            matmul(&x, rows, k, &w, n, &mut y);
            for r in 0..rows {
                for o in 0..n {
                    let want = dot(&x[r * k..(r + 1) * k], &w[o * k..(o + 1) * k]);
                    assert_eq!(
                        y[r * n + o].to_bits(),
                        want.to_bits(),
                        "{rows}x{k}x{n} ({r},{o})"
                    );
                }
            }
        }
    }
}
