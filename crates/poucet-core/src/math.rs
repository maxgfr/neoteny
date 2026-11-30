//! Deterministic single-precision transcendental functions.
//!
//! `f32::exp` and friends call the platform's libm, which differs between macOS, Linux and the
//! `wasm32` build of compiler-builtins by an ulp here and there. The engine must give the same
//! bits natively and in WebAssembly (SPEC §10, P7), so every transcendental it uses is computed
//! here with plain f32 arithmetic (no float64, no fused multiply-add): Cody-Waite range reduction
//! followed by the minimax polynomials of the Cephes single-precision library (Moshier, public
//! domain algorithms). Accuracy is about 1-2 ulp, far inside the PyTorch parity tolerances.

// The Cephes coefficients are kept exactly as published (they round to the same f32).
#![allow(clippy::excessive_precision)]

const LOG2E: f32 = std::f32::consts::LOG2_E;
/// ln 2 split in two parts (Cephes `C1`, `C2`): `C1` has few significant bits so `k * C1` is exact.
const LN2_HI: f32 = 0.693_359_375;
const LN2_LO: f32 = -2.121_944_4e-4;
const MAX_LOG: f32 = 88.722_84;
const MIN_LOG: f32 = -103.972_08;
const SQRT_HALF: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// `y * 2^k` for any `k` in [-152, 129] with at most one rounding (in the final product).
#[inline]
fn scale2(y: f32, k: i32) -> f32 {
    #[inline]
    fn pow2(k: i32) -> f32 {
        debug_assert!((-126..=127).contains(&k));
        f32::from_bits(((k + 127) as u32) << 23)
    }
    if k > 127 {
        y * pow2(127) * pow2(k - 127)
    } else if k < -126 {
        y * pow2(-126) * pow2((k + 126).max(-126))
    } else {
        y * pow2(k)
    }
}

/// `e^x`.
#[inline]
pub fn exp(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x > MAX_LOG {
        return f32::INFINITY;
    }
    if x < MIN_LOG {
        return 0.0;
    }
    // k = round(x / ln 2), half away from zero handled by floor(t + 0.5)
    let k = (LOG2E * x + 0.5).floor();
    let r = x - k * LN2_HI - k * LN2_LO;
    let z = r * r;
    let p = ((((1.987_569_1e-4 * r + 1.398_199_9e-3) * r + 8.333_452e-3) * r + 4.166_579_6e-2) * r
        + 1.666_666_5e-1)
        * r
        + 5.000_000_1e-1;
    let y = p * z + r + 1.0;
    scale2(y, k as i32)
}

/// `(m, e)` with `x = m * 2^e`, `m` in [0.5, 1), for finite positive `x` (subnormals included).
#[inline]
fn frexp(x: f32) -> (f32, i32) {
    let mut bits = x.to_bits();
    let mut e_adj = 0;
    if (bits >> 23) & 0xff == 0 {
        // subnormal: scale up by 2^25 first
        let y = x * f32::from_bits((25 + 127) << 23);
        bits = y.to_bits();
        e_adj = -25;
    }
    let e = ((bits >> 23) & 0xff) as i32 - 126;
    let m = f32::from_bits((bits & 0x807f_ffff) | (126 << 23));
    (m, e + e_adj)
}

/// Natural logarithm. `ln(0) = -inf`, `ln(x < 0) = NaN`.
#[inline]
pub fn ln(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return x;
    }
    let (mut m, mut e) = frexp(x);
    if m < SQRT_HALF {
        e -= 1;
        m = m + m - 1.0;
    } else {
        m -= 1.0;
    }
    let z = m * m;
    let mut y = (((((((7.037_683_6e-2 * m - 1.151_461e-1) * m + 1.167_699_9e-1) * m
        - 1.242_014_1e-1)
        * m
        + 1.424_932_3e-1)
        * m
        - 1.666_805_8e-1)
        * m
        + 2.000_071_5e-1)
        * m
        - 2.499_999_4e-1)
        * m
        + 3.333_333_1e-1;
    y = y * m * z;
    let ef = e as f32;
    y += LN2_LO * ef;
    y += -0.5 * z;
    let mut r = m + y;
    r += LN2_HI * ef;
    r
}

/// Hyperbolic tangent.
#[inline]
pub fn tanh(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let z = x.abs();
    if z > 0.5 * MAX_LOG {
        return if x > 0.0 { 1.0 } else { -1.0 };
    }
    if z >= 0.625 {
        let e = exp(z + z);
        let t = 1.0 - 2.0 / (e + 1.0);
        return if x < 0.0 { -t } else { t };
    }
    if x == 0.0 {
        return x;
    }
    let s = x * x;
    ((((-5.704_988_7e-3 * s + 2.063_908_9e-2) * s - 5.373_971_6e-2) * s + 1.333_144_2e-1) * s
        - 3.333_328_2e-1)
        * s
        * x
        + x
}

const FOPI: f32 = 1.273_239_5; // 4 / pi
const DP1: f32 = 0.785_156_25;
const DP2: f32 = 2.418_756_5e-4;
const DP3: f32 = 3.774_895e-8;

/// `(x_reduced, octant)` for `|x|` (Cephes reduction by pi/4, accurate for |x| < 8192).
#[inline]
fn reduce(ax: f32) -> (f32, u32) {
    let mut j = (FOPI * ax) as u32;
    let mut y = j as f32;
    if j & 1 == 1 {
        j += 1;
        y += 1.0;
    }
    let r = ((ax - y * DP1) - y * DP2) - y * DP3;
    (r, j & 7)
}

#[inline]
fn sin_poly(x: f32) -> f32 {
    let z = x * x;
    ((-1.951_529_6e-4 * z + 8.332_161e-3) * z - 1.666_665_5e-1) * z * x + x
}

#[inline]
fn cos_poly(x: f32) -> f32 {
    let z = x * x;
    ((2.443_315_7e-5 * z - 1.388_731_6e-3) * z + 4.166_664_6e-2) * z * z - 0.5 * z + 1.0
}

/// Sine (arguments below 8192 in magnitude; RoPE angles stay under the context length).
#[inline]
pub fn sin(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    let mut neg = x < 0.0;
    let (r, mut j) = reduce(x.abs());
    if j > 3 {
        neg = !neg;
        j -= 4;
    }
    let y = if j == 1 || j == 2 {
        cos_poly(r)
    } else {
        sin_poly(r)
    };
    if neg {
        -y
    } else {
        y
    }
}

/// Cosine (arguments below 8192 in magnitude).
#[inline]
pub fn cos(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    let mut neg = false;
    let (r, mut j) = reduce(x.abs());
    if j > 3 {
        neg = !neg;
        j -= 4;
    }
    if j > 1 {
        neg = !neg;
    }
    let y = if j == 1 || j == 2 {
        sin_poly(r)
    } else {
        cos_poly(r)
    };
    if neg {
        -y
    } else {
        y
    }
}

/// `base^e` for `base > 0`, as `exp(e * ln(base))`.
#[inline]
pub fn powf(base: f32, e: f32) -> f32 {
    exp(e * ln(base))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulps(a: f32, b: f32) -> i64 {
        (a.to_bits() as i32 as i64 - b.to_bits() as i32 as i64).abs()
    }

    #[test]
    fn exp_matches_libm() {
        let mut worst = 0.0f64;
        let mut x = -100.0f32;
        while x < 88.0 {
            let got = exp(x) as f64;
            let want = (x as f64).exp();
            if want > 1e-37 {
                worst = worst.max(((got - want) / want).abs());
            }
            x += 0.0137;
        }
        assert!(worst < 3e-7, "exp worst relative error {worst}");
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(exp(-200.0), 0.0);
        assert!(exp(100.0).is_infinite());
    }

    #[test]
    fn ln_matches_libm() {
        let mut worst = 0.0f64;
        let mut x = 1e-30f32;
        while x < 1e30 {
            let got = ln(x) as f64;
            let want = (x as f64).ln();
            worst = worst.max((got - want).abs() / want.abs().max(1.0));
            x *= 1.0371;
        }
        assert!(worst < 3e-7, "ln worst error {worst}");
        assert_eq!(ln(1.0), 0.0);
        assert!(ln(0.0).is_infinite());
        assert!(ln(1e-45).is_finite());
    }

    #[test]
    fn tanh_matches_libm() {
        let mut x = -12.0f32;
        while x < 12.0 {
            let got = tanh(x) as f64;
            let want = (x as f64).tanh();
            assert!(
                (got - want).abs() <= 2e-7 * want.abs().max(1e-3),
                "tanh({x})"
            );
            x += 0.00731;
        }
    }

    #[test]
    fn sin_cos_match_libm() {
        let mut x = -300.0f32;
        while x < 300.0 {
            assert!((sin(x) as f64 - (x as f64).sin()).abs() < 3e-7, "sin({x})");
            assert!((cos(x) as f64 - (x as f64).cos()).abs() < 3e-7, "cos({x})");
            x += 0.0291;
        }
        assert!(ulps(sin(0.5), 0.5f32.sin()) <= 2);
    }
}
