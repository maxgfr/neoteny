//! Element-wise and normalisation operators, defined exactly as in SPEC §2.2–2.3 and §9.3.

use crate::kernels::{dot, sum};
use crate::math;

/// `silu(x) = x / (1 + exp(−x))` (PyTorch `F.silu`), with the engine's deterministic `exp`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + math::exp(-x))
}

/// The llama SwiGLU product in place: `gate[i] = silu(gate[i]) · up[i]`, i.e. the input of
/// `down` in `down(silu(gate(x)) ⊙ up(x))`.
pub fn swiglu_inplace(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len(), "swiglu operands differ in length");
    for (g, &u) in gate.iter_mut().zip(up) {
        *g = silu(*g) * u;
    }
}

/// `RMSNorm(x) = g ⊙ x / sqrt(mean(x²) + eps)`, computed as `(x_i · inv) · g_i` with
/// `inv = 1 / sqrt(dot(x, x) / d + eps)`.
pub fn rms_norm(x: &[f32], g: &[f32], eps: f32, out: &mut [f32]) {
    let d = x.len();
    let ms = dot(x, x) / d as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    for ((o, &v), &w) in out.iter_mut().zip(x).zip(g) {
        *o = (v * inv) * w;
    }
}

/// Row-wise [`rms_norm`] over `[rows][d]`.
pub fn rms_norm_rows(x: &[f32], d: usize, g: &[f32], eps: f32, out: &mut [f32]) {
    for (xr, or) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        rms_norm(xr, g, eps, or);
    }
}

/// Softmax in place: subtract the maximum, exponentiate, sum in index order, divide.
pub fn softmax(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut m = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > m {
            m = v;
        }
    }
    for v in x.iter_mut() {
        *v = math::exp(*v - m);
    }
    let s = sum(x);
    for v in x.iter_mut() {
        *v /= s;
    }
}

/// `unit(x) = x / max(‖x‖₂, 1e-6)` in place, with `‖x‖₂ = sqrt(dot(x, x))`.
pub fn unit(x: &mut [f32]) {
    let n = dot(x, x).sqrt().max(1e-6);
    for v in x {
        *v /= n;
    }
}

/// `q8(x) = clamp(floor(127·x + 0.5), −127, 127)`, the stored int8 code (the value is `q / 127`).
#[inline]
pub fn q8(x: f32) -> i8 {
    (127.0 * x + 0.5).floor().clamp(-127.0, 127.0) as i8
}

/// The float value of a q8 code: `q / 127`.
#[inline]
pub fn dq8(q: i8) -> f32 {
    q as f32 / 127.0
}

/// Quantise a vector to q8 codes.
pub fn q8_vec(x: &[f32]) -> Vec<i8> {
    x.iter().map(|&v| q8(v)).collect()
}

/// Dequantise q8 codes into `out`.
pub fn dq8_into(q: &[i8], out: &mut [f32]) {
    for (o, &c) in out.iter_mut().zip(q) {
        *o = dq8(c);
    }
}

/// Index of the largest value (lowest index on ties). `None` for an empty slice.
pub fn argmax(x: &[f32]) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (i, &v) in x.iter().enumerate() {
        match best {
            Some((_, b)) if v <= b => {}
            _ => best = Some((i, v)),
        }
    }
    best.map(|(i, _)| i)
}

/// Rotary position embedding tables (half-split / GPT-NeoX convention).
///
/// For a head vector `h` of size `hd` and `i < hd/2`, the pair `(h[i], h[i + hd/2])` is rotated by
/// `θ = pos · inv_freq[i]`, `inv_freq[i] = 1 / base^(2i / hd)`:
/// `h'[i] = h[i]·cos θ − h[i+hd/2]·sin θ`, `h'[i+hd/2] = h[i+hd/2]·cos θ + h[i]·sin θ`.
#[derive(Clone, Debug)]
pub struct Rope {
    pub head_dim: usize,
    pub max_pos: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Rope {
    pub fn new(head_dim: usize, max_pos: usize, base: f32) -> Self {
        assert!(head_dim.is_multiple_of(2), "RoPE needs an even head size");
        let half = head_dim / 2;
        let inv: Vec<f32> = (0..half)
            .map(|i| 1.0 / math::powf(base, (2 * i) as f32 / head_dim as f32))
            .collect();
        let mut cos = vec![0.0; max_pos * half];
        let mut sin = vec![0.0; max_pos * half];
        for p in 0..max_pos {
            for i in 0..half {
                let th = p as f32 * inv[i];
                cos[p * half + i] = math::cos(th);
                sin[p * half + i] = math::sin(th);
            }
        }
        Rope {
            head_dim,
            max_pos,
            cos,
            sin,
        }
    }

    /// Rotate every head of `x` (`[heads][head_dim]`) for position `pos`.
    pub fn apply(&self, x: &mut [f32], pos: usize) {
        let half = self.head_dim / 2;
        let c = &self.cos[pos * half..(pos + 1) * half];
        let s = &self.sin[pos * half..(pos + 1) * half];
        for h in x.chunks_exact_mut(self.head_dim) {
            let (a, b) = h.split_at_mut(half);
            for i in 0..half {
                let (x1, x2) = (a[i], b[i]);
                a[i] = x1 * c[i] - x2 * s[i];
                b[i] = x2 * c[i] + x1 * s[i];
            }
        }
    }
}

/// The keys and values of one layer for the positions of the current context.
#[derive(Clone, Debug)]
pub struct KvCache {
    pub d: usize,
    pub cap: usize,
    pub len: usize,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

impl KvCache {
    pub fn new(d: usize, cap: usize) -> Self {
        KvCache {
            d,
            cap,
            len: 0,
            k: vec![0.0; d * cap],
            v: vec![0.0; d * cap],
        }
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }
}

/// Causal multi-head attention of the query rows `q` (`[n][d]`, positions `p0..p0+n`, already
/// rotated) over the cache (which already holds those positions). Scores are
/// `dot(q_h, k_h) · (1/sqrt(hd))`, softmax with max subtraction, and the output is the
/// probability-weighted sum of value rows in position order.
pub fn attend(
    q: &[f32],
    n: usize,
    p0: usize,
    cache: &KvCache,
    heads: usize,
    out: &mut [f32],
    scores: &mut Vec<f32>,
) {
    let d = cache.d;
    let hd = d / heads;
    let scale = 1.0 / (hd as f32).sqrt();
    for r in 0..n {
        let pos = p0 + r;
        let len = pos + 1;
        debug_assert!(len <= cache.len);
        let orow = &mut out[r * d..(r + 1) * d];
        orow.fill(0.0);
        for h in 0..heads {
            let qh = &q[r * d + h * hd..r * d + (h + 1) * hd];
            scores.clear();
            for u in 0..len {
                let kh = &cache.k[u * d + h * hd..u * d + (h + 1) * hd];
                scores.push(dot(qh, kh) * scale);
            }
            softmax(scores);
            let oh = &mut orow[h * hd..(h + 1) * hd];
            for (u, &p) in scores.iter().enumerate() {
                let vh = &cache.v[u * d + h * hd..u * d + (h + 1) * hd];
                for (o, &v) in oh.iter_mut().zip(vh) {
                    *o += p * v;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silu_matches_formula_in_f64() {
        let mut x = -20.0f32;
        while x < 20.0 {
            let xd = x as f64;
            let want = xd / (1.0 + (-xd).exp());
            assert!(
                (silu(x) as f64 - want).abs() < 1e-6 * want.abs().max(1.0),
                "{x}"
            );
            x += 0.013;
        }
        // saturation: exp overflows to +inf below −88.7, giving −0 rather than NaN
        assert_eq!(silu(-200.0), 0.0);
        assert_eq!(silu(200.0), 200.0);
        assert_eq!(silu(0.0), 0.0);
    }

    #[test]
    fn swiglu_is_silu_gate_times_up() {
        let mut g = vec![-2.0f32, -0.5, 0.0, 0.7, 3.0];
        let u = vec![1.5f32, -2.0, 4.0, 0.25, -1.0];
        let want: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
        swiglu_inplace(&mut g, &u);
        assert_eq!(g, want);
    }

    #[test]
    fn softmax_sums_to_one_and_survives_large_inputs() {
        let mut v = vec![1000.0, 1001.0, 999.0, -1e30];
        softmax(&mut v);
        assert!((v.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(v[3], 0.0);
        assert!(v[1] > v[0] && v[0] > v[2]);
    }

    #[test]
    fn q8_rounds_half_up_and_clamps() {
        assert_eq!(q8(1.0), 127);
        assert_eq!(q8(-1.0), -127);
        assert_eq!(q8(2.0), 127);
        assert_eq!(q8(0.5 / 127.0), 1);
        assert_eq!(q8(-0.5 / 127.0), 0);
        assert_eq!(dq8(127), 1.0);
    }

    #[test]
    fn rope_keeps_norms_and_is_identity_at_zero() {
        let r = Rope::new(8, 16, 10000.0);
        let mut x: Vec<f32> = (0..16).map(|i| i as f32 * 0.1 - 0.7).collect();
        let x0 = x.clone();
        r.apply(&mut x, 0);
        assert_eq!(x, x0);
        r.apply(&mut x, 9);
        let n0: f32 = x0.iter().map(|v| v * v).sum();
        let n1: f32 = x.iter().map(|v| v * v).sum();
        assert!((n0 - n1).abs() < 1e-4);
    }

    #[test]
    fn unit_has_norm_one() {
        let mut x = vec![3.0, 4.0];
        unit(&mut x);
        assert_eq!(x, vec![0.6, 0.8]);
        let mut z = vec![0.0; 3];
        unit(&mut z);
        assert_eq!(z, vec![0.0; 3]);
    }
}
