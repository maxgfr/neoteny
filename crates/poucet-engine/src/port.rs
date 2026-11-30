//! The port (SPEC §2.3): addresses, queries, pebble keys, and the sentinel mixture in
//! probability space with its exact leave-one-out counterfactuals.

use poucet_core::kernels::{dot, matmul};
use poucet_core::math;
use poucet_core::ops::{dq8_into, q8_vec, softmax, unit};

/// Port projections. Matrices are `[address_dim][d]`.
#[derive(Clone, Debug)]
pub struct PortWeights {
    pub norm: Vec<f32>,
    /// `W_a`, `b_a`
    pub addr_w: Vec<f32>,
    pub addr_b: Vec<f32>,
    /// `W_q`, `U_q`, `b_q`
    pub q_w: Vec<f32>,
    pub qc_w: Vec<f32>,
    pub q_b: Vec<f32>,
    /// `W_k`, `U_k`, `b_k`
    pub k_w: Vec<f32>,
    pub kc_w: Vec<f32>,
    pub k_b: Vec<f32>,
}

/// Smallest probability fed to `ln` (keeps `log p` finite when a probability underflows).
pub const P_FLOOR: f32 = f32::MIN_POSITIVE;

/// `ln(max(p, P_FLOOR))`.
#[inline]
pub fn log_p(p: f32) -> f32 {
    math::ln(p.max(P_FLOOR))
}

impl PortWeights {
    pub fn dim(&self) -> usize {
        self.addr_b.len()
    }

    pub fn d(&self) -> usize {
        self.norm.len()
    }

    pub fn n_params(&self) -> usize {
        self.norm.len()
            + self.addr_w.len()
            + self.addr_b.len()
            + self.q_w.len()
            + self.qc_w.len()
            + self.q_b.len()
            + self.k_w.len()
            + self.kc_w.len()
            + self.k_b.len()
    }

    /// `unit(W x + b)`.
    fn proj1(&self, w: &[f32], b: &[f32], x: &[f32], out: &mut [f32]) {
        let (a, d) = (self.dim(), self.d());
        matmul(x, 1, d, w, a, out);
        for (o, &bi) in out.iter_mut().zip(b) {
            *o += bi;
        }
        unit(out);
    }

    /// `unit((W x + U y) + b)`.
    fn proj2(&self, w: &[f32], u: &[f32], b: &[f32], x: &[f32], y: &[f32], out: &mut [f32]) {
        let (a, d) = (self.dim(), self.d());
        let mut tmp = vec![0.0f32; a];
        matmul(x, 1, d, w, a, out);
        matmul(y, 1, d, u, a, &mut tmp);
        for ((o, &t), &bi) in out.iter_mut().zip(&tmp).zip(b) {
            *o = (*o + t) + bi;
        }
        unit(out);
    }

    /// Address query `a_t = unit(W_a c_t + b_a)` (also a pebble address from `ρ̄`).
    pub fn address(&self, c: &[f32], out: &mut [f32]) {
        self.proj1(&self.addr_w, &self.addr_b, c, out);
    }

    /// Fine query `q_t = unit(W_q ρ_t + U_q c_t + b_q)`.
    pub fn query(&self, rho: &[f32], c: &[f32], out: &mut [f32]) {
        self.proj2(&self.q_w, &self.qc_w, &self.q_b, rho, c, out);
    }

    /// Key `k_{i,j} = unit(W_k ρ_{i,j−1} + U_k ρ̄_i + b_k)`.
    pub fn key(&self, rho_prev: &[f32], rho_bar: &[f32], out: &mut [f32]) {
        self.proj2(&self.k_w, &self.kc_w, &self.k_b, rho_prev, rho_bar, out);
    }

    /// Quantised address and keys of a span from the reader states `ρ_{i,0..=L}` (`[L+1][d]`,
    /// row 0 is the state of the last token before the span). Returns `(Â, k̂)` with `k̂` as
    /// `[L][dim]`.
    pub fn pebble_keys(&self, rhos: &[f32], len: usize) -> (Vec<i8>, Vec<i8>) {
        let (a, d) = (self.dim(), self.d());
        assert!(len >= 1 && rhos.len() >= (len + 1) * d);
        let mut bar = vec![0.0f32; d];
        for j in 1..=len {
            for (b, &r) in bar.iter_mut().zip(&rhos[j * d..(j + 1) * d]) {
                *b += r;
            }
        }
        for b in bar.iter_mut() {
            *b /= len as f32;
        }
        let mut addr = vec![0.0f32; a];
        self.address(&bar, &mut addr);
        // k_j = unit((W_k ρ_{j−1} + U_k ρ̄) + b_k): U_k ρ̄ once, W_k ρ for all j in one product
        // (every output has the order of a single dot product, so this equals `key` per j)
        let mut uk = vec![0.0f32; a];
        matmul(&bar, 1, d, &self.kc_w, a, &mut uk);
        let mut wk = vec![0.0f32; len * a];
        matmul(&rhos[..len * d], len, d, &self.k_w, a, &mut wk);
        let mut keys = Vec::with_capacity(len * a);
        for k in wk.chunks_exact_mut(a) {
            for ((o, &t), &bi) in k.iter_mut().zip(&uk).zip(&self.k_b) {
                *o = (*o + t) + bi;
            }
            unit(k);
            keys.extend(q8_vec(k));
        }
        (q8_vec(&addr), keys)
    }
}

/// One pebble taking part in a read at one position.
#[derive(Clone, Debug)]
pub struct ReadItem<'a> {
    pub id: u64,
    /// `a_tᵀÂ_i`.
    pub addr_score: f32,
    pub span: &'a [u16],
    /// `k̂_i`, `[L][dim]` int8 codes.
    pub keys: &'a [i8],
}

/// The scores of one read: `s_{i,j} = q_tᵀk̂_{i,j} / τ + λ·a_tᵀÂ_i`, entries in read-set order
/// then `j` order.
#[derive(Clone, Debug, Default)]
pub struct Scores {
    /// `(item index, token, score)`
    pub entries: Vec<(usize, u32, f32)>,
    pub n_items: usize,
}

impl Scores {
    pub fn compute(q: &[f32], items: &[ReadItem<'_>], tau: f32, lambda: f32) -> Self {
        let dim = q.len();
        let mut entries = Vec::new();
        let mut kf = vec![0.0f32; dim];
        for (ii, it) in items.iter().enumerate() {
            for (j, &tok) in it.span.iter().enumerate() {
                dq8_into(&it.keys[j * dim..(j + 1) * dim], &mut kf);
                let s = dot(q, &kf) / tau + lambda * it.addr_score;
                entries.push((ii, tok as u32, s));
            }
        }
        Scores {
            entries,
            n_items: items.len(),
        }
    }
}

/// The mixture at one position, with or without one item.
#[derive(Clone, Debug, Default)]
pub struct Mix {
    /// `α_0`.
    pub alpha0: f32,
    /// `α` of every entry of [`Scores::entries`] (0 for an excluded item's entries).
    pub alpha: Vec<f32>,
    /// `m_t = 1 − α_0`.
    pub mass: f32,
}

impl Mix {
    /// `α = softmax over {0} ∪ {(i,j)}` with `s_0 = b_0`, leaving out the entries of item
    /// `exclude`. The softmax runs over the sentinel first, then the kept entries in order.
    pub fn compute(sc: &Scores, b0: f32, exclude: Option<usize>) -> Self {
        let mut v = Vec::with_capacity(sc.entries.len() + 1);
        v.push(b0);
        for &(ii, _, s) in &sc.entries {
            if Some(ii) != exclude {
                v.push(s);
            }
        }
        softmax(&mut v);
        let alpha0 = v[0];
        let mut alpha = Vec::with_capacity(sc.entries.len());
        let mut it = v[1..].iter();
        for &(ii, _, _) in &sc.entries {
            if Some(ii) == exclude {
                alpha.push(0.0);
            } else {
                alpha.push(*it.next().unwrap());
            }
        }
        Mix {
            alpha0,
            alpha,
            mass: 1.0 - alpha0,
        }
    }

    /// `p^o(v) = α_0·p^c(v) + Σ_{z_{i,j} = v} α_{i,j}` (entries added in order).
    pub fn prob(&self, sc: &Scores, pc_v: f32, v: u32) -> f32 {
        let mut p = self.alpha0 * pc_v;
        for (&(_, tok, _), &a) in sc.entries.iter().zip(&self.alpha) {
            if tok == v {
                p += a;
            }
        }
        p
    }

    /// Mass held by each item: `Σ_j α_{i,j}`.
    pub fn item_mass(&self, sc: &Scores) -> Vec<f32> {
        let mut m = vec![0.0f32; sc.n_items];
        for (&(ii, _, _), &a) in sc.entries.iter().zip(&self.alpha) {
            m[ii] += a;
        }
        m
    }

    /// The full open-book distribution into `out` (`pc` is `p^c`).
    pub fn distribution(&self, sc: &Scores, pc: &[f32], out: &mut Vec<f32>) {
        out.clear();
        out.extend(pc.iter().map(|&p| self.alpha0 * p));
        for (&(_, tok, _), &a) in sc.entries.iter().zip(&self.alpha) {
            out[tok as usize] += a;
        }
    }

    /// `argmax_v p^o(v)` (lowest id on ties) without building the distribution: the best token
    /// is either the argmax of `p^c` or a token of the entries.
    pub fn argmax(&self, sc: &Scores, pc: &[f32], pc_argmax: u32) -> u32 {
        let mut best = (pc_argmax, self.prob(sc, pc[pc_argmax as usize], pc_argmax));
        for &(_, tok, _) in &sc.entries {
            let p = self.prob(sc, pc[tok as usize], tok);
            if p > best.1 || (p == best.1 && tok < best.0) {
                best = (tok, p);
            }
        }
        best.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn items() -> (Vec<Vec<u16>>, Vec<Vec<i8>>) {
        let spans = vec![vec![3u16, 5, 7], vec![5u16, 9]];
        let mut s = 1u64;
        let mut r = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % 255) as i32 - 127
        };
        let keys = spans
            .iter()
            .map(|sp| (0..sp.len() * 8).map(|_| r() as i8).collect())
            .collect();
        (spans, keys)
    }

    #[test]
    fn mixture_sums_to_one_and_loo_is_recomputation() {
        let (spans, keys) = items();
        let its: Vec<ReadItem> = spans
            .iter()
            .zip(&keys)
            .enumerate()
            .map(|(i, (s, k))| ReadItem {
                id: i as u64 + 1,
                addr_score: 0.3 + 0.1 * i as f32,
                span: s,
                keys: k,
            })
            .collect();
        let mut q = vec![0.2f32, -0.1, 0.5, 0.3, -0.4, 0.1, 0.2, 0.6];
        unit(&mut q);
        let sc = Scores::compute(&q, &its, 0.1, 5.0);
        let pc: Vec<f32> = {
            let mut v: Vec<f32> = (0..12).map(|i| (i as f32 * 0.37).sin()).collect();
            softmax(&mut v);
            v
        };
        let mix = Mix::compute(&sc, 2.0, None);
        let mut dist = Vec::new();
        mix.distribution(&sc, &pc, &mut dist);
        let total: f32 = dist.iter().sum();
        assert!((total - 1.0).abs() < 1e-6, "sum {total}");
        for v in 0..12u32 {
            assert!((dist[v as usize] - mix.prob(&sc, pc[v as usize], v)).abs() < 1e-7);
        }
        // leave-one-out of item 0 equals a read with item 1 alone
        let loo = Mix::compute(&sc, 2.0, Some(0));
        let alone = Scores::compute(&q, &its[1..], 0.1, 5.0);
        let mix1 = Mix::compute(&alone, 2.0, None);
        for v in 0..12u32 {
            let a = loo.prob(&sc, pc[v as usize], v);
            let b = mix1.prob(&alone, pc[v as usize], v);
            assert_eq!(a.to_bits(), b.to_bits(), "token {v}");
        }
        let m = mix.item_mass(&sc);
        assert!(((m[0] + m[1]) - mix.mass).abs() < 1e-6);
        let am = mix.argmax(&sc, &pc, poucet_core::ops::argmax(&pc).unwrap() as u32);
        let full = poucet_core::ops::argmax(&dist).unwrap() as u32;
        assert_eq!(am, full);
    }
}

#[cfg(test)]
mod key_tests {
    use super::*;

    #[test]
    fn batched_keys_equal_one_key_at_a_time() {
        let (a, d, len) = (8usize, 16usize, 5usize);
        let mut s = 3u64;
        let mut r = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
                })
                .collect()
        };
        let p = PortWeights {
            norm: vec![1.0; d],
            addr_w: r(a * d),
            addr_b: r(a),
            q_w: r(a * d),
            qc_w: r(a * d),
            q_b: r(a),
            k_w: r(a * d),
            kc_w: r(a * d),
            k_b: r(a),
        };
        let rhos = r((len + 1) * d);
        let (_, keys) = p.pebble_keys(&rhos, len);
        let mut bar = vec![0.0f32; d];
        for j in 1..=len {
            for (b, &v) in bar.iter_mut().zip(&rhos[j * d..(j + 1) * d]) {
                *b += v;
            }
        }
        for b in bar.iter_mut() {
            *b /= len as f32;
        }
        let mut k = vec![0.0f32; a];
        for j in 1..=len {
            p.key(&rhos[(j - 1) * d..j * d], &bar, &mut k);
            assert_eq!(&keys[(j - 1) * a..j * a], &q8_vec(&k)[..]);
        }
    }
}
