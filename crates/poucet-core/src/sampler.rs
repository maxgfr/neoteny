//! Seeded random numbers and token sampling.

use crate::math;
use crate::ops::argmax;

/// xorshift64* generator: tiny, seedable, identical on every target.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        // splitmix64 of the seed so that small seeds give unrelated streams; never zero
        let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        Rng(if z == 0 { 1 } else { z })
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform in [0, 1) with 24 bits.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Standard normal (Box-Muller on the deterministic math functions).
    pub fn normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f32::consts::PI * u2)
    }

    /// Uniform integer in `0..n`.
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n.max(1)
    }
}

/// Draw an index from a probability vector (cumulative sum in index order). Falls back to the
/// last index with positive mass when rounding leaves the draw past the total.
pub fn sample(probs: &[f32], rng: &mut Rng) -> usize {
    let u = rng.next_f32();
    let mut c = 0.0f32;
    let mut last = 0;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last = i;
        }
        c += p;
        if u < c {
            return i;
        }
    }
    last
}

/// Sample from `probs` raised to `1/temperature` and renormalised; `temperature <= 0` is greedy
/// (argmax, lowest id on ties). `scratch` receives the tempered distribution.
pub fn sample_tempered(
    probs: &[f32],
    temperature: f32,
    rng: &mut Rng,
    scratch: &mut Vec<f32>,
) -> usize {
    if temperature <= 0.0 {
        return argmax(probs).unwrap_or(0);
    }
    scratch.clear();
    if temperature == 1.0 {
        scratch.extend_from_slice(probs);
    } else {
        let inv = 1.0 / temperature;
        scratch.extend(probs.iter().map(|&p| {
            if p > 0.0 {
                math::exp(inv * math::ln(p))
            } else {
                0.0
            }
        }));
        let s = crate::kernels::sum(scratch);
        for v in scratch.iter_mut() {
            *v /= s;
        }
    }
    sample(scratch, rng)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_is_deterministic_and_greedy_is_argmax() {
        let mut a = Rng::new(3);
        let mut b = Rng::new(3);
        assert_eq!(a.next_u64(), b.next_u64());
        let p = [0.1, 0.6, 0.3];
        let mut s = Vec::new();
        assert_eq!(sample_tempered(&p, 0.0, &mut a, &mut s), 1);
        let mut counts = [0; 3];
        for _ in 0..3000 {
            counts[sample_tempered(&p, 1.0, &mut a, &mut s)] += 1;
        }
        assert!(counts[1] > 1500 && counts[0] > 150);
    }
}
