//! The pebble table (SPEC §2.4) and the store state persisted in PBS1 (§8.3).

use poucet_core::ops::dq8_into;

use crate::config::{flags, Origin, Status, RING};

/// A return occasion kept as a view: the event's cue and tokens, its relief, day and origin.
#[derive(Clone, Debug, PartialEq)]
pub struct Return {
    pub day: u32,
    pub relief: f32,
    pub origin: Origin,
    pub cue: Vec<u16>,
    pub toks: Vec<u16>,
}

/// One episodic memory.
#[derive(Clone, Debug, PartialEq)]
pub struct Pebble {
    pub id: u64,
    pub created_unix: u64,
    pub day: u32,
    pub origin: Origin,
    pub status: Status,
    pub flags: u16,
    pub cue: Vec<u16>,
    pub span: Vec<u16>,
    /// `Â`, `[dim]` int8 codes.
    pub addr: Vec<i8>,
    /// `k̂`, `[L][dim]` int8 codes.
    pub keys: Vec<i8>,
    /// Signed sum of relief earned, nats.
    pub e: f32,
    pub r: u16,
    pub h: u16,
    pub r_parent: u16,
    pub hits: u32,
    pub recur: u32,
    pub succ: u16,
    pub idle: u16,
    /// Surprise at write.
    pub g: f32,
    pub supersedes: u64,
    pub last_hit_day: u32,
    pub folded_night: u32,
    pub returns: Vec<Return>,
}

impl Pebble {
    pub fn is_live(&self) -> bool {
        self.status.is_live()
    }

    pub fn has(&self, f: u16) -> bool {
        self.flags & f != 0
    }

    pub fn pinned(&self) -> bool {
        self.has(flags::PINNED)
    }

    /// Net returns `r − h`.
    pub fn net(&self) -> i32 {
        self.r as i32 - self.h as i32
    }
}

/// The store: every pebble (live and reserve), the write-gate ring and the clock bookkeeping.
#[derive(Clone, Debug)]
pub struct Store {
    pub base_sha256: [u8; 32],
    pub habit_night: u32,
    pub birth_unix: u64,
    pub day: u32,
    pub next_id: u64,
    pub ring: [f32; RING],
    pub ring_head: u16,
    pub ring_count: u16,
    /// All pebbles, sorted by id.
    pub pebbles: Vec<Pebble>,
    /// Dequantised addresses of the live pebbles, `[n_live][dim]` (cache).
    live_addr: Vec<f32>,
    /// Indices into `pebbles` of the live pebbles, in id order (cache).
    live_idx: Vec<usize>,
    dirty: bool,
    dim: usize,
}

impl Store {
    pub fn new(base_sha256: [u8; 32], dim: usize) -> Self {
        Store {
            base_sha256,
            habit_night: 0,
            birth_unix: 0,
            day: 0,
            next_id: 1,
            ring: [0.0; RING],
            ring_head: 0,
            ring_count: 0,
            pebbles: Vec::new(),
            live_addr: Vec::new(),
            live_idx: Vec::new(),
            dirty: true,
            dim,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Mark the live caches stale (after any change of status or of the pebble list).
    pub fn touch(&mut self) {
        self.dirty = true;
    }

    pub fn index_of(&self, id: u64) -> Option<usize> {
        self.pebbles.binary_search_by_key(&id, |p| p.id).ok()
    }

    pub fn get(&self, id: u64) -> Option<&Pebble> {
        self.index_of(id).map(|i| &self.pebbles[i])
    }

    pub fn get_mut(&mut self, id: u64) -> Option<&mut Pebble> {
        self.dirty = true;
        self.index_of(id).map(|i| &mut self.pebbles[i])
    }

    /// Append a pebble with the next id; returns the id.
    pub fn push(&mut self, mut p: Pebble) -> u64 {
        p.id = self.next_id;
        self.next_id += 1;
        let id = p.id;
        self.pebbles.push(p);
        self.dirty = true;
        id
    }

    /// Delete a pebble. Returns it if it existed.
    pub fn remove(&mut self, id: u64) -> Option<Pebble> {
        let i = self.index_of(id)?;
        self.dirty = true;
        Some(self.pebbles.remove(i))
    }

    pub fn n_live(&self) -> usize {
        self.pebbles.iter().filter(|p| p.is_live()).count()
    }

    pub fn n_reserve(&self) -> usize {
        self.pebbles.len() - self.n_live()
    }

    fn refresh(&mut self) {
        if !self.dirty {
            return;
        }
        let dim = self.dim;
        self.live_idx.clear();
        self.live_addr.clear();
        for (i, p) in self.pebbles.iter().enumerate() {
            if p.is_live() {
                self.live_idx.push(i);
                let at = self.live_addr.len();
                self.live_addr.resize(at + dim, 0.0);
                dq8_into(&p.addr, &mut self.live_addr[at..at + dim]);
            }
        }
        self.dirty = false;
    }

    /// The live pebbles' indices and dequantised address matrix.
    pub fn live(&mut self) -> (&[usize], &[f32]) {
        self.refresh();
        (&self.live_idx, &self.live_addr)
    }

    /// Push a surprise value into the write-gate ring.
    pub fn ring_push(&mut self, g: f32) {
        self.ring[self.ring_head as usize] = g;
        self.ring_head = ((self.ring_head as usize + 1) % RING) as u16;
        if (self.ring_count as usize) < RING {
            self.ring_count += 1;
        }
    }

    /// Fill an empty ring with prior surprise values, in order (the start of a visit on a fresh
    /// store, issue #33). Returns `false`, and changes nothing, when the ring already holds values.
    pub fn seed_ring(&mut self, prior: &[f32]) -> bool {
        if self.ring_count > 0 || prior.is_empty() {
            return false;
        }
        for &g in prior {
            self.ring_push(g);
        }
        true
    }

    /// The write threshold `Q`: sort the valid ring entries ascending and take index
    /// `floor(p·(n−1))`. `None` while the ring is empty.
    pub fn ring_percentile(&self, p: f32) -> Option<f32> {
        let n = self.ring_count as usize;
        if n == 0 {
            return None;
        }
        // valid entries are ring[0..n] until the ring wraps, then all of them
        let mut v: Vec<f32> = self.ring[..n].to_vec();
        v.sort_by(f32::total_cmp);
        let idx = (p * (n - 1) as f32).floor() as usize;
        Some(v[idx.min(n - 1)])
    }
}

/// Bigram set of a token sequence.
pub fn bigrams(t: &[u16]) -> Vec<(u16, u16)> {
    let mut b: Vec<(u16, u16)> = t.windows(2).map(|w| (w[0], w[1])).collect();
    b.sort_unstable();
    b.dedup();
    b
}

/// Jaccard similarity of two bigram sets (`|A∩B| / |A∪B|`, 0 when both are empty).
pub fn jaccard(a: &[(u16, u16)], b: &[(u16, u16)]) -> f32 {
    let (mut i, mut j, mut inter) = (0, 0, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                inter += 1;
                i += 1;
                j += 1;
            }
        }
    }
    let union = a.len() + b.len() - inter;
    if union == 0 {
        0.0
    } else {
        inter as f32 / union as f32
    }
}

/// An event is distinct for a pebble when its bigram Jaccard with the pebble's span and with every
/// stored return's tokens is below `j_max`.
pub fn is_distinct(event: &[(u16, u16)], p: &Pebble, j_max: f32) -> bool {
    if jaccard(event, &bigrams(&p.span)) >= j_max {
        return false;
    }
    p.returns
        .iter()
        .all(|r| jaccard(event, &bigrams(&r.toks)) < j_max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jaccard_of_bigrams() {
        let a = bigrams(&[1, 2, 3, 4]);
        let b = bigrams(&[2, 3, 4, 5]);
        assert!((jaccard(&a, &b) - 0.5).abs() < 1e-7);
        assert_eq!(jaccard(&a, &a), 1.0);
        assert_eq!(jaccard(&bigrams(&[1]), &bigrams(&[1])), 0.0);
    }

    #[test]
    fn ring_percentile_rule() {
        let mut s = Store::new([0; 32], 4);
        assert_eq!(s.ring_percentile(0.5), None);
        for g in [5.0, 1.0, 3.0, 2.0, 4.0] {
            s.ring_push(g);
        }
        // sorted 1 2 3 4 5, floor(0.5 * 4) = 2
        assert_eq!(s.ring_percentile(0.5), Some(3.0));
        assert_eq!(s.ring_percentile(0.9), Some(4.0));
        assert_eq!(s.ring_percentile(1.0), Some(5.0));
        for i in 0..600 {
            s.ring_push(i as f32);
        }
        assert_eq!(s.ring_count as usize, RING);
        assert_eq!(s.ring_percentile(0.0), Some(88.0));
    }

    #[test]
    fn seed_ring_only_when_empty() {
        let mut s = Store::new([0; 32], 4);
        assert!(!s.seed_ring(&[]));
        assert!(s.seed_ring(&[3.0, 1.0, 2.0]));
        assert_eq!(s.ring_count, 3);
        assert_eq!(s.ring_percentile(0.5), Some(2.0));
        assert!(!s.seed_ring(&[9.0]));
        assert_eq!(s.ring_count, 3);
        s.ring_push(4.0);
        assert_eq!(&s.ring[..4], &[3.0, 1.0, 2.0, 4.0]);
    }
}
