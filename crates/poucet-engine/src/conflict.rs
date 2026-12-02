//! Candidate selection and the conflict rule (SPEC §2.3 `cand_t`, `R_t = resolve(cand_t)`, §2.5
//! step 3).

use poucet_core::kernels::{dot, matmul};
use poucet_core::ops::dq8_into;

use crate::config::Gates;
use crate::store::{Pebble, Store};

/// A candidate: index into `Store::pebbles` and its address score `a_tᵀÂ_i`.
pub type Cand = (usize, f32);

/// The `k` live pebbles with the highest address score, kept only if the score is at least
/// `tau_open`, sorted by (score descending, id ascending). `buf` is scratch.
pub fn select(
    store: &mut Store,
    a: &[f32],
    k: usize,
    tau_open: f32,
    buf: &mut Vec<f32>,
) -> Vec<Cand> {
    let dim = store.dim();
    let (idx, addr) = store.live();
    let n = idx.len();
    if n == 0 {
        return Vec::new();
    }
    buf.resize(n, 0.0);
    matmul(a, 1, dim, addr, n, buf);
    let idx = idx.to_vec();
    top_k(&idx, buf, k, tau_open)
}

/// The candidates of a read set chosen outside the engine (the demo's address by meaning, issue
/// #38): the live pebbles among `ids`, at most `k`, sorted by (address score descending, id
/// ascending), with no `tau_open`. Ids that are not live are ignored. `buf` is scratch.
pub fn select_among(
    store: &mut Store,
    a: &[f32],
    k: usize,
    ids: &[u64],
    buf: &mut Vec<f32>,
) -> Vec<Cand> {
    let dim = store.dim();
    let (idx, addr) = store.live();
    let n = idx.len();
    if n == 0 || ids.is_empty() {
        return Vec::new();
    }
    buf.resize(n, 0.0);
    matmul(a, 1, dim, addr, n, buf);
    let idx = idx.to_vec();
    let (mut sel, mut sc) = (Vec::new(), Vec::new());
    for (j, &i) in idx.iter().enumerate() {
        if ids.contains(&store.pebbles[i].id) {
            sel.push(i);
            sc.push(buf[j]);
        }
    }
    top_k(&sel, &sc, k, f32::NEG_INFINITY)
}

/// Top-`k` of address scores `scores[j]` of the live pebbles `idx[j]` (in id order), kept only if
/// at least `tau_open`, sorted by (score descending, id ascending).
pub fn top_k(idx: &[usize], scores: &[f32], k: usize, tau_open: f32) -> Vec<Cand> {
    let mut top: Vec<Cand> = Vec::with_capacity(k + 1);
    // live indices are in id order, so on equal scores the earlier entry has the lower id
    for (j, &s) in scores.iter().enumerate() {
        if s < tau_open || s.is_nan() {
            continue;
        }
        if top.len() == k && s <= top[k - 1].1 {
            continue;
        }
        let pos = top.iter().position(|&(_, t)| s > t).unwrap_or(top.len());
        top.insert(pos, (idx[j], s));
        top.truncate(k);
    }
    top
}

/// Address cosine of two pebbles: the dot product of their dequantised addresses.
pub fn addr_cos(a: &Pebble, b: &Pebble) -> f32 {
    let dim = a.addr.len();
    let mut x = vec![0.0f32; dim];
    let mut y = vec![0.0f32; dim];
    dq8_into(&a.addr, &mut x);
    dq8_into(&b.addr, &mut y);
    dot(&x, &y)
}

/// Two live pebbles conflict when their address cosine is at least `tau_same` and their spans
/// differ.
pub fn conflicts(a: &Pebble, b: &Pebble, tau_same: f32) -> bool {
    a.span != b.span && addr_cos(a, b) >= tau_same
}

/// `true` when `a` beats `b`: a pebble with net returns `r − h ≥ R` beats one without; otherwise
/// the later date wins (creation time, then id).
pub fn beats(a: &Pebble, b: &Pebble, returns_required: u32) -> bool {
    let key = |p: &Pebble| (p.net() >= returns_required as i32, p.created_unix, p.id);
    key(a) > key(b)
}

/// The shadow read of a conflict set at one position: its most recent loser, read in place of
/// the winner.
#[derive(Clone, Debug, PartialEq)]
pub struct Shadow {
    pub loser: usize,
    pub loser_score: f32,
    pub winner: usize,
    /// Slot of the winner in the resolved read set.
    pub winner_slot: usize,
}

/// `R_t = resolve(cand_t)`: within each conflict set only the winner is read. Returns the read
/// set (candidate order kept) and one shadow per conflict set.
pub fn resolve(store: &Store, gates: &Gates, cand: &[Cand]) -> (Vec<Cand>, Vec<Shadow>) {
    if !gates.conflict_enabled || cand.len() < 2 {
        return (cand.to_vec(), Vec::new());
    }
    let n = cand.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for i in 0..n {
        for j in i + 1..n {
            let (a, b) = (&store.pebbles[cand[i].0], &store.pebbles[cand[j].0]);
            if conflicts(a, b, gates.tau_same) {
                let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                if ri != rj {
                    parent[ri.max(rj)] = ri.min(rj);
                }
            }
        }
    }
    let roots: Vec<usize> = (0..n).map(|i| find(&mut parent, i)).collect();
    let mut losers = vec![false; n];
    let mut sets: Vec<(usize, usize)> = Vec::new(); // (winner, most recent loser) as cand slots
    for root in 0..n {
        let members: Vec<usize> = (0..n).filter(|&i| roots[i] == root).collect();
        if members.len() < 2 {
            continue;
        }
        let p = |i: usize| &store.pebbles[cand[i].0];
        let mut w = members[0];
        for &m in &members[1..] {
            if beats(p(m), p(w), gates.returns_required) {
                w = m;
            }
        }
        let mut recent: Option<usize> = None;
        for &m in &members {
            if m == w {
                continue;
            }
            losers[m] = true;
            let later = |a: &Pebble, b: &Pebble| (a.created_unix, a.id) > (b.created_unix, b.id);
            if recent.is_none_or(|r| later(p(m), p(r))) {
                recent = Some(m);
            }
        }
        sets.push((w, recent.unwrap()));
    }
    let read: Vec<Cand> = (0..n).filter(|&i| !losers[i]).map(|i| cand[i]).collect();
    let shadows = sets
        .into_iter()
        .map(|(w, l)| Shadow {
            loser: cand[l].0,
            loser_score: cand[l].1,
            winner: cand[w].0,
            winner_slot: read.iter().position(|c| c.0 == cand[w].0).unwrap(),
        })
        .collect();
    (read, shadows)
}
