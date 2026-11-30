//! Habit files (SPEC §8.2): `W' = W + (alpha / r)·B·A` at load, released and folded ids.

use poucet_core::quant::load_f32;
use poucet_gguf::Gguf;

use crate::config::{flags, Status};
use crate::engine::Engine;
use crate::hash::{hex, sha256, unhex32};
use crate::model::matrix_shape;
use crate::{Error, Result};

/// Matrices an adapter may target, with their GGUF name suffix.
pub const TARGETS: [&str; 7] = [
    "attn.q", "attn.k", "attn.v", "attn.o", "mlp.gate", "mlp.up", "mlp.down",
];

/// What applying a habit file did.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct HabitReport {
    pub night: u32,
    pub committed: bool,
    pub scale: f32,
    pub rank: u32,
    pub alpha: f32,
    /// `(block, target)` of every changed matrix.
    pub matrices: Vec<(usize, String)>,
    pub folded: Vec<u64>,
    pub released: Vec<u64>,
    /// Ids named by the file that the store does not hold.
    pub unknown_ids: Vec<u64>,
    pub sha256: String,
}

fn u64s(g: &Gguf<'_>, key: &str) -> Vec<u64> {
    g.get_array(key)
        .and_then(|a| a.to_i64_vec())
        .map(|v| v.into_iter().map(|x| x as u64).collect())
        .unwrap_or_default()
}

/// `W + (alpha / r)·B·A` with `B` `[out][r]`, `A` `[r][in]`: `s = Σ_k B[o][k]·A[k][i]` in
/// increasing `k`, then `W[o][i] + (alpha / r)·s`.
pub fn apply_lora(
    w: &mut [f32],
    b: &[f32],
    a: &[f32],
    out: usize,
    inp: usize,
    r: usize,
    alpha: f32,
) {
    let scale = alpha / r as f32;
    let mut row = vec![0.0f32; inp];
    for o in 0..out {
        row.fill(0.0);
        for k in 0..r {
            let bk = b[o * r + k];
            for (s, &av) in row.iter_mut().zip(&a[k * inp..(k + 1) * inp]) {
                *s += bk * av;
            }
        }
        for (wv, &s) in w[o * inp..(o + 1) * inp].iter_mut().zip(&row) {
            *wv += scale * s;
        }
    }
}

impl Engine {
    /// Apply a habit file. Habit files are cumulative: the matrices are rebuilt from the base
    /// weights each time, so only the latest file matters.
    pub fn apply_habit(&mut self, bytes: &[u8]) -> Result<HabitReport> {
        self.apply_habit_with(bytes, true)
    }

    /// [`Engine::apply_habit`]; with `store_ids = false` only the weights change: the folded and
    /// released ids and the night are not applied to the store (a habit file made from another
    /// store, such as an exploratory one shown in the demo, names pebbles of that store).
    pub fn apply_habit_with(&mut self, bytes: &[u8], store_ids: bool) -> Result<HabitReport> {
        let g = Gguf::parse(bytes).map_err(|e| Error::Format(e.to_string()))?;
        if g.architecture() != Some("poucet-habit") {
            return Err(Error::Format(
                "general.architecture is not \"poucet-habit\"".into(),
            ));
        }
        let base = g
            .get_str("poucet.habit.base_sha256")
            .and_then(unhex32)
            .ok_or_else(|| Error::Format("poucet.habit.base_sha256 missing or invalid".into()))?;
        if base != self.base_sha256 {
            return Err(Error::Input(format!(
                "habit file is for base {}, the loaded base is {}",
                hex(&base),
                hex(&self.base_sha256)
            )));
        }
        let night = g.get_u64("poucet.habit.night").unwrap_or(0) as u32;
        let rank = g.get_u64("poucet.habit.rank").unwrap_or(0) as usize;
        let alpha = g.get_f64("poucet.habit.alpha").unwrap_or(0.0) as f32;
        let mut rep = HabitReport {
            night,
            committed: g.get_bool("poucet.habit.committed").unwrap_or(true),
            scale: g.get_f64("poucet.habit.scale").unwrap_or(1.0) as f32,
            rank: rank as u32,
            alpha,
            sha256: hex(&sha256(bytes)),
            ..Default::default()
        };

        // With an external backbone (webslm), the adapter is applied there (as a PEFT LoRA); here
        // only the store follows the file (folded and released ids, the night).
        let own_backbone = self.model.has_backbone();
        // restore the base weights changed by a previous habit
        for (bi, target, w) in std::mem::take(&mut self.base_backup) {
            *self.model.blocks[bi].matrix_mut(&target).unwrap() = w;
        }

        let cfg = self.model.cfg.clone();
        let ld = |name: &str, shape: &[usize]| {
            load_f32(&g, name, shape).map_err(|e| Error::Format(e.to_string()))
        };
        for bi in 0..cfg.block_count {
            if !own_backbone {
                break;
            }
            for target in TARGETS {
                let [out, inp] = matrix_shape(&cfg, target).unwrap();
                let full = format!("habit.blk.{bi}.{target}.weight");
                let an = format!("habit.blk.{bi}.{target}.A");
                let bn = format!("habit.blk.{bi}.{target}.B");
                let replace = g.tensor(&full).is_some();
                let lora = g.tensor(&an).is_some() || g.tensor(&bn).is_some();
                if !replace && !lora {
                    continue;
                }
                let orig = self.model.blocks[bi].matrix(target).unwrap().clone();
                let mut w = orig.clone();
                if replace {
                    w = ld(&full, &[out, inp])?;
                } else {
                    if rank == 0 {
                        return Err(Error::Format("poucet.habit.rank is 0".into()));
                    }
                    let a = ld(&an, &[rank, inp])?;
                    let b = ld(&bn, &[out, rank])?;
                    apply_lora(&mut w, &b, &a, out, inp, rank, alpha);
                }
                *self.model.blocks[bi].matrix_mut(target).unwrap() = w;
                self.base_backup.push((bi, target.to_string(), orig));
                rep.matrices.push((bi, target.to_string()));
            }
        }

        let folded = if store_ids {
            u64s(&g, "poucet.habit.folded_ids")
        } else {
            Vec::new()
        };
        let released = if store_ids {
            u64s(&g, "poucet.habit.released_ids")
        } else {
            Vec::new()
        };
        for id in folded {
            match self.store.get_mut(id) {
                Some(p) => {
                    p.flags |= flags::FOLDED;
                    p.flags &= !flags::LAPSED;
                    p.folded_night = night;
                    rep.folded.push(id);
                }
                None => rep.unknown_ids.push(id),
            }
        }
        for id in released {
            match self.store.get_mut(id) {
                Some(p) => {
                    if p.is_live() {
                        p.status = Status::Reserve;
                    }
                    rep.released.push(id);
                }
                None => rep.unknown_ids.push(id),
            }
        }
        if store_ids {
            self.store.habit_night = night;
        }
        self.habit = Some((night, sha256(bytes)));
        // the context was computed with the old weights (an external backbone starts over: the
        // caller resets the context)
        if own_backbone {
            let toks = self.ctx.tokens.clone();
            self.ctx.clear();
            self.append(&toks);
        }
        Ok(rep)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lora_is_w_plus_scaled_ba() {
        let (out, inp, r) = (3, 4, 2);
        let mut w = vec![0.5f32; out * inp];
        let b: Vec<f32> = (0..out * r).map(|i| i as f32 * 0.1).collect();
        let a: Vec<f32> = (0..r * inp).map(|i| 1.0 - i as f32 * 0.2).collect();
        apply_lora(&mut w, &b, &a, out, inp, r, 4.0);
        for o in 0..out {
            for i in 0..inp {
                let s: f32 = (0..r).map(|k| b[o * r + k] * a[k * inp + i]).sum();
                assert!((w[o * inp + i] - (0.5 + 2.0 * s)).abs() < 1e-6);
            }
        }
    }
}
