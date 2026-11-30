//! The three-way readout (SPEC §2.7): memory, habit or unknown, from the memory mass and the
//! temperature-scaled closed-book confidence.

use poucet_core::ops::softmax;

use crate::config::Gates;

/// Where an answer token comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Readout {
    Memory,
    Habit,
    Unknown,
}

impl Readout {
    pub fn name(self) -> &'static str {
        match self {
            Readout::Memory => "memory",
            Readout::Habit => "habit",
            Readout::Unknown => "unknown",
        }
    }
}

/// `conf = max_v softmax(logits / T_c)_v`.
pub fn confidence(logits: &[f32], temperature: f32, scratch: &mut Vec<f32>) -> f32 {
    scratch.clear();
    scratch.extend(logits.iter().map(|&l| l / temperature));
    softmax(scratch);
    scratch.iter().copied().fold(0.0f32, f32::max)
}

/// `memory if m ≥ θ_m; habit else if conf ≥ θ_h; unknown otherwise`.
pub fn readout(mass: f32, conf: f32, g: &Gates) -> Readout {
    if mass >= g.theta_memory {
        Readout::Memory
    } else if conf >= g.theta_habit {
        Readout::Habit
    } else {
        Readout::Unknown
    }
}
