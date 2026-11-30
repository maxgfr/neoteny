//! Credit rules of one event (SPEC §2.5 steps 2 and 4).

use crate::config::{flags, Gates, Origin, Status};
use crate::store::{is_distinct, Pebble, Return};

/// Maximum number of returns kept per pebble.
pub const MAX_RETURNS: usize = 4;

/// What crediting did to one pebble.
#[derive(Clone, Debug, PartialEq)]
pub struct Credit {
    pub pebble: u64,
    /// `u = relief_i(o)`, nats summed over the event.
    pub relief: f32,
    pub distinct: bool,
    /// The relief (or part of it) is a shadow relief of a conflict loser (§2.5 step 3).
    pub shadow: bool,
}

/// The event as the ledger sees it.
pub struct EventView<'a> {
    pub origin: Origin,
    pub day: u32,
    pub cue: &'a [u16],
    pub toks: &'a [u16],
    pub bigrams: &'a [(u16, u16)],
    /// `need(o)`.
    pub need: f32,
    /// The open-book argmax equalled the gold token at every position where `m_t > 0.5`, and
    /// there was at least one such position.
    pub success: bool,
}

/// Keep `ret` among the returns if it is one of the `MAX_RETURNS` with the highest relief (stable:
/// on equal relief the older return stays first).
pub fn keep_return(p: &mut Pebble, ret: Return) {
    let pos = p
        .returns
        .iter()
        .position(|r| ret.relief > r.relief)
        .unwrap_or(p.returns.len());
    p.returns.insert(pos, ret);
    p.returns.truncate(MAX_RETURNS);
}

/// The branch of step 2 that a relief `u` takes: `u > ε`, `u < −ε`, or neither.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relief {
    Positive,
    Harm,
    Small,
}

impl Relief {
    pub fn of(u: f32, eps: f32) -> Self {
        if u > eps {
            Relief::Positive
        } else if u < -eps {
            Relief::Harm
        } else {
            Relief::Small
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "positive" => Some(Relief::Positive),
            "harm" => Some(Relief::Harm),
            "small" => Some(Relief::Small),
            _ => None,
        }
    }
}

/// Apply step 2 to pebble `p` that held mass above the floor during event `ev`, with relief `u`.
pub fn credit(p: &mut Pebble, u: f32, shadow: bool, ev: &EventView<'_>, g: &Gates) -> Credit {
    credit_as(p, u, Relief::of(u, g.epsilon), shadow, ev, g)
}

/// [`credit`] with the branch given (`class`), for the guard-band forcing of gate P5.
pub fn credit_as(
    p: &mut Pebble,
    u: f32,
    class: Relief,
    shadow: bool,
    ev: &EventView<'_>,
    g: &Gates,
) -> Credit {
    let distinct = is_distinct(ev.bigrams, p, g.jaccard_max);
    p.hits = p.hits.saturating_add(1);
    p.last_hit_day = ev.day;
    let c_w = if ev.origin == Origin::Parent {
        g.parent_credit
    } else {
        1.0
    };
    if class == Relief::Positive {
        p.e += c_w * u;
        if distinct {
            if ev.origin == Origin::Parent {
                p.r_parent = p.r_parent.saturating_add(1);
            } else {
                p.r = p.r.saturating_add(1);
            }
            keep_return(
                p,
                Return {
                    day: ev.day,
                    relief: u,
                    origin: ev.origin,
                    cue: ev.cue.to_vec(),
                    toks: ev.toks.to_vec(),
                },
            );
            p.idle = 0;
            if p.status == Status::Quarantine {
                p.status = Status::Earned;
            }
        }
    } else if class == Relief::Harm {
        p.e += u;
        p.h = p.h.saturating_add(1);
    } else if ev.need <= g.epsilon {
        p.idle = p.idle.saturating_add(1);
    }
    if ev.success {
        p.succ = p.succ.saturating_add(1);
    }
    Credit {
        pebble: p.id,
        relief: u,
        distinct,
        shadow,
    }
}

/// Step 4: what the erase rule `h − r ≥ 2` does to a pebble.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EraseAction {
    Keep,
    Erase,
    Retire,
}

pub fn erase_action(p: &Pebble) -> EraseAction {
    if p.has(flags::PINNED) || (p.h as i32 - p.r as i32) < 2 {
        return EraseAction::Keep;
    }
    match p.status {
        Status::Quarantine => EraseAction::Erase,
        Status::Earned => EraseAction::Retire,
        _ => EraseAction::Keep,
    }
}
