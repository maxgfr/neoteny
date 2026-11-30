//! `poucet-engine`: the day half of Poucet, forward-only, native and WebAssembly (SPEC §2–§9).
//!
//! * [`model`]: the backbone (§2.2) with its context shift (§9.3);
//! * [`tokenizer`]: byte-level BPE with the line prefix space and the punctuation
//!   pre-tokens of Amendments 2 and 3 (§3.4, `line-prefix-punct-v3`);
//! * [`port`]: addresses, keys, the sentinel mixture and its leave-one-out (§2.3);
//! * [`store`], [`ledger`], [`conflict`], [`day`]: the pebble table and the day loop (§2.4–2.5);
//! * [`need`]: the three-way readout (§2.7);
//! * [`habit`]: habit files (§8.2);
//! * [`state`]: the PBS1 store file (§8.3);
//! * [`engine`]: the engine behind the JavaScript API (§9.4);
//! * [`external`]: an external backbone (webslm in the browser) feeding the port (Amendment 1);
//! * [`fixture`]: seeded random models and streams for tests and benchmarks;
//! * [`parity`], [`bench`], [`json`]: replay, parity dumps and benchmarks shared by the CLI and
//!   the WebAssembly module.

pub mod bench;
pub mod config;
pub mod conflict;
pub mod day;
pub mod engine;
pub mod external;
pub mod fixture;
pub mod habit;
pub mod hash;
pub mod json;
pub mod ledger;
pub mod model;
pub mod need;
pub mod parity;
pub mod port;
pub mod state;
pub mod store;
pub mod tokenizer;

pub use config::{Gates, ModelConfig, Origin, Status};
pub use day::EventReport;
pub use engine::{
    Engine, GenOptions, GenReport, GenState, PebbleFilter, RestoreReport, TokenTrace,
};
pub use external::{PlannedSegment, Segment, SegmentKind};
pub use habit::HabitReport;
pub use need::Readout;

/// Errors of the engine.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// A malformed file (GGUF, habit, PBS1).
    Format(String),
    /// A bad argument.
    Input(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Format(m) => write!(f, "format error: {m}"),
            Error::Input(m) => write!(f, "invalid input: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
