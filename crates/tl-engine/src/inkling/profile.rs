//! A cheap per-stage timer, printed when `TL_PROFILE=1`.
//!
//! The counters are process-wide atomics in nanoseconds. Taking the two `Instant`s costs a few tens of
//! nanoseconds per visit, so the instrumentation stays in the code paths; the atomics are only touched
//! when profiling is enabled.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

/// The stages a forward pass is broken into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// The attention sublayer: reads, projections, attention, gate, output projection.
    Attention,
    /// The routed experts: routing, expert decode, gate/up, activation, down.
    Experts,
    /// Decoding quantised expert matrices (a subset of [`Stage::Experts`]).
    Decode,
    /// The AttnRes reads and the loop messages.
    Reads,
    /// The short convolutions.
    Convolutions,
    /// The vocabulary head.
    Head,
    /// Everything else (embedding, norms, allocation).
    Other,
}

const STAGES: usize = 7;

fn index(stage: Stage) -> usize {
    match stage {
        Stage::Attention => 0,
        Stage::Experts => 1,
        Stage::Decode => 2,
        Stage::Reads => 3,
        Stage::Convolutions => 4,
        Stage::Head => 5,
        Stage::Other => 6,
    }
}

static COUNTERS: [AtomicU64; STAGES] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static VISITS: AtomicU64 = AtomicU64::new(0);
static TOKENS: AtomicU64 = AtomicU64::new(0);

fn enabled_cell() -> &'static bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    ENABLED.get_or_init(|| std::env::var_os("TL_PROFILE").is_some())
}

/// Whether the caller should accumulate timings.
pub fn enabled() -> bool {
    *enabled_cell()
}

/// Add the time since `started` to `stage`'s counter.
pub fn add(stage: Stage, started: Instant) {
    if enabled() {
        let nanos = started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        COUNTERS[index(stage)].fetch_add(nanos, Ordering::Relaxed);
    }
}

/// Count one layer visit and one token position.
pub fn count_visit(positions: usize) {
    if enabled() {
        VISITS.fetch_add(1, Ordering::Relaxed);
        TOKENS.fetch_add(positions as u64, Ordering::Relaxed);
    }
}

/// Forget every counter and restart the clock from now.
pub fn reset() {
    for counter in &COUNTERS {
        counter.store(0, Ordering::Relaxed);
    }
    VISITS.store(0, Ordering::Relaxed);
    TOKENS.store(0, Ordering::Relaxed);
}

/// A human-readable breakdown of the counters collected since [`reset`].
pub fn report() -> String {
    let mut lines = Vec::new();
    let names = [
        "attention",
        "experts",
        "  decode",
        "reads",
        "convolutions",
        "head",
        "other",
    ];
    let mut total = 0.0f64;
    let mut values = [0.0f64; STAGES];
    for (i, counter) in COUNTERS.iter().enumerate() {
        values[i] = counter.load(Ordering::Relaxed) as f64 / 1e9;
        if i != 2 {
            total += values[i];
        }
    }
    for (name, value) in names.iter().zip(values) {
        let share = if total > 0.0 {
            value / total * 100.0
        } else {
            0.0
        };
        lines.push(format!("{name:<15} {value:>8.3}s {share:>5.1}%"));
    }
    let visits = VISITS.load(Ordering::Relaxed);
    let tokens = TOKENS.load(Ordering::Relaxed);
    lines.push(format!(
        "total {total:.3}s over {visits} visits and {tokens} positions ({:.2} tok/s at {:.1} ms/visit)",
        if total > 0.0 { tokens as f64 / total } else { 0.0 },
        if visits > 0 {
            total * 1000.0 / visits as f64
        } else {
            0.0
        }
    ));
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_add_and_report() {
        let started = Instant::now();
        add(Stage::Attention, started);
        count_visit(4);
        let text = report();
        assert!(text.contains("attention"));
        assert!(text.contains("visits"));
    }
}
