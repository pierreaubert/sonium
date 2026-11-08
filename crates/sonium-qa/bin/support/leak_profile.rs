//! Env-gated stage timers for the native LEAK coupled kernel.
//!
//! Enabled with `SONIUM_LEAK_PROFILE=1`. Timers only read the clock and
//! accumulate integer nanoseconds; they never touch floating-point state,
//! so results stay bit-exact whether profiling is on or off.

// Rust guideline compliant 2026-10-09
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

/// Stage indices; keep `NAMES` in the same order.
pub(crate) mod stage {
    pub(crate) const TIMESTEP_LIMIT: usize = 0;
    pub(crate) const PRESSURE_LOADS: usize = 1;
    pub(crate) const PREDICT_NODAL: usize = 2;
    pub(crate) const PREDICT_SURFACE: usize = 3;
    pub(crate) const GAS_OUTFLOW: usize = 4;
    pub(crate) const GAS_ADVANCE: usize = 5;
    pub(crate) const GAS_WORK_AUDIT: usize = 6;
    pub(crate) const LOADS_EVALUATE: usize = 7;
    pub(crate) const MECHANICS_CLONE: usize = 8;
    pub(crate) const MECHANICAL_LOADS: usize = 9;
    pub(crate) const ADVANCE_TOTAL: usize = 10;
    pub(crate) const ACTUAL_GEOMETRY: usize = 11;
    pub(crate) const WORK_PREPARE: usize = 12;
    pub(crate) const ROLLBACK_CLONE: usize = 13;
    pub(crate) const WORK_FINISH: usize = 14;
    pub(crate) const HISTORY_WRITE: usize = 15;
    pub(crate) const GAS_CLONE: usize = 16;
    pub(crate) const WORK_NODAL: usize = 17;
    pub(crate) const WORK_PRESSURE_SNAP: usize = 18;
    pub(crate) const WORK_SHELL_SNAP: usize = 19;
    pub(crate) const WORK_CONTACT_SNAP: usize = 20;
    pub(crate) const WORK_PRESSURE_ADV: usize = 21;
    pub(crate) const WORK_SHELL_ADV: usize = 22;
    pub(crate) const WORK_CONTACT_ADV: usize = 23;
    pub(crate) const COUNT: usize = 24;
}

const NAMES: [&str; stage::COUNT] = [
    "timestep_limit",
    "pressure_loads+geometry",
    "predict_nodal_epoch",
    "predict_surface+geometry",
    "gas_outflow",
    "gas_advance",
    "gas_work_audit",
    "loads_evaluate",
    "mechanics_clone",
    "mechanical_loads",
    "advance_total",
    "actual_geometry",
    "work_prepare",
    "rollback_clone",
    "work_finish",
    "history_write",
    "gas_clone",
    "work_nodal_advance",
    "work_pressure_snapshot",
    "work_shell_snapshot",
    "work_contact_snapshot",
    "work_pressure_advance",
    "work_shell_advance",
    "work_contact_advance",
];

static NS: [AtomicU64; stage::COUNT] = [const { AtomicU64::new(0) }; stage::COUNT];
static CALLS: [AtomicU64; stage::COUNT] = [const { AtomicU64::new(0) }; stage::COUNT];

/// Whether `SONIUM_LEAK_PROFILE` is set to a non-empty, non-`0` value.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SONIUM_LEAK_PROFILE")
            .is_some_and(|v| !v.is_empty() && v != "0")
    })
}

/// RAII stage span; records elapsed nanoseconds on drop when enabled.
pub(crate) struct Span {
    stage: usize,
    start: Option<Instant>,
}

/// Starts timing `stage` (no-op when profiling is disabled).
pub(crate) fn span(stage: usize) -> Span {
    Span {
        stage,
        start: enabled().then(Instant::now),
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            NS[self.stage].fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            CALLS[self.stage].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Prints accumulated stage totals to stderr, largest first.
pub(crate) fn report() {
    if !enabled() {
        return;
    }
    let mut rows: Vec<_> = (0..stage::COUNT)
        .map(|i| {
            (
                NAMES[i],
                NS[i].load(Ordering::Relaxed),
                CALLS[i].load(Ordering::Relaxed),
            )
        })
        .collect();
    rows.sort_by_key(|row| std::cmp::Reverse(row.1));
    let total: u64 = rows.iter().map(|row| row.1).sum();
    eprintln!("SONIUM_LEAK_PROFILE stage totals (nested spans double-count):");
    for (name, ns, calls) in rows {
        eprintln!(
            "  {name:28} {:10.3} ms  calls={calls:9}  {:6.2}%",
            ns as f64 / 1e6,
            100. * ns as f64 / total.max(1) as f64
        );
    }
    eprintln!("  {:28} {:10.3} ms", "SUM(spans)", total as f64 / 1e6);
}
