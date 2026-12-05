//! Opt-in timing for terminal work in a CPU AMG cycle.

use std::cell::Cell;
use std::time::{Duration, Instant};

/// Terminal-level CPU timing counters from one profiled solve.
#[derive(Clone, Copy, Debug, Default)]
pub struct AmgCoarseProfile {
    /// Number of terminal CPU multigrid visits.
    pub visits: usize,
    /// Wall time spent at the terminal level, including fallback smoothing.
    pub elapsed: Duration,
}

thread_local! {
    static PROFILE: Cell<Option<AmgCoarseProfile>> = const { Cell::new(None) };
}

struct Restore(Option<AmgCoarseProfile>);

impl Drop for Restore {
    fn drop(&mut self) {
        PROFILE.set(self.0);
    }
}

/// Measure coarsest-level CPU work in the enclosed solve on this thread.
pub fn profile_amg_coarse<R>(solve: impl FnOnce() -> R) -> (R, AmgCoarseProfile) {
    let _restore = Restore(PROFILE.replace(Some(AmgCoarseProfile::default())));
    let solved = solve();
    (solved, PROFILE.get().unwrap_or_default())
}

pub(super) struct Timer(Option<Instant>);

pub(super) fn start() -> Timer {
    Timer(PROFILE.get().is_some().then(Instant::now))
}

impl Drop for Timer {
    fn drop(&mut self) {
        if let (Some(start), Some(mut result)) = (self.0, PROFILE.get()) {
            result.visits += 1;
            result.elapsed += start.elapsed();
            PROFILE.set(Some(result));
        }
    }
}
