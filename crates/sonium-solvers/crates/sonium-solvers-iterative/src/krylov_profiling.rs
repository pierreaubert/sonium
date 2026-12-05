//! Opt-in CPU Krylov measurement used by the Helmholtz sweep benchmark.

use std::cell::Cell;
use std::time::{Duration, Instant};

/// Measured work within one CPU Krylov solve on the calling thread.
#[derive(Clone, Copy, Debug, Default)]
pub struct KrylovProfile {
    /// Arnoldi, recycle-image, and Ritz-vector orthogonalization wall time.
    pub orthogonalization: Duration,
    /// Peak simultaneous allocated scalar capacity of basis vectors.
    ///
    /// Includes retained and replacement vectors during their overlap. This
    /// excludes allocator overhead, work vectors, and projected dense matrices.
    pub peak_basis_bytes: usize,
}

#[derive(Clone, Copy, Default)]
struct ActiveProfile {
    metrics: KrylovProfile,
    resident_basis_bytes: usize,
}

thread_local! {
    static PROFILE: Cell<Option<ActiveProfile>> = const { Cell::new(None) };
}

struct RestoreProfile(Option<ActiveProfile>);

impl Drop for RestoreProfile {
    fn drop(&mut self) {
        PROFILE.set(self.0);
    }
}

/// Measure one CPU Krylov solve. The feature is absent from default builds.
pub fn profile_krylov<R>(solve: impl FnOnce() -> R) -> (R, KrylovProfile) {
    let _restore = RestoreProfile(PROFILE.replace(Some(ActiveProfile::default())));
    let result = solve();
    let profile = PROFILE.get().unwrap_or_default().metrics;
    (result, profile)
}

fn observe(update: impl FnOnce(&mut ActiveProfile)) {
    if let Some(mut profile) = PROFILE.get() {
        update(&mut profile);
        PROFILE.set(Some(profile));
    }
}

pub(super) struct OrthogonalizationTimer(Option<Instant>);

pub(super) fn orthogonalization_timer() -> OrthogonalizationTimer {
    OrthogonalizationTimer(PROFILE.get().is_some().then(Instant::now))
}

impl Drop for OrthogonalizationTimer {
    fn drop(&mut self) {
        if let Some(start) = self.0 {
            let elapsed = start.elapsed();
            observe(|profile| profile.metrics.orthogonalization += elapsed);
        }
    }
}

pub(super) fn vector_capacity_bytes<T>(vectors: &[Vec<T>]) -> usize {
    vectors
        .iter()
        .map(|vector| vector.capacity() * size_of::<T>())
        .sum()
}

pub(super) fn observe_basis_bytes(bytes: usize) {
    observe(|profile| {
        profile.metrics.peak_basis_bytes = profile
            .metrics
            .peak_basis_bytes
            .max(profile.resident_basis_bytes + bytes);
    });
}

pub(super) struct ResidentBasis(usize);

/// Account for vectors owned by a caller while a helper allocates related basis storage.
pub(super) fn resident_basis(bytes: usize) -> ResidentBasis {
    observe(|profile| profile.resident_basis_bytes += bytes);
    ResidentBasis(bytes)
}

impl Drop for ResidentBasis {
    fn drop(&mut self) {
        observe(|profile| profile.resident_basis_bytes -= self.0);
    }
}
