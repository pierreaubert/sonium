//! Verify `krylov-profiling` accounts for recycle setup and harmonic-Ritz updates.

// Rust guideline compliant 2026-10-09

#![cfg(feature = "krylov-profiling")]
#![expect(
    deprecated,
    reason = "contract verifies profiling for the historical recycled solver too"
)]

use num_complex::Complex64;
use sonium_solvers_iterative::{
    GcroDrConfig, GcroDrSubspace, GmresConfig, RecycledSubspace, profile_krylov, try_gcro_dr,
    try_gmres_recycled,
};
use sonium_solvers_sparse::CsrMatrix;

fn shifted_1d_laplacian(n: usize, shift: f64) -> CsrMatrix<Complex64> {
    let mut triplets = Vec::with_capacity(3 * n);
    for i in 0..n {
        triplets.push((i, i, Complex64::new(2.0 - shift, 0.05)));
        if i > 0 {
            triplets.push((i, i - 1, Complex64::new(-1.0, 0.0)));
        }
        if i + 1 < n {
            triplets.push((i, i + 1, Complex64::new(-1.0, 0.0)));
        }
    }
    CsrMatrix::from_triplets(n, n, triplets)
}

#[test]
fn krylov_profile_accounts_for_gcro_dr_and_recycled_updates() {
    let n = 64;
    let a0 = shifted_1d_laplacian(n, 0.10);
    let a1 = shifted_1d_laplacian(n, 0.12);
    let rhs: Vec<Complex64> = (0..n)
        .map(|i| Complex64::new(((i + 1) as f64 * 0.23).sin(), 0.0))
        .collect();
    let cfg = GmresConfig {
        restart: 12,
        max_iterations: 40,
        tolerance: 1e-8,
        ..Default::default()
    };

    let mut gcro_sub = GcroDrSubspace::new(4);
    let (s0, p0) = profile_krylov(|| {
        try_gcro_dr(
            &a0,
            &rhs,
            None,
            &mut gcro_sub,
            &GcroDrConfig::from_gmres(&cfg),
        )
        .expect("GCRO-DR step 0")
    });
    assert!(s0.converged);
    assert!(
        p0.recycle_updates >= 1,
        "first GCRO-DR solve must update subspace"
    );
    assert!(p0.recycle_update.as_nanos() > 0);
    assert_eq!(
        p0.recycle_setup.as_nanos(),
        0,
        "empty initial subspace has no setup"
    );

    let (s1, p1) = profile_krylov(|| {
        try_gcro_dr(
            &a1,
            &rhs,
            None,
            &mut gcro_sub,
            &GcroDrConfig::from_gmres(&cfg),
        )
        .expect("GCRO-DR step 1")
    });
    assert!(s1.converged);
    assert!(
        p1.recycle_setup.as_nanos() > 0,
        "populated GCRO-DR must charge C-basis setup"
    );
    assert!(p1.recycle_updates >= 1);
    assert!(p1.recycle_update.as_nanos() > 0);
    assert!(p1.peak_basis_bytes > 0);

    let mut rec_sub = RecycledSubspace::new(4);
    let (r0, rp0) = profile_krylov(|| {
        try_gmres_recycled(&a0, &rhs, None, &mut rec_sub, &cfg).expect("recycled step 0")
    });
    assert!(r0.converged);
    assert!(rp0.recycle_updates >= 1);
    let (r1, rp1) = profile_krylov(|| {
        try_gmres_recycled(&a1, &rhs, None, &mut rec_sub, &cfg).expect("recycled step 1")
    });
    assert!(r1.converged);
    assert!(
        rp1.recycle_setup.as_nanos() > 0,
        "populated recycled GMRES must charge coarse setup"
    );
    assert!(rp1.recycle_updates >= 1);
}
