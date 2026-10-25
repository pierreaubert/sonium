//! Residual materialization, scaled norms, and checked reuse contracts.

// Rust guideline compliant 2026-02-21
#![cfg(feature = "cuda")]
use num_complex::{Complex32, Complex64};
use sonium_compute::cuda::CudaResidualNorm;
use sonium_compute::{
    Backend, CudaBackend, CudaFailureInjectionPoint, MemoryPool, MemoryPoolConfig,
};

fn pool() -> Option<MemoryPool<CudaBackend>> {
    match CudaBackend::new_default() {
        Ok(backend) => Some(MemoryPool::new(backend, MemoryPoolConfig::default()).unwrap()),
        Err(error) => {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "{error}"
            );
            eprintln!("SKIP cuda2_residual_norm: {error}");
            None
        }
    }
}

#[test]
fn residual_norm_all_scalars_tails_replay_and_reuse() {
    let Some(pool) = pool() else {
        return;
    };
    let backend = pool.backend();
    macro_rules! check {
        ($t:ty, $value:expr, $tol:expr) => {{
            for n in [0, 1, 255, 256, 257, 65539] {
                let host_b: Vec<$t> = (0..n).map(|i| $value(i)).collect();
                let host_ax: Vec<$t> = (0..n).map(|i| $value(i + 3)).collect();
                let expected: Vec<$t> = host_b
                    .iter()
                    .zip(&host_ax)
                    .map(|(&b, &ax)| b - ax)
                    .collect();
                let expected_norm = expected.iter().fold(0.0_f64, |norm, &value| {
                    norm.hypot(sonium_compute::DeviceScalar::magnitude(&value) as f64)
                });
                let mut b = pool.try_alloc::<$t>(n).unwrap();
                let mut ax = pool.try_alloc::<$t>(n).unwrap();
                backend.try_copy_h2d(&host_b, b.raw_mut()).unwrap();
                let mut prepared = CudaResidualNorm::<$t>::try_new(&pool, n).unwrap();
                for _ in 0..2 {
                    backend.try_copy_h2d(&host_ax, ax.raw_mut()).unwrap();
                    let before = backend.begin_runtime_stats();
                    prepared.try_update(backend, b.raw(), ax.raw_mut()).unwrap();
                    backend.try_synchronize().unwrap();
                    let stats = backend.runtime_stats_since(before);
                    assert_eq!(stats.allocation_operations, 0);
                    assert_eq!(
                        stats.transfer.h2d_bytes
                            + stats.transfer.d2h_bytes
                            + stats.transfer.d2d_bytes,
                        0
                    );
                    assert_eq!(stats.kernel_launches, if n <= 256 { 1 } else { 2 });
                    let mut residual = vec![<$t as sonium_compute::DeviceScalar>::zero(); n];
                    backend.try_copy_d2h(ax.raw(), &mut residual).unwrap();
                    assert_eq!(residual, expected);
                    let mut norm = [0.0];
                    backend.try_copy_d2h(prepared.norm(), &mut norm).unwrap();
                    assert!(
                        (norm[0] - expected_norm).abs() <= $tol * expected_norm.max(1.0),
                        "n={n}: {} != {expected_norm}",
                        norm[0]
                    );
                }
            }
        }};
    }
    check!(f32, |i: usize| ((i * 17 % 31) as f32 - 15.0) / 7.0, 1e-7);
    check!(f64, |i: usize| ((i * 17 % 31) as f64 - 15.0) / 7.0, 1e-13);
    check!(
        Complex32,
        |i: usize| Complex32::new((i % 17) as f32, (i % 7) as f32 / 3.0),
        1e-7
    );
    check!(
        Complex64,
        |i: usize| Complex64::new((i % 17) as f64, (i % 7) as f64 / 3.0),
        1e-13
    );
    // The captured resources remain alive and every replay resets Ax separately.
    let mut b = pool.try_alloc::<f64>(257).unwrap();
    let mut ax = pool.try_alloc::<f64>(257).unwrap();
    let mut prepared = CudaResidualNorm::<f64>::try_new(&pool, 257).unwrap();
    let graph = backend
        .try_capture_graph_checked(|backend| prepared.try_update(backend, b.raw(), ax.raw_mut()))
        .unwrap();
    for rhs in [2.0, 3.0] {
        backend.try_copy_h2d(&vec![rhs; 257], b.raw_mut()).unwrap();
        backend.try_copy_h2d(&vec![1.0; 257], ax.raw_mut()).unwrap();
        graph.try_launch().unwrap();
        let mut norm = [0.0];
        backend.try_copy_d2h(prepared.norm(), &mut norm).unwrap();
        assert!((norm[0] - (rhs - 1.0) * 257.0_f64.sqrt()).abs() < 1e-12);
    }
}

#[test]
fn residual_norm_extremes_admission_failure_and_quota() {
    let Some(pool) = pool() else {
        return;
    };
    let backend = pool.backend();
    let mut b = pool.try_alloc::<f64>(257).unwrap();
    let mut ax = pool.try_alloc::<f64>(257).unwrap();
    let mut prepared = CudaResidualNorm::<f64>::try_new(&pool, 257).unwrap();
    for value in [1e300, 1e-300, 0.0, f64::INFINITY, f64::NAN] {
        let mut host = vec![0.0; 257];
        host[0] = value;
        host[256] = value;
        backend.try_copy_h2d(&host, b.raw_mut()).unwrap();
        backend.try_copy_h2d(&vec![0.0; 257], ax.raw_mut()).unwrap();
        prepared.try_update(backend, b.raw(), ax.raw_mut()).unwrap();
        let mut norm = [0.0];
        backend.try_copy_d2h(prepared.norm(), &mut norm).unwrap();
        if value.is_finite() {
            let expected = value * 2.0_f64.sqrt();
            assert!(
                norm[0] == expected || (norm[0] / expected - 1.0).abs() < 1e-14,
                "{} != {expected}",
                norm[0]
            );
        } else {
            assert!(!norm[0].is_finite());
        }
    }
    let short = pool.try_alloc::<f64>(1).unwrap();
    assert!(
        prepared
            .try_update(backend, short.raw(), ax.raw_mut())
            .is_err()
    );
    let foreign = CudaBackend::new_default().unwrap();
    assert!(
        prepared
            .try_update(&foreign, b.raw(), ax.raw_mut())
            .is_err()
    );
    backend.inject_failure(CudaFailureInjectionPoint::Launch);
    assert!(prepared.try_update(backend, b.raw(), ax.raw_mut()).is_err());
    backend.recover_after_error().unwrap();
    backend.try_copy_h2d(&vec![0.0; 257], b.raw_mut()).unwrap();
    backend.try_copy_h2d(&vec![0.0; 257], ax.raw_mut()).unwrap();
    prepared.try_update(backend, b.raw(), ax.raw_mut()).unwrap();
    let tiny = MemoryPool::new(
        CudaBackend::new_default().unwrap(),
        MemoryPoolConfig::with_cap(16),
    )
    .unwrap();
    assert!(CudaResidualNorm::<f64>::try_new(&tiny, 1).is_err());
    assert!(CudaResidualNorm::<f64>::try_new(&pool, usize::MAX).is_err());
}
