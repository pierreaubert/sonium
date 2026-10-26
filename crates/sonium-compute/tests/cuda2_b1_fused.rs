//! Native fused BEM assembly admission, publication, and quota contracts.
#![cfg(feature = "cuda")]

// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use sonium_compute::cuda::quadrature_assembly::CudaBemFusedAssemblyC64;
use sonium_compute::{
    Backend, BemQuadraturePairC64, BemQuadratureSampleC64, Buffer, BufferElement, CudaBackend,
    CudaFailureInjectionPoint, MemoryPool, MemoryPoolConfig,
};

fn upload<T: BufferElement>(
    pool: &MemoryPool<CudaBackend>,
    values: &[T],
) -> Buffer<T, CudaBackend> {
    let mut out = pool.try_alloc(values.len()).unwrap();
    pool.backend().try_copy_h2d(values, out.raw_mut()).unwrap();
    out
}

#[test]
fn fused_chart_system_rejects_bad_inputs_and_recovers() {
    let backend = match CudaBackend::new(0) {
        Ok(b) => b,
        Err(e) => {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "CUDA required: {e}"
            );
            eprintln!("SKIP native fused BEM assembly: {e}");
            return;
        }
    };
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(1 << 20)).unwrap();
    let b = pool.backend();
    let mut plan = CudaBemFusedAssemblyC64::try_new(pool.clone(), 1).unwrap();
    let pairs = upload(
        &pool,
        &[BemQuadraturePairC64::new(
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            0,
            1,
        )],
    );
    let samples = upload(
        &pool,
        &[BemQuadratureSampleC64::full(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            0.5,
            1.0,
        )],
    );
    let mut routes = upload(&pool, &[0i32]);
    let mut weights = [Complex64::default(); 10];
    weights[0] = Complex64::new(1.0, 0.0);
    weights[4] = Complex64::new(0.2, -0.1);
    weights[8] = Complex64::new(0.5, 0.0);
    weights[9] = Complex64::new(0.25, 0.0);
    let mut coefficients = upload(&pool, &weights);
    let mut matrix = upload(&pool, &[Complex64::new(123.0, 0.0)]);
    let mut rhs = upload(&pool, &[Complex64::new(456.0, 0.0)]);
    let assemble = |plan: &mut CudaBemFusedAssemblyC64,
                    matrix: &mut Buffer<Complex64, CudaBackend>,
                    rhs: &mut Buffer<Complex64, CudaBackend>| {
        plan.try_assemble(
            pairs.raw(),
            samples.raw(),
            routes.raw(),
            coefficients.raw(),
            matrix.raw_mut(),
            rhs.raw_mut(),
            0.5,
            1.0,
        )
    };
    assemble(&mut plan, &mut matrix, &mut rhs).unwrap();
    let mut a = [Complex64::default()];
    let mut r = a;
    b.try_copy_d2h(matrix.raw(), &mut a).unwrap();
    b.try_copy_d2h(rhs.raw(), &mut r).unwrap();
    let green = Complex64::from_polar(0.5 / (4.0 * std::f64::consts::PI), 0.5);
    assert!((a[0] - green - weights[8]).norm() < 1e-14);
    assert!((r[0] - green * weights[4] - weights[9]).norm() < 1e-14);
    // Reject checked operations before they can enqueue finite-validation work.
    let capture_before = b.begin_runtime_stats();
    let capture_bytes = pool.bytes_in_use();
    b.stream()
        .begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
        .unwrap();
    assert!(assemble(&mut plan, &mut matrix, &mut rhs).is_err());
    assert!(CudaBemFusedAssemblyC64::try_new(pool.clone(), 1).is_err());
    let graph = b.stream().end_capture(
        cudarc::driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
    ).expect("rejected checked assembly must leave the capture valid");
    drop(graph);
    let capture_stats = b.runtime_stats_since(capture_before);
    assert_eq!(capture_stats.kernel_launches, 0);
    assert_eq!(capture_stats.allocation_operations, 0);
    assert_eq!(capture_stats.transfer.h2d_bytes, 0);
    assert_eq!(capture_stats.transfer.d2h_bytes, 0);
    assert_eq!(pool.bytes_in_use(), capture_bytes);
    let mut capture_matrix = [Complex64::default()];
    let mut capture_rhs = [Complex64::default()];
    b.try_copy_d2h(matrix.raw(), &mut capture_matrix).unwrap();
    b.try_copy_d2h(rhs.raw(), &mut capture_rhs).unwrap();
    assert_eq!(capture_matrix, a);
    assert_eq!(capture_rhs, r);
    b.inject_failure(CudaFailureInjectionPoint::Launch);
    assert!(assemble(&mut plan, &mut matrix, &mut rhs).is_err());
    b.recover_after_error().unwrap();
    assemble(&mut plan, &mut matrix, &mut rhs).unwrap();
    let before = b.begin_runtime_stats();
    assemble(&mut plan, &mut matrix, &mut rhs).unwrap();
    assert_eq!(b.runtime_stats_since(before).allocation_operations, 0);
    // Pre-launch invalid physics preserves previously successful output.
    assert!(
        plan.try_assemble(
            pairs.raw(),
            samples.raw(),
            routes.raw(),
            coefficients.raw(),
            matrix.raw_mut(),
            rhs.raw_mut(),
            f64::NAN,
            1.0
        )
        .is_err()
    );
    let mut after = [Complex64::default()];
    b.try_copy_d2h(matrix.raw(), &mut after).unwrap();
    assert_eq!(a, after);
    let bad_pairs = upload(
        &pool,
        &[BemQuadraturePairC64::new(
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            u64::MAX,
            2,
        )],
    );
    assert!(
        plan.try_assemble(
            bad_pairs.raw(),
            samples.raw(),
            routes.raw(),
            coefficients.raw(),
            matrix.raw_mut(),
            rhs.raw_mut(),
            0.5,
            1.0
        )
        .is_err()
    );
    b.try_copy_h2d(&[3i32], routes.raw_mut()).unwrap();
    assert!(
        plan.try_assemble(
            pairs.raw(),
            samples.raw(),
            routes.raw(),
            coefficients.raw(),
            matrix.raw_mut(),
            rhs.raw_mut(),
            0.5,
            1.0
        )
        .is_err()
    );
    b.try_copy_h2d(&[-1i32], routes.raw_mut()).unwrap();
    assert!(
        plan.try_assemble(
            pairs.raw(),
            samples.raw(),
            routes.raw(),
            coefficients.raw(),
            matrix.raw_mut(),
            rhs.raw_mut(),
            0.5,
            1.0
        )
        .is_err()
    );
    b.try_copy_h2d(&[0i32], routes.raw_mut()).unwrap();
    weights[0].re = f64::INFINITY;
    b.try_copy_h2d(&weights, coefficients.raw_mut()).unwrap();
    assert!(
        plan.try_assemble(
            pairs.raw(),
            samples.raw(),
            routes.raw(),
            coefficients.raw(),
            matrix.raw_mut(),
            rhs.raw_mut(),
            0.5,
            1.0
        )
        .is_err()
    );
    let foreign =
        MemoryPool::new(CudaBackend::new(0).unwrap(), MemoryPoolConfig::with_cap(64)).unwrap();
    let mut foreign_rhs = foreign.try_alloc::<Complex64>(1).unwrap();
    assert!(
        plan.try_assemble(
            pairs.raw(),
            samples.raw(),
            routes.raw(),
            coefficients.raw(),
            matrix.raw_mut(),
            foreign_rhs.raw_mut(),
            0.5,
            1.0
        )
        .is_err()
    );
    assert!(CudaBemFusedAssemblyC64::try_new(pool.clone(), usize::MAX).is_err());
    let tiny =
        MemoryPool::new(CudaBackend::new(0).unwrap(), MemoryPoolConfig::with_cap(15)).unwrap();
    assert!(CudaBemFusedAssemblyC64::try_new(tiny.clone(), 1).is_err());
    assert_eq!(tiny.bytes_in_use(), 0);
}
