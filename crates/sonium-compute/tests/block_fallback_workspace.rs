//! Scalar recovery inside block GMRES retains its device scratch.

// Rust guideline compliant 2026-02-21
use num_complex::{Complex32, Complex64};
use num_traits::{Float, FromPrimitive};
use sonium_compute::gmres::IdentityBackendPreconditioner;
use sonium_compute::{
    Backend, BlockGmresConfig, BlockGmresWorkspace, CpuBackend, DeviceCsr, DeviceScalar,
    MemoryPool, MemoryPoolConfig, PrebakedSpmv, gmres_backend_block_preconditioned_with_workspace,
};

fn repeated<B: Backend, T: DeviceScalar + std::ops::AddAssign + PartialEq>(
    pool: &MemoryPool<B>,
    tolerance: f64,
    counters: impl Fn() -> Option<[usize; 3]>,
) {
    let backend = pool.backend();
    let real = |value| T::Real::from_f64(value).unwrap();
    let scalar = |value| T::from_real(real(value));
    // Enough rows to distinguish bulk transfers from compact Krylov data.
    let n = 257;
    let rows: Vec<_> = (0..=n as i32).collect();
    let columns: Vec<_> = (0..n as i32).collect();
    let diagonal: Vec<_> = (0..n).map(|i| scalar((i % 4 + 2) as f64)).collect();
    let matrix = DeviceCsr::try_from_host(backend, n, n, &rows, &columns, &diagonal).unwrap();
    let a = PrebakedSpmv::try_from_csr(backend, &matrix).unwrap();
    let mut rhs = backend.raw_alloc::<T>(n * 3).unwrap();
    let mut output = backend.raw_alloc::<T>(n * 3).unwrap();
    let mut workspace = BlockGmresWorkspace::with_fallback_pool(n, pool);
    let config = BlockGmresConfig {
        max_block_iterations: 8,
        tolerance: real(tolerance),
    };
    for trial in 0..3 {
        // Dependent columns force scalar recovery; the zero column is deflated.
        let scale = 1.0 + trial as f64 * 0.25;
        let expected: Vec<T> = (0..n * 3)
            .map(|i| {
                if i < n * 2 {
                    scalar((1.0 + (i % n % 7) as f64 * 0.05) * (i / n + 1) as f64 * scale)
                } else {
                    scalar(0.0)
                }
            })
            .collect();
        let b: Vec<T> = expected
            .iter()
            .enumerate()
            .map(|(i, &x)| x * diagonal[i % n])
            .collect();
        backend.try_copy_h2d(&b, &mut rhs).unwrap();
        let before = counters();
        let status = gmres_backend_block_preconditioned_with_workspace(
            backend,
            &a,
            &IdentityBackendPreconditioner,
            &rhs,
            None,
            &mut output,
            3,
            &config,
            &mut workspace,
        )
        .unwrap();
        assert!(status.converged, "{status:?}");
        assert!(workspace.fallback_cached_bytes().unwrap() > 0);
        let after = counters();
        if let (Some(before), Some(after)) = (before, after) {
            if trial > 0 {
                assert_eq!(after[0], before[0], "warm fallback allocated");
            }
            // The CUDA allowance is close to one column for each scalar
            // width, well below transferring all three RHS columns.
            let scalar_bytes = std::mem::size_of::<T>();
            assert!(
                after[1] - before[1] <= 256 * scalar_bytes + 8,
                "recovery exceeded its upload budget: {before:?} -> {after:?}"
            );
            assert!(
                after[2] - before[2] <= 256 * scalar_bytes + 8,
                "recovery exceeded its download budget: {before:?} -> {after:?}"
            );
        }
        let mut actual = vec![scalar(0.0); n * 3];
        backend.try_copy_d2h(&output, &mut actual).unwrap();
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!((actual - expected).norm_sqr().sqrt() < real(30.0 * tolerance));
        }
    }
    let mut guess = backend.raw_alloc::<T>(n * 3).unwrap();
    backend.try_copy_d2d(&output, &mut guess).unwrap();
    let before = counters();
    let warm = gmres_backend_block_preconditioned_with_workspace(
        backend,
        &a,
        &IdentityBackendPreconditioner,
        &rhs,
        Some(&guess),
        &mut output,
        3,
        &config,
        &mut workspace,
    )
    .unwrap();
    assert!(warm.converged);
    assert_eq!(warm.block_iterations, 0);
    let after = counters();
    if let (Some(before), Some(after)) = (before, after) {
        assert_eq!(after[0], before[0], "exact warm start allocated");
        assert_eq!(
            after[1], before[1],
            "exact warm start reuploaded its solution"
        );
    }
    let mut expected_output = vec![T::zero(); n * 3];
    backend.try_copy_d2h(&output, &mut expected_output).unwrap();
    let mut original_rhs = vec![T::zero(); n * 3];
    backend.try_copy_d2h(&rhs, &mut original_rhs).unwrap();
    let mut invalid = original_rhs.clone();
    invalid[n * 3 - 1] = T::from_real(T::Real::nan());
    backend.try_copy_h2d(&invalid, &mut rhs).unwrap();
    let error = gmres_backend_block_preconditioned_with_workspace(
        backend,
        &a,
        &IdentityBackendPreconditioner,
        &rhs,
        None,
        &mut output,
        3,
        &config,
        &mut workspace,
    )
    .unwrap_err();
    assert!(
        matches!(error, sonium_compute::BlockGmresError::InvalidArgument(message) if message.contains("RHS"))
    );
    backend.try_copy_h2d(&original_rhs, &mut rhs).unwrap();
    backend.try_copy_h2d(&invalid, &mut guess).unwrap();
    let error = gmres_backend_block_preconditioned_with_workspace(
        backend,
        &a,
        &IdentityBackendPreconditioner,
        &rhs,
        Some(&guess),
        &mut output,
        3,
        &config,
        &mut workspace,
    )
    .unwrap_err();
    assert!(
        matches!(error, sonium_compute::BlockGmresError::InvalidArgument(message) if message.contains("initial guess"))
    );
    let mut preserved = vec![T::zero(); n * 3];
    backend.try_copy_d2h(&output, &mut preserved).unwrap();
    assert_eq!(
        preserved, expected_output,
        "invalid input changed published output"
    );
    workspace.clear();
    assert_eq!(workspace.device_buffer_count(), 0);
    assert_eq!(workspace.device_capacity(), 0);
    assert_eq!(workspace.fallback_cached_bytes().unwrap(), 0);
    assert_eq!(pool.bytes_in_use(), 0);
}

#[test]
fn cpu_dependent_blocks_reuse_scalar_workspace_all_scalars() {
    let pool = MemoryPool::new(CpuBackend::new(), MemoryPoolConfig::with_cap(1 << 20)).unwrap();
    repeated::<_, f32>(&pool, 1e-5, || None);
    repeated::<_, f64>(&pool, 1e-10, || None);
    repeated::<_, Complex32>(&pool, 1e-5, || None);
    repeated::<_, Complex64>(&pool, 1e-10, || None);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_dependent_blocks_reuse_scalar_workspace_all_scalars() {
    let backend = match sonium_compute::CudaBackend::new(0) {
        Ok(backend) => backend,
        Err(error) => {
            assert!(
                std::env::var_os("SONIUM_REQUIRE_CUDA").is_none(),
                "CUDA required: {error}"
            );
            return;
        }
    };
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(1 << 20)).unwrap();
    let allocations = || {
        let stats = pool.backend().runtime_stats();
        Some([
            stats.allocation_operations,
            stats.transfer.h2d_bytes,
            stats.transfer.d2h_bytes,
        ])
    };
    repeated::<_, f32>(&pool, 1e-5, allocations);
    repeated::<_, f64>(&pool, 1e-10, allocations);
    repeated::<_, Complex32>(&pool, 1e-5, allocations);
    repeated::<_, Complex64>(&pool, 1e-10, allocations);
}

#[test]
fn fallback_pool_rejects_wrong_backend_and_reports_quota_failure() {
    let pool = MemoryPool::new(CpuBackend::new(), MemoryPoolConfig::with_cap(32)).unwrap();
    let backend = pool.backend();
    let a = DeviceCsr::try_from_host(backend, 2, 2, &[0, 1, 2], &[0, 1], &[2.0_f64, 3.0]).unwrap();
    let mut rhs = backend.raw_alloc::<f64>(4).unwrap();
    let mut out = backend.raw_alloc::<f64>(4).unwrap();
    backend
        .try_copy_h2d(&[2.0, 6.0, 4.0, 12.0], &mut rhs)
        .unwrap();
    backend.try_copy_h2d(&[7.0; 4], &mut out).unwrap();
    let mut workspace = BlockGmresWorkspace::with_fallback_pool(2, &pool);
    let config = BlockGmresConfig {
        max_block_iterations: 4,
        tolerance: 1e-10,
    };
    let error = gmres_backend_block_preconditioned_with_workspace(
        &CpuBackend::new(),
        &a,
        &IdentityBackendPreconditioner,
        &rhs,
        None,
        &mut out,
        2,
        &config,
        &mut workspace,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        sonium_compute::BlockGmresError::InvalidArgument(_)
    ));
    let mut untouched = [0.0; 4];
    backend.try_copy_d2h(&out, &mut untouched).unwrap();
    assert_eq!(untouched, [7.0; 4]);
    let error = gmres_backend_block_preconditioned_with_workspace(
        backend,
        &a,
        &IdentityBackendPreconditioner,
        &rhs,
        None,
        &mut out,
        2,
        &config,
        &mut workspace,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        sonium_compute::BlockGmresError::Allocation { .. }
    ));
    workspace.clear();
    assert_eq!(pool.bytes_in_use(), 0);
}

#[derive(Clone, Copy, Debug)]
struct MeasuredCounters {
    allocations: usize,
    h2d_bytes: usize,
    d2h_bytes: usize,
    synchronization_calls: usize,
}

impl MeasuredCounters {
    fn delta(self, before: Self) -> Self {
        Self {
            allocations: self.allocations - before.allocations,
            h2d_bytes: self.h2d_bytes - before.h2d_bytes,
            d2h_bytes: self.d2h_bytes - before.d2h_bytes,
            synchronization_calls: self.synchronization_calls - before.synchronization_calls,
        }
    }
}

fn indefinite_near_dependent<B: Backend>(
    backend: B,
    counters: impl Fn(&B) -> Option<MeasuredCounters>,
) {
    use sonium_compute::DevicePreconditioner;
    use sonium_compute::preconditioner::PointJacobiBackend;

    const N: usize = 257;
    const TOLERANCE: f64 = 1.0e-10;
    const COUPLING: f64 = 3.5;
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(1 << 20)).unwrap();
    let backend = pool.backend();
    // Each two-by-two stiffness block has negative determinant and a
    // nonzero off-diagonal. The last row is a positive uncoupled DOF.
    let diagonal: Vec<_> = (0..N).map(|i| 2.0 + (i % 2) as f64).collect();
    let mut rows = vec![0];
    let mut columns = Vec::new();
    let mut values = Vec::new();
    for (i, &entry) in diagonal.iter().enumerate() {
        if i % 2 == 1 {
            columns.push(i as i32 - 1);
            values.push(COUPLING);
        }
        columns.push(i as i32);
        values.push(entry);
        if i % 2 == 0 && i + 1 < N {
            columns.push(i as i32 + 1);
            values.push(COUPLING);
        }
        rows.push(columns.len() as i32);
    }
    let matrix = DeviceCsr::try_from_host(backend, N, N, &rows, &columns, &values).unwrap();
    let operator = PrebakedSpmv::try_from_csr(backend, &matrix).unwrap();
    let precond = PointJacobiBackend::try_from_diagonal(backend, &diagonal).unwrap();
    let mut rhs = backend.raw_alloc::<f64>(N * 3).unwrap();
    let mut output = backend.raw_alloc::<f64>(N * 3).unwrap();
    let mut workspace = BlockGmresWorkspace::with_fallback_pool(N, &pool);
    let config = BlockGmresConfig {
        max_block_iterations: 12,
        tolerance: TOLERANCE,
    };
    let action = |column: &[f64], i: usize| {
        let coupled = column.get(i ^ 1).copied().unwrap_or(0.0);
        diagonal[i] * column[i] + COUPLING * coupled
    };
    for trial in 0..3 {
        let x: Vec<_> = (0..N)
            .map(|i| f64::from((i % 11) as i32 - 4) / 7.0 + trial as f64)
            .collect();
        let near: Vec<_> = x
            .iter()
            .enumerate()
            .map(|(i, value)| 2.0 * value + if i % 2 == 0 { 2.0e-10 } else { -2.0e-10 })
            .collect();
        let host_rhs: Vec<_> = [x, near, vec![0.0; N]]
            .iter()
            .flat_map(|column| (0..N).map(|i| action(column, i)))
            .collect();
        backend.try_copy_h2d(&host_rhs, &mut rhs).unwrap();
        let before = counters(backend);
        let applies = precond.diagnostics().apply_count;
        let status = gmres_backend_block_preconditioned_with_workspace(
            backend,
            &operator,
            &precond,
            &rhs,
            None,
            &mut output,
            3,
            &config,
            &mut workspace,
        )
        .expect("preconditioned rank-deficient solve");
        let after = counters(backend);
        assert!(status.converged, "{status:?}");
        assert_eq!(status.rhs[2].iterations, 0, "zero RHS must be deflated");
        assert!(workspace.fallback_cached_bytes().unwrap() > 0);
        let applies = precond.diagnostics().apply_count - applies;
        assert!(
            applies > 0,
            "test must exercise the resident preconditioner"
        );
        let mut host_output = vec![f64::NAN; N * 3];
        backend.try_copy_d2h(&output, &mut host_output).unwrap();
        let mut residuals = Vec::new();
        for (j, (x, b)) in host_output
            .chunks_exact(N)
            .zip(host_rhs.chunks_exact(N))
            .enumerate()
        {
            let squared_residual: f64 = b
                .iter()
                .enumerate()
                .map(|(i, &rhs)| (rhs - action(x, i)).powi(2))
                .sum();
            let squared_rhs: f64 = b.iter().map(|value| value * value).sum();
            let residual = squared_residual.sqrt() / squared_rhs.sqrt().max(1.0);
            assert!(residual <= TOLERANCE, "column {j} residual {residual}");
            assert!((residual - status.rhs[j].final_residual).abs() < 1.0e-13);
            residuals.push(residual);
        }
        if let (Some(before), Some(after)) = (before, after) {
            let delta = after.delta(before);
            if trial > 0 {
                assert_eq!(delta.allocations, 0, "warm scalar recovery allocated");
            }
            assert!(
                delta.h2d_bytes < 3 * N * size_of::<f64>(),
                "uploaded a full block: {delta:?}"
            );
            assert!(
                delta.d2h_bytes < 3 * N * size_of::<f64>(),
                "downloaded a full block: {delta:?}"
            );
            eprintln!(
                "CUDA trial {trial}: {delta:?}, preconditioner applies {applies}, 1 zero RHS, residuals {residuals:?}"
            );
        } else {
            eprintln!(
                "CPU trial {trial}: preconditioner applies {applies}, 1 zero RHS, residuals {residuals:?}"
            );
        }
        // Change active block width after measuring three same-shape trials.
        if trial == 2 {
            // Keep one nonzero column just within tolerance while the other
            // needs work. The returned statistic must describe the supplied guess.
            let mut mixed = host_output.clone();
            mixed[..N]
                .iter_mut()
                .for_each(|v| *v *= 1.0 + TOLERANCE / 4.0);
            mixed[N..].fill(0.0);
            let mut guess = backend.raw_alloc::<f64>(N * 3).unwrap();
            backend.try_copy_h2d(&mixed, &mut guess).unwrap();
            let mixed_status = gmres_backend_block_preconditioned_with_workspace(
                backend,
                &operator,
                &precond,
                &rhs,
                Some(&guess),
                &mut output,
                3,
                &config,
                &mut workspace,
            )
            .unwrap();
            assert!(mixed_status.converged);
            assert_eq!(mixed_status.rhs[0].iterations, 0);
            assert!((mixed_status.rhs[0].final_residual - TOLERANCE / 4.0).abs() < 1.0e-13);
            assert!(mixed_status.rhs[1].iterations > 0);
            assert_eq!(mixed_status.rhs[2].iterations, 0);
        }
    }
}

#[test]
fn cpu_recovers_nearly_dependent_rhs_for_indefinite_operator() {
    indefinite_near_dependent(CpuBackend::new(), |_| None);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_recovers_nearly_dependent_rhs_for_indefinite_operator() {
    let backend = match sonium_compute::CudaBackend::new(0) {
        Ok(backend) => backend,
        Err(error) => {
            assert!(
                std::env::var_os("SONIUM_REQUIRE_CUDA").is_none(),
                "CUDA required: {error}"
            );
            return;
        }
    };
    indefinite_near_dependent(backend, |backend| {
        let stats = backend.runtime_stats();
        Some(MeasuredCounters {
            allocations: stats.allocation_operations,
            h2d_bytes: stats.transfer.h2d_bytes,
            d2h_bytes: stats.transfer.d2h_bytes,
            synchronization_calls: stats.synchronization_calls,
        })
    });
}
