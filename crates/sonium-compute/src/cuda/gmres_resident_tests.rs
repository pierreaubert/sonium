//! Numerical and admission tests for prepared CUDA FGMRES.

// Rust guideline compliant 2026-02-21
use super::*;
use crate::{DeviceCsr, IdentityDevicePreconditioner, MemoryPoolConfig, PersistentDeviceCsr};
use std::sync::atomic::{AtomicUsize, Ordering};

fn pool() -> Option<MemoryPool<CudaBackend>> {
    let backend = match CudaBackend::new_default() {
        Ok(backend) => backend,
        Err(error) => {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "{error}"
            );
            eprintln!("SKIP cuda_resident_gmres: {error}");
            return None;
        }
    };
    Some(MemoryPool::new(backend, MemoryPoolConfig::with_cap(128 << 20)).unwrap())
}
fn upload<T: DeviceScalar>(pool: &MemoryPool<CudaBackend>, values: &[T]) -> Buffer<T, CudaBackend> {
    let mut b = pool.try_alloc(values.len()).unwrap();
    pool.backend().try_copy_h2d(values, b.raw_mut()).unwrap();
    b
}
fn fixture<T: DeviceScalar>(
    pool: &MemoryPool<CudaBackend>,
    n: usize,
    diagonal: T,
    lower: T,
    upper: T,
) -> (
    PersistentDeviceCsr<CudaBackend, T>,
    Vec<i32>,
    Vec<i32>,
    Vec<T>,
    Vec<T>,
) {
    let mut rows = vec![0];
    let mut cols = vec![];
    let mut values = vec![];
    for i in 0..n {
        if i > 0 {
            cols.push((i - 1) as i32);
            values.push(lower);
        }
        cols.push(i as i32);
        values.push(diagonal);
        if i + 1 < n {
            cols.push((i + 1) as i32);
            values.push(upper);
        }
        rows.push(cols.len() as i32);
    }
    let expected: Vec<_> = (0..n)
        .map(|i| {
            T::from_real(num_traits::FromPrimitive::from_f64(1.0 + (i % 13) as f64 / 13.0).unwrap())
        })
        .collect();
    let rhs = (0..n)
        .map(|i| {
            (rows[i] as usize..rows[i + 1] as usize)
                .fold(T::zero(), |s, k| s + values[k] * expected[cols[k] as usize])
        })
        .collect();
    let matrix = DeviceCsr::try_from_host(pool.backend(), n, n, &rows, &cols, &values).unwrap();
    (
        PersistentDeviceCsr::try_from_device_csr(pool.backend(), matrix).unwrap(),
        rows,
        cols,
        values,
        rhs,
    )
}
fn verify<T: DeviceScalar>(rows: &[i32], cols: &[i32], values: &[T], rhs: &[T], x: &[T], tol: f64) {
    use num_traits::ToPrimitive;
    let mut r2 = 0.0f64;
    let mut b2 = 0.0f64;
    for i in 0..rhs.len() {
        let ax = (rows[i] as usize..rows[i + 1] as usize)
            .fold(T::zero(), |s, k| s + values[k] * x[cols[k] as usize]);
        r2 = r2.hypot((rhs[i] - ax).magnitude().to_f64().unwrap());
        b2 = b2.hypot(rhs[i].magnitude().to_f64().unwrap());
    }
    let residual = if b2 == 0.0 { r2 } else { r2 / b2 };
    assert!(
        residual.is_finite() && residual <= tol,
        "independent residual={residual:e}"
    );
}

#[test]
fn cuda_resident_gmres_real_restart_reuse_and_extreme_scale() {
    let Some(pool) = pool() else { return };
    let backend = pool.backend();
    let mut workspace = CudaGmresWorkspace::<f64>::try_new(&pool, 33, 7).unwrap();
    for scale in [1.0, 1e-250, 1e250] {
        let (a, rows, cols, values, rhs) = fixture(&pool, 33, 3.0 * scale, -scale, -0.5 * scale);
        let b = upload(&pool, &rhs);
        let mut out = upload(&pool, &[f64::NAN; 33]);
        let status = workspace
            .try_solve(
                &a,
                &IdentityDevicePreconditioner,
                b.raw(),
                None,
                out.raw_mut(),
                200,
                1e-10,
            )
            .unwrap();
        assert_eq!(status.termination, CudaGmresTermination::Converged);
        assert!(status.iterations > 7);
        let mut x = vec![0.0; 33];
        backend.try_copy_d2h(out.raw(), &mut x).unwrap();
        verify(&rows, &cols, &values, &rhs, &x, 1e-10);
        let warm = upload(&pool, &x);
        let status = workspace
            .try_solve(
                &a,
                &IdentityDevicePreconditioner,
                b.raw(),
                Some(warm.raw()),
                out.raw_mut(),
                0,
                1e-10,
            )
            .unwrap();
        assert_eq!(status.termination, CudaGmresTermination::Converged);
        assert_eq!(status.iterations, 0);
        let status = workspace
            .try_solve(
                &a,
                &IdentityDevicePreconditioner,
                b.raw(),
                None,
                out.raw_mut(),
                1,
                1e-14,
            )
            .unwrap();
        assert_eq!(status.termination, CudaGmresTermination::MaxIterations);
        assert_eq!(status.iterations, 1);
    }
    let (a, _, _, _, _) = fixture(&pool, 33, 1.0, 0.0, 0.0);
    let zero = upload(&pool, &[0.0; 33]);
    let mut out = upload(&pool, &[f64::NAN; 33]);
    let status = workspace
        .try_solve(
            &a,
            &IdentityDevicePreconditioner,
            zero.raw(),
            None,
            out.raw_mut(),
            0,
            0.0,
        )
        .unwrap();
    assert_eq!(status.termination, CudaGmresTermination::Converged);
    assert_eq!(status.iterations, 0);
    let b = upload(&pool, &[1.0; 33]);
    let status = workspace
        .try_solve(
            &a,
            &IdentityDevicePreconditioner,
            b.raw(),
            None,
            out.raw_mut(),
            10,
            1e-12,
        )
        .unwrap();
    assert_eq!(status.termination, CudaGmresTermination::Converged);
    assert_eq!(status.iterations, 1);
    let nan = upload(&pool, &[f64::NAN; 33]);
    let status = workspace
        .try_solve(
            &a,
            &IdentityDevicePreconditioner,
            nan.raw(),
            None,
            out.raw_mut(),
            10,
            1e-12,
        )
        .unwrap();
    assert_eq!(status.termination, CudaGmresTermination::Nonfinite);
    let status = workspace
        .try_solve(
            &a,
            &IdentityDevicePreconditioner,
            b.raw(),
            None,
            out.raw_mut(),
            10,
            1e-12,
        )
        .unwrap();
    assert_eq!(status.termination, CudaGmresTermination::Converged);
}

struct Variable {
    calls: AtomicUsize,
}
impl DevicePreconditioner<CudaBackend, Complex64> for Variable {
    fn apply(
        &self,
        backend: &CudaBackend,
        x: &CudaBuffer<Complex64>,
        y: &mut CudaBuffer<Complex64>,
    ) {
        self.try_apply(backend, x, y).unwrap();
    }
    fn try_apply(
        &self,
        backend: &CudaBackend,
        x: &CudaBuffer<Complex64>,
        y: &mut CudaBuffer<Complex64>,
    ) -> BackendResult<()> {
        let k = self.calls.fetch_add(1, Ordering::Relaxed);
        backend.try_copy_d2d(x, y)?;
        backend.try_scale(Complex64::new(0.5 + (k % 3) as f64 * 0.2, 0.1), y)
    }
}
#[test]
fn cuda_resident_gmres_complex_flexible_and_orthogonality() {
    let Some(pool) = pool() else { return };
    let (a, rows, cols, values, rhs) = fixture(
        &pool,
        35,
        Complex64::new(3.0, 0.7),
        Complex64::new(-0.7, 0.2),
        Complex64::new(-0.3, -0.4),
    );
    let b = upload(&pool, &rhs);
    let mut out = pool.try_alloc::<Complex64>(35).unwrap();
    let mut workspace = CudaGmresWorkspace::<Complex64>::try_new(&pool, 35, 25).unwrap();
    let variable = Variable {
        calls: AtomicUsize::new(0),
    };
    let status = workspace
        .try_solve(&a, &variable, b.raw(), None, out.raw_mut(), 200, 1e-11)
        .unwrap();
    assert_eq!(status.termination, CudaGmresTermination::Converged);
    let mut x = vec![Complex64::new(0.0, 0.0); 35];
    pool.backend().try_copy_d2h(out.raw(), &mut x).unwrap();
    verify(&rows, &cols, &values, &rhs, &x, 1e-11);
    assert!(status.iterations < 25);
    let mut basis = vec![Complex64::new(0.0, 0.0); 35 * 26];
    pool.backend()
        .try_copy_d2h(workspace.basis.raw(), &mut basis)
        .unwrap();
    for i in 0..status.iterations {
        for j in 0..status.iterations {
            let dot: Complex64 = (0..35)
                .map(|k| basis[i * 35 + k].conj() * basis[j * 35 + k])
                .sum();
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (dot - expected).norm() < 1e-12,
                "orthogonality {i},{j}: {dot}"
            );
        }
    }
    assert_eq!(variable.calls.load(Ordering::Relaxed), status.iterations);
}
#[test]
fn cuda_resident_gmres_admission_quota_and_singular() {
    let Some(pool) = pool() else { return };
    assert!(matches!(
        CudaGmresWorkspace::<f32>::try_new(&pool, 10, 4),
        Err(BackendError::Unsupported { .. })
    ));
    assert!(CudaGmresWorkspace::<f64>::try_new(&pool, 0, 4).is_err());
    assert!(CudaGmresWorkspace::<f64>::try_new(&pool, 10, usize::MAX).is_err());
    let tiny = MemoryPool::new(
        CudaBackend::new_default().unwrap(),
        MemoryPoolConfig::with_cap(32),
    )
    .unwrap();
    assert!(CudaGmresWorkspace::<f64>::try_new(&tiny, 100, 20).is_err());
    assert_eq!(tiny.bytes_in_use(), 0);
    let (a, _, _, _, _) = fixture(&pool, 7, 0.0, 0.0, 0.0);
    let b = upload(&pool, &[1.0; 7]);
    let mut out = pool.try_alloc::<f64>(7).unwrap();
    let mut workspace = CudaGmresWorkspace::<f64>::try_new(&pool, 7, 4).unwrap();
    let status = workspace
        .try_solve(
            &a,
            &IdentityDevicePreconditioner,
            b.raw(),
            None,
            out.raw_mut(),
            10,
            1e-10,
        )
        .unwrap();
    assert_eq!(status.termination, CudaGmresTermination::Breakdown);
    assert!(status.true_relative_residual > 1e-10);
    let foreign = MemoryPool::new(
        CudaBackend::new_default().unwrap(),
        MemoryPoolConfig::with_cap(1 << 20),
    )
    .unwrap();
    let other = foreign.try_alloc::<f64>(7).unwrap();
    assert!(
        workspace
            .try_solve(
                &a,
                &IdentityDevicePreconditioner,
                other.raw(),
                None,
                out.raw_mut(),
                10,
                1e-10
            )
            .is_err()
    );
}

#[test]
fn cuda_resident_gmres_zero_tolerance_rejects_underflowed_relative_residual() {
    let Some(pool) = pool() else { return };
    let backend = pool.backend();
    let matrix = DeviceCsr::try_from_host(backend, 2, 2, &[0, 1, 2], &[0, 1], &[1.0, 1.0]).unwrap();
    let operator = PersistentDeviceCsr::try_from_device_csr(backend, matrix).unwrap();
    let rhs = upload(&pool, &[1e300, 0.0]);
    let guess = upload(&pool, &[1e300, 1e-300]);
    let mut out = pool.try_alloc::<f64>(2).unwrap();
    let mut workspace = CudaGmresWorkspace::<f64>::try_new(&pool, 2, 2).unwrap();
    let status = workspace
        .try_solve(
            &operator,
            &IdentityDevicePreconditioner,
            rhs.raw(),
            Some(guess.raw()),
            out.raw_mut(),
            0,
            0.0,
        )
        .unwrap();
    assert_eq!(status.termination, CudaGmresTermination::MaxIterations);
    assert_eq!(status.iterations, 0);
    let status = workspace
        .try_solve(
            &operator,
            &IdentityDevicePreconditioner,
            rhs.raw(),
            Some(guess.raw()),
            out.raw_mut(),
            2,
            0.0,
        )
        .unwrap();
    assert_eq!(status.termination, CudaGmresTermination::Converged);
    assert_eq!(status.iterations, 1);
    let mut solution = [0.0; 2];
    backend.try_copy_d2h(out.raw(), &mut solution).unwrap();
    assert_eq!(solution, [1e300, 0.0]);
}

#[test]
fn cuda_resident_gmres_complex_division_extreme_finite_quotients() {
    let Some(pool) = pool() else { return };
    let backend = pool.backend();
    // Exercise the actual device helper directly: ordinary whole-solver
    // fixtures need not generate every representable triangular-solve quotient.
    let source = format!(
        "{}\n{}",
        include_str!("kernels/gmres_resident.cu"),
        r#"
extern "C" __global__ void regression_divide(const C* a,const C* b,C* out) {
    unsigned i=threadIdx.x;
    out[i]=divide(a[i],b[i]);
}"#
    );
    let module = backend
        .context()
        .load_module(compile_ptx(source).unwrap())
        .unwrap();
    let kernel = module.load_function("regression_divide").unwrap();
    let c = Complex64::new;
    let minimum = f64::from_bits(1);
    let cases = [
        (c(1e308, 1e308), c(1.0, 1.0), c(1e308, 0.0)),
        (c(1e308, 1e308), c(1e308, 1e308), c(1.0, 0.0)),
        (c(1e-308, 1e-308), c(1.0, 1.0), c(1e-308, 0.0)),
        (c(1e-308, 1e-308), c(1e-308, 1e-308), c(1.0, 0.0)),
        (c(1.0, 1.0), c(1e308, 1e308), c(1e-308, 0.0)),
        (c(f64::MAX, minimum), c(1.0, 0.0), c(f64::MAX, minimum)),
        (c(3.0, 4.0), c(1.0, -2.0), c(-1.0, 2.0)),
    ];
    let left = upload(&pool, &cases.map(|(a, _, _)| a));
    let right = upload(&pool, &cases.map(|(_, b, _)| b));
    let mut output = pool.try_alloc::<Complex64>(cases.len()).unwrap();
    // SAFETY: exactly cases.len() threads each access one in-bounds C-compatible
    // Complex64 element in disjoint input/output allocations on this stream.
    unsafe {
        backend
            .stream()
            .launch_builder(&kernel)
            .arg(raw(left.raw()))
            .arg(raw(right.raw()))
            .arg(raw_mut(output.raw_mut()))
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (cases.len() as u32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    let mut observed = vec![c(0.0, 0.0); cases.len()];
    backend.try_copy_d2h(output.raw(), &mut observed).unwrap();
    for (got, (_, _, expected)) in observed.iter().zip(cases) {
        for (got, expected) in [(got.re, expected.re), (got.im, expected.im)] {
            assert!(
                got.is_finite(),
                "nonfinite quotient {got:?}, expected {expected:?}"
            );
            if expected == 0.0 || expected.abs() == minimum {
                assert_eq!(got, expected);
            } else {
                assert!(
                    ((got - expected) / expected).abs() <= 2e-15,
                    "quotient {got:?}, expected {expected:?}"
                );
            }
        }
    }
}

fn graph_roundtrip<T: DeviceScalar>(
    pool: &MemoryPool<CudaBackend>,
    diagonal: T,
    lower: T,
    upper: T,
    preconditioner: &dyn DevicePreconditioner<CudaBackend, T>,
) {
    let backend = pool.backend();
    let before_workspace = pool.bytes_in_use();
    {
        let mut workspace = CudaGmresWorkspace::<T>::try_new(pool, 33, 7).unwrap();
        let workspace_bytes = pool.bytes_in_use();
        for mode in [CudaGmresGraphMode::PerIndex, CudaGmresGraphMode::Masked] {
            assert!(
                workspace
                    .try_prepare_arnoldi_graphs(mode, 200, 1e-10, 0)
                    .is_err()
            );
            let prepared = workspace
                .try_prepare_arnoldi_graphs(mode, 200, 1e-10, 7)
                .unwrap();
            assert_eq!(
                prepared.graph_count,
                if mode == CudaGmresGraphMode::PerIndex {
                    7
                } else {
                    1
                }
            );
            assert_eq!(
                pool.bytes_in_use(),
                workspace_bytes,
                "capture adds no explicit device scratch"
            );
            assert!(
                workspace
                    .try_prepare_arnoldi_graphs(mode, 200, 1e-10, 7)
                    .unwrap()
                    .reused
            );
            for multiplier in [1.0f64, 2.0, 0.0, -1.0] {
                // A new fixed-pattern numeric operator and RHS reuse the same
                // graphs without capturing or retaining either external input.
                let scale = T::from_real(
                    num_traits::FromPrimitive::from_f64(1.0 + multiplier.abs()).unwrap(),
                );
                let (a, rows, cols, values, mut rhs) =
                    fixture(pool, 33, diagonal * scale, lower * scale, upper * scale);
                let multiplier =
                    T::from_real(num_traits::FromPrimitive::from_f64(multiplier).unwrap());
                for value in &mut rhs {
                    *value = *value * multiplier;
                }
                let b = upload(pool, &rhs);
                let mut out = pool.try_alloc::<T>(33).unwrap();
                let status = workspace
                    .try_solve(&a, preconditioner, b.raw(), None, out.raw_mut(), 200, 1e-10)
                    .unwrap();
                assert_eq!(status.termination, CudaGmresTermination::Converged);
                if rhs
                    .iter()
                    .any(|v| v.magnitude() != <T::Real as num_traits::Zero>::zero())
                {
                    assert!(status.iterations > 7);
                }
                let mut x = vec![T::zero(); 33];
                backend.try_copy_d2h(out.raw(), &mut x).unwrap();
                verify(&rows, &cols, &values, &rhs, &x, 1e-10);
                let warm = upload(pool, &x);
                let status = workspace
                    .try_solve(
                        &a,
                        preconditioner,
                        b.raw(),
                        Some(warm.raw()),
                        out.raw_mut(),
                        200,
                        1e-10,
                    )
                    .unwrap();
                assert_eq!(status.termination, CudaGmresTermination::Converged);
                assert_eq!(status.iterations, 0);
                let mut frozen = [0; 4];
                backend
                    .try_copy_d2h(workspace.control.raw(), &mut frozen)
                    .unwrap();
                workspace.graphs.as_ref().unwrap().entries[0]
                    .try_launch()
                    .unwrap();
                let mut after_replay = [0; 4];
                backend
                    .try_copy_d2h(workspace.control.raw(), &mut after_replay)
                    .unwrap();
                assert_eq!(
                    after_replay, frozen,
                    "replay after convergence must freeze control"
                );
                let status = workspace
                    .try_solve(&a, preconditioner, b.raw(), None, out.raw_mut(), 1, 1e-14)
                    .unwrap();
                if rhs
                    .iter()
                    .any(|v| v.magnitude() != <T::Real as num_traits::Zero>::zero())
                {
                    assert_eq!(status.termination, CudaGmresTermination::MaxIterations);
                    assert_eq!(
                        status.iterations, 1,
                        "changed graph controls must not replay stale budget"
                    );
                }
                assert!(
                    workspace
                        .try_prepare_arnoldi_graphs(mode, 200, 1e-10, 7)
                        .unwrap()
                        .reused
                );
            }
        }
        // A failed preparation does not publish a partial graph set.
        backend.inject_failure(crate::CudaFailureInjectionPoint::Launch);
        assert!(
            workspace
                .try_prepare_arnoldi_graphs(CudaGmresGraphMode::Masked, 199, 1e-10, 7)
                .is_err()
        );
        assert_eq!(
            backend.stream().capture_status().unwrap(),
            cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        );
        // The launch injection may poison the context according to its
        // established contract. Do not claim recovery on a terminal error.
        if backend.check_pending_error().is_ok() {
            assert!(
                workspace
                    .try_prepare_arnoldi_graphs(CudaGmresGraphMode::Masked, 200, 1e-10, 7)
                    .unwrap()
                    .reused
            );
        }
        workspace.clear_arnoldi_graphs();
        assert!(workspace.graphs.is_none());
    }
    assert_eq!(
        pool.bytes_in_use(),
        before_workspace,
        "graphs drop before pooled scratch refunds"
    );
}

#[test]
fn cuda_resident_gmres_graphs_restart_rhs_numeric_and_config_reuse() {
    let Some(real_pool) = pool() else { return };
    graph_roundtrip(&real_pool, 3.0, -1.0, -0.5, &IdentityDevicePreconditioner);
    // A separate backend isolates injected terminal-failure state.
    let Some(complex_pool) = pool() else { return };
    graph_roundtrip(
        &complex_pool,
        Complex64::new(3.0, 0.7),
        Complex64::new(-0.7, 0.2),
        Complex64::new(-0.3, -0.4),
        &Variable {
            calls: AtomicUsize::new(0),
        },
    );
}
