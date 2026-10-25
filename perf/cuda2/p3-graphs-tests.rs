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
#[expect(
    clippy::type_complexity,
    reason = "independent raw CSR reference arrays remain explicit"
)]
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
        assert_eq!(workspace.shape(), (33, 7));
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
            assert_eq!(prepared.mode, mode);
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
                assert!(
                    status.true_relative_residual.is_finite()
                        && status.true_relative_residual <= 1e-10
                );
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
                assert!(
                    status.true_relative_residual.is_finite()
                        && status.true_relative_residual <= 1e-10
                );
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
