//! Numerically certified CUDA2 smoke measurements using existing resident solvers.

// Rust guideline compliant 2026-02-21
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sonium_compute::gmres::{
    GmresBackendConfig, GmresWorkspace, IdentityBackendPreconditioner,
    gmres_backend_preconditioned_pooled_with_workspace,
};
use sonium_compute::{
    Backend, CpuBackend, DeviceCsr, MemoryPool, MemoryPoolConfig, PcgBackendConfig,
    PcgBackendWorkspace, PersistentDeviceCsr, PointJacobiBackend, pcg_backend_preconditioned,
};
use std::error::Error;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const TOLERANCE: f64 = 1e-8;
const MAX_ITERATIONS: usize = 200;

fn run<B: Backend>(backend: B, device: &str, n: usize, samples: usize) -> Result<Value> {
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(1 << 30))?;
    let backend = pool.backend();
    // Screened 1D Poisson, equivalent to linear finite-element stiffness plus
    // diagonal reaction. Nonsymmetric GMRES variant changes the upper stencil.
    let mut results = Vec::new();
    for solver in ["pcg", "gmres"] {
        let mut rows = Vec::with_capacity(n + 1);
        let mut columns = Vec::with_capacity(3 * n);
        let mut values = Vec::with_capacity(3 * n);
        for i in 0..n {
            rows.push(i32::try_from(columns.len())?);
            if i > 0 {
                columns.push(i32::try_from(i - 1)?);
                values.push(-1.0);
            }
            columns.push(i32::try_from(i)?);
            values.push(3.0);
            if i + 1 < n {
                columns.push(i32::try_from(i + 1)?);
                values.push(if solver == "pcg" { -1.0 } else { -0.5 });
            }
        }
        rows.push(i32::try_from(columns.len())?);
        // Integer modular sequence is fixed across platforms and invocations.
        let expected: Vec<_> = (0..n)
            .map(|i| 1.0 + ((i * 17 + 23) % 97) as f64 / 97.0)
            .collect();
        let mut rhs = vec![0.0; n];
        let mut matrix_inf = 0.0_f64;
        for i in 0..n {
            let mut sum = 0.0;
            for k in rows[i] as usize..rows[i + 1] as usize {
                rhs[i] += values[k] * expected[columns[k] as usize];
                sum += values[k].abs();
            }
            matrix_inf = matrix_inf.max(sum);
        }
        let fixture = json!({"rows": rows, "columns": columns, "values": values, "rhs": rhs});
        let fixture_hash = format!("{:x}", Sha256::digest(serde_json::to_vec(&fixture)?));
        let start = Instant::now();
        let matrix = DeviceCsr::try_from_host(backend, n, n, &rows, &columns, &values)?;
        let matrix = PersistentDeviceCsr::try_from_device_csr(backend, matrix)?;
        let jacobi = PointJacobiBackend::from_csr_host(backend, n, &rows, &columns, &values);
        let mut b = pool.try_alloc::<f64>(n)?;
        let mut out = pool.try_alloc::<f64>(n)?;
        backend.try_copy_h2d(&rhs, b.raw_mut())?;
        let mut pcg_workspace = PcgBackendWorkspace::new(n);
        let mut gmres_workspace = GmresWorkspace::new(n);
        backend.try_synchronize()?;
        let setup_ms = start.elapsed().as_secs_f64() * 1000.0;
        let mut measurements = Vec::new();
        let mut actual = vec![0.0; n];
        // First solve charges workspace allocation/JIT separately. Every solve
        // uses x0=None; an already converged solution is never a warm start.
        for sample in 0..=samples {
            backend.try_synchronize()?;
            let start = Instant::now();
            let (converged, iterations, recursive) = if solver == "pcg" {
                let s = pcg_backend_preconditioned(
                    backend,
                    &pool,
                    &mut pcg_workspace,
                    &matrix,
                    &jacobi,
                    b.raw(),
                    None,
                    out.raw_mut(),
                    &PcgBackendConfig {
                        max_iterations: MAX_ITERATIONS,
                        tolerance: TOLERANCE,
                    },
                )?;
                (s.converged, s.iterations, s.final_residual)
            } else {
                let s = gmres_backend_preconditioned_pooled_with_workspace(
                    &pool,
                    &mut gmres_workspace,
                    &matrix,
                    &IdentityBackendPreconditioner,
                    b.raw(),
                    None,
                    out.raw_mut(),
                    &GmresBackendConfig {
                        max_iterations: MAX_ITERATIONS,
                        tolerance: TOLERANCE,
                    },
                )?;
                (s.converged, s.iterations, s.projected_residual)
            };
            backend.try_synchronize()?;
            let solve_ms = start.elapsed().as_secs_f64() * 1000.0;
            let start = Instant::now();
            backend.try_copy_d2h(out.raw(), &mut actual)?;
            backend.try_synchronize()?;
            let download_ms = start.elapsed().as_secs_f64() * 1000.0;
            let mut residual_sq = 0.0;
            let mut residual_inf = 0.0_f64;
            for i in 0..n {
                let ax: f64 = (rows[i] as usize..rows[i + 1] as usize)
                    .map(|k| values[k] * actual[columns[k] as usize])
                    .sum();
                let residual = rhs[i] - ax;
                residual_sq += residual * residual;
                residual_inf = residual_inf.max(residual.abs());
            }
            let true_residual = (residual_sq / rhs.iter().map(|v| v * v).sum::<f64>()).sqrt();
            let norm = |x: &[f64]| x.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
            let backward_error = residual_inf / (matrix_inf * norm(&actual) + norm(&rhs));
            if !converged
                || !true_residual.is_finite()
                || true_residual > TOLERANCE
                || !backward_error.is_finite()
            {
                return Err(format!("invalid {solver} sample {sample}: converged={converged}, true residual={true_residual}").into());
            }
            measurements.push(json!({"sample": sample, "timing_scope": if sample == 0 {"first_solve"} else {"warm_resident_solve"},
                "solve_ms": solve_ms, "download_ms": download_ms, "iterations": iterations,
                "termination": "converged", "recurrence_relative_residual": recursive,
                "true_relative_residual": true_residual, "backward_error": backward_error}));
        }
        results.push(json!({"task_id": "P0", "fixture": if solver == "pcg" {"screened_poisson_1d"} else {"nonsymmetric_tridiagonal"},
            "fixture_hash": fixture_hash, "device": device, "solver": solver, "dtype": "f64", "arithmetic_mode": "full_precision",
            "shape": [n,n], "nnz": values.len(), "nrhs": 1, "preconditioner": if solver == "pcg" {"jacobi"} else {"identity"},
            "tolerance": TOLERANCE, "max_iterations": MAX_ITERATIONS, "setup_ms": setup_ms,
            "refresh_ms": null, "peak_bytes": null, "launches": null, "host_syncs": null,
            "h2d_bytes": null, "d2h_bytes": null, "baseline_id": null, "speedup": null, "uncertainty": null,
            "decision": "baseline_only", "samples": measurements}));
    }
    Ok(json!({"rows": results}))
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let device = args.get(1).map(String::as_str).unwrap_or("cpu");
    let n: usize = args.get(2).map(|v| v.parse()).transpose()?.unwrap_or(1024);
    let samples: usize = args.get(3).map(|v| v.parse()).transpose()?.unwrap_or(10);
    if n == 0 || n > 500_000 || samples < 10 {
        return Err("require 1 <= n <= 500000 and samples >= 10".into());
    }
    let output = match device {
        "cpu" => run(CpuBackend::new(), device, n, samples)?,
        #[cfg(feature = "cuda")]
        "cuda" => run(
            sonium_compute::CudaBackend::new_default()?,
            device,
            n,
            samples,
        )?,
        _ => {
            return Err(
                "unsupported backend; build --features cuda for CUDA (no CPU fallback)".into(),
            );
        }
    };
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}
