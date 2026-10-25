//! Matched CPU PCG whole-solve measurements with independent residual certification.

// Rust guideline compliant 2026-02-21
use serde_json::json;
use sha2::{Digest, Sha256};
use sonium_compute::pcg::cpu_fused::CpuPcgJacobiWorkspace;
use sonium_compute::{
    Backend, CpuBackend, DeviceCsr, MemoryPool, MemoryPoolConfig, PcgBackendConfig,
    PcgBackendWorkspace, PersistentDeviceCsr, PointJacobiBackend, ReductionMode,
    pcg_backend_preconditioned,
};
use std::error::Error;
use std::time::Instant;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    let n: usize = args
        .get(1)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(100_000);
    let threads: usize = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(1);
    let samples: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(10);
    if n == 0 || n > 8_000_000 || threads == 0 || samples < 10 {
        return Err("require1<=n<=8000000,threads>0,samples>=10".into());
    }
    let worker_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let output = worker_pool
        .install(|| run(n, threads, samples))
        .map_err(std::io::Error::other)?;
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}

fn run(n: usize, threads: usize, samples: usize) -> Result<serde_json::Value, String> {
    let execute = || -> Result<serde_json::Value, Box<dyn Error>> {
        let start = Instant::now();
        let pool = MemoryPool::new(CpuBackend::new(), MemoryPoolConfig::with_cap(2 << 30))?;
        let cpu = pool.backend();
        let mut rows = Vec::with_capacity(n + 1);
        let mut cols = Vec::with_capacity(3 * n);
        let mut vals = Vec::with_capacity(3 * n);
        for i in 0..n {
            rows.push(i32::try_from(cols.len())?);
            if i > 0 {
                cols.push(i32::try_from(i - 1)?);
                vals.push(-1.0f64);
            }
            cols.push(i32::try_from(i)?);
            vals.push(3.0);
            if i + 1 < n {
                cols.push(i32::try_from(i + 1)?);
                vals.push(-1.0);
            }
        }
        rows.push(i32::try_from(cols.len())?);
        let expected: Vec<_> = (0..n)
            .map(|i| 1.0 + ((i * 17 + 23) % 97) as f64 / 97.0)
            .collect();
        let mut rhs_host = vec![0.0; n];
        for i in 0..n {
            for k in rows[i] as usize..rows[i + 1] as usize {
                rhs_host[i] += vals[k] * expected[cols[k] as usize];
            }
        }
        let mut digest = Sha256::new();
        for value in &rows {
            digest.update(value.to_le_bytes());
        }
        for value in &cols {
            digest.update(value.to_le_bytes());
        }
        for value in &vals {
            digest.update(value.to_le_bytes());
        }
        for value in &rhs_host {
            digest.update(value.to_le_bytes());
        }
        let fixture_hash = format!("{:x}", digest.finalize());
        let matrix = DeviceCsr::try_from_host(cpu, n, n, &rows, &cols, &vals)?;
        let matrix = PersistentDeviceCsr::try_from_device_csr(cpu, matrix)?;
        let jacobi = PointJacobiBackend::from_csr_host(cpu, n, &rows, &cols, &vals);
        let mut rhs = pool.try_alloc::<f64>(n)?;
        let mut output = pool.try_alloc::<f64>(n)?;
        cpu.try_copy_h2d(&rhs_host, rhs.raw_mut())?;
        let mut baseline = PcgBackendWorkspace::new(n);
        let mut candidate =
            CpuPcgJacobiWorkspace::try_new(&pool, &vec![1.0 / 3.0; n], ReductionMode::Fast)?;
        let setup_ms = start.elapsed().as_secs_f64() * 1000.0;
        let config = PcgBackendConfig {
            max_iterations: 200,
            tolerance: 1e-8,
        };
        let mut measurements = Vec::new();
        for round in 0..3 {
            for sample in 0..=samples {
                let order = if (round + sample) % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                };
                for fused in order {
                    let start = Instant::now();
                    let status = if fused {
                        candidate.try_solve(
                            cpu,
                            &matrix,
                            rhs.raw(),
                            None,
                            output.raw_mut(),
                            &config,
                        )?
                    } else {
                        pcg_backend_preconditioned(
                            cpu,
                            &pool,
                            &mut baseline,
                            &matrix,
                            &jacobi,
                            rhs.raw(),
                            None,
                            output.raw_mut(),
                            &config,
                        )?
                    };
                    let solve_ms = start.elapsed().as_secs_f64() * 1000.0;
                    let mut rr = 0.0;
                    let mut bb = 0.0;
                    let mut residual_inf = 0.0f64;
                    let mut x_inf = 0.0f64;
                    let mut b_inf = 0.0f64;
                    let mut a_inf = 0.0f64;
                    let x = output.raw().as_slice();
                    for i in 0..n {
                        let mut ax = 0.0;
                        let mut row_norm = 0.0;
                        for k in rows[i] as usize..rows[i + 1] as usize {
                            ax += vals[k] * x[cols[k] as usize];
                            row_norm += vals[k].abs();
                        }
                        let residual = rhs_host[i] - ax;
                        rr += residual * residual;
                        bb += rhs_host[i] * rhs_host[i];
                        residual_inf = residual_inf.max(residual.abs());
                        x_inf = x_inf.max(x[i].abs());
                        b_inf = b_inf.max(rhs_host[i].abs());
                        a_inf = a_inf.max(row_norm);
                    }
                    let relative = (rr / bb).sqrt();
                    let backward = residual_inf / (a_inf * x_inf + b_inf);
                    if !status.converged
                        || !relative.is_finite()
                        || relative > config.tolerance
                        || !backward.is_finite()
                    {
                        return Err(format!("uncertified sample: fused={fused},residual={relative},status={status:?}").into());
                    }
                    measurements.push(json!({"round":round,"sample":sample,"variant":if fused{"fused"}else{"baseline"},"timing_scope":if sample==0{"warmup"}else{"zero_start_solve"},"solve_ms":solve_ms,"iterations":status.iterations,"termination":"converged","true_relative_residual":relative,"backward_error":backward}));
                }
            }
        }
        Ok(
            json!({"task_id":"P6","fixture_sha256_le_arrays":fixture_hash,"fixture":"screened_poisson_1d_modular_solution_v1","n":n,"nnz":vals.len(),"dtype":"f64","threads":threads,"preconditioner":"same Jacobi inverse diagonal1/3","mode":"Fast; fused fixed4096-element reduction chunks, baseline native SIMD BLAS","tolerance":config.tolerance,"setup_ms":setup_ms,"candidate_scope":"zero-start reset and solve plus one final true residual SpMV; baseline original solver, independent host certificate excluded equally","first_touch":"host allocations touched during setup; placement controlled externally if numactl available","samples":measurements}),
        )
    };
    execute().map_err(|e| e.to_string())
}
