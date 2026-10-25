//! Separate host-scalar vector-fusion, device-control and graph experiments.

// Rust guideline compliant 2026-02-21
#[cfg(feature = "cuda")]
#[path = "cuda2_pcg_vector/host.rs"]
mod host;

#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use sonium_compute::cuda::CudaPcgPrepared;
    use sonium_compute::{
        Backend, CudaBackend, DeviceCsr, MemoryPool, MemoryPoolConfig, PcgBackendConfig,
        PcgBackendWorkspace, PersistentDeviceCsr, PointJacobiBackend, pcg_backend_preconditioned,
    };
    use std::time::Instant;
    let args: Vec<_> = std::env::args().collect();
    let n: usize = args.get(1).map(|v| v.parse()).transpose()?.unwrap_or(1024);
    if n == 0 || n > 500_000 {
        return Err("require n in 1..=500000".into());
    }
    let pool = MemoryPool::new(
        CudaBackend::new_default()?,
        MemoryPoolConfig::with_cap(1 << 30),
    )?;
    let backend = pool.backend();
    let mut rows = vec![0];
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for i in 0..n {
        if i > 0 {
            cols.push((i - 1) as i32);
            vals.push(-1.0);
        }
        cols.push(i as i32);
        vals.push(3.0);
        if i + 1 < n {
            cols.push((i + 1) as i32);
            vals.push(-1.0);
        }
        rows.push(cols.len() as i32);
    }
    let expected: Vec<_> = (0..n)
        .map(|i| 1.0 + ((i * 17 + 23) % 97) as f64 / 97.0)
        .collect();
    let mut rhs = vec![0.0; n];
    for i in 0..n {
        for k in rows[i] as usize..rows[i + 1] as usize {
            rhs[i] += vals[k] * expected[cols[k] as usize];
        }
    }
    let fixture = json!({"rows":rows,"columns":cols,"values":vals,"rhs":rhs});
    let hash = format!("{:x}", Sha256::digest(serde_json::to_vec(&fixture)?));
    let make_matrix = || -> sonium_compute::BackendResult<_> {
        PersistentDeviceCsr::try_from_device_csr(
            backend,
            DeviceCsr::try_from_host(backend, n, n, &rows, &cols, &vals)?,
        )
    };
    let mut b = pool.try_alloc::<f64>(n)?;
    let mut out = pool.try_alloc::<f64>(n)?;
    backend.try_copy_h2d(&rhs, b.raw_mut())?;
    let matrix = make_matrix()?;
    let jacobi = PointJacobiBackend::from_csr_host(backend, n, &rows, &cols, &vals);
    let config = PcgBackendConfig {
        max_iterations: 200,
        tolerance: 1e-8,
    };
    let mut workspace = PcgBackendWorkspace::new(n);
    let host_matrix = make_matrix()?;
    let host_start = Instant::now();
    let mut host_candidate = host::HostScalarPcg::new(&pool, host_matrix, &vec![1.0 / 3.0; n])?;
    let host_prepare_ms = host_start.elapsed().as_secs_f64() * 1000.0;
    let mut setups = Vec::new();
    let mut candidates = Vec::new();
    for replay in [false, true] {
        let matrix = make_matrix()?;
        let start = Instant::now();
        let c = CudaPcgPrepared::try_new(&pool, matrix, &vec![1.0 / 3.0; n], 1e-8, 200, replay)?;
        setups.push(start.elapsed().as_secs_f64() * 1000.0);
        candidates.push(c);
    }
    let mut records = Vec::new();
    let mut actual = vec![0.0; n];
    // A warmup for each mode covers lazy library/module/workspace preparation.
    // Warm rows all reset to zero and reuse the identical resident RHS.
    for round in 0..=3 {
        for sample in 0..if round == 0 { 1 } else { 10 } {
            for mode in 0..4 {
                backend.try_synchronize()?;
                let stats = backend.begin_runtime_stats();
                let start = Instant::now();
                let (iterations, status, recursive) = if mode == 0 {
                    let s = pcg_backend_preconditioned(
                        backend,
                        &pool,
                        &mut workspace,
                        &matrix,
                        &jacobi,
                        b.raw(),
                        None,
                        out.raw_mut(),
                        &config,
                    )?;
                    (
                        s.iterations,
                        if s.converged { 1 } else { 4 },
                        s.final_residual,
                    )
                } else if mode == 1 {
                    host_candidate.solve(b.raw(), 1e-8, 200)?
                } else {
                    let c = &mut candidates[mode - 2];
                    c.try_reset_device(b.raw(), None)?;
                    let s = c.try_solve()?;
                    (s.iterations, s.status, s.residual_norm / s.rhs_norm)
                };
                backend.try_synchronize()?;
                let solve_ms = start.elapsed().as_secs_f64() * 1000.0;
                let stats = backend.runtime_stats_since(stats);
                let start = Instant::now();
                if mode == 0 {
                    backend.try_copy_d2h(out.raw(), &mut actual)?;
                } else if mode == 1 {
                    host_candidate.download(&mut actual)?;
                } else {
                    candidates[mode - 2].try_download_solution(&mut actual)?;
                }
                backend.try_synchronize()?;
                let download_ms = start.elapsed().as_secs_f64() * 1000.0;
                let mut rn = 0.0_f64;
                let mut bn = 0.0_f64;
                let mut ri = 0.0_f64;
                let mut ai = 0.0_f64;
                let mut xi = 0.0_f64;
                let mut bi = 0.0_f64;
                for i in 0..n {
                    let mut ax = 0.0;
                    let mut rownorm = 0.0;
                    for k in rows[i] as usize..rows[i + 1] as usize {
                        ax += vals[k] * actual[cols[k] as usize];
                        rownorm += vals[k].abs();
                    }
                    rn = rn.hypot(rhs[i] - ax);
                    bn = bn.hypot(rhs[i]);
                    ri = ri.max((rhs[i] - ax).abs());
                    ai = ai.max(rownorm);
                    xi = xi.max(actual[i].abs());
                    bi = bi.max(rhs[i].abs());
                }
                let tr = rn / bn;
                let be = ri / (ai * xi + bi);
                if status != 1 || !tr.is_finite() || tr > 1e-8 || !be.is_finite() {
                    return Err(format!("mode{mode} status{status} true_residual{tr}").into());
                }
                records.push(json!({"round":round,"sample":sample,"mode":(["baseline_unfused_host_scalars","fused_vectors_host_scalars","fused_device_scalars","fused_device_scalars_graph"][mode]),
            "timing_scope":if round==0{"first_solve"}else{"warm_resident_solve_including_reset"},"solve_ms":solve_ms,"download_ms":download_ms,
            "iterations":iterations,"termination":"converged","recurrence_relative_residual":recursive,"true_relative_residual":tr,"backward_error":be,
            "allocation_operations":stats.allocation_operations,"staging_allocation_operations":stats.staging_allocation_operations,"host_syncs":null,"explicit_synchronize_calls":stats.synchronization_calls,
            "launches":null,"tracked_host_kernel_submissions":stats.kernel_launches,"library_operations":stats.library_operations,"h2d_bytes":null,"d2h_bytes":null,"tracked_buffer_h2d_bytes":stats.transfer.h2d_bytes,"tracked_buffer_d2h_bytes":stats.transfer.d2h_bytes}));
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"task_id":"P2-A-separate","fixture":"screened_poisson_1d","fixture_hash":hash,"dtype":"f64","arithmetic_mode":"full_precision",
        "shape":[n,n],"nnz":vals.len(),"nrhs":1,"preconditioner":"jacobi","tolerance":1e-8,"max_iterations":200,
        "host_vector_prepare_ms":host_prepare_ms,"candidate_prepare_ms":setups,"setup_scope":"candidate compile+scratch+vendor preprocess+capture; matrix upload excluded for all modes",
        "reset_scope":"all modes zero initial guess, resident identical RHS; device-control candidates additionally copy RHS device-to-device; host-vector baseline directly borrows resident RHS; reset included",
        "host_control_note":"alpha/beta/curvature/stopping on host; cuBLAS p^Tq readback + fused rho/norm host readback; scalar kernel args not H2D uploads; parallel partial finalization; no capture",
        "graph_scope":"custom phases captured privately; cuSPARSE outside graph on backend stream; replay/upload backend stream",
        "profiling_note":"launch/sync/transfer totals unavailable without profiler; tracked counters omit vendor scalar downloads and expanded graph nodes",
        "samples":records})
        )?
    );
    Ok(())
}
#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("cuda2_pcg requires --features cuda; no CPU fallback");
    std::process::exit(1);
}
