//! Matched sparse residual/norm and multi-RHS application experiments.

// Rust guideline compliant 2026-02-21
#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use sha2::{Digest, Sha256};
    use sonium_compute::cuda::CudaResidualNorm;
    use sonium_compute::{
        Backend, CudaBackend, DeviceCsr, MemoryPool, MemoryPoolConfig, PersistentDeviceCsr,
        ReductionMode,
    };
    use std::time::Instant;
    let args: Vec<_> = std::env::args().collect();
    let n: usize = args.get(1).map(|s| s.parse()).transpose()?.unwrap_or(10000);
    let family = args.get(2).map(String::as_str).unwrap_or("regular");
    let nrhs: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(4);
    let samples: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(10);
    if !(1024..=1_000_000).contains(&n)
        || !["regular", "skewed", "block"].contains(&family)
        || ![1, 4, 16, 32].contains(&nrhs)
        || samples < 10
    {
        return Err(
            "require 1024<=N<=1000000, regular/skewed/block, NRHS=1/4/16/32, SAMPLES>=10".into(),
        );
    }
    let backend = CudaBackend::new_default()?.try_with_csr_preprocessing(true)?;
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(2 << 30))?;
    let backend = pool.backend();
    let mut rows = vec![0i32];
    let mut cols = Vec::<i32>::new();
    let mut values = Vec::<f64>::new();
    for row in 0..n {
        let mut entries = Vec::new();
        match family {
            "regular" => {
                for offset in [-32i64, -1, 0, 1, 32] {
                    let col = row as i64 + offset;
                    if (0..n as i64).contains(&col) {
                        entries.push((col as usize, if offset == 0 { 6.0 } else { -1.0 }));
                    }
                }
            }
            "skewed" => {
                // Real empty rows, with occasional very long rows and many short ones.
                let count = if row % 11 == 0 {
                    0
                } else if row % 97 == 0 {
                    1024.min(n)
                } else {
                    1 + row % 7
                };
                for k in 0..count {
                    entries.push(((row + k) % n, if k == 0 { 4.0 } else { -0.25 }));
                }
            }
            _ => {
                // Genuine dense 4x4 blocks, with irregular tail block if needed.
                for col in row / 4 * 4..(row / 4 * 4 + 4).min(n) {
                    entries.push((col, if row == col { 5.0 } else { -0.5 }));
                }
            }
        }
        entries.sort_unstable_by_key(|(col, _)| *col);
        for (col, value) in entries {
            cols.push(i32::try_from(col)?);
            values.push(value);
        }
        rows.push(i32::try_from(values.len())?);
    }
    let host_x: Vec<f64> = (0..n).map(|i| 1.0 + (i * 17 % 97) as f64 / 97.0).collect();
    let apply_host = |values: &[f64], x: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|row| {
                (rows[row] as usize..rows[row + 1] as usize)
                    .map(|k| values[k] * x[cols[k] as usize])
                    .sum()
            })
            .collect()
    };
    let host_ax = apply_host(&values, &host_x);
    let host_b: Vec<_> = host_ax
        .iter()
        .enumerate()
        .map(|(i, ax)| ax + 0.25 + (i % 13) as f64 / 7.0)
        .collect();
    let expected_norm = host_b
        .iter()
        .zip(&host_ax)
        .fold(0.0_f64, |norm, (b, ax)| norm.hypot(b - ax));
    let mut hash = Sha256::new();
    for v in &rows {
        hash.update(v.to_le_bytes());
    }
    for v in &cols {
        hash.update(v.to_le_bytes());
    }
    for v in values.iter().chain(&host_x).chain(&host_b) {
        hash.update(v.to_le_bytes());
    }
    let fixture_hash = format!("{:x}", hash.finalize());
    let start = Instant::now();
    let matrix = DeviceCsr::try_from_host(backend, n, n, &rows, &cols, &values)?;
    let mut matrix = PersistentDeviceCsr::try_from_device_csr(backend, matrix)?;
    let mut x = pool.try_alloc::<f64>(n)?;
    let mut b = pool.try_alloc::<f64>(n)?;
    let mut out = pool.try_alloc::<f64>(n)?;
    backend.try_copy_h2d(&host_x, x.raw_mut())?;
    backend.try_copy_h2d(&host_b, b.raw_mut())?;
    let mut fused = CudaResidualNorm::<f64>::try_new(&pool, n)?;
    backend.try_synchronize()?;
    let setup_ms = start.elapsed().as_secs_f64() * 1000.0;
    for _ in 0..3 {
        matrix.try_residual(backend, x.raw(), b.raw(), out.raw_mut())?;
        backend.try_nrm2_with_mode(ReductionMode::Fast, out.raw())?;
        matrix.try_apply(backend, x.raw(), out.raw_mut())?;
        fused.try_update(backend, b.raw(), out.raw_mut())?;
    }
    backend.try_synchronize()?;
    let mut residual_samples = Vec::new();
    for round in 0..3 {
        for sample in 0..samples {
            for candidate in if (round + sample) % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                backend.try_synchronize()?;
                let before = backend.begin_runtime_stats();
                let start = Instant::now();
                let observed = if candidate {
                    matrix.try_apply(backend, x.raw(), out.raw_mut())?;
                    fused.try_update(backend, b.raw(), out.raw_mut())?;
                    let mut norm = [0.0];
                    backend.try_copy_d2h(fused.norm(), &mut norm)?;
                    norm[0]
                } else {
                    matrix.try_residual(backend, x.raw(), b.raw(), out.raw_mut())?;
                    backend.try_nrm2_with_mode(ReductionMode::Fast, out.raw())?
                };
                backend.try_synchronize()?;
                let solve_ms = start.elapsed().as_secs_f64() * 1000.0;
                let stats = backend.runtime_stats_since(before);
                let mut actual = vec![0.0; n];
                backend.try_copy_d2h(out.raw(), &mut actual)?;
                let error = actual
                    .iter()
                    .zip(host_b.iter().zip(&host_ax))
                    .map(|(r, (b, ax))| (r - (b - ax)).abs())
                    .fold(0.0_f64, f64::max);
                if error > 1e-11 || (observed / expected_norm - 1.0).abs() > 1e-11 {
                    return Err(format!(
                        "invalid residual/norm {family}: {error} {observed} vs {expected_norm}"
                    )
                    .into());
                }
                residual_samples.push(serde_json::json!({"round":round,"sample":sample,"candidate":candidate,"solve_ms":solve_ms,"norm":observed,"relative_norm_error":(observed/expected_norm-1.0).abs(),"residual_max_error":error,"launches":stats.kernel_launches,"library_operations":stats.library_operations,"allocations":stats.allocation_operations,"d2h_bytes":stats.transfer.d2h_bytes,"h2d_bytes":stats.transfer.h2d_bytes}));
            }
        }
    }
    let start = Instant::now();
    let host_block: Vec<_> = (0..nrhs)
        .flat_map(|rhs| host_x.iter().map(move |x| x * (rhs + 1) as f64))
        .collect();
    let packing_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut block_x = pool.try_alloc::<f64>(n * nrhs)?;
    let mut block_y = pool.try_alloc::<f64>(n * nrhs)?;
    backend.try_copy_h2d(&host_block, block_x.raw_mut())?;
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for col in host_block.chunks_exact(n) {
        let mut v = pool.try_alloc::<f64>(n)?;
        backend.try_copy_h2d(col, v.raw_mut())?;
        xs.push(v);
        ys.push(pool.try_alloc::<f64>(n)?);
    }
    for _ in 0..3 {
        for (x, y) in xs.iter().zip(&mut ys) {
            matrix.try_apply(backend, x.raw(), y.raw_mut())?;
        }
        matrix.try_apply_colmajor(backend, nrhs, block_x.raw(), block_y.raw_mut())?;
    }
    backend.try_synchronize()?;
    let mut spmm_samples = Vec::new();
    for round in 0..3 {
        for sample in 0..samples {
            for candidate in if (round + sample) % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                backend.try_synchronize()?;
                let before = backend.begin_runtime_stats();
                let start = Instant::now();
                if candidate {
                    matrix.try_apply_colmajor(backend, nrhs, block_x.raw(), block_y.raw_mut())?;
                } else {
                    for (x, y) in xs.iter().zip(&mut ys) {
                        matrix.try_apply(backend, x.raw(), y.raw_mut())?;
                    }
                }
                backend.try_synchronize()?;
                let solve_ms = start.elapsed().as_secs_f64() * 1000.0;
                let stats = backend.runtime_stats_since(before);
                let mut actual = vec![0.0; n * nrhs];
                if candidate {
                    backend.try_copy_d2h(block_y.raw(), &mut actual)?;
                } else {
                    for (y, col) in ys.iter().zip(actual.chunks_exact_mut(n)) {
                        backend.try_copy_d2h(y.raw(), col)?;
                    }
                }
                let mut max_error = 0.0_f64;
                for (rhs, col) in actual.chunks_exact(n).enumerate() {
                    for (value, expected) in col.iter().zip(&host_ax) {
                        max_error = max_error.max((value - expected * (rhs + 1) as f64).abs());
                    }
                }
                if max_error > 1e-9 {
                    return Err(format!("invalid SpMM result {max_error}").into());
                }
                spmm_samples.push(serde_json::json!({"round":round,"sample":sample,"candidate":candidate,"solve_ms":solve_ms,"max_error":max_error,"allocations":stats.allocation_operations,"library_operations":stats.library_operations}));
            }
        }
    }
    // Fixed-pattern numeric refresh must preserve the vendor descriptor and
    // produce the new physical operation. Structural replacement uses a new CSR.
    let refreshed: Vec<_> = values.iter().map(|v| v * 1.25).collect();
    let start = Instant::now();
    matrix.try_copy_values_from_host(backend, &refreshed)?;
    backend.try_synchronize()?;
    let refresh_ms = start.elapsed().as_secs_f64() * 1000.0;
    matrix.try_apply(backend, x.raw(), out.raw_mut())?;
    let mut actual = vec![0.0; n];
    backend.try_copy_d2h(out.raw(), &mut actual)?;
    let refreshed_error = actual
        .iter()
        .zip(apply_host(&refreshed, &host_x))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    if refreshed_error > 1e-10 {
        return Err(format!("numeric refresh invalid: {refreshed_error}").into());
    }
    let bad_update_rejected = matrix
        .try_copy_values_from_host(backend, &values[..values.len().saturating_sub(1)])
        .is_err();
    if !bad_update_rejected {
        return Err("invalid numeric update admitted".into());
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &serde_json::json!({"task_id":"P5","fixture_hash":fixture_hash,"family":family,"n":n,"nnz":values.len(),"nrhs":nrhs,"dtype":"f64","arithmetic_mode":"full_precision","setup_ms":setup_ms,"packing_ms":packing_ms,"refresh_ms":refresh_ms,"refresh_max_error":refreshed_error,"bad_update_rejected":bad_update_rejected,"fused_scratch_bytes":fused.scratch_bytes(),"timing_scope":"resident full operation; scalar norm observation included equally for residual case","residual_samples":residual_samples,"spmm_samples":spmm_samples})
        )?
    );
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("cuda2_sparse_reuse requires --features cuda; no CPU fallback");
    std::process::exit(1);
}
