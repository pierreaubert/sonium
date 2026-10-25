//! Matched retained c64 LU: repeated vector solves versus one matrix-RHS solve.
//!
//! Run with `--features cuda -- N NRHS SAMPLES`; output preserves raw samples.
//! Preparation and host packing are timed separately. Resident timings include
//! the same final synchronization and preserve the immutable RHS in both paths.

// Rust guideline compliant 2026-02-21
#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use num_complex::Complex64;
    use sha2::{Digest, Sha256};
    use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig, Transpose};
    use std::time::Instant;
    let args: Vec<_> = std::env::args().collect();
    let parse = |index: usize, default: usize| -> Result<usize, Box<dyn std::error::Error>> {
        Ok(args
            .get(index)
            .map(|s| s.parse())
            .transpose()?
            .unwrap_or(default))
    };
    let n = parse(1, 32)?;
    let nrhs = parse(2, 4)?;
    let samples = parse(3, 10)?;
    if !(2..=4096).contains(&n) || !(1..=32).contains(&nrhs) || samples < 10 {
        return Err("expected 2<=N<=4096, 1<=NRHS<=32, SAMPLES>=10".into());
    }
    let backend = CudaBackend::new_default()?;
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(1 << 30))?;
    let backend = pool.backend();
    let start = Instant::now();
    let mut a = vec![Complex64::new(0.0, 0.0); n * n];
    for j in 0..n {
        for i in 0..n {
            a[i + j * n] = if i == j {
                Complex64::new(n as f64 + 2.0, 0.5)
            } else {
                Complex64::new(((i * 13 + j * 7) % 19) as f64 / 19.0 - 0.5, 0.02)
            };
        }
    }
    let expected: Vec<_> = (0..n * nrhs)
        .map(|i| Complex64::new((i % 11) as f64 / 11.0, (i % 7) as f64 / 13.0))
        .collect();
    let mut packed = vec![Complex64::new(0.0, 0.0); n * nrhs];
    for col in 0..nrhs {
        for row in 0..n {
            for k in 0..n {
                packed[row + col * n] += a[row + k * n] * expected[k + col * n];
            }
        }
    }
    let fixture_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut hash = Sha256::new();
    for value in a.iter().chain(&packed) {
        hash.update(value.re.to_le_bytes());
        hash.update(value.im.to_le_bytes());
    }
    let fixture_hash = format!("{:x}", hash.finalize());
    let a_inf = (0..n)
        .map(|row| (0..n).map(|col| a[row + col * n].norm()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    let start = Instant::now();
    let lu = backend.dense_lu_c64_from_column_major(n, &a)?;
    let mut block_rhs = pool.try_alloc::<Complex64>(n * nrhs)?;
    let mut block_out = pool.try_alloc::<Complex64>(n * nrhs)?;
    let mut rhs = Vec::new();
    let mut outputs = Vec::new();
    for column in packed.chunks_exact(n) {
        let mut buffer = pool.try_alloc::<Complex64>(n)?;
        backend.try_copy_h2d(column, buffer.raw_mut())?;
        rhs.push(buffer);
        outputs.push(pool.try_alloc::<Complex64>(n)?);
    }
    backend.try_copy_h2d(&packed, block_rhs.raw_mut())?;
    backend.synchronize()?;
    let setup_ms = start.elapsed().as_secs_f64() * 1000.0;
    // Warm both paths before observations; neither consumes the previous output.
    for _ in 0..3 {
        for (input, output) in rhs.iter().zip(&mut outputs) {
            backend.dense_lu_c64_solve(&lu, input.raw(), output.raw_mut(), Transpose::NoTrans)?;
        }
        backend.dense_lu_c64_solve_block(
            &lu,
            block_rhs.raw(),
            block_out.raw_mut(),
            Transpose::NoTrans,
            nrhs,
        )?;
    }
    backend.synchronize()?;
    let mut rows = Vec::new();
    for round in 0..3 {
        for sample in 0..samples {
            // Alternate order to reduce clock/thermal bias.
            for path in if sample % 2 == 0 {
                ["vector", "block"]
            } else {
                ["block", "vector"]
            } {
                let stats_start = backend.begin_runtime_stats();
                let start = Instant::now();
                if path == "vector" {
                    for (input, output) in rhs.iter().zip(&mut outputs) {
                        backend.dense_lu_c64_solve(
                            &lu,
                            input.raw(),
                            output.raw_mut(),
                            Transpose::NoTrans,
                        )?;
                    }
                } else {
                    backend.dense_lu_c64_solve_block(
                        &lu,
                        block_rhs.raw(),
                        block_out.raw_mut(),
                        Transpose::NoTrans,
                        nrhs,
                    )?;
                }
                backend.synchronize()?;
                let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
                let stats = backend.runtime_stats_since(stats_start);
                // Certification outside timings, against the original equation.
                let mut actual = vec![Complex64::new(0.0, 0.0); n * nrhs];
                if path == "vector" {
                    for (output, column) in outputs.iter().zip(actual.chunks_exact_mut(n)) {
                        backend.try_copy_d2h(output.raw(), column)?;
                    }
                } else {
                    backend.try_copy_d2h(block_out.raw(), &mut actual)?;
                }
                let mut residual_sq = 0.0;
                let mut rhs_sq = 0.0;
                let mut residual_inf = 0.0_f64;
                let mut rhs_inf = 0.0_f64;
                let x_inf = actual.iter().map(|z| z.norm()).fold(0.0_f64, f64::max);
                for col in 0..nrhs {
                    for row in 0..n {
                        let ax: Complex64 =
                            (0..n).map(|k| a[row + k * n] * actual[k + col * n]).sum();
                        let defect = (ax - packed[row + col * n]).norm();
                        residual_sq += defect * defect;
                        residual_inf = residual_inf.max(defect);
                        rhs_inf = rhs_inf.max(packed[row + col * n].norm());
                        rhs_sq += packed[row + col * n].norm_sqr();
                    }
                }
                let residual = (residual_sq / rhs_sq).sqrt();
                if !residual.is_finite() || residual > 1e-12 {
                    return Err(format!("{path} true relative residual {residual}").into());
                }
                rows.push(serde_json::json!({"round":round,"sample":sample,"path":path,"solve_ms":elapsed_ms,"true_relative_residual":residual,"backward_error":residual_inf / (a_inf * x_inf + rhs_inf),"allocation_operations":stats.allocation_operations,"h2d_bytes":stats.transfer.h2d_bytes,"d2h_bytes":stats.transfer.d2h_bytes}));
            }
        }
    }
    println!(
        "{}",
        serde_json::json!({"family":"retained_dense_lu_rhs","dtype":"c64","fixture_hash":fixture_hash,"n":n,"nrhs":nrhs,"fixture_ms":fixture_ms,"cold_joint_setup_ms":setup_ms,"scope":"resident apply plus final stream synchronize; certification excluded","samples":rows,"decision":"candidate; promotion requires matched application measurements"})
    );
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("cuda2_dense_rhs requires --features cuda");
    std::process::exit(2);
}
