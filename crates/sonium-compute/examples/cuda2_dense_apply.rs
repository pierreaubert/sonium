//! Compare repeated GEMV against GEMM using the current CPU and CUDA kernels.
//!
//! Usage: `cuda2_dense_apply cpu|cuda N NRHS [SAMPLES]`. All arithmetic is f64.
//! Inputs begin in row-major host storage; the explicit conversion and upload
//! costs are recorded separately from resident apply with one final sync.

// Rust guideline compliant 2026-02-21
use sha2::{Digest, Sha256};
use sonium_compute::{Backend, CpuBackend, MemoryPool, MemoryPoolConfig, Transpose};
use std::time::Instant;

type Error = Box<dyn std::error::Error>;

fn row_to_column(values: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut result = vec![0.0; values.len()];
    for row in 0..rows {
        for col in 0..cols {
            result[row + col * rows] = values[row * cols + col];
        }
    }
    result
}

fn run<B: Backend>(backend: B, n: usize, nrhs: usize, samples: usize) -> Result<(), Error> {
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(1 << 30))?;
    let backend = pool.backend();
    let start = Instant::now();
    let a_row: Vec<_> = (0..n * n)
        .map(|i| ((i / n * 13 + i % n * 7) % 97) as f64 / 97.0 - 0.25)
        .collect();
    let x_row: Vec<_> = (0..n * nrhs)
        .map(|i| ((i / nrhs * 17 + i % nrhs * 3) % 59) as f64 / 59.0 - 0.5)
        .collect();
    let fixture_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    let a = row_to_column(&a_row, n, n);
    let x = row_to_column(&x_row, n, nrhs);
    let packing_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut hasher = Sha256::new();
    for value in a.iter().chain(&x) {
        hasher.update(value.to_le_bytes());
    }
    let fixture_hash = format!("{:x}", hasher.finalize());
    // Independent scalar row-major certificate. Compute once, then certify every
    // timed result after download; the certificate never calls Backend BLAS.
    let start = Instant::now();
    let mut reference = vec![0.0; n * nrhs];
    let mut scale = vec![0.0; n * nrhs];
    for row in 0..n {
        for k in 0..n {
            for col in 0..nrhs {
                let product = a_row[row * n + k] * x_row[k * nrhs + col];
                reference[row + col * n] += product;
                scale[row + col * n] += product.abs();
            }
        }
    }
    let certificate_setup_ms = start.elapsed().as_secs_f64() * 1000.0;
    // Separate matrix preparation, per-column preparation, and packed preparation
    // allow cold and repeated use to be interpreted without joint-setup guesses.
    let start = Instant::now();
    let mut matrix = pool.try_alloc::<f64>(n * n)?;
    backend.try_copy_h2d(&a, matrix.raw_mut())?;
    backend.synchronize()?;
    let matrix_prepare_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    let mut columns = Vec::new();
    let mut column_out = Vec::new();
    for column in x.chunks_exact(n) {
        let mut input = pool.try_alloc::<f64>(n)?;
        backend.try_copy_h2d(column, input.raw_mut())?;
        columns.push(input);
        column_out.push(pool.try_alloc::<f64>(n)?);
    }
    backend.synchronize()?;
    let vector_prepare_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    let mut block = pool.try_alloc::<f64>(n * nrhs)?;
    let mut block_out = pool.try_alloc::<f64>(n * nrhs)?;
    backend.try_copy_h2d(&x, block.raw_mut())?;
    backend.synchronize()?;
    let block_prepare_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut actual = vec![0.0; n * nrhs];
    let mut records = Vec::new();
    // Three untimed warmups cover both dispatch paths before sampling.
    for round in 0..4 {
        let observations = if round == 0 { 3 } else { samples };
        for sample in 0..observations {
            for path in if sample % 2 == 0 {
                ["gemv_loop", "gemm"]
            } else {
                ["gemm", "gemv_loop"]
            } {
                let start = Instant::now();
                if path == "gemv_loop" {
                    for (input, output) in columns.iter().zip(&mut column_out) {
                        // Backend BLAS accepts row-major storage. Our packed
                        // matrix is row-major A^T, so transpose yields A*x.
                        backend.try_gemv(
                            Transpose::Trans,
                            n,
                            n,
                            1.0,
                            matrix.raw(),
                            n,
                            input.raw(),
                            0.0,
                            output.raw_mut(),
                        )?;
                    }
                } else {
                    // X^T*A^T produces row-major Y^T, exactly column-major Y,
                    // with the same packed matrix and RHS as the vector path.
                    backend.try_gemm(
                        Transpose::NoTrans,
                        Transpose::NoTrans,
                        nrhs,
                        n,
                        n,
                        1.0,
                        block.raw(),
                        n,
                        matrix.raw(),
                        n,
                        0.0,
                        block_out.raw_mut(),
                        n,
                    )?;
                }
                backend.synchronize()?;
                let solve_ms = start.elapsed().as_secs_f64() * 1000.0;
                if path == "gemv_loop" {
                    for (column, output) in actual.chunks_exact_mut(n).zip(&column_out) {
                        backend.try_copy_d2h(output.raw(), column)?;
                    }
                } else {
                    backend.try_copy_d2h(block_out.raw(), &mut actual)?;
                }
                // Componentwise scale covers cancellation without weakening the
                // fixed f64 1e-12 contract. Nonfinite values never pass.
                let mut max_scaled_error = 0.0_f64;
                let mut defect_sq = 0.0;
                let mut reference_sq = 0.0;
                for ((value, expected), bound) in actual.iter().zip(&reference).zip(&scale) {
                    let error = (value - expected).abs();
                    let scaled = error / bound.max(1.0);
                    if !value.is_finite() || !scaled.is_finite() || scaled > 1e-12 {
                        return Err(format!("{path}: invalid output {value}, certificate {expected}, scaled error {scaled}").into());
                    }
                    max_scaled_error = max_scaled_error.max(scaled);
                    defect_sq += error * error;
                    reference_sq += expected * expected;
                }
                if round > 0 {
                    records.push(serde_json::json!({"round":round,"sample":sample,"path":path,"solve_ms":solve_ms,"max_scaled_error":max_scaled_error,"relative_output_error":(defect_sq/reference_sq).sqrt()}));
                }
            }
        }
    }
    println!(
        "{}",
        serde_json::json!({"task_id":"P4.2.1/P6.5","backend":backend.capabilities().backend_name,"dtype":"f64","n":n,"nrhs":nrhs,"rayon_threads":rayon::current_num_threads(),"fixture_hash":fixture_hash,"fixture_ms":fixture_ms,"packing_ms":packing_ms,"matrix_prepare_ms":matrix_prepare_ms,"vector_prepare_ms":vector_prepare_ms,"block_prepare_ms":block_prepare_ms,"certificate_setup_ms":certificate_setup_ms,"peak_pool_bytes":pool.high_water_bytes(),"timing_scope":"resident application plus one final backend synchronize; packing/upload/download/certificate excluded","samples":records,"decision":"experiment only; existing dispatch unchanged"})
    );
    Ok(())
}

fn main() -> Result<(), Error> {
    let args: Vec<_> = std::env::args().collect();
    let backend = args.get(1).ok_or("expected cpu|cuda N NRHS [SAMPLES]")?;
    let n: usize = args.get(2).ok_or("missing N")?.parse()?;
    let nrhs: usize = args.get(3).ok_or("missing NRHS")?.parse()?;
    let samples: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(10);
    if ![256, 1024, 4096].contains(&n) || ![1, 4, 16, 32].contains(&nrhs) || samples < 10 {
        return Err("expected N=256/1024/4096, NRHS=1/4/16/32, SAMPLES>=10".into());
    }
    match backend.as_str() {
        "cpu" => run(CpuBackend, n, nrhs, samples),
        #[cfg(feature = "cuda")]
        "cuda" => run(
            sonium_compute::CudaBackend::new_default()?,
            n,
            nrhs,
            samples,
        ),
        _ => Err("backend unavailable; CUDA requires --features cuda".into()),
    }
}
