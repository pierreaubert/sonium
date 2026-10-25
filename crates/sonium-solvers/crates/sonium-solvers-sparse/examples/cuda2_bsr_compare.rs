//! Compare existing CSR and BSR execution on genuine four-component couplings.
//!
//! This evaluates existing public CPU actions, including their validation and
//! dispatch. It adds no production dispatch and reports CUDA BSR as unavailable.

// Rust guideline compliant 2026-02-21
use serde_json::json;
use sha2::{Digest, Sha256};
use sonium_solvers_core::traits::LinearOperator;
use sonium_solvers_sparse::{BsrMatrix, CsrMatrix, selected_spmv_kernel};
use std::hint::black_box;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let n: usize = args.get(1).map(|s| s.parse()).transpose()?.unwrap_or(10000);
    let samples: usize = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(10);
    if !(4..=2_000_000).contains(&n) || samples < 10 {
        return Err("require 4<=N<=2000000 and >=10 samples per round".into());
    }
    let mut csr = CsrMatrix::<f64>::new(n, n);
    csr.row_ptrs.clear();
    csr.row_ptrs.push(0);
    // Neighboring four-component nodes couple through full dense 4x4 blocks.
    // The physical tail node has only its remaining components.
    let block_rows = n.div_ceil(4);
    for row in 0..n {
        let br = row / 4;
        for bc in br.saturating_sub(1)..=(br + 1).min(block_rows - 1) {
            for col in bc * 4..(bc * 4 + 4).min(n) {
                csr.col_indices.push(col);
                csr.values.push(if row == col {
                    8.0
                } else if br == bc {
                    0.1 * (1 + (row + col) % 3) as f64
                } else {
                    -0.05 * (1 + (row + col) % 3) as f64
                });
            }
        }
        csr.row_ptrs.push(csr.values.len());
    }
    csr.validate_structure()?;
    let x: Vec<_> = (0..n)
        .map(|i| 1.0 + ((i * 17 + 23) % 97) as f64 / 97.0)
        .collect();
    let expected: Vec<f64> = (0..n)
        .map(|row| {
            (csr.row_ptrs[row]..csr.row_ptrs[row + 1])
                .map(|k| csr.values[k] * x[csr.col_indices[k]])
                .sum()
        })
        .collect();
    let mut hash = Sha256::new();
    for index in csr.row_ptrs.iter().chain(&csr.col_indices) {
        hash.update((*index as u64).to_le_bytes());
    }
    for value in csr.values.iter().chain(&x) {
        hash.update(value.to_le_bytes());
    }
    let fixture_hash = format!("{:x}", hash.finalize());
    let padded_n = n.div_ceil(4) * 4;
    let partial_tail_rejected = if padded_n == n {
        None
    } else {
        let rejected = BsrMatrix::<f64, 4>::try_from_csr(&csr).is_err();
        if !rejected {
            return Err("native BSR silently admitted partial scalar block".into());
        }
        Some(rejected)
    };
    let start = Instant::now();
    // The public format requires multiples of four. Padding is an explicit
    // benchmark adapter, with cost charged to preparation and storage reported.
    let mut padded = csr.clone();
    padded.num_rows = padded_n;
    padded.num_cols = padded_n;
    padded.row_ptrs.resize(padded_n + 1, csr.nnz());
    let mut padded_x = x.clone();
    padded_x.resize(padded_n, 0.0);
    let padding_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    let bsr = BsrMatrix::<f64, 4>::try_from_csr(&padded)?;
    let conversion_ms = start.elapsed().as_secs_f64() * 1000.0;
    let conversion_peak_payload = payload_csr(&csr) + payload_csr(&padded) + payload_bsr(&bsr);
    drop(padded);
    let mut csr_y = vec![0.0; n];
    let mut bsr_y = vec![0.0; padded_n];
    // Warm lazy pools and inspector metadata. Both actions overwrite outputs.
    for _ in 0..3 {
        csr.apply_into(&x, &mut csr_y);
        bsr.apply_into(&padded_x, &mut bsr_y);
    }
    certify(&csr_y, &expected, n)?;
    certify(&bsr_y, &expected, n)?;
    let repeats = (2_000_000 / csr.nnz()).clamp(1, 32);
    let mut raw = Vec::new();
    for round in 0..3 {
        for sample in 0..samples {
            for candidate in if (round + sample) % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                let start = Instant::now();
                for _ in 0..repeats {
                    if candidate {
                        bsr.apply_into(black_box(&padded_x), black_box(&mut bsr_y));
                    } else {
                        csr.apply_into(black_box(&x), black_box(&mut csr_y));
                    }
                }
                let solve_ms = start.elapsed().as_secs_f64() * 1000.0 / repeats as f64;
                let error = if candidate {
                    certify(&bsr_y, &expected, n)?
                } else {
                    certify(&csr_y, &expected, n)?
                };
                raw.push(
                    json!({"round":round,"sample":sample,"candidate":candidate,"solve_ms":solve_ms,
                    "max_error":error,"repeats_per_sample":repeats}),
                );
            }
        }
    }
    let csr_indices = (csr.row_ptrs.len() + csr.col_indices.len()) * size_of::<usize>();
    let bsr_indices = (bsr.block_row_ptrs.len() + bsr.block_col_indices.len()) * size_of::<usize>();
    let bsr_zeros = bsr.block_values.iter().filter(|&&v| v == 0.0).count();
    let runtime = sonium_solvers_sys::runtime::runtime();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "task_id":"P5-BSR", "source_base_commit":"098dda7", "dtype":"f64", "arithmetic_mode":"full_precision",
            "n":n, "padded_n":padded_n,"padded_rows":padded_n-n,"nrhs":1,"block_size":4,"fixture_hash":fixture_hash,
            "fixture":"neighboring full 4x4 blocks, last physical node may have fewer components",
            "partial_tail_checked_rejection":partial_tail_rejected,"adapter":"explicit zero extension for BSR; compare physical rows and require zero artificial output",
            "csr_nnz":csr.nnz(),"bsr_stored_blocks":bsr.nnz_blocks(),"bsr_stored_scalar_slots":bsr.nnz(),
            "bsr_padded_zero_slots":bsr_zeros,"csr_index_bytes":csr_indices,"bsr_index_bytes":bsr_indices,
            "csr_payload_bytes":payload_csr(&csr),"bsr_payload_bytes":payload_bsr(&bsr),
            "csr_allocation_bytes":allocation_csr(&csr),"bsr_allocation_bytes":allocation_bsr(&bsr),
            "padding_workspace_bytes":2*(padded_n-n)*size_of::<f64>(),"conversion_peak_matrix_payload_bytes":conversion_peak_payload,
            "padding_ms":padding_ms,"conversion_ms":conversion_ms,"total_prepare_ms":padding_ms+conversion_ms,
            "cpu_csr_kernel":selected_spmv_kernel::<f64>().name(),
            "bandwidth_threads":runtime.bandwidth_threads,"bandwidth_threads_for_nnz":sonium_solvers_sys::runtime::bandwidth_threads_for_nnz(csr.nnz()),
            "compute_threads":runtime.compute_threads,"environment":{
                "SONIUM_BW_THREADS":std::env::var("SONIUM_BW_THREADS").ok(),
                "SONIUM_BW_MAX_THREADS":std::env::var("SONIUM_BW_MAX_THREADS").ok(),
                "RAYON_NUM_THREADS":std::env::var("RAYON_NUM_THREADS").ok()},
            "timing_scope":"existing public CPU apply_into; warmed output storage, format validation and existing SIMD/parallel dispatch included",
            "cuda_native_bsr":{"status":"Unsupported","source_evidence":"BackendCapabilities exposes CSR SpMV/SpMM; CUDA Backend has no BSR format entry point. Host BsrMatrix is not a native CUDA operation."},
            "automatic_dispatch_promoted":false,"samples":raw
        }))?
    );
    Ok(())
}

fn certify(actual: &[f64], expected: &[f64], physical_n: usize) -> Result<f64> {
    let mut error = 0.0_f64;
    for (&actual, &expected) in actual[..physical_n].iter().zip(expected) {
        if !actual.is_finite() {
            return Err("nonfinite action".into());
        }
        error = error.max((actual - expected).abs());
    }
    if actual[physical_n..].iter().any(|&v| v != 0.0) || error > 1e-12 {
        return Err(format!("incorrect physical action or padded output: {error}").into());
    }
    Ok(error)
}
fn payload_csr(matrix: &CsrMatrix<f64>) -> usize {
    (matrix.row_ptrs.len() + matrix.col_indices.len()) * size_of::<usize>()
        + matrix.values.len() * size_of::<f64>()
}
fn payload_bsr(matrix: &BsrMatrix<f64, 4>) -> usize {
    (matrix.block_row_ptrs.len() + matrix.block_col_indices.len()) * size_of::<usize>()
        + matrix.block_values.len() * size_of::<f64>()
}
fn allocation_csr(matrix: &CsrMatrix<f64>) -> usize {
    size_of_val(matrix)
        + (matrix.row_ptrs.capacity() + matrix.col_indices.capacity()) * size_of::<usize>()
        + matrix.values.capacity() * size_of::<f64>()
}
fn allocation_bsr(matrix: &BsrMatrix<f64, 4>) -> usize {
    size_of_val(matrix)
        + (matrix.block_row_ptrs.capacity() + matrix.block_col_indices.capacity())
            * size_of::<usize>()
        + matrix.block_values.capacity() * size_of::<f64>()
}
