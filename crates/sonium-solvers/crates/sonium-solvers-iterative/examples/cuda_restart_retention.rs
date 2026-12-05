//! Quantify CUDA GMRES restart/workspace retention: cold pool+workspace per
//! solve versus retained pool, workspace, and device matrix across a
//! five-RHS frequency-style sequence on one Poisson operator.
//!
//! Reports per-solve wall time plus backend runtime counters (allocations,
//! transfers, synchronizations) normalized per restart cycle, so the cost
//! of re-creating device state is visible separately from Krylov work.
//!
//! Run: `cargo run --release -p sonium-solvers-iterative --features cuda
//! --example cuda_restart_retention`

#[cfg(feature = "cuda")]
fn main() {
    use sonium_compute::{
        Backend, BackendCsr, CudaBackend, IdentityDevicePreconditioner, MemoryPool,
        MemoryPoolConfig,
    };
    use sonium_solvers_iterative::{
        BackendKrylovConfig, BackendKrylovWorkspace, try_gmres_backend,
    };
    use std::time::Instant;

    let grid = 96usize;
    let n = grid * grid;
    let solves = 5usize;
    // 2D Poisson, CSR triplets sorted by column per row.
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::new();
    let mut values = Vec::new();
    for i in 0..grid {
        for j in 0..grid {
            row_ptr.push(col_idx.len() as i32);
            let row = i * grid + j;
            let mut cols = vec![row];
            if i > 0 {
                cols.push((i - 1) * grid + j);
            }
            if i + 1 < grid {
                cols.push((i + 1) * grid + j);
            }
            if j > 0 {
                cols.push(i * grid + j - 1);
            }
            if j + 1 < grid {
                cols.push(i * grid + j + 1);
            }
            cols.sort_unstable();
            for col in cols {
                col_idx.push(col as i32);
                values.push(if col == row { 4.0 } else { -1.0 });
            }
        }
    }
    row_ptr.push(col_idx.len() as i32);
    let rhs_of = |phase: usize| -> Vec<f64> {
        (0..n)
            .map(|k| {
                ((k % grid) as f64 * 0.11 + phase as f64).sin() + ((k / grid) as f64 * 0.07).cos()
            })
            .collect()
    };
    let cfg = BackendKrylovConfig {
        max_iterations: 2000,
        restart: 30,
        tolerance: 1e-8,
        require_native: true,
        exact_residual_check_interval: 1,
    };

    println!(
        "arm,solve,wall_ms,iterations,restarts,true_residual,alloc_ops,h2d_ops,h2d_bytes,d2h_ops,d2h_bytes,d2h_per_restart,completion_waits"
    );
    // Cold arm: fresh backend pool, matrix upload, and workspace per solve.
    for phase in 0..solves {
        let start = Instant::now();
        let backend = CudaBackend::new(0).expect("CUDA device present");
        let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(256 << 20)).expect("pool");
        let backend = pool.backend();
        let before = backend.begin_runtime_stats();
        let matrix =
            BackendCsr::try_from_host(backend, n, n, &row_ptr, &col_idx, &values).expect("upload");
        let mut rhs = pool.try_alloc::<f64>(n).expect("rhs");
        let mut out = pool.try_alloc::<f64>(n).expect("out");
        backend
            .try_copy_h2d(&rhs_of(phase), rhs.raw_mut())
            .expect("h2d rhs");
        backend
            .try_copy_h2d(&vec![0.0; n], out.raw_mut())
            .expect("h2d zero");
        let mut workspace = BackendKrylovWorkspace::new(n);
        let status = try_gmres_backend(
            backend,
            &pool,
            &mut workspace,
            &matrix,
            &IdentityDevicePreconditioner,
            rhs.raw(),
            None,
            out.raw_mut(),
            &cfg,
            None,
        )
        .expect("cold solve");
        let stats = backend.runtime_stats_since(before);
        let wall = start.elapsed().as_secs_f64() * 1000.0;
        assert!(status.converged, "cold solve {phase} did not converge");
        println!(
            "cold,{phase},{wall:.2},{},{},{:.3e},{},{},{},{},{},{:.2},{}",
            status.iterations,
            status.restarts,
            status.true_residual,
            stats.allocation_operations,
            stats.transfer.h2d_operations,
            stats.transfer.h2d_bytes,
            stats.transfer.d2h_operations,
            stats.transfer.d2h_bytes,
            stats.transfer.d2h_operations as f64 / status.restarts.max(1) as f64,
            stats.completion_waits,
        );
    }

    // Retained arm: one pool, one matrix upload, one workspace for all solves.
    let backend = CudaBackend::new(0).expect("CUDA device present");
    let pool = MemoryPool::new(backend, MemoryPoolConfig::with_cap(256 << 20)).expect("pool");
    let backend = pool.backend();
    let matrix =
        BackendCsr::try_from_host(backend, n, n, &row_ptr, &col_idx, &values).expect("upload");
    let mut rhs = pool.try_alloc::<f64>(n).expect("rhs");
    let mut out = pool.try_alloc::<f64>(n).expect("out");
    let mut workspace = BackendKrylovWorkspace::new(n);
    for phase in 0..solves {
        let before = backend.begin_runtime_stats();
        let start = Instant::now();
        backend
            .try_copy_h2d(&rhs_of(phase), rhs.raw_mut())
            .expect("h2d rhs");
        backend
            .try_copy_h2d(&vec![0.0; n], out.raw_mut())
            .expect("h2d zero");
        let status = try_gmres_backend(
            backend,
            &pool,
            &mut workspace,
            &matrix,
            &IdentityDevicePreconditioner,
            rhs.raw(),
            None,
            out.raw_mut(),
            &cfg,
            None,
        )
        .expect("retained solve");
        let wall = start.elapsed().as_secs_f64() * 1000.0;
        let stats = backend.runtime_stats_since(before);
        assert!(status.converged, "retained solve {phase} did not converge");
        println!(
            "retained,{phase},{wall:.2},{},{},{:.3e},{},{},{},{},{},{:.2},{}",
            status.iterations,
            status.restarts,
            status.true_residual,
            stats.allocation_operations,
            stats.transfer.h2d_operations,
            stats.transfer.h2d_bytes,
            stats.transfer.d2h_operations,
            stats.transfer.d2h_bytes,
            stats.transfer.d2h_operations as f64 / status.restarts.max(1) as f64,
            stats.completion_waits,
        );
    }
}

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("cuda_restart_retention requires --features cuda");
    std::process::exit(2);
}
