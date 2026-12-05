//! Export and solve one anisotropic Dirichlet diffusion fixture for PETSc parity.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use sonium_solvers_iterative::{GmresConfig, gmres_preconditioned};
use sonium_solvers_preconditioners::{
    AmgConfig, AmgPreconditioner, IlutConfig, IlutPreconditioner, profile_amg_coarse,
};
use sonium_solvers_sparse::CsrMatrix;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("expected Matrix Market output path")?;
    let side = 32;
    let n = side * side;
    let mut entries = Vec::new();
    for row in 0..n {
        let x = row % side;
        let y = row / side;
        entries.push((row, row, 6.0));
        if x > 0 {
            entries.push((row, row - 1, -2.0));
        }
        if x + 1 < side {
            entries.push((row, row + 1, -2.0));
        }
        if y > 0 {
            entries.push((row, row - side, -1.0));
        }
        if y + 1 < side {
            entries.push((row, row + side, -1.0));
        }
    }
    let matrix = CsrMatrix::from_triplets(n, n, entries);
    let mut out = BufWriter::new(File::create(path)?);
    writeln!(out, "%%MatrixMarket matrix coordinate real general")?;
    writeln!(out, "{n} {n} {}", matrix.nnz())?;
    for row in 0..n {
        for (col, value) in matrix.row_entries(row) {
            writeln!(out, "{} {} {value:.17e}", row + 1, col + 1)?;
        }
    }
    out.flush()?;
    let load = vec![1.0; n];
    let config = GmresConfig {
        tolerance: 1e-8,
        max_iterations: 500,
        restart: 30,
        convergence_check_interval: 1,
        ..Default::default()
    };
    let assess = |x: &[f64]| {
        let relative = (x
            .iter()
            .enumerate()
            .map(|(row, _)| {
                let value = matrix.row_entries(row).map(|(i, a)| a * x[i]).sum::<f64>();
                (1.0 - value).powi(2)
            })
            .sum::<f64>()
            / n as f64)
            .sqrt();
        assert!(
            relative <= config.tolerance,
            "fresh original residual {relative}"
        );
        relative
    };
    println!(
        "matrix_dofs={n} matrix_nnz={} tolerance={}",
        matrix.nnz(),
        config.tolerance
    );
    for drop in [1e-2, 1e-3, 1e-4] {
        for fill in [1, 2, 4] {
            let start = Instant::now();
            let pre = IlutPreconditioner::from_csr_with_config(
                &matrix,
                &IlutConfig {
                    drop_tolerance: drop,
                    fill_factor: fill,
                    ..Default::default()
                },
            );
            let setup = start.elapsed();
            let start = Instant::now();
            let result = gmres_preconditioned(&matrix, &pre, &load, &config);
            let solve = start.elapsed();
            assert!(result.converged);
            let relative = assess(&result.x);
            let info = pre.diagnostics();
            println!(
                "ilut drop={drop} fill={fill} retained_nnz={} estimated_bytes={} pivots={} setup_ms={:.4} solve_ms={:.4} iterations={} true_residual={relative:.4e}",
                info.total_nonzeros,
                info.estimated_storage_bytes,
                info.regularized_pivots,
                setup.as_secs_f64() * 1000.0,
                solve.as_secs_f64() * 1000.0,
                result.iterations,
            );
        }
    }
    let start = Instant::now();
    let amg = AmgPreconditioner::from_csr(&matrix, AmgConfig::default());
    let setup = start.elapsed();
    let start = Instant::now();
    let (result, coarse) =
        profile_amg_coarse(|| gmres_preconditioned(&matrix, &amg, &load, &config));
    let solve = start.elapsed();
    assert!(result.converged && coarse.visits > 0 && coarse.elapsed <= solve);
    let relative = assess(&result.x);
    println!(
        "amg grid_complexity={:.6} operator_complexity={:.6} coarse_visits={} coarse_ms={:.4} setup_ms={:.4} solve_ms={:.4} iterations={} true_residual={relative:.4e}",
        amg.grid_complexity(),
        amg.operator_complexity(),
        coarse.visits,
        coarse.elapsed.as_secs_f64() * 1000.0,
        setup.as_secs_f64() * 1000.0,
        solve.as_secs_f64() * 1000.0,
        result.iterations,
    );
    Ok(())
}
