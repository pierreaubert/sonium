//! FEM-assembled Helmholtz frequency sequence crossing the first resonance.
//!
//! P1 tetrahedral assembly (Kuhn 6-tet cube split) of `K - k^2 M + i*eta*M`
//! on the unit cube with Dirichlet boundaries, swept through the discrete
//! first eigenvalue `lambda_1` of `(K, M)` (computed by inverse iteration).
//! Compares cold / previous-solution / recycled / GCRO-DR GMRES arms, all
//! ILUT-preconditioned, with independently recomputed residuals. This is the
//! FEM counterpart of the iterative crate's finite-difference
//! `helmholtz_sweep` bench. The ILUT drop/fill and GMRES restart are
//! deliberately weak/small so the sequence is Krylov-hard enough for the
//! resonance crossing to show in iteration counts.
//!
//! Run: `cargo run --release -p sonium-fem --example helmholtz_fem_sequence`

#![expect(
    deprecated,
    reason = "comparison includes the historical recycled method"
)]

use num_complex::Complex64;
use sonium_solvers::{
    CsrMatrix, GcroDrConfig, GcroDrSubspace, GmresConfig, IlutConfig, IlutPreconditioner,
    RecycledSubspace, SparseLuFactorization, gmres_preconditioned_with_guess,
    try_gcro_dr_preconditioned, try_gmres_recycled_preconditioned,
};
use std::time::Instant;

const GRID: usize = 24; // intervals per axis; interior DOFs = 23^3 = 12167
const RECYCLE: usize = 5;
const TOLERANCE: f64 = 1e-8;

/// Assemble P1 stiffness and consistent mass on the interior DOFs.
fn assemble() -> (CsrMatrix<f64>, CsrMatrix<f64>, usize) {
    let side = GRID + 1;
    let node = |i: usize, j: usize, k: usize| i + side * (j + side * k);
    let mut dof = vec![usize::MAX; side * side * side];
    let mut n_dofs = 0;
    for k in 1..GRID {
        for j in 1..GRID {
            for i in 1..GRID {
                dof[node(i, j, k)] = n_dofs;
                n_dofs += 1;
            }
        }
    }
    // Kuhn subdivision of the unit cube around the (0,0,0)-(1,1,1) diagonal,
    // with local vertex offsets packed as x + 2y + 4z.
    const TETS: [[usize; 4]; 6] = [
        [0, 1, 3, 7],
        [0, 1, 5, 7],
        [0, 4, 5, 7],
        [0, 4, 6, 7],
        [0, 2, 6, 7],
        [0, 2, 3, 7],
    ];
    let h = 1.0 / GRID as f64;
    let mut stiff_entries: Vec<(usize, usize, f64)> = Vec::new();
    let mut mass_entries: Vec<(usize, usize, f64)> = Vec::new();
    for cz in 0..GRID {
        for cy in 0..GRID {
            for cx in 0..GRID {
                let corner = |bits: usize| {
                    let (i, j, k) = (
                        cx + (bits & 1),
                        cy + ((bits >> 1) & 1),
                        cz + ((bits >> 2) & 1),
                    );
                    (node(i, j, k), [i as f64 * h, j as f64 * h, k as f64 * h])
                };
                for tet in TETS {
                    let vertices = tet.map(corner);
                    let p: [[f64; 3]; 4] = vertices.map(|(_, point)| point);
                    // J columns are edge vectors from vertex 0.
                    let j = [
                        [p[1][0] - p[0][0], p[2][0] - p[0][0], p[3][0] - p[0][0]],
                        [p[1][1] - p[0][1], p[2][1] - p[0][1], p[3][1] - p[0][1]],
                        [p[1][2] - p[0][2], p[2][2] - p[0][2], p[3][2] - p[0][2]],
                    ];
                    let det = j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1])
                        - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0])
                        + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0]);
                    let volume = det.abs() / 6.0;
                    // Rows of J^-1 are the barycentric gradients for vertices 1..3.
                    let inv = [
                        [
                            (j[1][1] * j[2][2] - j[1][2] * j[2][1]) / det,
                            (j[0][2] * j[2][1] - j[0][1] * j[2][2]) / det,
                            (j[0][1] * j[1][2] - j[0][2] * j[1][1]) / det,
                        ],
                        [
                            (j[1][2] * j[2][0] - j[1][0] * j[2][2]) / det,
                            (j[0][0] * j[2][2] - j[0][2] * j[2][0]) / det,
                            (j[0][2] * j[1][0] - j[0][0] * j[1][2]) / det,
                        ],
                        [
                            (j[1][0] * j[2][1] - j[1][1] * j[2][0]) / det,
                            (j[0][1] * j[2][0] - j[0][0] * j[2][1]) / det,
                            (j[0][0] * j[1][1] - j[0][1] * j[1][0]) / det,
                        ],
                    ];
                    let mut grad = [[0.0; 3]; 4];
                    for axis in 0..3 {
                        grad[0][axis] = -(inv[0][axis] + inv[1][axis] + inv[2][axis]);
                        grad[1][axis] = inv[0][axis];
                        grad[2][axis] = inv[1][axis];
                        grad[3][axis] = inv[2][axis];
                    }
                    for a in 0..4 {
                        let dof_a = dof[vertices[a].0];
                        if dof_a == usize::MAX {
                            continue;
                        }
                        for b in 0..4 {
                            let dof_b = dof[vertices[b].0];
                            if dof_b == usize::MAX {
                                continue;
                            }
                            let ke = volume
                                * (grad[a][0] * grad[b][0]
                                    + grad[a][1] * grad[b][1]
                                    + grad[a][2] * grad[b][2]);
                            let me = volume / 20.0 * if a == b { 2.0 } else { 1.0 };
                            stiff_entries.push((dof_a, dof_b, ke));
                            mass_entries.push((dof_a, dof_b, me));
                        }
                    }
                }
            }
        }
    }
    (
        CsrMatrix::from_triplets(n_dofs, n_dofs, stiff_entries),
        CsrMatrix::from_triplets(n_dofs, n_dofs, mass_entries),
        n_dofs,
    )
}

/// Smallest eigenvalue of (K, M) by inverse iteration with an exact K solve.
fn first_eigenvalue(k: &CsrMatrix<f64>, m: &CsrMatrix<f64>, n: usize) -> f64 {
    let lu = SparseLuFactorization::factorize(k).expect("stiffness factorization");
    let mut x: Vec<f64> = (0..n)
        .map(|i| ((i + 1) as f64 * 0.37).sin() + 0.5)
        .collect();
    let mut lambda = 0.0;
    for _ in 0..60 {
        let y = lu.solve(&m.matvec(&x)).expect("stiffness solve");
        let my = m.matvec(&y);
        let norm = y.iter().zip(&my).map(|(a, b)| a * b).sum::<f64>().sqrt();
        x = y.iter().map(|v| v / norm).collect();
        let kx = k.matvec(&x);
        let mx = m.matvec(&x);
        lambda = x.iter().zip(&kx).map(|(a, b)| a * b).sum::<f64>()
            / x.iter().zip(&mx).map(|(a, b)| a * b).sum::<f64>();
    }
    lambda
}

fn main() {
    let (stiff, mass, n) = assemble();
    let lambda1 = first_eigenvalue(&stiff, &mass, n);
    eprintln!(
        "dofs={n} lambda1={lambda1:.6} (continuous 3*pi^2={:.6})",
        3.0 * std::f64::consts::PI.powi(2)
    );
    let helmholtz = |k2: f64| -> CsrMatrix<Complex64> {
        // A = K - k^2 M + i * 0.02 * M (fixed low damping).
        let shift = Complex64::new(-k2, 0.02);
        let values: Vec<Complex64> = stiff
            .values
            .iter()
            .zip(&mass.values)
            .map(|(k, m)| Complex64::new(*k, 0.0) + shift * m)
            .collect();
        CsrMatrix::try_from_raw_parts(
            n,
            n,
            stiff.row_ptrs.clone(),
            stiff.col_indices.clone(),
            values,
        )
        .expect("combined pattern")
    };
    let center = n / 2;
    let rhs: Vec<Complex64> = (0..n)
        .map(|i| {
            if i == center {
                Complex64::new(1.0, 0.0)
            } else {
                Complex64::ZERO
            }
        })
        .collect();
    let config = GmresConfig {
        max_iterations: 400,
        restart: 20,
        tolerance: TOLERANCE,
        ..Default::default()
    };
    let mut previous_x: Option<Vec<Complex64>> = None;
    let mut recycled = RecycledSubspace::new(RECYCLE);
    let mut gcro = GcroDrSubspace::new(RECYCLE);
    let mut totals: Vec<(String, f64, usize)> = Vec::new();
    println!(
        "step,k2_over_lambda1,method,setup_ms,solve_ms,iterations,restarts,converged,true_residual"
    );
    for (step, fraction) in [0.80, 0.88, 0.94, 0.98, 1.02, 1.10, 1.20]
        .into_iter()
        .enumerate()
    {
        let matrix = helmholtz(fraction * lambda1);
        let setup_start = Instant::now();
        let ilut =
            IlutPreconditioner::try_from_csr_with_config(&matrix, &IlutConfig::new(5e-2, 1, 1e-12))
                .expect("ILUT setup");
        let setup_ms = setup_start.elapsed().as_secs_f64() * 1000.0;
        let verify = |x: &[Complex64]| {
            let residual: f64 = matrix
                .matvec(x)
                .iter()
                .zip(&rhs)
                .map(|(ax, b)| (b - ax).norm_sqr())
                .sum::<f64>()
                .sqrt();
            residual // |rhs| = 1 (point source)
        };
        macro_rules! arm {
            ($method:expr, $solve:expr) => {{
                let start = Instant::now();
                let result = $solve;
                ($method, result, start.elapsed().as_secs_f64() * 1000.0)
            }};
        }
        let results = [
            arm!(
                "cold",
                gmres_preconditioned_with_guess(&matrix, &ilut, &rhs, None, &config)
            ),
            arm!(
                "previous-solution",
                gmres_preconditioned_with_guess(
                    &matrix,
                    &ilut,
                    &rhs,
                    previous_x.as_deref(),
                    &config
                )
            ),
            arm!("recycled", {
                #[allow(deprecated)]
                let out = try_gmres_recycled_preconditioned(
                    &matrix,
                    &ilut,
                    &rhs,
                    None,
                    &mut recycled,
                    &config,
                )
                .expect("recycled solve");
                out
            }),
            arm!(
                "gcro-dr",
                try_gcro_dr_preconditioned(
                    &matrix,
                    &ilut,
                    &rhs,
                    None,
                    &mut gcro,
                    &GcroDrConfig::from_gmres(&config),
                )
                .expect("GCRO-DR solve")
            ),
        ];
        for (method, result, solve_ms) in results {
            let true_residual = verify(&result.x);
            assert!(
                (true_residual - result.residual).abs() < 1e-9,
                "{method} step {step}: reported {} vs true {true_residual}",
                result.residual
            );
            println!(
                "{step},{fraction:.2},{method},{setup_ms:.2},{solve_ms:.2},{},{},{},{true_residual:.3e}",
                result.iterations, result.restarts, result.converged
            );
            let index = totals
                .iter()
                .position(|(name, ..)| name == method)
                .unwrap_or_else(|| {
                    totals.push((method.to_string(), 0.0, 0));
                    totals.len() - 1
                });
            totals[index].1 += setup_ms + solve_ms;
            totals[index].2 += usize::from(!result.converged);
            if method == "previous-solution" {
                previous_x = result.converged.then_some(result.x);
            }
        }
    }
    eprintln!("method,total_setup_solve_ms,non_converged_steps");
    for (method, ms, failed) in &totals {
        eprintln!("{method},{ms:.1},{failed}");
    }
}
