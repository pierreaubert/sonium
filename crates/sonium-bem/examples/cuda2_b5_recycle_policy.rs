//! Bounded GCRO-DR refresh and loss-of-benefit reset study on actual BEM matrices.

// Rust guideline compliant 2026-02-21
use num_complex::Complex64 as C;
use serde_json::json;
use sonium_bem::core::assembly::tbem::build_tbem_system_stabilized;
use sonium_bem::core::incident::IncidentField;
use sonium_bem::core::mesh::generators::generate_icosphere_mesh;
use sonium_bem::core::types::{BoundaryCondition, PhysicsParams};
use sonium_solvers::dense::DenseMatrix;
use sonium_solvers::iterative::{
    GcroDrConfig, GcroDrSubspace, GmresConfig, gmres_with_guess, try_gcro_dr,
};
use sonium_solvers::traits::LinearOperator;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

struct Observed<'a> {
    matrix: &'a DenseMatrix<C>,
    calls: AtomicUsize,
}
impl LinearOperator<C> for Observed<'_> {
    fn num_rows(&self) -> usize {
        self.matrix.nrows()
    }
    fn num_cols(&self) -> usize {
        self.matrix.ncols()
    }
    fn apply(&self, x: &[C]) -> Vec<C> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.matrix.matvec(x)
    }
    fn apply_into(&self, x: &[C], y: &mut [C]) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.matrix.matvec_into(x, y);
    }
    fn apply_transpose_into(&self, x: &[C], y: &mut [C]) {
        self.matrix.matvec_transpose_into(x, y);
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let subdivision: usize = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "1".into())
        .parse()?;
    if subdivision > 2 {
        return Err("bounded recycle prototype supports subdivision<=2".into());
    }
    let mut mesh = generate_icosphere_mesh(0.2, subdivision);
    let n = mesh.elements.len();
    let centers: Vec<_> = mesh.elements.iter().map(|e| e.center).collect();
    let normals: Vec<_> = mesh.elements.iter().map(|e| e.normal).collect();
    let started = Instant::now();
    let mut systems = Vec::new();
    for i in 0..12 {
        let ka = 0.5 * (1.0 + 0.01 * i as f64);
        let physics = PhysicsParams::new(
            ka * 343.0 / (2.0 * std::f64::consts::PI * 0.2),
            343.0,
            1.21,
            false,
        );
        let admittance = if i < 3 {
            0.0
        } else if i < 6 {
            0.001
        } else if i < 9 {
            0.02
        } else {
            0.1
        };
        for (row, e) in mesh.elements.iter_mut().enumerate() {
            e.dof_addresses = vec![row];
            e.boundary_condition = BoundaryCondition::VelocityWithAdmittance {
                velocity: vec![C::default()],
                admittance: C::new(admittance, 0.25 * admittance),
            };
        }
        let system = build_tbem_system_stabilized(&mesh.elements, &mesh.nodes, &physics, 1.0, 4.0);
        let mut rhs = system.rhs;
        for (b, inc) in rhs
            .iter_mut()
            .zip(IncidentField::plane_wave_z().compute_rhs_with_beta(
                &centers,
                &normals,
                &physics,
                physics.burton_miller_beta_scaled(4.0),
            ))
        {
            *b += inc;
        }
        systems.push((system.matrix, rhs, ka, admittance));
    }
    let preparation_ms = started.elapsed().as_secs_f64() * 1e3;
    let config = GmresConfig {
        restart: 30,
        max_iterations: 400,
        tolerance: 1e-8,
        exact_residual_check_interval: 1,
        ..Default::default()
    };
    let gcro = GcroDrConfig::from_gmres(&config);
    let mut rows = Vec::new();
    for arm in ["fresh_gmres", "gcro_dr", "gcro_dr_budget_reset"] {
        let mut subspace = GcroDrSubspace::new(6);
        let mut seed_cost = 0;
        let mut losses = 0;
        for (index, (matrix, rhs, ka, admittance)) in systems.iter().enumerate() {
            let before = subspace.num_vectors();
            let operator = Observed {
                matrix,
                calls: AtomicUsize::new(0),
            };
            let started = Instant::now();
            let result = if arm == "fresh_gmres" {
                gmres_with_guess(&operator, rhs, None, &config)
            } else {
                try_gcro_dr(&operator, rhs, None, &mut subspace, &gcro)?
            };
            let solve_refresh_ms = started.elapsed().as_secs_f64() * 1e3;
            let action = matrix.matvec(&result.x);
            let residual = action
                .iter()
                .zip(rhs)
                .map(|(a, b)| (a - b).norm_sqr())
                .sum::<f64>()
                .sqrt()
                / rhs.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
            if !result.converged || residual > 1e-7 {
                return Err(format!("{arm} point{index} failed true residual{residual}").into());
            }
            let calls = operator.calls.load(Ordering::Relaxed);
            let mut reset = false;
            if arm == "gcro_dr_budget_reset" {
                if before == 0 {
                    seed_cost = calls;
                    losses = 0;
                } else {
                    losses = if calls > seed_cost + seed_cost / 10 {
                        losses + 1
                    } else {
                        0
                    };
                }
                // A bounded prototype: two consecutive solves exceeding the last
                // empty-basis cost by >10% drop the basis before the next point.
                // No oracle/fresh extra solve is run or hidden in this policy.
                if losses >= 2 {
                    subspace.reset();
                    reset = true;
                    losses = 0;
                }
            }
            rows.push(json!({"arm":arm,"index":index,"ka":ka,"admittance_real":admittance,"stored_vectors_before":before,
                "stored_vectors_after":subspace.num_vectors(),"actual_operator_callbacks_including_refresh":calls,
                "reported_spmv_count":result.op_counts.spmv_count,"iterations":result.iterations,"independent_residual":residual,
                "solve_refresh_ms":solve_refresh_ms,"loss_of_benefit_reset":reset}));
        }
        if arm != "fresh_gmres" {
            let (matrix, rhs, _, _) = &systems[0];
            let operator = Observed {
                matrix,
                calls: AtomicUsize::new(0),
            };
            let mut invalid = rhs.clone();
            invalid[0] = C::new(f64::NAN, 0.0);
            assert!(try_gcro_dr(&operator, &invalid, None, &mut subspace, &gcro).is_err());
            subspace.reset();
            assert!(!subspace.is_populated());
            let recovered = try_gcro_dr(&operator, rhs, None, &mut subspace, &gcro)?;
            assert!(recovered.converged);
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"task":"B5","N":n,"mode":"gcro_refresh_and_budget_reset",
        "preparation_ms":preparation_ms,"actual_matrix_count":systems.len(),"rows":rows,
        "policy":"prototype only; reset after two >10% actual callback-cost losses relative to latest empty-basis seed; no global default change",
        "failure_recovery":"NaN RHS rejected, workflow explicitly resets basis, next finite zero-start solve succeeds",
        "timing_scope":"single bounded diagnostic, includes current A(k)U refresh; not controlled promotion"})
        )?
    );
    Ok(())
}
