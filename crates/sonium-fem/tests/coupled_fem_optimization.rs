//! A steady P1 thermoelastic cantilever followed by a constrained material design.

use std::cell::Cell;
use std::time::Instant;

use sonium_fem::assembly::assemble_bilinear;
use sonium_fem::basis::PolynomialDegree;
use sonium_fem::forms::{BilinearForm, LocalMatrix};
use sonium_fem::mesh::generators::rectangular_mesh_triangles;
use sonium_fem::optimization::adjoint::compute_adjoint_sensitivity;
use sonium_fem::physics::coupled::thermoelasticity::build_thermoelastic_coupled_blocks;
use sonium_fem::physics::solid::elasticity::{IsotropicMaterial, PlaneAssumption};
use sonium_fem::physics::thermal::heat_conduction::ThermalMaterial;
use sonium_fem::spaces::{BasisTabulation, VectorH1Space};
use sonium_solvers::dense::DenseMatrix;
use sonium_solvers::lu_factorize;
use sonium_solvers::optimization::{Bound, Constraint, ConstraintKind, IpmConfig, ipm};

/// Isotropic thermal stress applied to the divergence of virtual displacement.
struct ThermalWork(f64);

impl BilinearForm<f64> for ThermalWork {
    fn integrate_point(
        &self,
        test: &BasisTabulation,
        trial: &BasisTabulation,
        weight: f64,
        matrix: &mut LocalMatrix<f64>,
    ) {
        let scale = self.0 * weight * test.det_j;
        for row in 0..test.n_dofs {
            for col in 0..trial.n_dofs {
                matrix.add(row, col, scale * test.grad(row, row % 2) * trial.value(col));
            }
        }
    }
}

struct ThermoelasticDesign {
    nominal: DenseMatrix<f64>,
    derivative: DenseMatrix<f64>,
    load: Vec<f64>,
    receiver: Vec<f64>,
    max_residual: Cell<f64>,
}

impl ThermoelasticDesign {
    fn cantilever() -> Self {
        let mesh = rectangular_mesh_triangles(0.0, 1.0, 0.0, 0.25, 6, 2);
        let degree = PolynomialDegree::P1;
        let blocks = build_thermoelastic_coupled_blocks(
            &mesh,
            degree,
            2,
            IsotropicMaterial::new(1.0, 0.0),
            Some(PlaneAssumption::PlaneStress),
            ThermalMaterial::new(1.0, 1.0, 1.0),
            0.0,
        );
        // For E=1 and Poisson ratio zero the isotropic in-plane thermal
        // stress coefficient is the thermal expansion coefficient.
        let coupling = assemble_bilinear(
            &ThermalWork(0.01),
            &VectorH1Space::new(degree, 2),
            &VectorH1Space::new(degree, 1),
            &mesh,
            2,
        );
        let free: Vec<_> = mesh
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, point)| (point.x > 0.0).then_some(i))
            .collect();
        let thermal = blocks.heat_conduction.to_csr();
        let structural = blocks.mechanical_stiffness.to_csr();
        let coupling = coupling.to_csr();
        let coefficient = |matrix: &sonium_solvers::CsrMatrix<f64>, row, col| {
            matrix
                .row_entries(row)
                .find(|(i, _)| *i == col)
                .map_or(0.0, |entry| entry.1)
        };
        let n = free.len();
        let dof = |index: usize| 2 * free[index / 2] + index % 2;
        let nominal = DenseMatrix::from_fn(3 * n, 3 * n, |row, col| match (row < n, col < n) {
            (true, true) => coefficient(&thermal, free[row], free[col]),
            (true, false) => 0.0,
            (false, true) => -coefficient(&coupling, dof(row - n), free[col]),
            (false, false) => coefficient(&structural, dof(row - n), dof(col - n)),
        });
        let derivative = DenseMatrix::from_fn(3 * n, 3 * n, |row, col| {
            if row < n && col < n {
                nominal[[row, col]]
            } else {
                0.0
            }
        });
        let mut load = vec![0.0; 3 * n];
        let mut receiver = load.clone();
        for (index, &node) in free.iter().enumerate() {
            if mesh.nodes[node].x == 1.0 {
                load[index] = 1.0 / 3.0;
                receiver[n + 2 * index] = 10.0 / 3.0;
            }
        }
        Self {
            nominal,
            derivative,
            load,
            receiver,
            max_residual: Cell::new(0.0),
        }
    }

    fn evaluate(
        &self,
        design: f64,
        adjoint: bool,
        inject_failed_solve: bool,
    ) -> Option<(f64, f64)> {
        let n = self.load.len();
        let matrix = DenseMatrix::from_fn(n, n, |row, col| {
            if inject_failed_solve && row == 0 {
                // Exercise a real singular-solve error in a deterministic
                // trial without changing the objective of accepted designs.
                0.0
            } else {
                self.nominal[[row, col]] + design * self.derivative[[row, col]]
            }
        });
        let factor = lu_factorize(&matrix).ok()?;
        let state = factor.solve(&self.load).ok()?;
        self.check_linear_residual(&matrix, &state, &self.load, false);
        let value = dot(&state, &self.receiver) + 0.5 * (design - 1.8).powi(2);
        if !adjoint {
            return Some((value, f64::NAN));
        }
        let state_derivative_rhs = apply(&self.derivative, &state, false);
        let derivative =
            compute_adjoint_sensitivity(&self.receiver, &[state_derivative_rhs], |rhs| {
                let lambda = factor
                    .solve_transpose(rhs)
                    .expect("transposed coupled system");
                self.check_linear_residual(&matrix, &lambda, rhs, true);
                lambda
            });
        Some((value, derivative.sensitivities[0] + design - 1.8))
    }

    fn check_linear_residual(
        &self,
        matrix: &DenseMatrix<f64>,
        x: &[f64],
        rhs: &[f64],
        transpose: bool,
    ) {
        let residual = apply(matrix, x, transpose);
        let error = residual
            .iter()
            .zip(rhs)
            .map(|(ax, b)| (ax - b).abs())
            .fold(0.0, f64::max);
        let scale = rhs.iter().map(|b| b.abs()).fold(0.0, f64::max);
        self.max_residual
            .set(self.max_residual.get().max(error / scale));
    }
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

fn apply(matrix: &DenseMatrix<f64>, x: &[f64], transpose: bool) -> Vec<f64> {
    (0..x.len())
        .map(|row| {
            x.iter()
                .enumerate()
                .map(|(col, value)| {
                    let coefficient = if transpose {
                        matrix[[col, row]]
                    } else {
                        matrix[[row, col]]
                    };
                    coefficient * value
                })
                .sum()
        })
        .collect()
}

#[test]
fn thermoelastic_material_design_matches_adjoint_and_counts_failed_trials() {
    let model = ThermoelasticDesign::cantilever();
    let initial = 1.15;
    let bound = 0.85;
    let (_, adjoint) = model.evaluate(initial, true, false).unwrap();
    let mut previous: f64 = 1.0;
    for step in [0.08, 0.04, 0.02, 0.01, 0.005] {
        let plus = model.evaluate(initial + step, false, false).unwrap().0;
        let minus = model.evaluate(initial - step, false, false).unwrap().0;
        let slope = (plus - minus) / (2.0 * step);
        let error = (slope - adjoint).abs();
        eprintln!(
            "step={step:.3} adjoint={adjoint:.9e} finite_difference={slope:.9e} error={error:.3e}"
        );
        assert!(error < previous * 0.30);
        previous = error;
    }
    assert!(previous < 2.0e-6);

    let objective_calls = Cell::new(0);
    let gradient_calls = Cell::new(0);
    let failed_pde_calls = Cell::new(0);
    let start = Instant::now();
    let result = ipm(
        &|x: &[f64]| {
            objective_calls.set(objective_calls.get() + 1);
            // Preflight and initial objective evaluations succeed. Inject a
            // singular system at the first filter trial to test its accounting.
            let inject = objective_calls.get() == 3;
            model.evaluate(x[0], false, inject).map_or_else(
                || {
                    failed_pde_calls.set(failed_pde_calls.get() + 1);
                    f64::NAN
                },
                |(objective, _)| objective,
            )
        },
        &|x: &[f64]| {
            gradient_calls.set(gradient_calls.get() + 1);
            let (_, gradient) = model
                .evaluate(x[0], true, false)
                .expect("feasible-state gradient");
            vec![gradient]
        },
        None::<&fn(&[f64], &[f64]) -> DenseMatrix<f64>>,
        &[initial],
        &[Constraint {
            kind: ConstraintKind::Inequality,
            dim: 1,
            fun: Box::new(move |x| vec![bound - x[0]]),
            jac: Some(Box::new(|_| {
                DenseMatrix::from_row_major_vec(1, 1, vec![-1.0])
            })),
        }],
        &IpmConfig {
            bounds: vec![Bound {
                lower: Some(0.2),
                upper: Some(1.6),
            }],
            ..IpmConfig::default()
        },
    )
    .expect("IPM accepts recoverable trial errors");
    let elapsed = start.elapsed();
    assert!(result.converged, "{result:?}");
    let report = result.kkt.as_ref().unwrap();
    let diagnostics = report.ipm.as_ref().unwrap();
    assert_eq!(result.fun_evals, objective_calls.get());
    assert_eq!(result.grad_evals, gradient_calls.get());
    assert_eq!(failed_pde_calls.get(), 1);
    assert_eq!(diagnostics.failed_objective_trials, failed_pde_calls.get());
    assert!(diagnostics.line_search_backtracks >= diagnostics.failed_objective_trials);
    assert_eq!(
        result.fun_evals,
        2 + diagnostics.line_search_trials + diagnostics.restoration_successes
    );
    let design = result.x[0];
    let (_, gradient) = model.evaluate(design, true, false).unwrap();
    let constraint = bound - design;
    let multiplier = report.multipliers.constraints[0];
    let lower = report.multipliers.lower_bounds[0];
    let upper = report.multipliers.upper_bounds[0];
    let stationarity = (gradient + multiplier - lower + upper).abs();
    let complementarity = (constraint * multiplier)
        .abs()
        .max((design - 0.2) * lower)
        .max((1.6 - design) * upper);
    assert!(constraint.abs() < 1.0e-8 && multiplier > 0.0);
    assert!(lower >= 0.0 && upper >= 0.0);
    assert!(stationarity < 1.0e-9 && complementarity < 1.0e-9);
    assert!(model.max_residual.get() < 1.0e-12);
    eprintln!(
        "DOFs={} design={design:.9} stationarity={stationarity:.3e}          complementarity={complementarity:.3e} linear_residual={:.3e}          objective_calls={} gradient_calls={} line_trials={} backtracks={}          failed_pde={} elapsed_seconds={:.6}",
        model.load.len(),
        model.max_residual.get(),
        objective_calls.get(),
        gradient_calls.get(),
        diagnostics.line_search_trials,
        diagnostics.line_search_backtracks,
        failed_pde_calls.get(),
        elapsed.as_secs_f64(),
    );
}
