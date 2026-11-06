//! Verify actual axisymmetric reference equations, loads, scaling and constraints.

// Rust guideline compliant 2026-10-09

use sonium_sim_speaker_modeling::structural_reference::{Config, Degree, Report, solve};
use std::f64::consts::PI;

fn quadratic(report: &Report, x: &[f64]) -> f64 {
    let k = &report.stiffness;
    (0..x.len())
        .map(|i| {
            x[i] * (k.row_ptrs[i]..k.row_ptrs[i + 1])
                .map(|j| k.values[j] * x[k.col_indices[j]])
                .sum::<f64>()
        })
        .sum()
}

#[test]
fn affine_patch_energy_matches_three_dimensional_isotropic_volume() {
    for degree in [Degree::P1, Degree::P2] {
        let report = solve(Config {
            degree,
            radial_cells: 6,
            axial_cells: 2,
            ..Default::default()
        })
        .unwrap();
        let alpha = 1.0e-5;
        let beta = 3.0e-5;
        let x: Vec<_> = report
            .dof_coordinates
            .iter()
            .flat_map(|p| [alpha * p[0], beta * p[1]])
            .collect();
        let c = &report.config;
        let mu = c.youngs_modulus_pa / (2.0 * (1.0 + c.poisson_ratio));
        let lambda = c.youngs_modulus_pa * c.poisson_ratio
            / ((1.0 + c.poisson_ratio) * (1.0 - 2.0 * c.poisson_ratio));
        let expected = (lambda * (2.0 * alpha + beta).powi(2)
            + 2.0 * mu * (2.0 * alpha * alpha + beta * beta))
            * PI
            * c.radius_m.powi(2)
            * c.thickness_m;
        assert!((quadratic(&report, &x) / expected - 1.0).abs() < 1.0e-11);
    }
}

#[test]
fn quadratic_edge_and_axis_dofs_are_constrained_and_load_is_axisymmetric() {
    let report = solve(Config {
        degree: Degree::P2,
        radial_cells: 6,
        axial_cells: 2,
        ..Default::default()
    })
    .unwrap();
    assert!(report.dof_coordinates.len() > report.mesh_nodes.len());
    assert_eq!(
        report.displacement_m.len(),
        2 * report.dof_coordinates.len()
    );
    let r = report.config.radius_m;
    for (i, p) in report.dof_coordinates.iter().enumerate() {
        for component in 0..2 {
            let fixed = (p[0] - r).abs() < 1.0e-12 || (p[0].abs() < 1.0e-12 && component == 0);
            assert_eq!(report.constraints.contains(&(2 * i + component)), fixed);
            if fixed {
                assert_eq!(report.displacement_m[2 * i + component], 0.0);
            }
        }
    }
    assert!((report.summary.applied_force_n / (PI * r * r) - 1.0).abs() < 1.0e-12);
    assert!(report.summary.reaction_relative_error < 1.0e-8);
    assert!(report.summary.scaled_residual < 1.0e-10);
    assert!(report.summary.work_relative_error < 1.0e-8);
}

#[test]
fn pressure_and_modulus_scaling_follow_linear_elasticity() {
    let config = Config {
        degree: Degree::P2,
        radial_cells: 12,
        axial_cells: 2,
        ..Default::default()
    };
    let base = solve(config.clone()).unwrap();
    let pressure = solve(Config {
        pressure_pa: 2.0 * config.pressure_pa,
        ..config.clone()
    })
    .unwrap();
    let stiffness = solve(Config {
        youngs_modulus_pa: 2.0 * config.youngs_modulus_pa,
        ..config
    })
    .unwrap();
    for ((a, b), c) in base
        .displacement_m
        .iter()
        .zip(&pressure.displacement_m)
        .zip(&stiffness.displacement_m)
    {
        let scale = base.summary.center_reference_m;
        assert!((b - 2.0 * a).abs() / scale < 1.0e-10);
        assert!((c - 0.5 * a).abs() / scale < 1.0e-10);
    }
    assert!((pressure.summary.strain_energy_j / base.summary.strain_energy_j - 4.0).abs() < 1.0e-9);
    assert!(
        (stiffness.summary.strain_energy_j / base.summary.strain_energy_j - 0.5).abs() < 1.0e-9
    );
}

#[test]
fn reference_rejects_unbounded_nonfinite_and_large_deflection_inputs() {
    let inputs = [
        Config {
            radius_m: f64::NAN,
            ..Default::default()
        },
        Config {
            youngs_modulus_pa: -1.0,
            ..Default::default()
        },
        Config {
            poisson_ratio: 0.5,
            ..Default::default()
        },
        Config {
            radial_cells: usize::MAX,
            ..Default::default()
        },
        Config {
            axial_cells: usize::MAX,
            ..Default::default()
        },
        Config {
            quadrature_order: 1,
            ..Default::default()
        },
        Config {
            pressure_pa: 1.0e9,
            ..Default::default()
        },
        Config {
            degree: Degree::P2,
            radial_cells: 96,
            axial_cells: 16,
            ..Default::default()
        },
    ];
    for config in inputs {
        assert!(config.validate().is_err());
        assert!(solve(config).is_err());
    }
}

#[test]
fn quadratic_displacement_resolves_the_independent_thin_plate_reference() {
    // Same geometry, material, traction, constraints and quadrature; only degree changes.
    // The 1% reference discrepancy is a bounded homogeneous bending regression,
    // not an exact finite-thickness error bound or a whole-speaker criterion.
    let config = Config {
        radial_cells: 48,
        axial_cells: 4,
        ..Default::default()
    };
    let linear = solve(config.clone()).unwrap();
    let quadratic = solve(Config {
        degree: Degree::P2,
        ..config
    })
    .unwrap();
    assert!(quadratic.summary.center_relative_error < 0.01);
    assert!(quadratic.summary.mean_relative_error < 0.01);
    assert!(linear.summary.center_relative_error > 0.4);
    assert!(linear.summary.mean_relative_error > 0.4);
}
