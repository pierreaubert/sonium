//! Nonlinear remanence, consistent differential winding response and range refusals.

// Rust guideline compliant 2026-10-09
use sonium_sim_speaker_modeling::dual_gap_motor::nonlinear::{Config, Material, extract};
use sonium_sim_speaker_modeling::dual_gap_motor::{Geometry, Resolution, extract as linear};

fn resolution() -> Resolution {
    Resolution {
        maximum_cell_size_m: 0.008,
        subdivisions_per_strip: 2,
        maximum_nodes: 30_000,
        quadrature_order: 4,
        maximum_quadrature_states: 4_000_000,
    }
}
fn materials(g: &Geometry) -> Vec<Material> {
    g.regions
        .iter()
        .filter(|r| r.relative_permeability > 10.0)
        .map(|r| Material {
            region: r.name.clone(),
            bh_points_t_a_per_m: vec![
                (0.0, 0.0),
                (0.4, 100.0),
                (1.0, 400.0),
                (1.5, 1500.0),
                (2.0, 85000.0),
                (3.0, 800000.0),
                (20.0, 14328170.163),
            ],
            provenance: "Assumed monotone test fixture; no measured material data".into(),
        })
        .collect()
}
fn close(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol * a.abs().max(b.abs()).max(1e-12),
        "{a} != {b}"
    );
}
#[test]
fn linear_constitutive_limit_recovers_shared_field_and_full_matrix() {
    let g = Geometry::assumed_symmetric_dual_gap();
    let expected = linear(&g, resolution()).unwrap();
    let mut m = materials(&g);
    for item in &mut m {
        let region = g.regions.iter().find(|r| r.name == item.region).unwrap();
        item.bh_points_t_a_per_m = vec![
            (0.0, 0.0),
            (
                100.0,
                100.0 / (4e-7 * std::f64::consts::PI * region.relative_permeability),
            ),
        ];
    }
    let actual = extract(&g, resolution(), &m, [0.0; 2], Config::default()).unwrap();
    for i in 0..2 {
        close(
            actual.lorentz_force_factor_tm[i],
            expected.force_factor_tm[i],
            1e-8,
        );
        close(
            actual.bias_flux_linkage_wb[i],
            expected.bias_flux_linkage_wb[i],
            1e-8,
        );
        for j in 0..2 {
            close(
                actual.differential_inductance_h[i][j],
                expected.inductance_h[i][j],
                1e-8,
            );
        }
    }
    close(
        actual.bias.constitutive_energy_j,
        expected.bias.quadratic_field_energy_j,
        1e-8,
    );
    close(
        actual.bias.constitutive_energy_j,
        actual.bias.constitutive_coenergy_j,
        1e-8,
    );
}
#[test]
fn biased_matrix_matches_independent_perturbed_current_solutions() {
    let g = Geometry::assumed_symmetric_dual_gap();
    let m = materials(&g);
    let dc = [0.7, -0.3];
    let base = extract(&g, resolution(), &m, dc, Config::default()).unwrap();
    let step = 1e-3;
    for j in 0..2 {
        let mut plus = dc;
        plus[j] += step;
        let mut minus = dc;
        minus[j] -= step;
        let plus = extract(&g, resolution(), &m, plus, Config::default()).unwrap();
        let minus = extract(&g, resolution(), &m, minus, Config::default()).unwrap();
        for i in 0..2 {
            let derivative =
                (plus.bias_flux_linkage_wb[i] - minus.bias_flux_linkage_wb[i]) / (2.0 * step);
            close(derivative, base.differential_inductance_h[i][j], 1e-5);
        }
    }
    assert!(base.bias.work_relative_defect < 1e-8);
    assert!(base.reciprocity_relative_defect < 1e-9);
    assert!((base.bias.constitutive_energy_j - base.bias.constitutive_coenergy_j).abs() > 1e-3);
    for i in 0..2 {
        close(
            2.0 * base.unit_current[i].differential_energy_j_per_a2,
            base.differential_inductance_h[i][i],
            1e-8,
        );
    }
    assert!(
        base.bias
            .iterations
            .windows(2)
            .all(|s| s[0].load_fraction != s[1].load_fraction
                || s[1].true_relative_residual < s[0].true_relative_residual)
    );
    let linear = linear(&g, resolution()).unwrap();
    assert!(
        (linear.inductance_h[0][0] - base.differential_inductance_h[0][0]).abs()
            > 0.1 * linear.inductance_h[0][0]
    );
}
#[test]
fn zero_remanence_and_zero_current_give_zero_bias_with_positive_derivatives() {
    let mut g = Geometry::assumed_symmetric_dual_gap();
    let m = materials(&g);
    for r in &mut g.regions {
        r.remanence_rz_t = [0.0; 2];
    }
    let e = extract(&g, resolution(), &m, [0.0; 2], Config::default()).unwrap();
    assert!(e.bias.potential_atheta_tm.iter().all(|a| *a == 0.0));
    assert_eq!(e.lorentz_force_factor_tm, [0.0; 2]);
    assert_eq!(e.bias.work_relative_defect, 0.0);
    assert!(e.differential_inductance_h[0][0] > 0.0);
}
#[test]
fn ambiguous_materials_invalid_budgets_and_out_of_range_bias_are_refused() {
    let g = Geometry::assumed_symmetric_dual_gap();
    let m = materials(&g);
    let run = |m: &[Material], c| extract(&g, resolution(), m, [0.0; 2], c);
    let mut duplicate = m.clone();
    duplicate.push(m[0].clone());
    assert!(run(&duplicate, Config::default()).is_err());
    let mut unknown = m.clone();
    unknown[0].region = "missing".into();
    assert!(run(&unknown, Config::default()).is_err());
    let mut remanent = m.clone();
    remanent[0].region = "lower magnet".into();
    assert!(run(&remanent, Config::default()).is_err());
    let mut invalid = m.clone();
    invalid[0].bh_points_t_a_per_m[1].1 = 0.0;
    assert!(run(&invalid, Config::default()).is_err());
    assert!(
        run(
            &m,
            Config {
                continuation_steps: 0,
                ..Config::default()
            }
        )
        .is_err()
    );
    assert!(
        run(
            &m,
            Config {
                maximum_iterations: 1,
                ..Config::default()
            }
        )
        .is_err()
    );
    let mut short = m;
    for r in &mut short {
        r.bh_points_t_a_per_m = vec![(0.0, 0.0), (0.01, 10.0)];
    }
    assert!(
        run(&short, Config::default())
            .unwrap_err()
            .to_string()
            .contains("B-H range exceeded")
    );
}

#[test]
fn graded_exterior_preserves_physical_mesh_and_matches_uniform_observables() {
    let g = Geometry::assumed_symmetric_dual_gap();
    let m = materials(&g);
    let resolution = Resolution {
        maximum_cell_size_m: 0.002,
        subdivisions_per_strip: 8,
        ..resolution()
    };
    let uniform = extract(&g, resolution, &m, [0.0; 2], Config::default()).unwrap();
    let graded = extract(
        &g,
        resolution,
        &m,
        [0.0; 2],
        Config {
            exterior_grading_length_m: Some(0.01),
            ..Config::default()
        },
    )
    .unwrap();
    let core = |points: &[[f64; 2]]| {
        points
            .iter()
            .copied()
            .filter(|p| p[0] <= 0.065 && (-0.024..=0.024).contains(&p[1]))
            .collect::<Vec<_>>()
    };
    assert_eq!(core(&uniform.positions_rz_m), core(&graded.positions_rz_m));
    assert!(graded.positions_rz_m.len() < uniform.positions_rz_m.len());
    for i in 0..2 {
        close(
            graded.lorentz_force_factor_tm[i],
            uniform.lorentz_force_factor_tm[i],
            0.01,
        );
        for j in 0..2 {
            close(
                graded.differential_inductance_h[i][j],
                uniform.differential_inductance_h[i][j],
                0.01,
            );
        }
    }
    let radial_step = graded
        .positions_rz_m
        .iter()
        .filter(|p| p[0] > 0.065)
        .map(|p| p[0] - 0.065)
        .fold(f64::INFINITY, f64::min);
    let axial_step = graded
        .positions_rz_m
        .iter()
        .filter(|p| p[1] > 0.024)
        .map(|p| p[1] - 0.024)
        .fold(f64::INFINITY, f64::min);
    assert!(
        radial_step <= resolution.maximum_cell_size_m
            && axial_step <= resolution.maximum_cell_size_m
    );
    for (i, p) in graded.positions_rz_m.iter().enumerate() {
        if p[0] == 0.0
            || p[0] == g.outer_radius_m
            || p[1] == g.axial_domain_m[0]
            || p[1] == g.axial_domain_m[1]
        {
            assert_eq!(graded.bias.potential_atheta_tm[i], 0.0);
            for state in &graded.unit_current {
                assert_eq!(state.potential_atheta_tm_per_a[i], 0.0);
            }
        }
    }
}

#[test]
fn grading_is_explicit_legacy_defaults_stay_uniform_and_invalid_scales_are_refused() {
    let legacy =
        serde_json::json!({"continuation_steps":8,"maximum_iterations":60,"maximum_backtracks":20});
    let config: Config = serde_json::from_value(legacy.clone()).unwrap();
    assert_eq!(config.exterior_grading_length_m, None);
    assert_eq!(serde_json::to_value(config).unwrap(), legacy);
    let g = Geometry::assumed_symmetric_dual_gap();
    for invalid in [0.0, -1.0, 1e-20, f64::NAN, f64::INFINITY] {
        assert!(
            extract(
                &g,
                resolution(),
                &materials(&g),
                [0.0; 2],
                Config {
                    exterior_grading_length_m: Some(invalid),
                    ..Config::default()
                }
            )
            .is_err()
        );
    }
}

#[test]
fn fresh_coarse_initialization_reaches_the_same_fine_operating_point() {
    let g = Geometry::assumed_symmetric_dual_gap();
    let m = materials(&g);
    let resolution = Resolution {
        maximum_cell_size_m: 0.004,
        subdivisions_per_strip: 4,
        ..resolution()
    };
    let plain = extract(&g, resolution, &m, [0.7, -0.3], Config::default()).unwrap();
    let seeded = extract(
        &g,
        resolution,
        &m,
        [0.7, -0.3],
        Config {
            bias_initialization_subdivisions: Some(2),
            ..Config::default()
        },
    )
    .unwrap();
    let coarse = seeded.initialization.as_ref().unwrap();
    assert!(coarse.initialization.is_none());
    assert_eq!(coarse.geometry, g);
    assert_eq!(coarse.materials, m);
    assert_eq!(coarse.bias_current_a, seeded.bias_current_a);
    assert_eq!(seeded.positions_rz_m, plain.positions_rz_m);
    assert!(
        seeded
            .bias
            .iterations
            .iter()
            .all(|s| s.load_fraction == 1.0)
    );
    assert!(coarse.bias.iterations.iter().any(|s| s.load_fraction < 1.0));
    assert!(seeded.bias.iterations.len() < plain.bias.iterations.len());
    for i in 0..2 {
        close(
            seeded.lorentz_force_factor_tm[i],
            plain.lorentz_force_factor_tm[i],
            1e-8,
        );
        close(
            seeded.bias_flux_linkage_wb[i],
            plain.bias_flux_linkage_wb[i],
            1e-8,
        );
        for j in 0..2 {
            close(
                seeded.differential_inductance_h[i][j],
                plain.differential_inductance_h[i][j],
                1e-8,
            );
        }
    }
    for invalid in [0, 4, 5] {
        assert!(
            extract(
                &g,
                resolution,
                &m,
                [0.0; 2],
                Config {
                    bias_initialization_subdivisions: Some(invalid),
                    ..Config::default()
                }
            )
            .is_err()
        );
    }
}
