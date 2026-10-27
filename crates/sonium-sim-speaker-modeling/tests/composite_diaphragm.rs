//! Electromechanical, distributed-load, and acceptance-gate regressions.

// Rust guideline compliant 2026-02-21

use num_complex::Complex64;
use sonium_sim_speaker_modeling::{
    composite_diaphragm::{CompositeDiaphragmConfig, CompositeDiaphragmModel, DiaphragmPly},
    fem_bem_coupling::DtnMap,
};

fn fixture(angle: f64) -> (Vec<[f64; 3]>, Vec<[usize; 3]>, CompositeDiaphragmConfig) {
    let mut nodes = Vec::new();
    let mut triangles = Vec::new();
    let mut fixed = Vec::new();
    let mut force = Vec::new();
    for y in 0..4 {
        for x in 0..5 {
            let i = nodes.len();
            nodes.push([x as f64 * 0.015, y as f64 * 0.01, 0.0]);
            if x == 0 || x == 4 || y == 0 || y == 3 {
                fixed.extend((0..6).map(|d| 6 * i + d));
                force.push([0.0; 3]);
            } else {
                force.push([0.0, 0.0, 1.0]);
            }
        }
    }
    for y in 0..3 {
        for x in 0..4 {
            let i = y * 5 + x;
            triangles.extend([[i, i + 1, i + 6], [i, i + 6, i + 5]]);
        }
    }
    let config = CompositeDiaphragmConfig {
        plies: vec![DiaphragmPly {
            e1_pa: 135e9,
            e2_pa: 9e9,
            g12_pa: 5e9,
            nu12: 0.28,
            thickness_m: 0.0002,
            angle_rad: angle,
            density_kg_m3: 1600.0,
        }],
        reference_direction: [1.0, 0.0, 0.0],
        loss_factor: 0.03,
        fixed_dofs: fixed,
        force_per_ampere: force,
        coil_resistance_ohm: 6.0,
        coil_inductance_h: 0.0001,
    };
    (nodes, triangles, config)
}

#[test]
fn voltage_driven_anisotropy_changes_response_and_closes_power() {
    let solve = |angle| {
        let (nodes, tri, cfg) = fixture(angle);
        CompositeDiaphragmModel::build(&nodes, &tri, cfg)
            .unwrap()
            .solve_frequency(1000.0, Complex64::new(1.0, 0.3), None)
            .unwrap()
    };
    let a = solve(0.0);
    let b = solve(std::f64::consts::FRAC_PI_2);
    assert!(
        (a.electrical_impedance_ohm.unwrap() - b.electrical_impedance_ohm.unwrap()).norm() > 0.01
    );
    for r in [a, b] {
        assert!(r.structural_loss_w > 0.0);
        assert!(r.relative_power_defect < 1e-10);
        assert!(r.relative_residual < 1e-10);
        assert!(r.nodal_displacement[0].iter().all(|v| v.norm() == 0.0));
        let max = r
            .element_normal_velocity_rms
            .iter()
            .map(|v| v.norm())
            .fold(0.0, f64::max);
        assert!(max > 0.0);
        assert!(
            r.element_normal_velocity_rms
                .iter()
                .any(|v| v.norm() < 0.5 * max)
        );
    }
}

#[test]
fn distributed_radiation_load_changes_current_and_accounts_for_work() {
    let (nodes, tri, cfg) = fixture(0.4);
    let model = CompositeDiaphragmModel::build(&nodes, &tri, cfg).unwrap();
    let n = tri.len();
    let matrix = (0..n * n)
        .map(|i| {
            if i / n == i % n {
                Complex64::new(1000.0, -500.0)
            } else {
                Complex64::default()
            }
        })
        .collect();
    let mut load = DtnMap {
        frequency_hz: 1500.0,
        n,
        matrix,
    };
    let voltage = Complex64::new(1.0, 0.0);
    let free = model.solve_frequency(1500.0, voltage, None).unwrap();
    let loaded = model.solve_frequency(1500.0, voltage, Some(&load)).unwrap();
    assert!(loaded.radiation_power_w > 0.0);
    assert!((free.coil_current_rms_a - loaded.coil_current_rms_a).norm() > 1e-6);
    assert!(loaded.relative_power_defect < 1e-10);
    let zero = model
        .solve_frequency(1500.0, Complex64::default(), Some(&load))
        .unwrap();
    assert_eq!(zero.electrical_impedance_ohm, None);
    assert_eq!(zero.input_power_w, 0.0);
    load.frequency_hz = 1000.0;
    assert!(model.solve_frequency(1500.0, voltage, Some(&load)).is_err());
    load.frequency_hz = 1500.0;
    load.matrix.pop();
    assert!(model.solve_frequency(1500.0, voltage, Some(&load)).is_err());
}

#[test]
fn active_load_and_invalid_model_inputs_are_rejected() {
    let (nodes, tri, mut cfg) = fixture(0.0);
    let model = CompositeDiaphragmModel::build(&nodes, &tri, cfg.clone()).unwrap();
    let n = tri.len();
    let matrix = (0..n * n)
        .map(|i| {
            if i / n == i % n {
                Complex64::new(-1000.0, 0.0)
            } else {
                Complex64::default()
            }
        })
        .collect();
    assert!(
        model
            .solve_frequency(
                1000.0,
                Complex64::new(1.0, 0.0),
                Some(&DtnMap {
                    frequency_hz: 1000.0,
                    n,
                    matrix
                })
            )
            .is_err()
    );
    cfg.fixed_dofs.push(nodes.len() * 6);
    assert!(CompositeDiaphragmModel::build(&nodes, &tri, cfg).is_err());
    let (_, _, cfg) = fixture(0.0);
    assert!(CompositeDiaphragmModel::build(&nodes, &[[0, 1, nodes.len()]], cfg).is_err());
}
