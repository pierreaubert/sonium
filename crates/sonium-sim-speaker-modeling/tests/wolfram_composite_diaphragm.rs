//! Exact-tensor Wolfram comparison for anisotropic shell physics.

// Rust guideline compliant 2026-02-21

use num_complex::Complex64;
use serde::Deserialize;
use sonium_fem::{
    mesh::Point,
    physics::solid::{
        composites::{Laminate, OrthotropicPly},
        shell::composite::{CompositeShellElement, CompositeShellSection},
    },
};
use sonium_qa_support::subprocess::WolframCommandExt;
use sonium_sim_speaker_modeling::{
    composite_diaphragm::{CompositeDiaphragmConfig, CompositeDiaphragmModel, DiaphragmPly},
    fem_bem_coupling::DtnMap,
};
use std::{path::PathBuf, process::Command};

#[derive(Debug, Deserialize)]
struct Reference {
    schema_version: u32,
    engine: String,
    a: [[f64; 3]; 3],
    b: [[f64; 3]; 3],
    d: [[f64; 3]; 3],
    density_moments: [f64; 3],
    twice_strain_energy_j: f64,
    voltage_driven_triangle: TriangleReference,
}

#[derive(Debug, Deserialize)]
struct TriangleReference {
    stiffness_n_per_m: f64,
    mass_kg: f64,
    displacement_rms_m: [f64; 2],
    current_rms_a: [f64; 2],
    impedance_ohm: [f64; 2],
}

fn check(reference: Reference) {
    assert_eq!(reference.schema_version, 1);
    assert!(!reference.engine.is_empty());
    let plies = [
        (0.0, 0.0001),
        (std::f64::consts::PI / 6.0, 0.00008),
        (-std::f64::consts::PI / 4.0, 0.00012),
    ]
    .map(|(angle_rad, thickness)| OrthotropicPly {
        e1: 135e9,
        e2: 9e9,
        g12: 5e9,
        nu12: 0.28,
        thickness,
        angle_rad,
    });
    let section = CompositeShellSection::new(
        Laminate {
            plies: plies.to_vec(),
        },
        &[1600.0, 1550.0, 1650.0],
    )
    .unwrap();
    let abd = section.stiffness_abd_at(0.0);
    for (actual, expected) in [abd.a, abd.b, abd.d].iter().flatten().flatten().zip(
        [reference.a, reference.b, reference.d]
            .iter()
            .flatten()
            .flatten(),
    ) {
        assert!(
            (actual - expected).abs() < 1e-12 + expected.abs() * 2e-12,
            "{actual} != {expected}"
        );
    }
    for (actual, expected) in section
        .density_moments()
        .iter()
        .zip(reference.density_moments)
    {
        assert!((actual - expected).abs() < 1e-20 + expected.abs() * 2e-12);
    }
    let points = [
        Point::new_3d(0.0, 0.0, 0.0),
        Point::new_3d(0.1, 0.0, 0.0),
        Point::new_3d(0.02, 0.08, 0.0),
    ];
    let element =
        CompositeShellElement::from_points([0, 1, 2], &points, section.clone(), [1.0, 0.0, 0.0])
            .unwrap();
    let eps = [0.001, -0.0003, 0.0005];
    let kap = [0.2, -0.1, 0.06];
    let u: Vec<_> = points
        .iter()
        .flat_map(|p| {
            [
                eps[0] * p.x + eps[2] * p.y / 2.0,
                eps[1] * p.y + eps[2] * p.x / 2.0,
                -kap[0] * p.x * p.x / 2.0 - kap[2] * p.x * p.y / 2.0 - kap[1] * p.y * p.y / 2.0,
                -kap[2] * p.x / 2.0 - kap[1] * p.y,
                kap[0] * p.x + kap[2] * p.y / 2.0,
                0.0,
            ]
        })
        .collect();
    let k = element.stiffness_global();
    let energy: f64 = (0..18)
        .map(|i| (0..18).map(|j| u[i] * k[i * 18 + j] * u[j]).sum::<f64>())
        .sum();
    assert!(
        (energy - reference.twice_strain_energy_j).abs() < 1e-12,
        "shell energy {energy} vs Wolfram {}",
        reference.twice_strain_energy_j
    );
    let right_triangle = [
        Point::new_3d(0.0, 0.0, 0.0),
        Point::new_3d(0.1, 0.0, 0.0),
        Point::new_3d(0.0, 0.08, 0.0),
    ];
    let element =
        CompositeShellElement::from_points([0, 1, 2], &right_triangle, section, [1.0, 0.0, 0.0])
            .unwrap();
    let expected = reference.voltage_driven_triangle;
    assert!(
        (element.stiffness_global()[2 * 18 + 2] / expected.stiffness_n_per_m - 1.0).abs() < 2e-12
    );
    assert!((element.mass_global()[2 * 18 + 2] / expected.mass_kg - 1.0).abs() < 2e-12);
    let config = CompositeDiaphragmConfig {
        plies: plies
            .iter()
            .zip([1600.0, 1550.0, 1650.0])
            .map(|(p, rho)| DiaphragmPly {
                e1_pa: p.e1,
                e2_pa: p.e2,
                g12_pa: p.g12,
                nu12: p.nu12,
                thickness_m: p.thickness,
                angle_rad: p.angle_rad,
                density_kg_m3: rho,
            })
            .collect(),
        reference_direction: [1.0, 0.0, 0.0],
        loss_factor: 0.03,
        fixed_dofs: (0..18).filter(|&i| i != 2).collect(),
        force_per_ampere: vec![[0.0, 0.0, 4.0], [0.0; 3], [0.0; 3]],
        coil_resistance_ohm: 6.0,
        coil_inductance_h: 0.0001,
    };
    let nodes = right_triangle.map(|p| [p.x, p.y, p.z]);
    let model = CompositeDiaphragmModel::build(&nodes, &[[0, 1, 2]], config).unwrap();
    let load = DtnMap {
        frequency_hz: 1000.0,
        n: 1,
        matrix: vec![Complex64::new(1000.0, -500.0)],
    };
    let response = model
        .solve_frequency(1000.0, Complex64::new(1.0, 0.0), Some(&load))
        .unwrap();
    for (actual, pair) in [
        (
            response.nodal_displacement[0][2],
            expected.displacement_rms_m,
        ),
        (response.coil_current_rms_a, expected.current_rms_a),
        (
            response.electrical_impedance_ohm.unwrap(),
            expected.impedance_ohm,
        ),
    ] {
        let reference = Complex64::new(pair[0], pair[1]);
        assert!(
            (actual - reference).norm() / reference.norm() < 2e-11,
            "{actual} vs Wolfram {reference}"
        );
    }
    assert!(response.relative_power_defect < 1e-12);
}

#[test]
fn composite_abd_inertia_and_shell_energy_match_wolfram() {
    check(
        serde_json::from_str(include_str!(
            "../../sonium-qa/wolfram/goldens/composite_diaphragm.json"
        ))
        .unwrap(),
    );
    if let Some(executable) = std::env::var_os("WOLFRAMSCRIPT") {
        let path = sonium_qa_support::corpus_dir().join("wolfram/composite_diaphragm.wls");
        let output = Command::new(executable)
            .arg("-file")
            .arg(path)
            .wolfram_output()
            .expect("requested live Wolfram evaluation");
        assert!(
            output.status.success(),
            "Wolfram failed: {} {}",
            String::from_utf8_lossy(&output.stderr),
            String::from_utf8_lossy(&output.stdout)
        );
        check(serde_json::from_slice(&output.stdout).expect("Wolfram must return reference JSON"));
    }
}
