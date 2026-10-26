//! Independent analytical and optional live Wolfram checks for rotating-machine FEM features.
//!
//! Oracle: `wolfram/rotating_machine.wls` (14 cases). Set WOLFRAMSCRIPT to
//! require the live oracle; a configured engine failure is fatal. Without
//! it, these tests exercise production APIs against analytical reductions;
//! they do not claim a Wolfram execution. See wolfram/fem_extensions.md.

// Rust guideline compliant 2026-02-21

use std::{
    collections::BTreeMap, env, f64::consts::PI, path::PathBuf, process::Command, sync::OnceLock,
};

use serde::Deserialize;
use sonium_fem::{
    basis::PolynomialDegree,
    physics::electromagnetics::rotating_machine::{self as motor, losses::BertottiCoefficients},
};
use sonium_qa::subprocess::WolframCommandExt;

#[derive(Debug, Deserialize)]
struct Oracle {
    schema_version: u32,
    cases: BTreeMap<String, Vec<f64>>,
}

fn oracle() -> Option<&'static Oracle> {
    // Cache errors as well as successes: panicking inside initialization
    // would launch another engine for every waiting test after a failure.
    static REFERENCE: OnceLock<Result<Option<Oracle>, String>> = OnceLock::new();
    let reference = REFERENCE.get_or_init(|| {
        let Some(executable) = env::var_os("WOLFRAMSCRIPT") else {
            return Ok(None);
        };
        let mut cases = BTreeMap::new();
        for (script_name, expected_cases) in [("rotating_machine.wls", 14)] {
            let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("wolfram")
                .join(script_name);
            let output = Command::new(&executable)
                .arg("-file")
                .arg(script)
                .wolfram_output()
                .map_err(|error| format!("launch Wolfram reference {script_name}: {error}"))?;
            if !output.status.success() {
                return Err(format!(
                    "Wolfram reference {script_name} failed ({}): {}\n{}",
                    output.status,
                    String::from_utf8_lossy(&output.stderr),
                    String::from_utf8_lossy(&output.stdout)
                ));
            }
            let stdout = String::from_utf8(output.stdout)
                .map_err(|error| format!("Wolfram UTF-8: {error}"))?;
            let json = stdout
                .lines()
                .rev()
                .find(|line| line.trim_start().starts_with('{'))
                .ok_or_else(|| format!("Wolfram must emit JSON; stdout:\n{stdout}"))?;
            let reference: Oracle = serde_json::from_str(json)
                .map_err(|error| format!("Wolfram oracle schema: {error}; stdout:\n{stdout}"))?;
            if reference.schema_version != 1 {
                return Err(format!(
                    "unsupported Wolfram schema {}",
                    reference.schema_version
                ));
            }
            if reference.cases.len() != expected_cases {
                return Err(format!(
                    "{script_name}: expected {expected_cases} cases, got {}",
                    reference.cases.len()
                ));
            }
            for (name, values) in reference.cases {
                if cases.insert(name.clone(), values).is_some() {
                    return Err(format!(
                        "duplicate Wolfram reference case {name} in {script_name}"
                    ));
                }
            }
        }
        Ok(Some(Oracle {
            schema_version: 1,
            cases,
        }))
    });
    reference
        .as_ref()
        .unwrap_or_else(|error| panic!("{error}"))
        .as_ref()
}

fn compare(name: &str, actual: &[f64], analytical: &[f64], relative: f64, absolute: f64) {
    let check = |reference: &[f64], origin: &str| {
        assert_eq!(actual.len(), reference.len(), "{name}: {origin} length");
        for (index, (&got, &want)) in actual.iter().zip(reference).enumerate() {
            assert!(
                got.is_finite()
                    && want.is_finite()
                    && (got - want).abs() <= absolute + relative * want.abs(),
                "{name}[{index}] {origin}: actual={got:e}, expected={want:e}"
            );
        }
    };
    check(analytical, "analytical");
    if let Some(reference) = oracle() {
        check(
            reference
                .cases
                .get(name)
                .unwrap_or_else(|| panic!("missing Wolfram case {name}")),
            "Wolfram",
        );
    }
}

#[test]
fn motor_park_transform_and_inverse() {
    let abc = motor::inverse_park([3.0, -2.0], PI / 6.0);
    let mut actual = abc.to_vec();
    actual.extend(motor::park(abc, PI / 6.0));
    compare(
        "park",
        &actual,
        &[
            1.0 + 1.5 * 3.0_f64.sqrt(),
            -2.0,
            1.0 - 1.5 * 3.0_f64.sqrt(),
            3.0,
            -2.0,
        ],
        1e-12,
        1e-12,
    );
}

#[test]
fn motor_terminal_voltage_matches_step_integrated_faraday_law() {
    let (v, i) = motor::step_voltage_series(
        &[0.1, 0.14, 0.11],
        &[2.0, 4.0, 1.0],
        0.5,
        &[0.01, 0.02, 0.01],
        Some((0.08, 0.0)),
    )
    .unwrap();
    let mut actual = v;
    actual.extend(i);
    compare(
        "voltage",
        &actual,
        &[2.5, 3.5, -1.75, 1.0, 3.0, 2.5],
        1e-12,
        1e-12,
    );
}

#[test]
fn motor_bertotti_separates_hysteresis_classical_and_excess_losses() {
    let model = BertottiCoefficients {
        kh: 2.0,
        kc: 0.03,
        ke: 0.4,
    };
    let actual = [0.0, 0.5, 1.5].map(|b| model.sinusoidal_w_per_m3(b, 50.0));
    let expected = [0.0_f64, 0.5, 1.5]
        .map(|b| 2.0 * 50.0 * b * b + 0.03 * (50.0 * b).powi(2) + 0.4 * (50.0 * b).powf(1.5));
    compare("bertotti", &actual, &expected, 1e-12, 1e-12);
}

#[test]
fn motor_copper_loss_scales_with_temperature_and_parallel_paths() {
    let mut input = motor::CopperLossInput {
        num_slots: 12,
        conductors_per_slot: 10.0,
        nominal_wire_area_m2: 1e-6,
        measured_copper_area_m2: None,
        stack_length_m: 0.1,
        n_parallel: 2.0,
        i_phase_rms_a: 4.0,
        coil_temp_c: 120.0,
        end_factor: 1.5,
        tooth_width_m: 0.01,
        bundle_width_m: 0.01,
    };
    let loss = motor::copper_loss_dc(&input);
    input.i_phase_rms_a = 0.0;
    let idle = motor::copper_loss_dc(&input);
    let power = 1.724e-8 * 1.393 * 4e12 * 12e-6 * 1.5;
    compare(
        "copper",
        &[
            loss.power_w,
            loss.r_phase_ohm,
            idle.power_w,
            idle.r_phase_ohm,
        ],
        &[power, power / 48.0, 0.0, power / 48.0],
        1e-12,
        1e-12,
    );
}

#[test]
fn motor_material_field_tangent_energy_and_coenergy() {
    let law = motor::AzMaterial::linear_permeability(0.002).unwrap();
    let (h, tangent) = law.h_and_tangent([0.3, -0.4], 1.0);
    compare(
        "magnetic_material",
        &[
            h[0],
            h[1],
            tangent[0][0],
            tangent[0][1],
            tangent[1][1],
            law.energy_density_j_per_m3([0.3, -0.4]),
            law.coenergy_density_j_per_m3([0.3, -0.4]),
        ],
        &[150.0, -200.0, 500.0, 0.0, 500.0, 62.5, 62.5],
        1e-12,
        1e-12,
    );
}

fn motor_patch() -> motor::AzProblem {
    use sonium_fem::mesh::{ElementType, Mesh, Point};
    let mut mesh = Mesh::new(2);
    for [x, y] in [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]] {
        mesh.add_node(Point::new_2d(x, y));
    }
    for edge in 0..4 {
        mesh.add_element_with_marker(ElementType::Triangle, vec![edge, (edge + 1) % 4, 4], 1);
    }
    mesh.detect_boundaries();
    motor::AzProblem {
        mesh,
        materials: BTreeMap::from([(
            1,
            motor::AzMaterial::linear_permeability(0.5)
                .unwrap()
                .with_conductivity(3.0)
                .unwrap(),
        )]),
        current_density_a_per_m2: BTreeMap::from([(1, 12.0)]),
        current_density_fn: None,
        degree: PolynomialDegree::P1,
        quadrature_order: 4,
        stack_length_m: 0.1,
        conductor_blocks: Vec::new(),
        element_magnet_scale: Vec::new(),
    }
}

#[test]
fn motor_az_static_field_solve_and_energy() {
    let result = motor::solve_az(
        &motor_patch(),
        &[0, 1, 2, 3],
        &motor::AzSolveConfig::default(),
        None,
        None,
    )
    .unwrap();
    compare(
        "az_static",
        &[
            result.vector_potential_wb_per_m[4],
            result.energy.energy_j,
            result.energy.coenergy_j,
            result.final_residual,
        ],
        &[0.5, 0.1, 0.1, 0.0],
        1e-12,
        1e-10,
    );
}

#[test]
fn motor_eddy_backward_euler_and_floating_conductor_constraint() {
    let mut problem = motor_patch();
    let step = motor::TransientStep {
        previous_potential: vec![0.0, 0.0, 0.0, 0.0, 0.2],
        dt_s: 0.1,
        conductor_e0_v_per_m: Vec::new(),
    };
    let result = motor::solve_az(
        &problem,
        &[0, 1, 2, 3],
        &motor::AzSolveConfig::default(),
        None,
        Some(&step),
    )
    .unwrap();
    compare(
        "az_eddy",
        &[result.vector_potential_wb_per_m[4]],
        &[5.0 / 13.0],
        1e-12,
        1e-12,
    );
    problem.conductor_blocks.push(motor::ConductorBlock {
        markers: vec![1],
        target_current_a: 0.0,
    });
    let result = motor::solve_az(
        &problem,
        &[0, 1, 2, 3],
        &motor::AzSolveConfig::default(),
        None,
        Some(&step),
    )
    .unwrap();
    compare(
        "az_floating",
        &[
            result.vector_potential_wb_per_m[4],
            result.conductor_e0_v_per_m[0],
        ],
        &[13.0 / 29.0, 24.0 / 29.0],
        1e-12,
        1e-12,
    );
}

#[test]
fn motor_thermal_twin_closes_volume_sink_budget_with_anisotropy() {
    let mesh = motor_patch().mesh;
    // Uniform heating and a distributed shaft sink yield uniform T,
    // independent of anisotropic conduction, with Q = G (T - T_sink).
    let problem = motor::ThermalProblem {
        k_tangential_w_per_mk: vec![20.0; 4],
        k_radial_w_per_mk: Some(vec![2.0; 4]),
        heat_source_w_per_m3: vec![1000.0; 4],
        drop_markers: Vec::new(),
        element_keep: Vec::new(),
        surfaces: Vec::new(),
        volume_sinks: vec![motor::VolumeSink {
            name: "shaft".into(),
            markers: vec![1],
            g_w_per_k: 10.0,
            t_sink_c: 20.0,
            symmetry_mult: 1.0,
        }],
        stack_length_m: 0.1,
    };
    let result = motor::solve_steady_thermal(&mesh, &problem).unwrap();
    let mut actual = result.temperature_c;
    actual.extend([
        result.heat_generated_w,
        result.sinks[0].heat_removed_w,
        result.heat_residual_w,
    ]);
    compare(
        "motor_thermal",
        &actual,
        &[30.0, 30.0, 30.0, 30.0, 30.0, 100.0, 100.0, 0.0],
        1e-10,
        1e-8,
    );
}

#[test]
fn rotor_thermal_expansion_has_zero_stress() {
    let mesh = motor_patch().mesh;
    let problem = motor::RotorStressProblem {
        materials: BTreeMap::from([(
            1,
            motor::MechMaterial::Isotropic {
                youngs_modulus_pa: 200e9,
                poisson_ratio: 0.3,
                density_kg_per_m3: 7800.0,
                thermal_expansion_per_k: 12e-6,
                yield_pa: 250e6,
            },
        )]),
        drop_markers: Vec::new(),
        delta_t_k: vec![50.0; 4],
    };
    let result = motor::RotorStressSolver::new(&mesh, &problem)
        .unwrap()
        .solve(0.0)
        .unwrap();
    // Rigid-body constraints affect translation, so compare displacement differences.
    let dx = result.displacement_m[1][0] - result.displacement_m[0][0];
    let dy = result.displacement_m[3][1] - result.displacement_m[0][1];
    let max_stress = result.von_mises_pa.iter().copied().fold(0.0, f64::max);
    compare(
        "rotor_expansion",
        &[dx, dy, max_stress],
        &[0.0006, 0.0006, 0.0],
        1e-10,
        1e-6,
    );
}

#[test]
fn motor_torque_matches_period_integrated_electrical_work() {
    let n = 32;
    let mut psi = [Vec::new(), Vec::new(), Vec::new()];
    let mut current = psi.clone();
    let angles: Vec<_> = (0..n)
        .map(|k| 2.0 * PI * k as f64 / (n as f64 * 2.0))
        .collect();
    for &angle in &angles {
        for phase in 0..3 {
            let theta = 2.0 * angle - 2.0 * PI * phase as f64 / 3.0;
            psi[phase].push(0.1 * theta.cos());
            current[phase].push(-4.0 * theta.sin());
        }
    }
    let psi_refs = psi.each_ref().map(Vec::as_slice);
    let current_refs = current.each_ref().map(Vec::as_slice);
    let work = motor::terminal_work_mean_nm(&psi_refs, &current_refs, &angles, 2, 1.0).unwrap();
    let polygon = motor::flux_linkage_mean_torque_nm(&psi_refs, &current_refs, 2).unwrap();
    compare(
        "motor_torque",
        &[work, polygon],
        &[
            1.2,
            1.2 * (2.0 * PI / n as f64).sin() / (2.0 * PI / n as f64),
        ],
        1e-11,
        1e-12,
    );
}

#[test]
fn motor_harmonic_loss_spectrum_preserves_peak_and_nyquist_amplitudes() {
    let history: Vec<_> = (0..16)
        .map(|k| {
            let t = 2.0 * PI * k as f64 / 16.0;
            3.0 + 2.0 * t.cos() + 0.5 * (3.0 * t).sin() + 0.25 * (8.0 * t).cos()
        })
        .collect();
    let (amplitudes, frequencies) = motor::harmonic_amplitudes(&history, 16, 1, 50.0, 1.0);
    let mut actual = amplitudes;
    actual.extend(frequencies);
    compare(
        "motor_harmonics",
        &actual,
        &[
            2.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.25, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0,
            350.0, 400.0,
        ],
        1e-12,
        1e-12,
    );
}

#[test]
fn motor_demagnetization_crosses_knee_and_latches_loss() {
    let mu0 = 4e-7 * PI;
    // Intrinsic J(H): constant 1 T above -1/mu0, then linear to zero.
    let curve = motor::MagnetDemagCurve::new(
        &[[-2.0 / mu0, -2.0], [-1.0 / mu0, 0.0], [0.0, 1.0]],
        1.0,
        1.0,
    )
    .unwrap();
    let reversible = curve.updated_factor([0.5, 0.0], [1.0, 0.0], 1.0);
    let deep = curve.updated_factor([-0.5, 0.0], [1.0, 0.0], 1.0);
    let recovered = curve.updated_factor([1.0, 0.0], [1.0, 0.0], deep);
    compare(
        "motor_demag",
        &[reversible, deep, recovered],
        &[1.0, 0.8, 0.8],
        1e-12,
        1e-12,
    );
}

#[test]
fn measured_iron_loss_interpolation_units_and_extrapolation() {
    let frequencies = [50.0, 100.0, 200.0];
    let curves: Vec<Vec<_>> = frequencies
        .iter()
        .map(|&f| {
            [0.2, 0.5, 1.0]
                .into_iter()
                .map(|b| (b, f * f * b * b))
                .collect()
        })
        .collect();
    let surface = motor::MeasuredLossSurface::new(
        &frequencies,
        &curves,
        2.0,
        true,
        BertottiCoefficients {
            kh: 0.0,
            kc: 2.0,
            ke: 0.0,
        },
    )
    .unwrap();
    let inside = surface.w_per_m3(0.4, 150.0);
    let outside = surface.w_per_m3(2.0, 400.0);
    compare(
        "measured_iron",
        &[inside.0, inside.1, outside.0, outside.1],
        &[7200.0, 0.0, 1280000.0, 1.0],
        1e-10,
        1e-8,
    );
}
