//! Independent analytical and optional live Wolfram checks for fluid-dynamics FEM features.
//!
//! Oracle: `wolfram/fluid_dynamics.wls` (17 cases). Set WOLFRAMSCRIPT to
//! require the live oracle; a configured engine failure is fatal. Without
//! it, these tests exercise production APIs against analytical reductions;
//! they do not claim a Wolfram execution. See wolfram/fem_extensions.md.

// Rust guideline compliant 2026-02-21

use std::{collections::BTreeMap, env, path::PathBuf, process::Command, sync::OnceLock};

use serde::Deserialize;
use sonium_fem::{
    basis::PolynomialDegree,
    mesh::generators::unit_square_triangles,
    physics::fluid::{
        ale::{QuadGrid, ale_rusanov_flux, ale_step, remap_donor, swept_gain},
        compressible_flow::{
            CompressibleBoundaryCondition, CompressibleDgConfig, CompressibleDgOperator,
            CompressibleDgState, ConservativeState, IdealGas, ViscosityModel,
        },
        stokes::{
            time_stepping::{AdaptiveStepController, BdfCoefficients},
            turbulence::{TurbulenceModel, smagorinsky_eddy_viscosity, wale_eddy_viscosity},
        },
    },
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
        for (script_name, expected_cases) in [("fluid_dynamics.wls", 17)] {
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
fn variable_bdf2_differentiates_nonuniform_quadratics() {
    // Interpolate samples at -(1+1/r), -1, 0 and differentiate at zero.
    for (index, ratio) in [0.5, 1.0, 1.5, 2.0].into_iter().enumerate() {
        let c = BdfCoefficients::bdf2_variable(ratio);
        let t = -(1.0 + 1.0 / ratio);
        let derivative = c.a0 * 3.0 + c.a1 * 3.0 + c.a2 * (3.0 + 2.0 * t + 2.0 * t * t);
        compare(
            &format!("bdf2_{index}"),
            &[c.a0, c.a1, c.a2, derivative],
            &[
                (1.0 + 2.0 * ratio) / (1.0 + ratio),
                -(1.0 + ratio),
                ratio * ratio / (1.0 + ratio),
                2.0,
            ],
            1e-12,
            1e-12,
        );
    }
}

#[test]
fn adaptive_cfl_controller_limits_growth_and_shrinks_immediately() {
    let mut control = AdaptiveStepController::new(0.01, 0.5, 0.001, 0.1, 1.5);
    let actual = [0.0, 1.0, 100.0, 0.0].map(|speed| control.dt_for_speed(speed, 0.1));
    compare(
        "adaptive_cfl",
        &actual,
        &[0.015, 0.0225, 0.001, 0.0015],
        1e-12,
        1e-14,
    );
}

#[test]
fn sst_algebraic_clamp_and_newton_tangent() {
    let model = TurbulenceModel::KOmegaSstAlgebraic {
        c1: 0.1,
        characteristic_length_m: 0.05,
        nu_t_max_ratio: 1000.0,
    };
    let mut actual = Vec::new();
    for speed in [0.0, 0.5, 50.0] {
        let (mu, tangent) = model.effective_mu_and_speed_derivative(1.8e-5, 1.2, speed);
        actual.extend([mu, tangent]);
    }
    compare(
        "sst",
        &actual,
        &[1.8e-5, 0.0, 0.003018, 0.006, 0.018018, 0.0],
        1e-12,
        1e-14,
    );
}

#[test]
fn les_closures_match_tensor_invariants() {
    let mixed = [[0.0, 10.0, 0.0], [5.0, 0.0, 0.0], [0.0; 3]];
    let sd: f64 = 5000.0 / 3.0;
    let wale = 1e-4 * sd.powf(1.5) / (112.5_f64.powf(2.5) + sd.powf(1.25));
    compare(
        "les",
        &[
            smagorinsky_eddy_viscosity(0.1, 0.02, 50.0),
            wale_eddy_viscosity(0.5, 0.02, mixed),
            wale_eddy_viscosity(0.5, 0.02, [[0.0, 10.0, 0.0], [0.0; 3], [0.0; 3]]),
        ],
        &[2e-4, wale, 0.0],
        1e-12,
        1e-15,
    );
}

#[test]
fn compressible_transport_uses_sutherland_and_prandtl() {
    for (index, t) in [200.0, 273.15, 500.0].into_iter().enumerate() {
        let mu = 1.716e-5 * (t / 273.15_f64).powf(1.5) * 383.55 / (t + 110.4);
        compare(
            &format!("transport_{index}"),
            &[
                ViscosityModel::AIR.dynamic_viscosity(t),
                ViscosityModel::AIR.thermal_conductivity(t, IdealGas::AIR, 0.72),
            ],
            &[mu, mu * 1004.675 / 0.72],
            1e-12,
            1e-14,
        );
    }
}

#[test]
fn dg_p1_p2_preserve_freestream_and_conserved_integrals() {
    let mesh = unit_square_triangles(2);
    let uniform = ConservativeState::from_primitive(1.0, [2.0, 0.0, 0.0], 1.0, IdealGas::AIR);
    for (index, degree) in [PolynomialDegree::P1, PolynomialDegree::P2]
        .into_iter()
        .enumerate()
    {
        let config = CompressibleDgConfig {
            degree,
            boundaries: (1..=4)
                .map(|m| (m, CompressibleBoundaryCondition::FarField(uniform)))
                .collect(),
            ..Default::default()
        };
        let op = CompressibleDgOperator::new(&mesh, config).unwrap();
        let state = CompressibleDgState::from_function_degree(&mesh, degree, |_| uniform).unwrap();
        let rhs = op.spatial_operator(&state).unwrap();
        let max_rhs = rhs
            .iter()
            .flat_map(|u| {
                [
                    u.density,
                    u.momentum[0],
                    u.momentum[1],
                    u.momentum[2],
                    u.total_energy,
                ]
            })
            .fold(0.0_f64, |a, b| a.max(b.abs()));
        let mut actual = op.conserved_totals(&state).to_vec();
        actual.push(max_rhs);
        compare(
            &format!("dg_{index}"),
            &actual,
            &[1.0, 2.0, 0.0, 0.0, 4.5, 0.0],
            1e-11,
            1e-10,
        );
    }
}

#[test]
fn ale_flux_subtracts_mesh_transport() {
    let u = ConservativeState::from_primitive(2.0, [3.0, 0.0, 0.0], 5.0, IdealGas::AIR);
    compare(
        "ale_flux",
        &ale_rusanov_flux(u, u, IdealGas::AIR, [1.0, 0.0, 0.0], 1.0),
        &[4.0, 17.0, 0.0, 0.0, 58.0],
        1e-12,
        1e-12,
    );
}

#[test]
fn ale_geometric_conservation_and_donor_remap() {
    let old = QuadGrid::rectangle(2, 2, 0.0, 1.0, 0.0, 1.0).unwrap();
    let mut new = old.clone();
    new.set_node(1, 1, [0.6, 0.55]);
    let uniform = ConservativeState::from_primitive(1.0, [0.0; 3], 1.0, IdealGas::AIR);
    let states = vec![uniform; 4];
    for (index, result) in [
        ale_step(&old, &new, &states, IdealGas::AIR, 0.01).unwrap(),
        remap_donor(&old, &new, &states).unwrap(),
    ]
    .into_iter()
    .enumerate()
    {
        let mut actual = Vec::new();
        for u in result {
            actual.extend([u.density, u.total_energy]);
        }
        compare(
            &format!("ale_gcl_{index}"),
            &actual,
            &[1.0, 2.5, 1.0, 2.5, 1.0, 2.5, 1.0, 2.5],
            1e-12,
            1e-12,
        );
    }
    compare(
        "ale_sweep",
        &[swept_gain([0.0, 0.0], [1.0, 0.0], [0.0, -0.2], [1.0, -0.2])],
        &[0.2],
        1e-12,
        1e-14,
    );
}

#[test]
fn fsi_mortar_integrates_trace_mass_and_preserves_virtual_work() {
    use sonium_fem::physics::coupled::fsi::{
        FsiMortarConfig, FsiMortarOperators, FsiMortarSurface,
    };
    let surface = FsiMortarSurface::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![[0, 1, 2]],
        vec![0, 1, 2],
    )
    .unwrap();
    let op = FsiMortarOperators::build(&surface, &surface, FsiMortarConfig::default()).unwrap();
    let fluid = vec![1.0; 9];
    let solid = vec![0.0; 9];
    let residual = op.constraint_residual(&fluid, &solid);
    let forces = op.multiplier_forces(&[2.0; 9]);
    let mut actual = residual;
    actual.extend([
        forces.fluid_forces.iter().sum(),
        forces.solid_forces.iter().sum(),
        forces.virtual_work(&fluid, &solid),
    ]);
    let mut expected = vec![1.0 / 6.0; 9];
    expected.extend([3.0, -3.0, 3.0]);
    compare("fsi_mortar", &actual, &expected, 1e-10, 1e-12);
}
