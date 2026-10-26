//! Independent analytical and optional live Wolfram checks for solid-mechanics FEM features.
//!
//! Oracle: `wolfram/solid_mechanics.wls` (18 cases). Set WOLFRAMSCRIPT to
//! require the live oracle; a configured engine failure is fatal. Without
//! it, these tests exercise production APIs against analytical reductions;
//! they do not claim a Wolfram execution. See wolfram/fem_extensions.md.

// Rust guideline compliant 2026-02-21

use std::{
    collections::BTreeMap, env, f64::consts::PI, path::PathBuf, process::Command, sync::OnceLock,
};

use serde::Deserialize;
use sonium_fem::physics::solid::{
    elasticity::viscoelastic_freq::{
        ComplexModulusModel, ConstantLossModulus, ModulusPoint, PronyBranch, PronyComplexModulus,
        TabulatedComplexModulus,
    },
    joints::type8_bilinear_force,
    nonlinear_solid::eas_linear_stiffness,
    plasticity::{
        foam_plas33::{FoamPlas33, FoamPlasIncrement, FoamPlasState},
        funct::Funct1D,
        samp76_quadratic::Samp76Quadratic,
    },
    shell::ShellSection,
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
        for (script_name, expected_cases) in [("solid_mechanics.wls", 18)] {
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
fn coupled_native_plasticity_accumulates_damage_and_erodes() {
    use sonium_fem::physics::solid::{
        fracture::{
            coupled::{CoupledPoint, JohnsonCookCriterion, SolveOptions},
            ductile::JohnsonCookDamage,
        },
        plasticity::crash::{JohnsonCookMaterial, JohnsonCookState},
    };
    // Constant fracture strain isolates native history transfer and erosion.
    let criterion = JohnsonCookCriterion::room_temperature(JohnsonCookDamage::new(
        0.01, 0.0, 0.0, 0.0, 0.0, 1.0,
    ));
    let mut point = CoupledPoint::new(
        JohnsonCookMaterial::c4340_steel(),
        JohnsonCookState::new(293.0),
        criterion,
    );
    let mut last_ep = 0.0;
    let mut count = 0;
    while !point.eroded && count < 100 {
        let step = point.step(
            &[0.0, 0.0, 0.0, 0.004, 0.0, 0.0],
            0.001,
            &SolveOptions::solid(),
        );
        compare(
            "damage_history",
            &[step.damage - 100.0 * point.ep, step.triaxiality],
            &[0.0, 0.0],
            1e-10,
            1e-10,
        );
        if !point.eroded {
            last_ep = point.ep;
        }
        count += 1;
    }
    assert!(
        point.eroded && last_ep < 0.01 && point.ep >= 0.01,
        "erosion must bracket fracture strain"
    );
    let frozen = point.step(
        &[0.0, 0.0, 0.0, 0.004, 0.0, 0.0],
        0.001,
        &SolveOptions::solid(),
    );
    compare("damage_frozen", &frozen.stress, &[0.0; 6], 0.0, 1e-12);
}

#[test]
fn prony_modulus_matches_fourier_transform_of_relaxation() {
    let model = PronyComplexModulus::new(
        2e6,
        vec![PronyBranch {
            modulus_pa: 6e6,
            relaxation_time_s: 0.01,
        }],
        0.3,
    )
    .unwrap();
    assert!(model.complex_youngs_modulus_pa(0.0).is_err());
    for (index, omega_tau) in [0.01, 0.1, 1.0, 10.0].into_iter().enumerate() {
        let e = model
            .complex_youngs_modulus_pa(omega_tau / (2.0 * PI * 0.01))
            .unwrap();
        let denominator = 1.0 + omega_tau * omega_tau;
        compare(
            &format!("prony_{index}"),
            &[e.re, e.im],
            &[
                2e6 + 6e6 * omega_tau * omega_tau / denominator,
                6e6 * omega_tau / denominator,
            ],
            1e-12,
            1e-8,
        );
    }
}

#[test]
fn constant_and_tabulated_complex_moduli() {
    let constant = ConstantLossModulus::new(2e6, 0.2, 0.3).unwrap();
    let table = TabulatedComplexModulus::new(
        vec![
            ModulusPoint {
                frequency_hz: 10.0,
                storage_pa: 2e6,
                loss_pa: 1e5,
            },
            ModulusPoint {
                frequency_hz: 1000.0,
                storage_pa: 8e6,
                loss_pa: 3e5,
            },
        ],
        0.3,
    )
    .unwrap();
    let a = constant.complex_youngs_modulus_pa(100.0).unwrap();
    let b = table.complex_youngs_modulus_pa(100.0).unwrap();
    compare(
        "complex_moduli",
        &[a.re, a.im, b.re, b.im],
        &[2e6, 4e5, 4e6, 2e5],
        1e-12,
        1e-8,
    );
    assert!(table.complex_youngs_modulus_pa(1.0).is_err());
}

#[test]
fn foam33_compression_cap_and_trapped_air() {
    let law = FoamPlas33::new(350e6, -177000.0, 677000.0, -3.34, 1e5, 0.1, 0.0).unwrap();
    let (air, cap) = law.pressure_and_cap(0.9).unwrap();
    let mut state = FoamPlasState::default();
    let out = law
        .step(
            &mut state,
            &FoamPlasIncrement {
                strain: [-0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
                volume_ratio: 0.9,
            },
        )
        .unwrap();
    compare(
        "foam33",
        &[air, cap, out.stress[0], out.stress[1], out.stress[2]],
        &[12500.0, 726118.0, -738618.0, 0.0, 0.0],
        1e-12,
        1e-8,
    );
    assert!(out.yielding);
}

#[test]
fn samp76_pressure_sensitive_quadratic_surface() {
    let law = Samp76Quadratic::new(
        350e6,
        0.0,
        5e5,
        9e5,
        4.2e5,
        Funct1D::new(vec![0.0, 0.5], vec![1.0, 11.0]).unwrap(),
    )
    .unwrap();
    let pressures = [-5e5 / 3.0, 0.0, 3e5];
    let actual: Vec<_> = pressures
        .iter()
        .map(|&p| law.yield_squared(p, 0.0).unwrap())
        .collect();
    compare("samp76", &actual, &[2.5e11, 5.292e11, 8.1e11], 1e-12, 1e-3);
}

#[test]
fn shell_section_integrates_membrane_bending_shear_and_rotary_inertia() {
    let section = ShellSection::new(210e9, 0.3, 0.002, 7800.0);
    compare(
        "shell_section",
        &[
            section.membrane_stiffness(),
            section.bending_stiffness(),
            section.transverse_shear_stiffness(),
            section.mass_per_area(),
            section.rotary_inertia_per_area(),
        ],
        &[
            210e9 * 0.002 / 0.91,
            210e9 * 0.002_f64.powi(3) / (12.0 * 0.91),
            (5.0 / 6.0) * 210e9 / 2.6 * 0.002,
            15.6,
            7800.0 * 0.002_f64.powi(3) / 12.0,
        ],
        1e-12,
        1e-12,
    );
}

#[test]
fn type8_joint_crosses_both_bilinear_knees() {
    let actual =
        [-0.03, -0.01, 0.0, 0.01, 0.03].map(|d| type8_bilinear_force(d, 1000.0, 100.0, 0.01));
    compare(
        "joint_type8",
        &actual,
        &[-12.0, -10.0, 0.0, 10.0, 12.0],
        1e-12,
        1e-12,
    );
}

#[test]
fn eas_hex_affine_patch_energy_and_rigid_translation() {
    let coords = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let k = eas_linear_stiffness(2.0, 3.0, &coords);
    let u: Vec<_> = coords
        .iter()
        .flat_map(|p| [0.01 * p[0], -0.02 * p[1], 0.03 * p[2]])
        .collect();
    let energy: f64 = (0..24)
        .map(|i| {
            (0..24)
                .map(|j| 0.5 * u[i] * k[i * 24 + j] * u[j])
                .sum::<f64>()
        })
        .sum();
    let translation = (0..24)
        .map(|i| (0..8).map(|j| k[i * 24 + 3 * j]).sum::<f64>().abs())
        .fold(0.0, f64::max);
    compare(
        "eas_hex",
        &[energy, translation],
        &[0.0046, 0.0],
        1e-10,
        1e-12,
    );
}

#[test]
fn full_gauss_and_reduced_hex_plasticity_match_affine_tractions() {
    use sonium_fem::physics::solid::{
        nonlinear_solid::{
            hex_gauss_plastic_forces, hex_plastic_forces_objective, HexExplicitGeom,
            HexExplicitParams, HexExplicitState, HexGaussPlasticGeom, HexGaussPlasticState,
            HexMesh,
        },
        plasticity::law_metals::{Law36, Law36State, RateCurve},
    };
    let material = Law36::new(
        200e9,
        0.3,
        vec![RateCurve::new(0.0, vec![0.0, 1.0], vec![1e20, 1e20], 1.0).unwrap()],
        0.0,
        f64::INFINITY,
        f64::INFINITY,
        f64::INFINITY,
        f64::INFINITY,
    );
    let coords = HexMesh::unit_cube(1.0).element_coords(0);
    let velocity =
        std::array::from_fn(|i| coords[i / 3][i % 3] * 0.001 * if i % 3 == 0 { 1.0 } else { -0.3 });
    let params = HexExplicitParams::new(7800.0, 5000.0);
    let gauss = hex_gauss_plastic_forces(
        &HexGaussPlasticGeom::new(coords).unwrap(),
        &mut HexGaussPlasticState::new(Law36State::new()),
        &material,
        &velocity,
        0.001,
        &params,
    )
    .unwrap();
    let reduced = hex_plastic_forces_objective(
        &HexExplicitGeom::new(coords).unwrap(),
        &mut HexExplicitState::new(Law36State::new()),
        &material,
        &velocity,
        0.001,
        &params,
    )
    .unwrap();
    for (index, out) in [gauss, reduced].into_iter().enumerate() {
        let mut actual = out.base.stress.to_vec();
        actual.extend((0..8).map(|node| out.base.forces[3 * node]));
        let mut expected = vec![200000.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        expected.extend(coords.iter().map(|p| (p[0] - 0.5) * 100000.0));
        compare(
            &format!("hex_plastic_{index}"),
            &actual,
            &expected,
            1e-10,
            1e-6,
        );
    }
}

#[test]
fn foam_corotation_recovers_polar_factors_and_rotates_tensor_history() {
    use sonium_fem::physics::solid::plasticity::foam_explicit::{
        polar_decomposition, rotate_voigt6,
    };
    let f = [[0.0, -3.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 4.0]];
    let (r, u) = polar_decomposition(&f);
    let mut actual: Vec<_> = r.into_iter().flatten().collect();
    actual.extend(u.into_iter().flatten());
    actual.extend(rotate_voigt6(&r, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
    compare(
        "foam_rotation",
        &actual,
        &[
            0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0,
            4.0, 2.0, 1.0, 3.0, -4.0, 6.0, -5.0,
        ],
        1e-12,
        1e-12,
    );
}

#[test]
fn explicit_shell_lumped_mass_rotary_inertia_and_free_acceleration() {
    use sonium_fem::{
        mesh::Point,
        physics::solid::shell::{
            explicit::{ShellExplicitModel, ShellExplicitState},
            ShellElement,
        },
    };
    let section = ShellSection::new(210e9, 0.3, 0.002, 7800.0);
    let element = ShellElement::from_points(
        [0, 1, 2],
        &Point::new_2d(0.0, 0.0),
        &Point::new_2d(1.0, 0.0),
        &Point::new_2d(0.0, 1.0),
        section,
    );
    let mut model = ShellExplicitModel::elastic(vec![element], 18).unwrap();
    let mut state = ShellExplicitState::new(18);
    let mut forces = vec![0.0; 18];
    for node in 0..3 {
        forces[6 * node] = 5.2;
    }
    let mut actual = vec![model.masses()[0], model.masses()[3]];
    model.step(&mut state, &forces, 0.001).unwrap();
    actual.extend([state.v[0], state.u[0]]);
    compare(
        "shell_explicit",
        &actual,
        &[2.6, 2.6 * 0.002_f64.powi(2) / 12.0, 0.002, 0.000002],
        1e-12,
        1e-14,
    );
}

#[test]
fn corotational_quad_shell_has_affine_energy_and_small_rotation_objectivity() {
    use sonium_fem::{
        mesh::{Mesh, Point},
        physics::solid::shell::{CorotationalQuadShellForm, QuadShellElement},
    };
    let mut mesh = Mesh::new(2);
    for [x, y] in [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]] {
        mesh.add_node(Point::new_2d(x, y));
    }
    let element = QuadShellElement::from_mesh(
        [0, 1, 2, 3],
        &mesh,
        ShellSection::new(2e6, 0.3, 0.01, 1000.0),
    );
    let form = CorotationalQuadShellForm::new(vec![element], 24);
    let mut affine = vec![0.0; 24];
    let mut rigid = vec![0.0; 24];
    // Rotational DOFs use a small-rotation vector; finite-angle objectivity
    // is outside this formulation's contract.
    let angle = 1e-4_f64;
    let (sine, cosine) = angle.sin_cos();
    for (node, p) in mesh.nodes.iter().enumerate() {
        affine[6 * node] = 0.001 * p.x;
        rigid[6 * node] = cosine * p.x - sine * p.y - p.x;
        rigid[6 * node + 1] = sine * p.x + cosine * p.y - p.y;
        rigid[6 * node + 5] = angle;
    }
    compare(
        "quad_shell",
        &[
            form.element_strain_energy(0, &affine),
            form.element_strain_energy(0, &rigid),
        ],
        &[0.5 * 2e6 * 0.01 * 1e-6 / 0.91, 0.0],
        1e-9,
        1e-10,
    );
}

#[test]
fn explicit_rigid_contact_penalty_respects_gap_and_force_direction() {
    use sonium_fem::physics::solid::contact::explicit::{rigid_wall_contact, RigidWall};
    let wall = RigidWall::new([0.0; 3], [0.0, 0.0, 2.0], 1000.0);
    let coords = [0.0, 0.0, -0.01, 0.0, 0.0, 0.01];
    let mut forces = [0.0; 6];
    let pairs = rigid_wall_contact(&wall, &[0, 1], &coords, &[0.0; 6], &mut forces);
    assert_eq!(pairs.len(), 1);
    compare(
        "rigid_contact",
        &forces,
        &[0.0, 0.0, 10.0, 0.0, 0.0, 0.0],
        1e-12,
        1e-12,
    );
}
