//! Original-source controls for independent analytic LAW58 point mechanics.

// Rust guideline compliant 2026-10-09

use serde_json::Value;
use sonium_fem::physics::solid::plasticity::fabric58::{
    ExplicitFabric58, Fabric58Card, Fabric58State, Fabric58Step,
};
use sonium_fem::physics::solid::shell::fabric58_geometry::{
    Fabric58Axes, Fabric58QuadInput, Fabric58QuadReference, Fabric58TriInput, Fabric58TriReference,
};
use sonium_fem::physics::solid::shell::fabric58_point::{
    Fabric58Directions, Fabric58PreloadPoint, Fabric58ShellPoint, Fabric58ShellStep,
};

fn original_card() -> Fabric58Card {
    Fabric58Card {
        young: [0.38; 2],
        softening: [0.; 2],
        flex: 0.01,
        shear: [0.095, 0.190],
        locking_angle: 45.,
        damping: 0.05,
        yarn_count: [1; 2],
        crimp: [0.1; 2],
        minimum_area: 0.,
        zero_stress: 1.,
    }
}

fn array<const N: usize>(value: &Value) -> [f64; N] {
    assert_eq!(value.as_array().unwrap().len(), N);
    std::array::from_fn(|d| value[d].as_f64().unwrap())
}

fn close(actual: f64, expected: f64, context: &str) {
    assert!(
        actual.is_finite() && expected.is_finite(),
        "nonfinite {context}"
    );
    assert!(
        (actual - expected).abs() <= 1e-14 + 1e-12 * expected.abs().max(actual.abs()),
        "{context}: native={actual:.17e}, original={expected:.17e}"
    );
}

fn variables(s: &Fabric58State) -> [f64; 40] {
    let mut v = [0.; 40];
    v[..2].copy_from_slice(&s.yarn_stress);
    v[2] = s.shear_stress;
    v[3..5].copy_from_slice(&s.strain);
    v[5] = s.shear_tangent;
    v[6..8].copy_from_slice(&s.crimp);
    v[9] = s.initial_shear_stress;
    v[10..13].copy_from_slice(&s.reference_stress);
    v[13] = s.characteristic_length;
    v[14..16].copy_from_slice(&s.yarn_length);
    v[39] = s.warp;
    v
}

fn initial_state(v: [f64; 40], stress: [f64; 5]) -> Fabric58State {
    Fabric58State {
        stress,
        yarn_stress: [v[0], v[1]],
        shear_stress: v[2],
        strain: [v[3], v[4]],
        shear_tangent: v[5],
        crimp: [v[6], v[7]],
        initial_shear_stress: v[9],
        reference_stress: [v[10], v[11], v[12]],
        characteristic_length: v[13],
        yarn_length: [v[14], v[15]],
        warp: v[39],
    }
}

#[test]
fn every_actual_engine_point_matches_through_zero_step_and_startup_history() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/fabric58_runtime_source.json")).unwrap();
    assert_eq!(
        fixture["commit"],
        "33e685176cccf0c539a3ce07aa2096985a284e2a"
    );
    assert_eq!(fixture["qualified"], false);
    let controls = fixture["controls"].as_array().unwrap();
    assert_eq!(controls.len(), 612);
    let material = ExplicitFabric58::new(original_card()).unwrap();
    let mut points = 0;
    let mut zero_steps = 0;
    for c in controls {
        assert_eq!(array::<4>(&c["integer_parameters"]), [0., 0., 1., 1.]);
        let mut state = initial_state(array(&c["initial_state"]), array(&c["initial_stress"]));
        let element = c["element"].as_u64().unwrap();
        for s in c["steps"].as_array().unwrap() {
            // Only the shell caller's evolving warp factor is supplied between
            // native updates. Every other material history advances natively.
            state.warp = s["warp"].as_f64().unwrap();
            let strain = array::<5>(&s["shell_strain"]);
            let dt = s["dt"].as_f64().unwrap();
            let response = material
                .update(
                    &mut state,
                    Fabric58Step {
                        increment: array(&s["increment"]),
                        shell_strain: [strain[0], strain[1]],
                        time: s["time"].as_f64().unwrap(),
                        reference_start: 0.,
                        dt,
                        density: s["density"].as_f64().unwrap(),
                        area: s["area"].as_f64().unwrap(),
                        layer_thickness: s["layer_thickness"].as_f64().unwrap(),
                        characteristic_length: s["characteristic_length"].as_f64().unwrap(),
                        shear_factor: s["shear_factor"].as_f64().unwrap(),
                        single_point: true,
                    },
                )
                .unwrap();
            let context = format!("element{element}/cycle{}", s["cycle"]);
            for (field, actual, expected) in [
                ("elastic", response.stress, array::<5>(&s["stress"])),
                (
                    "viscous",
                    response.viscous_stress,
                    array::<5>(&s["viscous_stress"]),
                ),
            ] {
                for d in 0..5 {
                    close(actual[d], expected[d], &format!("{context}/{field}/{d}"));
                }
            }
            assert_eq!(
                response.sound_speed,
                s["sound_speed"].as_f64().unwrap(),
                "{context}/sound",
            );
            close(
                response.maximum_viscosity,
                s["maximum_viscosity"].as_f64().unwrap(),
                &format!("{context}/viscosity"),
            );
            for (d, (a, b)) in variables(&state)
                .into_iter()
                .zip(array::<40>(&s["state"]))
                .enumerate()
            {
                close(a, b, &format!("{context}/state/{d}"));
            }
            if dt == 0. {
                zero_steps += 1;
            }
            points += 1;
        }
    }
    assert_eq!(points, 3672);
    assert_eq!(zero_steps, 612);
}

#[test]
fn original_constitutive_histories_match_every_state_and_response_component() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/fabric58_point_source.json")).unwrap();
    assert_eq!(
        fixture["commit"],
        "33e685176cccf0c539a3ce07aa2096985a284e2a"
    );
    assert_eq!(fixture["qualified"], false);
    let controls = fixture["controls"].as_array().unwrap();
    assert_eq!(controls.len(), 162);
    let mut points = 0;
    for (case, c) in controls.iter().enumerate() {
        let p = array::<16>(&c["parameters"]);
        let card = Fabric58Card {
            young: [p[0], p[1]],
            softening: [p[2], p[3]],
            flex: p[4],
            shear: [p[5], p[6]],
            locking_angle: p[7],
            damping: p[8],
            yarn_count: [p[10] as u32, p[11] as u32],
            crimp: [p[12], p[13]],
            minimum_area: p[14],
            zero_stress: p[15],
        };
        assert_eq!(
            p[9], 0.,
            "controls require the original zero shear friction"
        );
        let material = ExplicitFabric58::new(card).unwrap();
        let mut state = material
            .initialize(
                c["initial_shear_tangent"].as_f64().unwrap(),
                c["characteristic_length"].as_f64().unwrap(),
            )
            .unwrap();
        state.warp = c["warp"].as_f64().unwrap();
        for (epoch, step) in c["steps"].as_array().unwrap().iter().enumerate() {
            let strain = array::<5>(&step["strain"]);
            let response = material
                .update(
                    &mut state,
                    Fabric58Step {
                        increment: array(&step["increment"]),
                        shell_strain: [strain[0], strain[1]],
                        time: step["time"].as_f64().unwrap(),
                        reference_start: 0.,
                        dt: step["dt"].as_f64().unwrap(),
                        density: c["density"].as_f64().unwrap(),
                        area: c["area"].as_f64().unwrap(),
                        layer_thickness: c["thickness"].as_f64().unwrap(),
                        characteristic_length: c["characteristic_length"].as_f64().unwrap(),
                        shear_factor: 5. / 6.,
                        single_point: c["integration_points"] == 1,
                    },
                )
                .unwrap();
            let label = format!("case{case}/epoch{epoch}");
            for (field, actual, expected) in [
                ("stress", response.stress, array::<5>(&step["stress"])),
                (
                    "viscous",
                    response.viscous_stress,
                    array::<5>(&step["viscous_stress"]),
                ),
            ] {
                for d in 0..5 {
                    close(actual[d], expected[d], &format!("{label}/{field}/{d}"));
                }
            }
            close(
                response.sound_speed,
                step["sound_speed"].as_f64().unwrap(),
                &format!("{label}/sound"),
            );
            close(
                response.maximum_viscosity,
                step["maximum_viscosity"].as_f64().unwrap(),
                &format!("{label}/viscosity"),
            );
            close(
                state.shear_tangent,
                step["shear_tangent"].as_f64().unwrap(),
                &format!("{label}/angle"),
            );
            let expected = array::<40>(&step["state"]);
            for (d, v) in variables(&state).iter().enumerate() {
                close(*v, expected[d], &format!("{label}/state/{d}"));
            }
            points += 1;
        }
    }
    assert_eq!(points, 1296);
}

fn step() -> Fabric58Step {
    Fabric58Step {
        increment: [0.; 5],
        shell_strain: [0.; 2],
        time: 0.01,
        reference_start: 0.,
        dt: 0.01,
        density: 8e-7,
        area: 25.,
        layer_thickness: 0.3,
        characteristic_length: 5.,
        shear_factor: 5. / 6.,
        single_point: true,
    }
}

#[test]
fn equal_biaxial_tension_keeps_the_coupled_crimp_symmetric() {
    let material = ExplicitFabric58::new(Fabric58Card {
        zero_stress: 0.,
        ..original_card()
    })
    .unwrap();
    let mut state = material.initialize(0., 5.).unwrap();
    let eps: f64 = 0.02;
    let response = material
        .update(
            &mut state,
            Fabric58Step {
                increment: [eps, eps, 0., 0., 0.],
                shell_strain: [eps; 2],
                ..step()
            },
        )
        .unwrap();
    let fiber_length = (eps.exp().powi(2) + 1.1_f64.powi(2) - 1.).sqrt();
    let expected = 0.38 * (fiber_length - 1.1) / fiber_length;
    close(response.stress[0], expected, "analytic biaxial tension");
    close(response.stress[1], expected, "analytic biaxial tension");
    assert_eq!(state.crimp, [0.; 2]);
}

#[test]
fn stretching_one_yarn_loads_the_other_through_coupled_crimp() {
    let material = ExplicitFabric58::new(Fabric58Card {
        zero_stress: 0.,
        ..original_card()
    })
    .unwrap();
    let mut state = material.initialize(0., 5.).unwrap();
    let response = material
        .update(
            &mut state,
            Fabric58Step {
                increment: [0.03, 0., 0., 0., 0.],
                shell_strain: [0.03, 0.],
                ..step()
            },
        )
        .unwrap();
    assert!(response.stress[0] > 0.);
    assert!(
        response.stress[1] > 0.,
        "fixed-length weft carries crimp-coupled tension"
    );
    assert!(state.crimp[0] < 0.);
    assert_eq!(state.crimp[0], -state.crimp[1]);
}

#[test]
fn invalid_update_preserves_the_complete_committed_state() {
    let material = ExplicitFabric58::new(original_card()).unwrap();
    let initial = material.initialize(0.2, 5.).unwrap();
    for invalid in [
        Fabric58Step {
            dt: -0.01,
            ..step()
        },
        Fabric58Step {
            increment: [1000., 1000., 0., 0., 0.],
            ..step()
        },
        Fabric58Step {
            area: f64::NAN,
            ..step()
        },
    ] {
        let mut state = initial;
        assert!(material.update(&mut state, invalid).is_err());
        assert_eq!(state, initial);
    }
}

#[test]
fn invalid_materials_and_initial_geometry_are_rejected() {
    for card in [
        Fabric58Card {
            flex: 0.,
            ..original_card()
        },
        Fabric58Card {
            locking_angle: 90.,
            ..original_card()
        },
        Fabric58Card {
            yarn_count: [0, 1],
            ..original_card()
        },
        Fabric58Card {
            crimp: [f64::NAN, 0.1],
            ..original_card()
        },
    ] {
        assert!(ExplicitFabric58::new(card).is_err());
    }
    let material = ExplicitFabric58::new(original_card()).unwrap();
    assert!(material.initialize(f64::NAN, 5.).is_err());
    assert!(material.initialize(0., 0.).is_err());
}

#[test]
fn original_reference_preload_matches_state_shell_forces_and_reported_work() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/fabric58_preload_source.json")).unwrap();
    assert_eq!(
        fixture["commit"],
        "33e685176cccf0c539a3ce07aa2096985a284e2a"
    );
    assert_eq!(fixture["full_case_qualified"], false);
    let controls = fixture["controls"].as_array().unwrap();
    assert_eq!(controls.len(), 18);
    let mut updates = 0;
    for (case, c) in controls.iter().enumerate() {
        let p = array::<16>(&c["parameters"]);
        let material = ExplicitFabric58::new(Fabric58Card {
            young: [p[0], p[1]],
            softening: [p[2], p[3]],
            flex: p[4],
            shear: [p[5], p[6]],
            locking_angle: p[7],
            damping: p[8],
            yarn_count: [p[10] as u32, p[11] as u32],
            crimp: [p[12], p[13]],
            minimum_area: p[14],
            zero_stress: p[15],
        })
        .unwrap();
        let state = material
            .initialize(c["initial_shear_tangent"].as_f64().unwrap(), 5.)
            .unwrap();
        let mut point = Fabric58PreloadPoint::new(material, state);
        let thickness = c["thickness"].as_f64().unwrap();
        for (epoch, s) in c["steps"].as_array().unwrap().iter().enumerate() {
            let directions =
                Fabric58Directions::new([array(&s["directions"][0]), array(&s["directions"][1])])
                    .unwrap();
            let response = point
                .update(
                    directions,
                    array(&s["increment"]),
                    array(&s["total_strain"]),
                    s["area"].as_f64().unwrap(),
                    thickness,
                )
                .unwrap();
            let label = format!("reference{case}/epoch{epoch}");
            let expected = array::<5>(&s["resultants"]);
            for (d, v) in response.resultants.iter().enumerate() {
                close(*v, expected[d], &format!("{label}/force/{d}"));
            }
            close(
                point.reported_work(),
                s["reported_work"][0].as_f64().unwrap(),
                &format!("{label}/work"),
            );
            close(
                thickness * point.membrane_work(),
                point.reported_work(),
                &format!("{label}/extra_thickness"),
            );
            let expected = array::<40>(&s["state"]);
            for (d, v) in variables(&point.material_state()).iter().enumerate() {
                close(*v, expected[d], &format!("{label}/state/{d}"));
            }
            updates += 1;
        }
    }
    assert_eq!(updates, 144);
}

#[test]
fn skewed_yarns_keep_their_distinct_strain_and_stress_transforms() {
    let s = 0.5_f64.sqrt();
    let directions = Fabric58Directions::new([[1., 0.], [s, s]]).unwrap();
    let increment = [0.04, -0.02, 0.06];
    let yarn = directions.strain_to_yarn(increment).unwrap();
    close(yarn[0], 0.04, "first yarn normal strain");
    close(yarn[1], 0.04, "skewed second yarn normal strain");
    close(yarn[2], 1., "total yarn shear tangent");
    let shear = directions.stress_to_shell([0., 0., 2.]).unwrap();
    for (v, w) in shear.into_iter().zip([2. * s, -2. * s, 2. * s]) {
        close(v, w, "skewed shear transformation");
    }
    let normal = directions.stress_to_shell([3., 5., 0.]).unwrap();
    let shell_work = normal[0] * increment[0] + normal[1] * increment[1] + normal[2] * increment[2];
    close(
        shell_work,
        3. * yarn[0] + 5. * yarn[1],
        "independent normal-stress work duality",
    );
}

#[test]
fn invalid_reference_updates_preserve_material_force_and_work_histories() {
    let material = ExplicitFabric58::new(original_card()).unwrap();
    let mut point = Fabric58PreloadPoint::new(material, material.initialize(0., 5.).unwrap());
    let directions = Fabric58Directions::new([[1., 0.], [0., 1.]]).unwrap();
    point
        .update(directions, [0.02, 0.01, 0.], [0.02, 0.01, 0.], 25., 0.3)
        .unwrap();
    let mut unchanged = point;
    for (increment, area) in [
        ([0.01; 3], f64::NAN),
        ([f64::NAN, 0., 0.], 25.),
        ([1000.; 3], 25.),
    ] {
        assert!(
            point
                .update(directions, increment, [0.; 3], area, 0.3)
                .is_err()
        );
        assert_eq!(point.material_state(), unchanged.material_state());
        assert_eq!(point.reported_work(), unchanged.reported_work());
        assert_eq!(point.membrane_work(), unchanged.membrane_work());
    }
    let next = point
        .update(directions, [0.01; 3], [0.03, 0.02, 0.01], 25., 0.3)
        .unwrap();
    let expected = unchanged
        .update(directions, [0.01; 3], [0.03, 0.02, 0.01], 25., 0.3)
        .unwrap();
    assert_eq!(next.resultants, expected.resultants);
    assert_eq!(
        next.reported_work_increment,
        expected.reported_work_increment
    );
    for invalid in [
        [[1., 0.], [1., 0.]],
        [[0., 0.], [0., 1.]],
        [[f64::NAN, 0.], [0., 1.]],
    ] {
        assert!(Fabric58Directions::new(invalid).is_err());
    }
}

#[test]
fn original_quadrilateral_reference_states_are_reconstructed_from_mesh_inputs() {
    let input: Value =
        serde_json::from_str(include_str!("fixtures/fabric58_reference_inputs.json")).unwrap();
    let oracle: Value =
        serde_json::from_str(include_str!("fixtures/fabric58_runtime_source.json")).unwrap();
    assert_eq!(
        input["deck_sha256"],
        "c1a195d0eddec01c0a124210118e8396ce6300d597a3fbaf4707e895f009b3e7"
    );
    assert_eq!(
        input["reference_sha256"],
        "45f246bf9d23e63cf7718eb97aef7046a9bfb90e9d47930cb7136c3ad78dad15"
    );
    let observed: std::collections::BTreeMap<_, _> = oracle["controls"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c["element"].as_u64().unwrap(), c))
        .collect();
    let material = ExplicitFabric58::new(original_card()).unwrap();
    let mut worst = 0_f64;
    let mut failures = Vec::new();
    for q in input["quads"].as_array().unwrap() {
        let element = q["element"].as_u64().unwrap();
        let expected = array::<40>(&observed[&element]["initial_state"]);
        let folded =
            std::array::from_fn(|i| array::<3>(&input["nodes"][q["nodes"][i].to_string()]));
        let reference = std::array::from_fn(|i| {
            array::<3>(&input["reference_nodes"][q["nodes"][i].to_string()])
        });
        let result = Fabric58QuadReference::initialize(
            material,
            Fabric58QuadInput {
                folded,
                reference,
                vector: [1., 0., 0.],
                angles: [0., std::f64::consts::FRAC_PI_2],
                thickness: 0.3,
                characteristic_length: 0.,
                iterations: 0,
            },
        )
        .unwrap();
        let actual = variables(&result.material);
        for d in 0..40 {
            // Preserve all original reference-state components exactly.
            let budget = (actual[d] - expected[d]).abs()
                / (1e-12 + 1e-10 * expected[d].abs().max(actual[d].abs()));
            worst = worst.max(budget);
            if actual[d] != expected[d] {
                failures.push((element, d, actual[d], expected[d], budget));
            }
        }
        let source_stress = array::<5>(&observed[&element]["initial_stress"]);
        let source_strain = array::<5>(&observed[&element]["steps"][0]["shell_strain"]);
        for (d, (a, b)) in result
            .material
            .stress
            .into_iter()
            .zip(source_stress)
            .chain(
                result
                    .strain
                    .into_iter()
                    .zip(source_strain[..3].iter().copied()),
            )
            .enumerate()
        {
            let budget = (a - b).abs() / (1e-12 + 1e-10 * a.abs().max(b.abs()));
            worst = worst.max(budget);
            if a != b {
                failures.push((element, 40 + d, a, b, budget));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "reference reconstruction worst{worst}: first failures {:?}",
        &failures[..failures.len().min(12)]
    );
    assert_eq!(input["quads"].as_array().unwrap().len(), 588);
}

#[test]
fn parametric_yarns_follow_deformation_and_reject_changed_topology() {
    let square = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
    let frame = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let axes = Fabric58Axes::from_reference(
        &square,
        frame,
        [1., 0., 0.],
        [0., std::f64::consts::FRAC_PI_2],
    )
    .unwrap();
    let sheared = square.map(|p| [p[0] + 0.3 * p[1], p[1], p[2]]);
    let directions = axes.directions(&sheared, frame).unwrap();
    close(directions.shear_tangent(), 0.3, "parametric shear angle");
    close(
        directions.directions()[0][0],
        1.,
        "first yarn follows its fixed parametric direction",
    );
    assert!(axes.directions(&square[..3], frame).is_err());
    assert!(Fabric58Axes::from_reference(&square, frame, [0., 0., 1.], [0., 1.]).is_err());
}

#[test]
fn original_triangle_reference_states_are_reconstructed_from_mesh_inputs() {
    let input: Value =
        serde_json::from_str(include_str!("fixtures/fabric58_reference_inputs.json")).unwrap();
    let oracle: Value =
        serde_json::from_str(include_str!("fixtures/fabric58_runtime_source.json")).unwrap();
    let observed: std::collections::BTreeMap<_, _> = oracle["controls"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c["element"].as_u64().unwrap(), c))
        .collect();
    let material = ExplicitFabric58::new(original_card()).unwrap();
    let mut failures = Vec::new();
    for t in input["triangles"].as_array().unwrap() {
        let element = t["element"].as_u64().unwrap();
        let expected = array::<40>(&observed[&element]["initial_state"]);
        let folded =
            std::array::from_fn(|i| array::<3>(&input["nodes"][t["nodes"][i].to_string()]));
        let reference = std::array::from_fn(|i| {
            array::<3>(&input["reference_nodes"][t["nodes"][i].to_string()])
        });
        let result = Fabric58TriReference::initialize(
            material,
            Fabric58TriInput {
                folded,
                reference,
                vector: [1., 0., 0.],
                angles: [0., std::f64::consts::FRAC_PI_2],
                thickness: 0.3,
                characteristic_length: 0.,
                iterations: 0,
            },
        )
        .unwrap();
        for (d, (a, b)) in variables(&result.material)
            .into_iter()
            .zip(expected)
            .enumerate()
        {
            let budget = (a - b).abs() / (1e-12 + 1e-10 * a.abs().max(b.abs()));
            if a != b {
                failures.push((element, d, a, b, budget));
            }
        }
        let source_stress = array::<5>(&observed[&element]["initial_stress"]);
        let source_strain = array::<5>(&observed[&element]["steps"][0]["shell_strain"]);
        for (d, (a, b)) in result
            .material
            .stress
            .into_iter()
            .zip(source_stress)
            .chain(
                result
                    .strain
                    .into_iter()
                    .zip(source_strain[..3].iter().copied()),
            )
            .enumerate()
        {
            let budget = (a - b).abs() / (1e-12 + 1e-10 * a.abs().max(b.abs()));
            if a != b {
                failures.push((element, 40 + d, a, b, budget));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "triangle reference reconstruction: {:?}",
        &failures[..failures.len().min(12)]
    );
    assert_eq!(input["triangles"].as_array().unwrap().len(), 24);
}

#[test]
fn triangle_reference_affine_stretch_and_shear_match_analytical_increments() {
    let reference = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let material = ExplicitFabric58::new(original_card()).unwrap();
    let input = Fabric58TriInput {
        folded: reference.map(|p| [1.2 * p[0], 1.2 * p[1], p[2]]),
        reference,
        vector: [1., 0., 0.],
        angles: [0., std::f64::consts::FRAC_PI_2],
        thickness: 0.3,
        characteristic_length: 0.,
        iterations: 100,
    };
    let result = Fabric58TriReference::initialize(material, input).unwrap();
    let delta = 0.2 / 100.;
    let expected: f64 = (0..100).map(|n| delta / (1. + n as f64 * delta)).sum();
    close(
        result.strain[0],
        expected,
        "triangle affine stretch shell X strain",
    );
    close(
        result.strain[1],
        expected,
        "triangle affine stretch shell Y strain",
    );
    close(
        result.material.strain[0],
        expected,
        "triangle affine stretch first yarn",
    );
    close(
        result.material.strain[1],
        expected,
        "triangle affine stretch second yarn",
    );
    let shear = Fabric58TriReference::initialize(
        material,
        Fabric58TriInput {
            folded: reference.map(|p| [p[0] + 0.3 * p[1], p[1], p[2]]),
            ..input
        },
    )
    .unwrap();
    close(shear.strain[2], 0.3, "triangle affine engineering shear");
    close(
        shear.material.shear_tangent,
        0.297,
        "triangle yarn angle at source final integration epoch",
    );
    close(
        shear.material.reference_stress[2],
        0.095 * 0.297,
        "triangle unshifted reference shear stress",
    );
}

#[test]
fn complete_reference_preload_energy_matches_the_original_startup_observation() {
    let input: Value =
        serde_json::from_str(include_str!("fixtures/fabric58_reference_inputs.json")).unwrap();
    let material = ExplicitFabric58::new(original_card()).unwrap();
    let mut reported = 0.;
    let mut membrane = 0.;
    for q in input["quads"].as_array().unwrap() {
        let folded =
            std::array::from_fn(|i| array::<3>(&input["nodes"][q["nodes"][i].to_string()]));
        let reference = std::array::from_fn(|i| {
            array::<3>(&input["reference_nodes"][q["nodes"][i].to_string()])
        });
        let result = Fabric58QuadReference::initialize(
            material,
            Fabric58QuadInput {
                folded,
                reference,
                vector: [1., 0., 0.],
                angles: [0., std::f64::consts::FRAC_PI_2],
                thickness: 0.3,
                characteristic_length: 0.,
                iterations: 0,
            },
        )
        .unwrap();
        reported += result.reported_work;
        membrane += result.membrane_work;
    }
    for t in input["triangles"].as_array().unwrap() {
        let folded =
            std::array::from_fn(|i| array::<3>(&input["nodes"][t["nodes"][i].to_string()]));
        let reference = std::array::from_fn(|i| {
            array::<3>(&input["reference_nodes"][t["nodes"][i].to_string()])
        });
        let result = Fabric58TriReference::initialize(
            material,
            Fabric58TriInput {
                folded,
                reference,
                vector: [1., 0., 0.],
                angles: [0., std::f64::consts::FRAC_PI_2],
                thickness: 0.3,
                characteristic_length: 0.,
                iterations: 0,
            },
        )
        .unwrap();
        reported += result.reported_work;
        membrane += result.membrane_work;
    }
    let expected = input["initial_reported_internal_energy"].as_f64().unwrap();
    // The converted original history has seven significant digits. This
    // aggregate observation check is stricter than the full source-history gate.
    assert!(
        (reported - expected).abs() <= 1e-8 + 1e-6 * expected.abs(),
        "initial reference energy: native{reported:.17e}, original{expected:.17e}, membrane{membrane:.17e}"
    );
    close(
        0.3 * membrane,
        reported,
        "independently accumulated source preload-work correction",
    );
}

#[test]
fn dynamic_shell_caller_matches_original_projection_damping_and_stress_transform() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/fabric58_shell_source.json")).unwrap();
    assert_eq!(
        fixture["commit"],
        "33e685176cccf0c539a3ce07aa2096985a284e2a"
    );
    assert_eq!(fixture["qualified"], false);
    let controls = fixture["controls"].as_array().unwrap();
    assert_eq!(controls.len(), 72);
    let law = ExplicitFabric58::new(original_card()).unwrap();
    let mut updates = 0;
    for (index, c) in controls.iter().enumerate() {
        let mut state = law
            .initialize(c["initial_shear_tangent"].as_f64().unwrap(), 5.)
            .unwrap();
        state.warp = c["warp"].as_f64().unwrap();
        let mut point = Fabric58ShellPoint::new(law, state);
        for (epoch, s) in c["steps"].as_array().unwrap().iter().enumerate() {
            let directions =
                Fabric58Directions::new([array(&s["directions"][0]), array(&s["directions"][1])])
                    .unwrap();
            let step = Fabric58ShellStep {
                directions,
                increment: array(&s["increment"]),
                total_strain: array(&s["total_strain"]),
                time: s["time"].as_f64().unwrap(),
                reference_start: 0.,
                dt: s["dt"].as_f64().unwrap(),
                density: 8e-7,
                area: 25.,
                layer_thickness: 0.3,
                characteristic_length: 5.,
                shear_factor: c["shear_factor"].as_f64().unwrap(),
                single_point: true,
            };
            let before = point.material_state();
            let mut invalid = step;
            invalid.increment[4] = f64::NAN;
            assert!(point.update(invalid).is_err());
            assert_eq!(variables(&point.material_state()), variables(&before));
            assert_eq!(point.material_state().stress, before.stress);
            let response = point.update(step).unwrap();
            for (name, a, b) in [
                ("shell", response.stress, array::<5>(&s["stress"])),
                (
                    "elastic",
                    response.material.stress,
                    array::<5>(&s["material_stress"]),
                ),
                (
                    "viscous",
                    response.material.viscous_stress,
                    array::<5>(&s["viscous_stress"]),
                ),
            ] {
                for d in 0..5 {
                    close(a[d], b[d], &format!("shell{index}/{epoch}/{name}/{d}"));
                }
            }
            close(
                response.material.sound_speed,
                s["sound_speed"].as_f64().unwrap(),
                "shell sound",
            );
            close(
                response.material.maximum_viscosity,
                s["maximum_viscosity"].as_f64().unwrap(),
                "shell viscosity",
            );
            for (a, b) in variables(&point.material_state())
                .into_iter()
                .zip(array::<40>(&s["state"]))
            {
                close(a, b, &format!("shell{index}/{epoch}/state"));
            }
            updates += 1;
        }
    }
    assert_eq!(updates, 504);
}
