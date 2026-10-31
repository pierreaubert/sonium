//! Full original TYPE25 mesh topology checks; no transient parity claim.

// Rust guideline compliant 2026-02-21
use sonium_fem::physics::solid::contact::eroding_surface::{ElementFace, ErodingSurface};
use sonium_fem::physics::solid::fracture::ductile::JohnsonCookDamage;
use sonium_fem::physics::solid::fracture::johnson_explicit::{
    JohnsonExplicitFailure, JohnsonFailureState,
};
use sonium_fem::physics::solid::nonlinear_solid::tet_explicit_kinematics::tet4_large_strain_kinematics;
use sonium_fem::physics::solid::nonlinear_solid::{
    Tet4Geom, tet_volume_smoothing::TetVolumeSmoothing,
};
use sonium_fem::physics::solid::plasticity::law2_solid::ExplicitLaw2Solid;

#[path = "../bin/support/type25_tetra_material.rs"]
mod tetra_material;

#[test]
fn new_impact_owner_matches_source_exact_ties_and_ordering() {
    use sonium_fem::physics::solid::contact::type25_selection::{
        NewImpactCandidate, NewImpactSelection,
    };
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/selection_reference.json"
    ))
    .unwrap();
    for record in fixture["records"].as_array().unwrap() {
        let mut selection = NewImpactSelection::default();
        assert_eq!(selection.selected(), None);
        for (input, expected) in record["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .zip(record["expected"].as_array().unwrap())
        {
            let candidate = NewImpactCandidate {
                global_segment: input[0].as_u64().unwrap() as usize,
                local_segment: input[1].as_u64().unwrap() as usize,
                subtriangle: input[2].as_u64().unwrap() as u8,
                penetration: input[3].as_f64().unwrap(),
            };
            selection.consider(candidate).unwrap();
            let selected = selection.selected().unwrap();
            assert_eq!(
                selected.global_segment,
                expected["global_segment"].as_u64().unwrap() as usize
            );
            assert_eq!(
                selected.local_segment,
                expected["local_segment"].as_u64().unwrap() as usize
            );
            assert_eq!(
                selected.subtriangle,
                expected["subtriangle"].as_u64().unwrap() as u8
            );
            assert_eq!(
                selected.penetration,
                expected["penetration"].as_f64().unwrap()
            );
            let saved = selection;
            assert!(
                selection
                    .consider(NewImpactCandidate {
                        penetration: f64::NAN,
                        ..candidate
                    })
                    .is_err()
            );
            assert_eq!(selection, saved);
        }
    }
}

#[test]
fn two_surface_membership_matches_source_and_original_bidirectional_scope() {
    use sonium_fem::physics::solid::contact::type25_membership::{
        SurfaceMembership, cross_surface_pair,
    };
    use tetra_material::ContactFace;
    let memberships = [
        SurfaceMembership::Neither,
        SurfaceMembership::First,
        SurfaceMembership::Second,
        SurfaceMembership::Both,
    ];
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/membership_reference.json"
    ))
    .unwrap();
    for record in fixture["records"].as_array().unwrap() {
        let main = memberships[record["main"].as_u64().unwrap() as usize];
        let secondary = memberships[record["secondary"].as_u64().unwrap() as usize];
        let allowed = cross_surface_pair(main, secondary);
        assert_eq!(
            if allowed { 1.25 } else { 0. },
            record["expected_penetration"].as_f64().unwrap()
        );
    }
    let model = tetra_material::TetraMaterialAssembly::original().unwrap();
    let [self_contact, two_surfaces] = &model.contact_interfaces;
    assert_eq!(self_contact.id, 1);
    assert_eq!(two_surfaces.id, 2);
    assert_eq!(self_contact.secondary.len(), 220);
    assert_eq!(two_surfaces.secondary.len(), 408);
    assert_eq!(self_contact.main.len(), 1784);
    // Physical shell identities are shared by both orientations; this is not
    // a claim that the source's expanded segment count equals this map size.
    assert_eq!(two_surfaces.main.len(), 1784 + 180);
    let solid = ContactFace::SolidSlot(model.solid_contact_faces()[0].slot);
    let shell = ContactFace::ShellElement(model.fixed_shells.faces[0].id);
    for &node in model.solid_contact_stiffness.keys() {
        assert!(self_contact.permits(node, solid));
        assert!(!self_contact.permits(node, shell));
        assert!(!two_surfaces.permits(node, solid));
        assert!(two_surfaces.permits(node, shell));
    }
    for &node in model.fixed_shells.nodal_mass.keys() {
        assert!(!self_contact.permits(node, solid));
        assert!(!self_contact.permits(node, shell));
        assert!(two_surfaces.permits(node, solid));
        assert!(!two_surfaces.permits(node, shell));
    }
    for interface in &model.contact_interfaces {
        assert!(!interface.permits(170, solid));
        assert!(!interface.permits(0, solid));
    }
}

#[test]
fn original_all_surface_keeps_stable_slots_and_activates_internal_stiffness() {
    let mut model = tetra_material::TetraMaterialAssembly::original().unwrap();
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../decks/type25_original/tetra4/model.json")).unwrap();
    assert_eq!(model.solid_face_slots.len(), 1784);
    assert_eq!(
        model
            .solid_face_slots
            .values()
            .filter(|(_, k)| *k < 0.)
            .count(),
        1096
    );
    let saved = model.solid_face_slots.clone();
    let original = model.solid_contact_faces();
    assert_eq!(original.len(), 688);
    let original_slots: std::collections::BTreeSet<_> =
        original.iter().map(|face| face.slot).collect();
    let middle: Vec<_> = fixture["elements"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["kind"] == "TETRA4" && e["part"] == 2)
        .map(|e| e["id"].as_u64().unwrap() as usize)
        .collect();
    model.surface.erode(&middle).unwrap();
    let active = model.solid_contact_faces();
    assert_eq!(active.len(), 672);
    let mut activated = 0;
    for face in &active {
        let mut key = face.nodes;
        key.sort_unstable();
        let (slot, stiffness) = saved[&key];
        assert_eq!(face.slot, slot);
        assert_eq!(face.stiffness, stiffness.abs());
        assert!(face.stiffness > 0.);
        assert!(!middle.contains(&face.element));
        if !original_slots.contains(&slot) {
            activated += 1;
            assert!(stiffness < 0.);
        }
    }
    assert!(activated > 0);
    assert_eq!(model.solid_face_slots, saved);
    let outer: Vec<_> = fixture["elements"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["kind"] == "TETRA4" && e["part"] != 2)
        .map(|e| e["id"].as_u64().unwrap() as usize)
        .collect();
    model.surface.erode(&outer).unwrap();
    assert!(model.solid_contact_faces().is_empty());
    assert_eq!(model.solid_face_slots, saved);
}

#[test]
fn initial_main_gaps_match_source_for_shared_nodes_and_original_faces() {
    use sonium_fem::physics::solid::contact::type25_gap::{MainGapSegment, initial_main_gaps};
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/main_gap_reference.json"
    ))
    .unwrap();
    for record in fixture["records"].as_array().unwrap() {
        let half: std::collections::BTreeMap<usize, f64> =
            serde_json::from_value(record["half_thickness"].clone()).unwrap();
        let faces: Vec<[usize; 4]> = serde_json::from_value(record["faces"].clone()).unwrap();
        let solid: Vec<bool> = serde_json::from_value(record["solid"].clone()).unwrap();
        let segments: Vec<_> = faces
            .into_iter()
            .zip(solid)
            .map(|(nodes, solid)| MainGapSegment { nodes, solid })
            .collect();
        let actual = initial_main_gaps(
            &half,
            &segments,
            record["scale"].as_f64().unwrap(),
            record["maximum"].as_f64().unwrap(),
        )
        .unwrap();
        for (gap, expected) in actual.iter().zip(record["expected"].as_array().unwrap()) {
            for d in 0..4 {
                assert_eq!(gap.nodal[d], expected[d].as_f64().unwrap());
            }
            assert_eq!(gap.sorting, expected[4].as_f64().unwrap());
        }
    }
    assert!(initial_main_gaps(&Default::default(), &[], -1., 1.).is_err());
}

#[test]
fn original_prescribed_motion_uses_source_center_and_preserves_free_nodes() {
    let mut model = tetra_material::TetraMaterialAssembly::original().unwrap();
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/rigid_center_reference.json"
    ))
    .unwrap();
    let body = &model.prescribed_translation;
    assert_eq!(body.master, 170);
    assert_eq!(body.slaves.len(), 40);
    for d in 0..3 {
        assert!((body.center[d] - reference["center"][d].as_f64().unwrap()).abs() < 1e-12);
    }
    assert!((body.mass - reference["mass"].as_f64().unwrap()).abs() < 1e-15);
    let initial = model.position.clone();
    let moving: std::collections::BTreeSet<_> = body
        .slaves
        .iter()
        .copied()
        .chain(std::iter::once(body.master))
        .collect();
    for velocity in model.velocity.values_mut() {
        *velocity = [1., 2., 3.];
    }
    for time in [0., 0.125, 1., 2.5, 5.] {
        model.enforce_original_motion(time).unwrap();
        let mut free = 0;
        for (&node, position) in &model.position {
            if moving.contains(&node) {
                assert_eq!(
                    *position,
                    [
                        initial[&node][0] - 2.5 * time,
                        initial[&node][1],
                        initial[&node][2]
                    ]
                );
                assert_eq!(model.velocity[&node], [-2.5, 0., 0.]);
            } else if model.fixed_shells.nodal_mass.contains_key(&node) {
                assert_eq!(*position, initial[&node]);
                assert_eq!(model.velocity[&node], [0.; 3]);
            } else {
                free += 1;
                assert_eq!(*position, initial[&node]);
                assert_eq!(model.velocity[&node], [1., 2., 3.]);
            }
        }
        assert_eq!(free * 3, 540);
    }
    let saved = (model.position.clone(), model.velocity.clone());
    assert!(model.enforce_original_motion(f64::NAN).is_err());
    assert_eq!((model.position.clone(), model.velocity.clone()), saved);
    model.velocity.remove(&170);
    let saved = model.position.clone();
    assert!(model.enforce_original_motion(1.).is_err());
    assert_eq!(model.position, saved);
}

#[test]
fn initial_secondary_gap_tags_match_source_edge_state() {
    use sonium_fem::physics::solid::contact::type25_gap::initial_secondary_gap_exclusions;
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/gap_exclusion_reference.json"
    ))
    .unwrap();
    for record in fixture["records"].as_array().unwrap() {
        let segments: Vec<[usize; 4]> = serde_json::from_value(record["segments"].clone()).unwrap();
        let expected: std::collections::BTreeSet<usize> =
            serde_json::from_value(record["expected_nodes"].clone()).unwrap();
        assert_eq!(
            initial_secondary_gap_exclusions(&segments).unwrap(),
            expected,
            "{}",
            record["label"]
        );
    }
    assert!(initial_secondary_gap_exclusions(&[]).is_err());
    assert!(initial_secondary_gap_exclusions(&[[0, 1, 2, 3]]).is_err());
}

#[test]
fn original_fixed_shells_retain_mass_stiffness_and_geometric_thickness() {
    let model = tetra_material::TetraMaterialAssembly::original().unwrap();
    let shells = &model.fixed_shells;
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/fixed_shell_reference.json"
    ))
    .unwrap();
    assert_eq!(shells.faces.len(), 180);
    assert_eq!(shells.nodal_mass.len(), 188);
    assert!((shells.faces.iter().map(|face| face.area).sum::<f64>() - 5054.).abs() < 1e-10);
    assert!((shells.nodal_mass.values().sum::<f64>() - 0.0598899).abs() < 1e-14);
    let ids: std::collections::BTreeSet<_> = shells.faces.iter().map(|face| face.id).collect();
    assert_eq!(ids.len(), 180);
    for face in &shells.faces {
        let reference = fixture["faces"]
            .as_array()
            .unwrap()
            .iter()
            .find(|value| value["id"].as_u64().unwrap() as usize == face.id)
            .unwrap();
        assert!((face.area - reference["area"].as_f64().unwrap()).abs() < 1e-12);
        assert_eq!(face.stiffness, reference["stiffness"].as_f64().unwrap());
        assert_eq!(face.half_thickness, 0.75);
        assert_eq!(face.main_nodal_gaps, [0.75; 4]);
        assert_eq!(face.stiffness, 315.);
        for node in face.nodes {
            assert!(shells.nodal_mass[&node] > 0.);
            let reference_mass = fixture["nodal_mass"][node.to_string()].as_f64().unwrap();
            assert!((shells.nodal_mass[&node] - reference_mass).abs() < 1e-15);
            assert_eq!(shells.nodal_stiffness[&node], 315.);
            assert!(!model.solid_contact_stiffness.contains_key(&node));
        }
    }
    // Fixed mass remains separate from the deformable material assembly.
    assert!((model.mass.values().sum::<f64>() - 0.0405).abs() < 1e-12);
}

#[test]
fn nodal_stiffness_matches_source_and_original_solid_mesh() {
    use sonium_fem::physics::solid::contact::type25_stiffness::NodalContributions;
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/nodal_stiffness_reference.json"
    ))
    .unwrap();
    for record in fixture["records"].as_array().unwrap() {
        let n = |i: usize| record["input"][i].as_f64().unwrap();
        let contribution = NodalContributions {
            solid_volume: n(0),
            bulk_volume: n(1),
            shell_modulus_thickness: n(2),
            shell_count: record["input"][3].as_u64().unwrap() as usize,
            other_stiffness: n(4),
        };
        let expected = record["expected"].as_f64().unwrap();
        assert!(
            (contribution.stiffness().unwrap() - expected).abs() <= 1e-14 * expected.abs().max(1.)
        );
    }
    assert!(
        NodalContributions {
            solid_volume: -1.,
            ..Default::default()
        }
        .stiffness()
        .is_err()
    );
    let model = tetra_material::TetraMaterialAssembly::original().unwrap();
    let expected = fixture["original_solid_nodes"].as_object().unwrap();
    assert_eq!(model.solid_contact_stiffness.len(), 220);
    assert_eq!(expected.len(), model.solid_contact_stiffness.len());
    for (node, stiffness) in &model.solid_contact_stiffness {
        let reference = expected[&node.to_string()].as_f64().unwrap();
        assert!(
            (stiffness - reference).abs() <= 1e-13 * reference,
            "node {node}"
        );
    }
}

#[test]
fn solid_face_and_pair_stiffness_match_source_arithmetic() {
    use sonium_fem::physics::solid::contact::type25_stiffness::{
        SolidOwner, harmonic_candidate_stiffness, solid_face_stiffness,
    };
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/stiffness_reference.json"
    ))
    .unwrap();
    for record in fixture["records"].as_array().unwrap() {
        let n = |i: usize| record["input"][i].as_f64().unwrap();
        let first = SolidOwner {
            volume: n(2),
            bulk_modulus: n(3),
            fill_fraction: n(4),
        };
        let second = (n(8) == 1.).then_some(SolidOwner {
            volume: n(5),
            bulk_modulus: n(6),
            fill_fraction: n(7),
        });
        let face = solid_face_stiffness(n(0), n(1), first, second).unwrap();
        assert_eq!(face, record["face"].as_f64().unwrap());
        if face < 0. {
            assert!(harmonic_candidate_stiffness(face, n(9)).is_err());
        }
        let pair = harmonic_candidate_stiffness(face.abs(), n(9)).unwrap();
        assert_eq!(pair, record["candidate"].as_f64().unwrap());
        assert!(
            solid_face_stiffness(
                n(0),
                n(1),
                SolidOwner {
                    volume: 0.,
                    ..first
                },
                second
            )
            .is_err()
        );
    }
}

#[test]
fn secondary_history_matches_source_retention_deletion_and_reentry_sequences() {
    use sonium_fem::physics::solid::contact::type25_normal::{CandidateHistory, NormalHistory};
    use sonium_fem::physics::solid::contact::type25_pair::{
        PairHistory, PreviousImpact, SecondaryHistory,
    };
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/history_reference.json"
    ))
    .unwrap();
    for record in fixture["records"].as_array().unwrap() {
        let seed = record["seed"].as_array().unwrap();
        let number = |i: usize| seed[i].as_f64().unwrap();
        let mut history = SecondaryHistory::new(PairHistory {
            normal: CandidateHistory {
                current: NormalHistory {
                    penetration: number(0),
                    stiffness: number(5),
                },
                previous: NormalHistory {
                    penetration: number(1),
                    stiffness: number(6),
                },
                penetration_offset: number(4),
            },
            current_friction: std::array::from_fn(|i| number(7 + i)),
            previous_friction: std::array::from_fn(|i| number(10 + i)),
        });
        for (mode, expected) in record["modes"]
            .as_array()
            .unwrap()
            .iter()
            .zip(record["expected"].as_array().unwrap())
        {
            let previous = match mode.as_u64().unwrap() {
                0 => PreviousImpact::None,
                1 => PreviousImpact::Retained,
                2 => PreviousImpact::Deleted,
                _ => unreachable!(),
            };
            history.prepare_cycle(previous);
            let h = history.history();
            let slots = [
                h.normal.current.penetration,
                h.normal.previous.penetration,
                h.normal.penetration_offset,
                h.normal.current.stiffness,
                h.normal.previous.stiffness,
                h.current_friction[0],
                h.current_friction[1],
                h.current_friction[2],
                h.previous_friction[0],
                h.previous_friction[1],
                h.previous_friction[2],
            ];
            // PENE_OLD slots 3/4 are search data, not force-kernel history.
            for (actual, index) in slots.iter().zip([0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12]) {
                assert_eq!(*actual, expected[index].as_f64().unwrap());
            }
            // I25OPTCD rejects KLEAVE=-1. I25MAIN_OPT_TRI clears that marker
            // after search, allowing admission again in the following cycle.
            assert_eq!(history.eligible(), expected[13].as_f64().unwrap() != -1.);
            if previous == PreviousImpact::Deleted {
                assert_eq!(expected[13].as_f64().unwrap(), -1.);
            }
        }
    }
}

#[test]
fn original_tetra_material_assembly_preserves_rest_and_uniform_pressure_balance() {
    let mut model = tetra_material::TetraMaterialAssembly::original().unwrap();
    assert_eq!(model.states.len(), 720);
    assert!((model.mass.values().sum::<f64>() - 0.0405).abs() < 1e-12);
    assert_eq!(model.surface.exposed_faces().count(), 688);
    for v in model.velocity.values_mut() {
        *v = [2., -3., 4.];
    }
    let force = model.assemble(1e-4, 0.).unwrap();
    assert!(force.values().flatten().all(|f| f.abs() < 1e-12));
    for p in model.position.values_mut() {
        for x in p {
            *x *= 1.001;
        }
    }
    for v in model.velocity.values_mut() {
        *v = [0.; 3];
    }
    let force = model.assemble(1e-4, 1e-4).unwrap();
    let stress = (70. / 3.) * (1. - 1. / 1.001_f64.powi(3));
    for s in &model.states {
        for value in &s.stress[..3] {
            assert!((value - stress).abs() < 1e-12);
        }
        assert_eq!(s.failure.activity(), 1.);
    }
    for d in 0..3 {
        assert!(force.values().map(|f| f[d]).sum::<f64>().abs() < 1e-10);
    }
    assert!(model.states.iter().map(|s| s.internal_work).sum::<f64>() > 0.);
}

#[test]
fn original_tetra_failure_fades_then_removes_material_and_contact_faces() {
    let mut model = tetra_material::TetraMaterialAssembly::original().unwrap();
    for (&n, v) in &mut model.velocity {
        *v = [10. * model.position[&n][1], 0., 0.];
    }
    model.assemble(0.1, 0.1).unwrap();
    assert!(model.states.iter().all(|s| s.failure.activity() == 0.8));
    assert_eq!(model.surface.exposed_faces().count(), 688);
    // Compression during fading must not reactivate artificial viscosity.
    for p in model.position.values_mut() {
        for x in p {
            *x *= 0.999;
        }
    }
    for v in model.velocity.values_mut() {
        *v = [0.; 3];
    }
    for cycle in 1..=11 {
        model.assemble(0.1, 0.1 + f64::from(cycle) * 0.1).unwrap();
        assert!(model.states.iter().all(|s| s.bulk_pressure == 0.));
    }
    assert!(model.states.iter().all(|s| s.failure.activity() == 0.));
    assert_eq!(model.surface.exposed_faces().count(), 0);
    assert!(
        model
            .assemble(0.1, 1.3)
            .unwrap()
            .values()
            .flatten()
            .all(|f| *f == 0.)
    );
}

#[test]
fn original_tetra_compression_has_bulk_pressure_and_positive_viscous_work() {
    let mut model = tetra_material::TetraMaterialAssembly::original().unwrap();
    for p in model.position.values_mut() {
        for x in p {
            *x *= 0.999;
        }
    }
    let force = model.assemble(0.001, 0.001).unwrap();
    let jacobian = 0.999_f64.powi(3);
    let rate = (1. / jacobian - 1.) / 0.001;
    let volume = (125. / 6.) * jacobian;
    let length = volume.powf(1. / 3.);
    let pressure = (2.7e-6 / jacobian)
        * rate
        * length
        * (1.21 * rate * length + 0.05 * (70. / 2.7e-6_f64).sqrt());
    for s in &model.states {
        assert!((s.bulk_pressure - pressure).abs() < 1e-12);
        assert!(s.viscous_work > 0.);
        assert!(s.internal_work >= s.viscous_work);
    }
    for d in 0..3 {
        assert!(force.values().map(|f| f[d]).sum::<f64>().abs() < 1e-10);
    }
}

#[test]
fn original_tetra_kinematics_matches_unmodified_vendor_routine() {
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/tet_kinematics_reference.json"
    ))
    .unwrap();
    let coords = std::array::from_fn(|n| {
        std::array::from_fn(|d| reference["coords"][n][d].as_f64().unwrap())
    });
    let geom = Tet4Geom::new(coords).unwrap();
    for row in reference["records"].as_array().unwrap() {
        let velocity = std::array::from_fn(|n| {
            std::array::from_fn(|d| row["velocity"][n][d].as_f64().unwrap())
        });
        let result =
            tet4_large_strain_kinematics(&geom, &velocity, row["dt"].as_f64().unwrap()).unwrap();
        let stress = std::array::from_fn(|i| row["stress"][i].as_f64().unwrap());
        let rotated = result.rotate_stress(stress).unwrap();
        for (i, value) in rotated.iter().enumerate() {
            assert!((value - row["expected_rotated_stress"][i].as_f64().unwrap()).abs() < 1e-14);
        }
        for (name, actual) in [
            ("expected_strain_rate", result.strain_rate.as_slice()),
            (
                "expected_rotation_increment",
                result.rotation_increment.as_slice(),
            ),
        ] {
            for (i, v) in actual.iter().enumerate() {
                assert!(
                    (v - row[name][i].as_f64().unwrap()).abs() < 1e-14,
                    "{name}[{i}], dt={}",
                    row["dt"]
                );
            }
        }
    }
}

#[test]
fn original_tetra_mesh_volume_projection_conserves_volume_through_erosion() {
    let model: serde_json::Value =
        serde_json::from_str(include_str!("../decks/type25_original/tetra4/model.json")).unwrap();
    let mut connectivity = Vec::new();
    let mut reference = Vec::new();
    let mut current = Vec::new();
    let mut parts = Vec::new();
    for e in model["elements"].as_array().unwrap() {
        if e["kind"] != "TETRA4" {
            continue;
        }
        let nodes: [usize; 4] =
            std::array::from_fn(|i| e["positive_orientation_nodes"][i].as_u64().unwrap() as usize);
        let coords: [[f64; 3]; 4] = nodes.map(|n| {
            let p = &model["nodes"][n.to_string()];
            std::array::from_fn(|d| p[d].as_f64().unwrap())
        });
        reference.push(Tet4Geom::new(coords).unwrap().volume);
        // Nonuniform deformation on the complete original mesh, preserving
        // original connectivity and its internal diagonal mismatch.
        let deformed = coords.map(|p| [p[0] * (1. + 0.002 * p[1]), p[1], p[2]]);
        current.push(Tet4Geom::new(deformed).unwrap().volume);
        connectivity.push(nodes);
        parts.push(e["part"].as_u64().unwrap());
    }
    assert_eq!(reference.len(), 720);
    let node_count = connectivity.iter().flatten().max().unwrap() + 1;
    let projection = TetVolumeSmoothing::new(node_count, connectivity, reference.clone()).unwrap();
    let uniform: Vec<_> = reference.iter().map(|v| 1.2 * v).collect();
    let smoothed = projection.project(&uniform, &vec![1.; 720]).unwrap();
    for (v, expected) in smoothed.iter().zip(&uniform) {
        assert!((v.unwrap() - expected).abs() < 1e-12);
    }
    for remove_middle in [false, true] {
        let activity: Vec<_> = parts
            .iter()
            .map(|p| if *p == 2 && remove_middle { 0. } else { 0.8 })
            .collect();
        let result = projection.project(&current, &activity).unwrap();
        let actual: f64 = result.iter().flatten().sum();
        let expected: f64 = current
            .iter()
            .zip(&activity)
            .filter(|(_, a)| **a > 0.)
            .map(|(v, _)| v)
            .sum();
        assert!((actual - expected).abs() < 1e-9);
        assert_eq!(
            result.iter().filter(|v| v.is_some()).count(),
            if remove_middle { 480 } else { 720 }
        );
        assert!(
            result
                .iter()
                .zip(&current)
                .any(|(v, raw)| v.is_some_and(|v| (v - raw).abs() > 1e-5))
        );
    }
}

#[test]
fn original_solid_material_matches_vendor_explicit_blocks() {
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/law2_solid_reference.json"
    ))
    .unwrap();
    let law = ExplicitLaw2Solid::new(35., 0.15, 0.2, 0.6, 1e30).unwrap();
    for row in reference["records"].as_array().unwrap() {
        let stress = std::array::from_fn(|i| row["stress"][i].as_f64().unwrap());
        let increment = std::array::from_fn(|i| row["increment"][i].as_f64().unwrap());
        let out = law
            .update(stress, row["plastic_strain"].as_f64().unwrap(), increment)
            .unwrap();
        for (i, actual) in out.deviator.into_iter().enumerate() {
            assert!((actual - row["expected_deviator"][i].as_f64().unwrap()).abs() < 1e-14);
        }
        assert!(
            (out.plastic_increment - row["expected_plastic_increment"].as_f64().unwrap()).abs()
                < 1e-14
        );
        assert!(
            (out.previous_yield - row["expected_previous_yield"].as_f64().unwrap()).abs() < 1e-14
        );
    }
}

#[test]
fn original_failure_cycles_match_unmodified_vendor_subroutine() {
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/johnson_failure_reference.json"
    ))
    .unwrap();
    let model =
        JohnsonExplicitFailure::new(JohnsonCookDamage::new(0.1, 0.1, -0.1, 0., 0., 1e-20), 0.)
            .unwrap();
    let mut state = JohnsonFailureState::default();
    for row in reference["records"].as_array().unwrap() {
        let stress = std::array::from_fn(|i| row["stress"][i].as_f64().unwrap());
        model
            .advance(
                &mut state,
                stress,
                row["plastic_increment"].as_f64().unwrap(),
                row["rate"].as_f64().unwrap(),
                row["temperature"].as_f64().unwrap(),
                row["time"].as_f64().unwrap(),
            )
            .unwrap();
        for (name, actual) in [
            ("expected_damage", state.damage()),
            ("expected_activity", state.activity()),
            ("expected_failure_time", state.failure_time().unwrap_or(0.)),
        ] {
            let expected = row[name].as_f64().unwrap();
            assert!(
                (actual - expected).abs() < 1e-14,
                "{name} at {}: {actual} != {expected}",
                row["time"]
            );
        }
    }
    assert_eq!(state.activity(), 0.);
}

#[test]
fn original_volume_meshes_expose_failed_layer_without_retriangulation() {
    for (text, initial, remaining) in [
        (
            include_str!("../decks/type25_original/hexa8/model.json"),
            164,
            216,
        ),
        (
            include_str!("../decks/type25_original/tetra4/model.json"),
            688,
            672,
        ),
    ] {
        let model: serde_json::Value = serde_json::from_str(text).unwrap();
        let mut faces = Vec::new();
        let mut middle = Vec::new();
        let mut outer = Vec::new();
        for element in model["elements"].as_array().unwrap() {
            let part = element["part"].as_u64().unwrap();
            if part == 5 {
                continue;
            }
            let id = element["id"].as_u64().unwrap() as usize;
            if part == 2 {
                middle.push(id);
            } else {
                outer.push(id);
            }
            let nodes = element
                .get("positive_orientation_nodes")
                .unwrap_or(&element["nodes"])
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect::<Vec<_>>();
            let slots: &[&[usize]] = if nodes.len() == 4 {
                &[&[0, 2, 1], &[0, 1, 3], &[1, 2, 3], &[2, 0, 3]]
            } else {
                &[
                    &[0, 3, 2, 1],
                    &[4, 5, 6, 7],
                    &[0, 1, 5, 4],
                    &[1, 2, 6, 5],
                    &[2, 3, 7, 6],
                    &[3, 0, 4, 7],
                ]
            };
            for face in slots {
                faces.push(ElementFace {
                    element: id,
                    nodes: face.iter().map(|&n| nodes[n]).collect(),
                });
            }
        }
        let mut surface = ErodingSurface::new(faces).unwrap();
        assert_eq!(surface.exposed_faces().count(), initial);
        assert_eq!(surface.erode(&middle).unwrap(), middle.len());
        // Removing the central y layer creates two separate 10x1x4 bars.
        // Tetrahedra additionally retain the original internal diagonal mismatch.
        assert_eq!(surface.exposed_faces().count(), remaining);
        assert!(
            surface
                .exposed_faces()
                .all(|f| !middle.contains(&f.element))
        );
        assert_eq!(surface.erode(&outer).unwrap(), outer.len());
        assert_eq!(surface.exposed_faces().count(), 0);
    }
}

#[test]
fn type25_normal_force_matches_compiled_source_blocks() {
    use sonium_fem::physics::solid::contact::type25_normal::{
        NormalHistory, NormalInput, evaluate_normal,
    };
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/normal_force_reference.json"
    ))
    .unwrap();
    for row in reference["records"].as_array().unwrap() {
        let number = |key: &str| row[key].as_f64().unwrap();
        let main_mass = (0..4)
            .map(|i| row["main_masses"][i].as_f64().unwrap() * row["weights"][i].as_f64().unwrap())
            .sum();
        let previous = NormalHistory {
            penetration: 0.1,
            stiffness: 100.,
        };
        let mut current = NormalHistory {
            penetration: 0.15,
            stiffness: 150.,
        };
        let velocity = number("normal_velocity");
        let response = evaluate_normal(
            NormalInput {
                penetration: number("penetration"),
                normal_velocity: velocity,
                candidate_stiffness: 200.,
                secondary_mass: 2.,
                interpolated_main_mass: main_mass,
                damping_ratio: 0.05,
                dt: 0.01,
                penetration_tolerance: 1e-12,
                startup: row["startup"].as_bool().unwrap(),
            },
            previous,
            &mut current,
        )
        .unwrap();
        for (key, actual) in [
            ("expected_secondary_force", response.secondary_force),
            ("expected_energy", response.elastic_energy),
            (
                "expected_damping_force",
                response.damping_coefficient * velocity,
            ),
            ("expected_current_penetration", current.penetration),
            ("expected_current_stiffness", current.stiffness),
        ] {
            let expected = number(key);
            assert!(
                (actual - expected).abs() <= 1e-14 * expected.abs().max(1.),
                "{key}: {actual} != {expected}; row={row}"
            );
        }
    }
}

#[test]
fn type25_candidate_offset_and_seeding_match_compiled_source() {
    use sonium_fem::physics::solid::contact::type25_normal::{
        CandidateHistory, ImpactKind, NormalHistory, NormalInput, evaluate_normal,
    };
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/offset_reference.json"
    ))
    .unwrap();
    for row in reference["records"].as_array().unwrap() {
        let number = |key: &str| row[key].as_f64().unwrap();
        let mut state = CandidateHistory {
            previous: NormalHistory {
                penetration: 0.1,
                stiffness: 100.,
            },
            current: NormalHistory {
                penetration: 0.15,
                stiffness: 150.,
            },
            penetration_offset: 0.15,
        };
        let input = NormalInput {
            penetration: number("penetration"),
            normal_velocity: -1.,
            candidate_stiffness: 200.,
            secondary_mass: 2.,
            interpolated_main_mass: 6.,
            damping_ratio: 0.05,
            dt: 0.01,
            penetration_tolerance: 1e-12,
            startup: row["startup"].as_bool().unwrap(),
        };
        let status = match row["status"].as_i64().unwrap() {
            -1 => ImpactKind::New,
            0 => ImpactKind::Unclassified,
            1 => ImpactKind::Existing,
            _ => unreachable!(),
        };
        // Compose the independent geometry/seeding oracle with the separately
        // source-validated force kernel. This does not validate contact search.
        let mut expected_history = NormalHistory {
            penetration: state.current.penetration,
            stiffness: number("expected_seeded_stiffness"),
        };
        let expected = evaluate_normal(
            NormalInput {
                penetration: number("expected_shifted_penetration"),
                ..input
            },
            state.previous,
            &mut expected_history,
        )
        .unwrap();
        let actual = state.evaluate(input, status).unwrap();
        assert_eq!(state.penetration_offset, number("expected_offset"), "{row}");
        assert_eq!(state.current, expected_history, "{row}");
        assert_eq!(actual, expected, "{row}");
    }
}

#[test]
fn type25_incremental_friction_matches_compiled_source() {
    use sonium_fem::physics::solid::contact::type25_friction::{FrictionInput, evaluate_friction};
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/friction_reference.json"
    ))
    .unwrap();
    for row in reference["records"].as_array().unwrap() {
        let vector = |key: &str| std::array::from_fn(|i| row[key][i].as_f64().unwrap());
        let mut current = [1., 2., 3.];
        let input = FrictionInput {
            penetration: row["penetration"].as_f64().unwrap(),
            normal: vector("normal"),
            relative_velocity: vector("velocity"),
            normal_force: vector("normal_force"),
            candidate_stiffness: 200.,
            coefficient: 0.2,
            velocity_dt: 0.0075,
            dt: 0.01,
        };
        let actual = evaluate_friction(input, vector("previous"), &mut current).unwrap();
        let expected_force: [f64; 3] = vector("expected_force");
        let expected_current: [f64; 3] = vector("expected_current");
        for i in 0..3 {
            assert!(
                (actual.main_force[i] - expected_force[i]).abs() < 1e-14,
                "{row}"
            );
            assert!((current[i] - expected_current[i]).abs() < 1e-14, "{row}");
        }
        assert!(
            (actual.source_work - row["expected_work"].as_f64().unwrap()).abs() < 1e-14,
            "{row}"
        );
        let saved = current;
        assert!(
            evaluate_friction(
                FrictionInput {
                    normal: [2., 0., 0.],
                    ..input
                },
                vector("previous"),
                &mut current
            )
            .is_err()
        );
        assert_eq!(current, saved);
    }
}

#[test]
fn type25_solid_triangle_geometry_matches_compiled_source() {
    use sonium_fem::physics::solid::contact::type25_geometry::{
        SolidTriangleInput, solid_triangle,
    };
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/geometry_reference.json"
    ))
    .unwrap();
    for row in reference["records"].as_array().unwrap() {
        let input = SolidTriangleInput {
            vertices: [[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]],
            secondary: std::array::from_fn(|i| row["secondary"][i].as_f64().unwrap()),
            projected_coordinates: std::array::from_fn(|i| row["coordinates"][i].as_f64().unwrap()),
            nodal_gaps: [0.1, 0.2, 0.3],
            maximum_gap: 0.25,
            edge_bisectors: std::array::from_fn(|i| {
                std::array::from_fn(|j| row["bisectors"][i][j].as_f64().unwrap())
            }),
        };
        let actual = solid_triangle(input).unwrap();
        for (key, value) in [
            ("expected_penetration", actual.penetration),
            ("expected_distance", actual.distance),
            ("expected_gap", actual.gap),
        ] {
            assert!(
                (value - row[key].as_f64().unwrap()).abs() < 1e-14,
                "{key}: {row}"
            );
        }
        for i in 0..3 {
            assert!(
                (actual.normal[i] - row["expected_normal"][i].as_f64().unwrap()).abs() < 1e-14,
                "{row}"
            );
        }
        assert!((actual.weights.iter().sum::<f64>() - 1.).abs() < 1e-14);
        assert_eq!(actual.weights[3], 0.);
        assert!(
            solid_triangle(SolidTriangleInput {
                vertices: [[0.; 3]; 3],
                ..input
            })
            .is_err()
        );
    }
}

#[test]
fn type25_normals_preserve_source_single_precision() {
    use sonium_fem::physics::solid::contact::type25_normals::{
        shared_edge_bisector, triangle_geometry_bisectors, triangle_normal,
    };
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/normals_reference.json"
    ))
    .unwrap();
    for row in reference["records"].as_array().unwrap() {
        let vertices = std::array::from_fn(|i| {
            std::array::from_fn(|j| row["vertices"][i][j].as_f64().unwrap())
        });
        let normal = triangle_normal(vertices).unwrap();
        let neighbor = std::array::from_fn(|i| row["neighbor"][i].as_f64().unwrap() as f32);
        let edge = shared_edge_bisector(normal, neighbor).unwrap();
        let geometry = triangle_geometry_bisectors([edge; 3]).unwrap();
        for i in 0..3 {
            assert_eq!(
                normal[i],
                row["expected_face"][i].as_f64().unwrap() as f32,
                "{row}"
            );
            assert_eq!(
                edge[i],
                row["expected_edge"][i].as_f64().unwrap() as f32,
                "{row}"
            );
            assert_eq!(geometry[0][i], f64::from(edge[i]));
            assert!(
                (geometry[2][i] - row["expected_geometry_column5"][i].as_f64().unwrap()).abs()
                    < 1e-14,
                "{row}"
            );
        }
    }
    // This triangle is nondegenerate in f64 but collapses in source precision.
    assert!(triangle_normal([[1e8, 0., 0.], [1e8 + 1., 0., 0.], [1e8, 1., 0.]]).is_err());
    let original = tetra_material::TetraMaterialAssembly::original().unwrap();
    let mut count = 0;
    for face in original.surface.exposed_faces() {
        let vertices = std::array::from_fn(|i| original.position[&face.nodes[i]]);
        let normal = triangle_normal(vertices).unwrap();
        let norm = normal.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>();
        assert!((norm - 1.).abs() < 2e-7);
        count += 1;
    }
    assert_eq!(count, 688);
}

#[test]
fn type25_initial_neighbors_match_original_routines_on_full_surface() {
    use sonium_fem::physics::solid::contact::type25_neighbors::initial_solid_triangle_neighbors;
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/neighbors_reference.json"
    ))
    .unwrap();
    let original = tetra_material::TetraMaterialAssembly::original().unwrap();
    for row in reference["records"].as_array().unwrap() {
        let faces = row["faces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| std::array::from_fn(|i| f[i].as_u64().unwrap() as usize))
            .collect::<Vec<_>>();
        let actual = initial_solid_triangle_neighbors(&faces, &original.position).unwrap();
        assert_eq!(actual.len(), 688);
        for (i, neighbors) in actual.iter().enumerate() {
            for (edge, neighbor) in neighbors.iter().enumerate() {
                let expected = row["expected_neighbors"][i][edge]
                    .as_u64()
                    .map(|v| v as usize);
                assert_eq!(
                    neighbor.map(|p| p.0),
                    expected,
                    "{} face {i} edge {edge}",
                    row["label"]
                );
                if let Some((j, e)) = *neighbor {
                    assert_eq!(actual[j][e], Some((i, edge)));
                    assert_eq!(faces[i][edge], faces[j][(e + 1) % 3]);
                    assert_eq!(faces[i][(edge + 1) % 3], faces[j][e]);
                }
            }
        }
    }
}

#[test]
fn type25_triangle_projection_matches_compiled_source() {
    use sonium_fem::physics::solid::contact::type25_projection::project_triangle;
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/projection_reference.json"
    ))
    .unwrap();
    for row in reference["records"].as_array().unwrap() {
        let vertices = std::array::from_fn(|i| {
            std::array::from_fn(|j| row["vertices"][i][j].as_f64().unwrap())
        });
        let point = std::array::from_fn(|i| row["point"][i].as_f64().unwrap());
        let actual = project_triangle(vertices, point).unwrap();
        for (key, values) in [
            ("expected_plane", actual.plane_coordinates),
            ("expected_closest", actual.closest_coordinates),
        ] {
            for (i, value) in values.iter().enumerate() {
                let expected = row[key][i].as_f64().unwrap();
                assert!(
                    (value - expected).abs() <= 1e-14 * expected.abs().max(1.),
                    "{key}: {row}"
                );
            }
        }
        let expected = row["expected_squared_distance"].as_f64().unwrap();
        assert!(
            (actual.squared_distance - expected).abs() <= 1e-14 * expected.abs().max(1.),
            "{row}"
        );
        assert_eq!(
            actual.outside_plane_projection,
            row["expected_outside"].as_bool().unwrap()
        );
    }
    assert!(project_triangle([[0.; 3]; 3], [0.; 3]).is_err());
}

#[test]
fn original_opposite_face_edges_preserve_zero_bisector_geometry() {
    use sonium_fem::physics::solid::contact::{
        type25_geometry::{SolidTriangleInput, solid_triangle},
        type25_neighbors::initial_solid_triangle_neighbors,
        type25_normals::{shared_edge_bisector, triangle_geometry_bisectors, triangle_normal},
    };
    let original = tetra_material::TetraMaterialAssembly::original().unwrap();
    let faces = original
        .surface
        .exposed_faces()
        .map(|f| std::array::from_fn(|i| f.nodes[i]))
        .collect::<Vec<[usize; 3]>>();
    let neighbors = initial_solid_triangle_neighbors(&faces, &original.position).unwrap();
    let surface = sonium_fem::physics::solid::contact::type25_surface::ClosedSolidSurface::new(
        faces.clone(),
        &original.position,
    )
    .unwrap();
    let normals = faces
        .iter()
        .map(|f| triangle_normal(f.map(|n| original.position[&n])).unwrap())
        .collect::<Vec<_>>();
    let mut count = 0;
    for (i, face) in faces.iter().enumerate() {
        let bisectors = std::array::from_fn(|edge| {
            let (j, _) = neighbors[i][edge].unwrap();
            shared_edge_bisector(normals[i], normals[j]).unwrap()
        });
        let geometry_bisectors = triangle_geometry_bisectors(bisectors).unwrap();
        let vertices = face.map(|n| original.position[&n]);
        for edge in 0..3 {
            if bisectors[edge] != [0.; 3] {
                continue;
            }
            // Synthetic inward edge-midpoint probes exercise the actual original
            // topology; they are not a transient contact-search result.
            let secondary = std::array::from_fn(|k| {
                0.5 * (vertices[edge][k] + vertices[(edge + 1) % 3][k])
                    - 0.1 * f64::from(normals[i][k])
            });
            let coordinates = [[0.5, 0.5], [0., 0.5], [0.5, 0.]][edge];
            let result = solid_triangle(SolidTriangleInput {
                vertices,
                secondary,
                projected_coordinates: coordinates,
                nodal_gaps: [0.; 3],
                maximum_gap: 1.,
                edge_bisectors: geometry_bisectors,
            })
            .unwrap();
            assert_eq!(result.normal, [0.; 3]);
            let selected = surface.sample(i, secondary, [0.; 3], 1.).unwrap();
            assert_eq!(selected.geometry.normal, result.normal);
            assert!((selected.geometry.penetration - result.penetration).abs() < 1e-14);
            assert!(result.penetration > 0.);
            count += 1;
        }
    }
    assert_eq!(count, 720);
}

#[test]
fn type25_solid_cone_admission_matches_compiled_source() {
    use sonium_fem::physics::solid::contact::type25_projection::project_solid_candidate;
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/cones_reference.json"
    ))
    .unwrap();
    for row in reference["records"].as_array().unwrap() {
        let point = std::array::from_fn(|i| row["point"][i].as_f64().unwrap());
        let bisectors = std::array::from_fn(|i| {
            std::array::from_fn(|j| row["bisectors"][i][j].as_f64().unwrap())
        });
        let neighbors = std::array::from_fn(|i| row["neighbors"][i].as_bool().unwrap());
        let result = project_solid_candidate(
            [[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]],
            point,
            bisectors,
            neighbors,
        )
        .unwrap();
        assert_eq!(
            result.far,
            std::array::from_fn(|i| row["expected_far"][i].as_u64().unwrap() as u8),
            "{row}"
        );
        assert_eq!(
            result.cone_allows_contact(),
            row["expected_allows"].as_bool().unwrap(),
            "{row}"
        );
        for i in 0..3 {
            match (result.cone_sides[i], row["expected_sides"][i].as_f64()) {
                (Some(actual), Some(expected)) => {
                    assert!((actual - expected).abs() < 1e-14, "{row}")
                }
                (None, None) => {}
                other => panic!("cone branch mismatch: {other:?}; {row}"),
            }
        }
    }
}

#[test]
fn original_closed_surface_updates_geometry_without_repairing_adjacency() {
    use sonium_fem::physics::solid::contact::{
        type25_normals::triangle_normal, type25_surface::ClosedSolidSurface,
    };
    let original = tetra_material::TetraMaterialAssembly::original().unwrap();
    let faces = original
        .surface
        .exposed_faces()
        .map(|f| std::array::from_fn(|i| f.nodes[i]))
        .collect::<Vec<[usize; 3]>>();
    let mut surface = ClosedSolidSurface::new(faces.clone(), &original.position).unwrap();
    let adjacency = surface.neighbors().to_vec();
    let mut samples = Vec::new();
    for (i, face) in faces.iter().enumerate() {
        let vertices = face.map(|n| original.position[&n]);
        let normal = triangle_normal(vertices).unwrap();
        let point = std::array::from_fn(|k| {
            (vertices[0][k] + vertices[1][k] + vertices[2][k]) / 3. - 0.1 * f64::from(normal[k])
        });
        let result = surface.sample(i, point, [0.; 3], 1.).unwrap();
        assert!(result.projection.cone_allows_contact());
        assert!((result.penetration_after_cone() - 0.1).abs() < 1e-12);
        samples.push((point, result));
    }
    // Cyclic coordinate rotation and integer translation are exact for the
    // original mesh and preserve the source's f32 coordinate representation.
    let transform = |p: [f64; 3]| [p[2] + 8., p[0] - 16., p[1] + 4.];
    let mut moved = original
        .position
        .iter()
        .map(|(&id, &p)| (id, transform(p)))
        .collect::<std::collections::BTreeMap<_, _>>();
    surface.update_positions(&moved).unwrap();
    assert_eq!(surface.neighbors(), adjacency);
    assert_eq!(surface.faces(), faces);
    for (i, (point, before)) in samples.iter().enumerate() {
        let after = surface.sample(i, transform(*point), [0.; 3], 1.).unwrap();
        assert!((after.penetration_after_cone() - before.penetration_after_cone()).abs() < 1e-12);
        let expected = [
            before.geometry.normal[2],
            before.geometry.normal[0],
            before.geometry.normal[1],
        ];
        for (a, b) in after.geometry.normal.iter().zip(expected) {
            assert!((a - b).abs() < 1e-14);
        }
    }
    let point = transform(samples[0].0);
    let before = surface.sample(0, point, [0.; 3], 1.).unwrap();
    moved.remove(&faces[0][0]);
    assert!(surface.update_positions(&moved).is_err());
    assert_eq!(surface.sample(0, point, [0.; 3], 1.).unwrap(), before);
    assert_eq!(surface.neighbors(), adjacency);
}

#[test]
fn retained_sliding_matches_source_cutoff_and_exact_ties() {
    use sonium_fem::physics::solid::contact::type25_selection::{
        SlidingCandidate, SlidingSelection,
    };
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/sliding_reference.json"
    ))
    .unwrap();
    let candidate = |row: &serde_json::Value| SlidingCandidate {
        global_segment: row[0].as_u64().unwrap() as usize,
        local_segment: row[1].as_u64().unwrap() as usize,
        subtriangle: row[2].as_u64().unwrap() as u8,
        distance_squared: row[3].as_f64().unwrap(),
    };
    for record in reference["records"].as_array().unwrap() {
        let retained = candidate(&record["retained"]);
        let mut selection = SlidingSelection::new(retained).unwrap();
        for (input, expected) in record["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .zip(record["expected"].as_array().unwrap())
        {
            selection.consider(candidate(input)).unwrap();
            let actual = selection.selected();
            assert_eq!(
                actual.global_segment,
                expected["global_segment"].as_u64().unwrap() as usize
            );
            assert_eq!(
                actual.local_segment,
                expected["local_segment"].as_u64().unwrap() as usize
            );
            assert_eq!(
                actual.subtriangle,
                expected["subtriangle"].as_u64().unwrap() as u8
            );
            assert_eq!(
                selection.best_distance_squared(),
                expected["best_distance_squared"].as_f64().unwrap()
            );
        }
        for invalid in [
            SlidingCandidate {
                distance_squared: f64::NAN,
                ..retained
            },
            SlidingCandidate {
                distance_squared: -1.,
                ..retained
            },
            SlidingCandidate {
                global_segment: 0,
                ..retained
            },
            SlidingCandidate {
                local_segment: 0,
                ..retained
            },
            SlidingCandidate {
                subtriangle: 0,
                ..retained
            },
        ] {
            let before = selection;
            assert!(selection.consider(invalid).is_err());
            assert_eq!(selection, before);
            assert!(SlidingSelection::new(invalid).is_err());
        }
    }
}

#[test]
fn secondary_shell_solid_gaps_match_source_and_original_interfaces() {
    use sonium_fem::physics::solid::contact::type25_gap::{
        MainGapSegment, initial_shell_solid_secondary_gaps,
    };
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/secondary_gap_reference.json"
    ))
    .unwrap();
    let original = tetra_material::TetraMaterialAssembly::original().unwrap();
    for row in reference["records"].as_array().unwrap() {
        let half = row["half_thickness"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(n, t)| (n.parse().unwrap(), t.as_f64().unwrap()))
            .collect();
        let segments = row["faces"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(i, f)| MainGapSegment {
                nodes: std::array::from_fn(|j| f[j].as_u64().unwrap() as usize),
                solid: row["solid"][i].as_bool().unwrap(),
            })
            .collect::<Vec<_>>();
        let nodes = row["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_u64().unwrap() as usize)
            .collect::<Vec<_>>();
        let gaps = initial_shell_solid_secondary_gaps(
            &half,
            &segments,
            &nodes,
            row["scale"].as_f64().unwrap(),
            row["maximum"].as_f64().unwrap(),
            row["exclude"].as_bool().unwrap(),
        )
        .unwrap();
        for (&node, expected) in nodes.iter().zip(row["expected"].as_array().unwrap()) {
            assert_eq!(
                gaps[&node],
                expected.as_f64().unwrap(),
                "node {node}, {}",
                row["label"]
            );
        }
        match row["label"].as_str().unwrap() {
            "original_self" => assert_eq!(original.contact_interfaces[0].secondary_gaps, gaps),
            "original_cross" => assert_eq!(original.contact_interfaces[1].secondary_gaps, gaps),
            _ => {}
        }
        assert!(initial_shell_solid_secondary_gaps(&half, &segments, &[0], 1., 1., true).is_err());
        assert!(initial_shell_solid_secondary_gaps(&half, &[], &nodes, 1., 1., true).is_err());
    }
    assert_eq!(original.contact_interfaces[0].secondary_gaps.len(), 220);
    assert_eq!(original.contact_interfaces[1].secondary_gaps.len(), 408);
    for &node in original.fixed_shells.nodal_mass.keys() {
        assert_eq!(original.contact_interfaces[1].secondary_gaps[&node], 0.75);
    }
}

#[test]
fn type25_segments_match_source_order_orientation_membership_and_shell_links() {
    use sonium_fem::physics::solid::contact::{
        type25_membership::SurfaceMembership,
        type25_segments::{SurfaceSegment, prepare_segments},
    };
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/segments_reference.json"
    ))
    .unwrap();
    for record in reference["records"].as_array().unwrap() {
        let input: Vec<_> = record["segments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| SurfaceSegment {
                nodes: std::array::from_fn(|i| r[i].as_u64().unwrap() as usize),
                source_type: r[4].as_u64().unwrap() as u8,
                membership: match r[5].as_u64().unwrap() {
                    0 => SurfaceMembership::Neither,
                    1 => SurfaceMembership::First,
                    2 => SurfaceMembership::Second,
                    3 => SurfaceMembership::Both,
                    _ => unreachable!(),
                },
            })
            .collect();
        let prepared = prepare_segments(&input).unwrap();
        let expected = record["expected"].as_array().unwrap();
        assert_eq!(prepared.len(), expected.len());
        for (index, (segment, row)) in prepared.iter().zip(expected).enumerate() {
            assert_eq!(
                segment.nodes,
                std::array::from_fn(|i| row[i].as_u64().unwrap() as usize)
            );
            assert_eq!(segment.segment_type, row[4].as_i64().unwrap() as i32);
            assert_eq!(segment.membership as u64, row[5].as_u64().unwrap());
            if segment.segment_type != 0 {
                let other = segment.segment_type.unsigned_abs() as usize - 1;
                assert_eq!(
                    prepared[other].segment_type.unsigned_abs() as usize,
                    index + 1
                );
                assert_eq!(prepared[other].input_index, segment.input_index);
            }
            let original = input[segment.input_index].nodes;
            assert_eq!(
                segment.nodes,
                if segment.segment_type < 0 {
                    [original[1], original[0], original[3], original[2]]
                } else {
                    original
                }
            );
        }
        if record["label"]
            .as_str()
            .unwrap()
            .starts_with("exact_stable_ties")
        {
            assert_eq!(prepared[0].input_index, 0);
        }
    }
    assert!(prepare_segments(&[]).is_err());
    for (nodes, source_type) in [([0, 1, 2, 2], 1), ([1, 2, 3, 4], 4), ([1, 2, 3, 4], 8)] {
        assert!(
            prepare_segments(&[SurfaceSegment {
                nodes,
                source_type,
                membership: SurfaceMembership::First,
            }])
            .is_err()
        );
    }
}

#[test]
fn original_tetra_faces_match_source_reader_and_surface_buffer() {
    use sonium_fem::physics::solid::contact::type25_segments::tetrahedron_surface_faces;
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/tetra_faces_reference.json"
    ))
    .unwrap();
    for row in reference["records"].as_array().unwrap() {
        let nodes = std::array::from_fn(|i| row["nodes"][i].as_u64().unwrap() as usize);
        let positions: [[f64; 3]; 4] = std::array::from_fn(|i| {
            std::array::from_fn(|j| row["positions"][i][j].as_f64().unwrap())
        });
        let faces = tetrahedron_surface_faces(nodes, positions).unwrap();
        let expected = std::array::from_fn(|i| {
            std::array::from_fn(|j| row["expected"][i][j].as_u64().unwrap() as usize)
        });
        assert_eq!(faces, expected, "{}", row["label"]);
        // Orientation is physical as well as source-compatible: every normal
        // points away from the opposite vertex, including both input signs.
        for face in faces {
            let p = face.map(|n| positions[nodes.iter().position(|&id| id == n).unwrap()]);
            let opposite = positions[nodes.iter().position(|n| !face.contains(n)).unwrap()];
            let a: [f64; 3] = std::array::from_fn(|i| p[1][i] - p[0][i]);
            let b: [f64; 3] = std::array::from_fn(|i| p[2][i] - p[0][i]);
            let normal = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
            assert!(
                (0..3)
                    .map(|i| normal[i] * (opposite[i] - p[0][i]))
                    .sum::<f64>()
                    < 0.
            );
        }
    }
    assert!(tetrahedron_surface_faces([1, 2, 3, 4], [[0.; 3]; 4]).is_err());
    assert!(tetrahedron_surface_faces([1, 1, 3, 4], [[0.; 3]; 4]).is_err());
}

#[test]
fn original_segment_ids_match_actual_starter_listing() {
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/starter_segments_reference.json"
    ))
    .unwrap();
    let original = tetra_material::TetraMaterialAssembly::original().unwrap();
    for interface in &original.contact_interfaces {
        let printed = reference["interfaces"][interface.id.to_string()]
            .as_array()
            .unwrap();
        let expected_length = if interface.id == 1 { 1784 } else { 2144 };
        assert_eq!(interface.segments.len(), expected_length);
        for (index, row) in printed.iter().enumerate() {
            let actual = &interface.segments[index];
            assert_eq!(actual.global_segment, index + 1);
            assert_eq!(
                actual.prepared.nodes,
                std::array::from_fn(|i| row[i].as_u64().unwrap() as usize),
                "interface {}, segment {}",
                interface.id,
                index + 1
            );
            assert_eq!(actual.prepared.membership, interface.main[&actual.face]);
        }
        for (index, segment) in interface.segments.iter().enumerate() {
            assert_eq!(segment.global_segment, index + 1);
            let link = segment.prepared.segment_type;
            if link == 0 {
                continue;
            }
            let opposite = &interface.segments[link.unsigned_abs() as usize - 1];
            assert_eq!(opposite.face, segment.face);
            assert_eq!(
                opposite.prepared.segment_type.unsigned_abs() as usize,
                segment.global_segment
            );
            assert_eq!(opposite.prepared.membership, segment.prepared.membership);
        }
    }
}

#[test]
fn activated_segment_orientation_matches_source_owner_state_and_zero_ties() {
    use sonium_fem::physics::solid::contact::type25_segments::orient_activated_solid_segment;
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/activation_orientation_reference.json"
    ))
    .unwrap();
    for row in reference["records"].as_array().unwrap() {
        let nodes = std::array::from_fn(|i| row["nodes"][i].as_u64().unwrap() as usize);
        let owner = row["owner"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_u64().unwrap() as usize)
            .collect::<Vec<_>>();
        let positions = row["positions"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(n, p)| {
                (
                    n.parse::<usize>().unwrap(),
                    std::array::from_fn(|i| p[i].as_f64().unwrap()),
                )
            })
            .collect();
        let active = row["active"].as_bool().unwrap();
        let result = orient_activated_solid_segment(nodes, &owner, active, &positions).unwrap();
        let expected = std::array::from_fn(|i| row["expected"][i].as_u64().unwrap() as usize);
        assert_eq!(result, expected, "{row}");
        let mut incomplete = positions.clone();
        incomplete.remove(&owner[0]);
        assert!(orient_activated_solid_segment(nodes, &owner, active, &incomplete).is_err());
        assert!(orient_activated_solid_segment(nodes, &[], active, &positions).is_err());
    }
}

#[test]
fn original_erosion_updates_segment_activity_once_and_preserves_ids() {
    use tetra_material::ContactFace;
    let model: serde_json::Value =
        serde_json::from_str(include_str!("../decks/type25_original/tetra4/model.json")).unwrap();
    let elements: Vec<_> = model["elements"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["kind"] == "TETRA4")
        .map(|e| {
            (
                e["id"].as_u64().unwrap() as usize,
                e["nodes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|n| n.as_u64().unwrap() as usize)
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let original = tetra_material::TetraMaterialAssembly::original().unwrap();
    let key = *original
        .solid_face_slots
        .iter()
        .find(|(_, (_, k))| *k < 0.)
        .unwrap()
        .0;
    let owners: Vec<_> = elements
        .iter()
        .filter(|(_, nodes)| key.iter().all(|n| nodes.contains(n)))
        .map(|(id, _)| *id)
        .collect();
    assert_eq!(owners.len(), 2);
    for removed in owners {
        let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
        let before: Vec<_> = assembly
            .contact_interfaces
            .iter()
            .map(|interface| {
                interface
                    .segments
                    .iter()
                    .map(|s| (s.global_segment, s.face, s.nodes, s.stiffness))
                    .collect::<Vec<_>>()
            })
            .collect();
        let changes = assembly.erode_elements(&[removed, removed]).unwrap();
        assert_eq!(changes.removed_elements, 1);
        assert!(!changes.activated.is_empty());
        let exposed: std::collections::BTreeMap<_, _> = assembly
            .surface
            .exposed_faces()
            .map(|face| {
                let mut nodes = face.nodes.clone();
                nodes.sort_unstable();
                (nodes, face.element)
            })
            .collect();
        for (j, interface) in assembly.contact_interfaces.iter().enumerate() {
            for (i, segment) in interface.segments.iter().enumerate() {
                let (id, face, old_nodes, old_stiffness) = before[j][i];
                assert_eq!((segment.global_segment, segment.face), (id, face));
                assert_eq!(segment.prepared.nodes, old_nodes);
                match face {
                    ContactFace::ShellElement(_) => assert_eq!(
                        (segment.nodes, segment.stiffness),
                        (old_nodes, old_stiffness)
                    ),
                    ContactFace::SolidSlot(_) => {
                        let mut key = segment.nodes[..3].to_vec();
                        key.sort_unstable();
                        assert_eq!(segment.stiffness > 0., exposed.contains_key(&key));
                        if changes.activated.contains(&(interface.id, id)) {
                            assert_eq!(segment.stiffness, old_stiffness.abs());
                            assert!(
                                segment.nodes == old_nodes
                                    || segment.nodes
                                        == [old_nodes[1], old_nodes[0], old_nodes[2], old_nodes[3]]
                            );
                            let survivor = exposed[&key];
                            let owner_nodes =
                                &elements.iter().find(|(id, _)| *id == survivor).unwrap().1;
                            let opposite = *owner_nodes.iter().find(|n| !key.contains(n)).unwrap();
                            let p = segment.nodes.map(|n| assembly.position[&n]);
                            let a: [f64; 3] = std::array::from_fn(|d| p[1][d] - p[0][d]);
                            let b: [f64; 3] = std::array::from_fn(|d| p[2][d] - p[0][d]);
                            let normal = [
                                a[1] * b[2] - a[2] * b[1],
                                a[2] * b[0] - a[0] * b[2],
                                a[0] * b[1] - a[1] * b[0],
                            ];
                            assert!((0..3).map(|d| normal[d]*(assembly.position[&opposite][d]-p[0][d])).sum::<f64>() < 0.);
                        }
                    }
                }
            }
        }
        assert_eq!(
            assembly.erode_elements(&[removed]).unwrap(),
            Default::default()
        );
        assert!(assembly.erode_elements(&[usize::MAX]).is_err());
        let remaining: Vec<_> = elements.iter().map(|(id, _)| *id).collect();
        let final_changes = assembly.erode_elements(&remaining).unwrap();
        assert_eq!(final_changes.removed_elements, 719);
        assert!(final_changes.activated.is_empty());
        assert_eq!(assembly.surface.exposed_faces().count(), 0);
        for interface in &assembly.contact_interfaces {
            for segment in &interface.segments {
                if matches!(segment.face, ContactFace::SolidSlot(_)) {
                    assert_eq!(segment.stiffness, 0.);
                } else {
                    assert!(segment.stiffness > 0.);
                }
            }
        }
        assert_eq!(
            assembly.erode_elements(&remaining).unwrap(),
            Default::default()
        );
    }
}

#[test]
fn original_contact_erosion_rejects_missing_geometry_without_partial_updates() {
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let model: serde_json::Value =
        serde_json::from_str(include_str!("../decks/type25_original/tetra4/model.json")).unwrap();
    let key = *assembly
        .solid_face_slots
        .iter()
        .find(|(_, (_, k))| *k < 0.)
        .unwrap()
        .0;
    let mut owners: Vec<_> = model["elements"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| {
            e["kind"] == "TETRA4"
                && key.iter().all(|n| {
                    e["nodes"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|id| id.as_u64() == Some(*n as u64))
                })
        })
        .map(|e| e["id"].as_u64().unwrap() as usize)
        .collect();
    owners.sort_unstable();
    let snapshot = |assembly: &tetra_material::TetraMaterialAssembly| {
        assembly
            .contact_interfaces
            .iter()
            .flat_map(|interface| interface.segments.iter().map(|s| (s.nodes, s.stiffness)))
            .collect::<Vec<_>>()
    };
    let before = snapshot(&assembly);
    let position = assembly.position.remove(&key[0]).unwrap();
    assert!(assembly.erode_elements(&[owners[1]]).is_err());
    assert_eq!(snapshot(&assembly), before);
    assert_eq!(assembly.surface.exposed_faces().count(), 688);
    assembly.position.insert(key[0], position);
    assert_eq!(
        assembly
            .erode_elements(&[owners[1]])
            .unwrap()
            .removed_elements,
        1
    );
}

#[test]
fn engine_neighbor_repair_matches_source_and_preserves_reciprocal_reservations() {
    use sonium_fem::physics::solid::contact::type25_neighbor_repair::{
        RepairSegment, repair_solid_neighbors,
    };
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/neighbor_repair_reference.json"
    ))
    .unwrap();
    for row in reference["records"].as_array().unwrap() {
        let segments: Vec<_> = row["segments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| RepairSegment {
                global_segment: s["global_segment"].as_u64().unwrap() as usize,
                nodes: std::array::from_fn(|i| s["nodes"][i].as_u64().unwrap() as usize),
                active: s["active"].as_bool().unwrap(),
                solid: s["solid"].as_bool().unwrap(),
            })
            .collect();
        let positions = row["positions"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(n, p)| {
                (
                    n.parse().unwrap(),
                    std::array::from_fn(|i| p[i].as_f64().unwrap()),
                )
            })
            .collect();
        let links = |v: &serde_json::Value| {
            v.as_array()
                .unwrap()
                .iter()
                .map(|edges| {
                    std::array::from_fn(|i| {
                        let s = edges[i][0].as_u64().unwrap() as usize;
                        if s == 0 {
                            None
                        } else {
                            Some((s - 1, edges[i][1].as_u64().unwrap() as usize - 1))
                        }
                    })
                })
                .collect::<Vec<_>>()
        };
        let previous = links(&row["previous"]);
        let new: Vec<_> = row["newly_activated"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let repaired = repair_solid_neighbors(&segments, &positions, &previous, &new).unwrap();
        assert_eq!(repaired, links(&row["expected"]), "{}", row["label"]);
        for (i, edges) in repaired.iter().enumerate() {
            for (e, &link) in edges.iter().enumerate() {
                if let Some((j, f)) = link {
                    assert_eq!(repaired[j][f], Some((i, e)));
                }
            }
        }
        assert_eq!(
            repair_solid_neighbors(&segments, &positions, &repaired, &[]).unwrap(),
            repaired
        );
        let mut missing = positions.clone();
        missing.remove(&segments.iter().find(|s| s.active).unwrap().nodes[0]);
        assert!(repair_solid_neighbors(&segments, &missing, &previous, &new).is_err());
        assert!(
            repair_solid_neighbors(&segments, &positions, &previous, &[segments.len()]).is_err()
        );
    }
}

#[test]
fn original_stored_solid_neighbors_match_starter_and_repair_on_deletion() {
    use tetra_material::ContactFace;
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/neighbors_reference.json"
    ))
    .unwrap();
    let row = reference["records"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["label"] == "actual_starter_exterior_order")
        .unwrap();
    for interface in &assembly.contact_interfaces {
        let selected: Vec<_> = interface
            .segments
            .iter()
            .enumerate()
            .filter(|(_, s)| matches!(s.face, ContactFace::SolidSlot(_)) && s.stiffness > 0.)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(selected.len(), 688);
        for (i, &index) in selected.iter().enumerate() {
            let face = interface.segments[index].nodes;
            assert_eq!(
                &face[..3],
                &std::array::from_fn::<_, 3, _>(|j| row["faces"][i][j].as_u64().unwrap() as usize)
            );
            for (e, slot) in [0, 1, 3].into_iter().enumerate() {
                let expected = row["expected_neighbors"][i][e]
                    .as_u64()
                    .map(|j| selected[j as usize]);
                assert_eq!(
                    interface.segment_neighbors[index][slot].map(|(j, _)| j),
                    expected
                );
            }
            assert!(interface.segment_neighbors[index][2].is_none());
        }
    }
    let before: Vec<_> = assembly
        .contact_interfaces
        .iter()
        .map(|i| i.segment_neighbors.clone())
        .collect();
    let model: serde_json::Value =
        serde_json::from_str(include_str!("../decks/type25_original/tetra4/model.json")).unwrap();
    let removed = model["elements"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["kind"] == "TETRA4")
        .unwrap()["id"]
        .as_u64()
        .unwrap() as usize;
    let changes = assembly.erode_elements(&[removed]).unwrap();
    assert!(!changes.activated.is_empty());
    for (which, interface) in assembly.contact_interfaces.iter().enumerate() {
        for (i, segment) in interface.segments.iter().enumerate() {
            if segment.stiffness <= 0. {
                assert_eq!(interface.segment_neighbors[i], [None; 4]);
            }
            for (e, &link) in interface.segment_neighbors[i].iter().enumerate() {
                if let Some((j, f)) = link {
                    assert!(segment.stiffness > 0. && interface.segments[j].stiffness > 0.);
                    assert_eq!(interface.segment_neighbors[j][f], Some((i, e)));
                    let mut a = [segment.nodes[e], segment.nodes[(e + 1) % 4]];
                    let n = interface.segments[j].nodes;
                    let mut b = [n[f], n[(f + 1) % 4]];
                    a.sort_unstable();
                    b.sort_unstable();
                    assert_eq!(a, b);
                }
                if let Some((j, f)) = before[which][i][e]
                    && segment.stiffness > 0.
                    && interface.segments[j].stiffness > 0.
                {
                    assert_eq!(link, Some((j, f)), "unaffected reservation changed");
                }
            }
        }
    }
    let after: Vec<_> = assembly
        .contact_interfaces
        .iter()
        .map(|i| i.segment_neighbors.clone())
        .collect();
    assembly.erode_elements(&[removed]).unwrap();
    assert_eq!(
        assembly
            .contact_interfaces
            .iter()
            .map(|i| i.segment_neighbors.clone())
            .collect::<Vec<_>>(),
        after
    );
}

#[test]
fn original_neighbor_repair_failure_rolls_back_entire_erosion_update() {
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let before: Vec<_> = assembly
        .contact_interfaces
        .iter()
        .map(|interface| {
            (
                interface.segment_neighbors.clone(),
                interface
                    .segments
                    .iter()
                    .map(|s| (s.nodes, s.stiffness))
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let model: serde_json::Value =
        serde_json::from_str(include_str!("../decks/type25_original/tetra4/model.json")).unwrap();
    let removed = model["elements"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["kind"] == "TETRA4")
        .unwrap()["id"]
        .as_u64()
        .unwrap() as usize;
    // Solid activation geometry remains present; failure occurs later while
    // repair evaluates active shell candidates in the second interface.
    let node = *assembly.fixed_shells.nodal_mass.keys().next().unwrap();
    let position = assembly.position.remove(&node).unwrap();
    assert!(assembly.erode_elements(&[removed]).is_err());
    assert_eq!(assembly.surface.exposed_faces().count(), 688);
    for (interface, (neighbors, segments)) in assembly.contact_interfaces.iter().zip(before) {
        assert_eq!(interface.segment_neighbors, neighbors);
        assert_eq!(
            interface
                .segments
                .iter()
                .map(|s| (s.nodes, s.stiffness))
                .collect::<Vec<_>>(),
            segments
        );
    }
    assembly.position.insert(node, position);
    assert_eq!(
        assembly
            .erode_elements(&[removed])
            .unwrap()
            .removed_elements,
        1
    );
}

#[test]
fn stored_solid_normals_refresh_after_motion_and_erosion() {
    use sonium_fem::physics::solid::contact::type25_normals::triangle_normal;
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let mut zeros = 0;
    for interface in &assembly.contact_interfaces {
        let normals = interface.solid_normals(&assembly.position).unwrap();
        assert_eq!(normals.iter().flatten().count(), 688);
        zeros += normals
            .iter()
            .flatten()
            .flat_map(|n| n.edges)
            .filter(|e| *e == [0.; 3])
            .count();
    }
    assert!(zeros > 0, "opposite normals must remain zero");
    for p in assembly.position.values_mut() {
        p[2] += 0.013 * p[0] * p[1];
    }
    let model: serde_json::Value =
        serde_json::from_str(include_str!("../decks/type25_original/tetra4/model.json")).unwrap();
    let removed = model["elements"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["kind"] == "TETRA4")
        .unwrap()["id"]
        .as_u64()
        .unwrap() as usize;
    assembly.erode_elements(&[removed]).unwrap();
    for interface in &assembly.contact_interfaces {
        let normals = interface.solid_normals(&assembly.position).unwrap();
        for (segment, geometry) in interface.segments.iter().zip(normals) {
            if let Some(geometry) = geometry {
                assert!(segment.stiffness > 0.);
                assert_eq!(
                    geometry.face,
                    triangle_normal(std::array::from_fn(|j| assembly.position[&segment.nodes[j]]))
                        .unwrap()
                );
                assert!(geometry.edges.iter().flatten().all(|v| v.is_finite()));
            }
        }
    }
}

#[test]
fn unpaired_solid_edges_use_outward_normals_and_invalid_links_fail() {
    use sonium_fem::physics::solid::contact::{
        type25_neighbor_repair::RepairSegment, type25_normals::refresh_solid_triangle_normals,
    };
    let positions = [(1, [0., 0., 0.]), (2, [1., 0., 0.]), (3, [0., 1., 0.])]
        .into_iter()
        .collect();
    let segments = [
        RepairSegment {
            global_segment: 17,
            nodes: [1, 2, 3, 3],
            active: true,
            solid: true,
        },
        RepairSegment {
            global_segment: 21,
            nodes: [2, 1, 3, 3],
            active: true,
            solid: true,
        },
    ];
    let mut links = [[None; 4]; 2];
    let geometry = refresh_solid_triangle_normals(&segments, &positions, &links).unwrap();
    assert_eq!(geometry[0].unwrap().edges[0], [0., -1., 0.]);
    assert_eq!(geometry[0].unwrap().edges[2], [-1., 0., 0.]);
    assert!(geometry[0].unwrap().edges[1][0] > 0.7);
    assert_eq!(
        geometry[0].unwrap().edges[1][0],
        geometry[0].unwrap().edges[1][1]
    );
    links[0][0] = Some((1, 0));
    assert!(refresh_solid_triangle_normals(&segments, &positions, &links).is_err());
    links[1][0] = Some((0, 0));
    let geometry = refresh_solid_triangle_normals(&segments, &positions, &links).unwrap();
    assert_eq!(geometry[0].unwrap().edges[0], [0.; 3]);
    assert_eq!(geometry[1].unwrap().edges[0], [0.; 3]);
    let mut inactive = segments;
    inactive[1].active = false;
    assert!(refresh_solid_triangle_normals(&inactive, &positions, &links).is_err());
    links[0][0] = Some((99, 0));
    assert!(refresh_solid_triangle_normals(&segments, &positions, &links).is_err());
}

#[test]
fn shell_face_normals_match_original_source_blocks() {
    use sonium_fem::physics::solid::contact::type25_normals::shell_face_normals;
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/shell_normals_reference.json"
    ))
    .unwrap();
    assert_eq!(fixture["records"].as_array().unwrap().len(), 185);
    for record in fixture["records"].as_array().unwrap() {
        let vertices: Vec<[f64; 3]> = record["vertices"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| std::array::from_fn(|i| p[i].as_f64().unwrap()))
            .collect();
        let actual = shell_face_normals(&vertices).unwrap();
        for (side, columns) in [("front", actual.front), ("reverse", actual.reverse)] {
            for (j, normal) in columns.iter().enumerate() {
                for (k, &component) in normal.iter().enumerate() {
                    assert_eq!(
                        component,
                        record[side][j][k].as_f64().unwrap() as f32,
                        "{} {side} {j} {k}",
                        record["label"]
                    );
                }
            }
        }
    }
    assert!(shell_face_normals(&[[0.; 3]; 2]).is_err());
    assert!(shell_face_normals(&[[f64::NAN; 3]; 4]).is_err());
    assert!(shell_face_normals(&[[f64::MAX; 3]; 4]).is_err());
    assert!(shell_face_normals(&[[f64::from(f32::MAX); 3]; 4]).is_err());
}

#[test]
fn original_shell_normal_table_preserves_source_side_indices() {
    use tetra_material::ContactFace;
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/shell_normals_reference.json"
    ))
    .unwrap();
    for interface in &assembly.contact_interfaces {
        let normals = interface.shell_normals(&assembly.position).unwrap();
        let mut count = 0;
        for (i, segment) in interface.segments.iter().enumerate() {
            if let ContactFace::ShellElement(id) = segment.face {
                count += 1;
                let label = format!("original_shell_{id}");
                let record = fixture["records"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|r| r["label"] == label)
                    .unwrap();
                let side = if segment.prepared.segment_type > 0 {
                    "front"
                } else {
                    "reverse"
                };
                let expected: [[f32; 3]; 4] = std::array::from_fn(|j| {
                    std::array::from_fn(|k| record[side][j][k].as_f64().unwrap() as f32)
                });
                assert_eq!(normals[i], expected);
            } else {
                assert_eq!(normals[i], [[0.; 3]; 4]);
            }
        }
        assert_eq!(count, if interface.id == 1 { 0 } else { 360 });
    }
    let shell_node = assembly.fixed_shells.faces[0].nodes[0];
    assembly.position.remove(&shell_node);
    assert!(
        assembly.contact_interfaces[1]
            .shell_normals(&assembly.position)
            .is_err()
    );
}

#[test]
fn mixed_startup_neighbors_match_source_on_shells_and_junctions() {
    use sonium_fem::physics::solid::contact::type25_neighbors::initial_segment_neighbors;
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/mixed_neighbors_reference.json"
    ))
    .unwrap();
    for record in fixture["records"].as_array().unwrap() {
        let positions = record["positions"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(i, p)| (i + 1, std::array::from_fn(|j| p[j].as_f64().unwrap())))
            .collect();
        let faces: Vec<[usize; 4]> = record["faces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| std::array::from_fn(|j| f[j].as_u64().unwrap() as usize))
            .collect();
        let actual = initial_segment_neighbors(&faces, &positions).unwrap();
        for (i, row) in actual.iter().enumerate() {
            for (e, link) in row.iter().enumerate() {
                let expected = record["expected_neighbors"][i][e]
                    .as_u64()
                    .map(|n| n as usize);
                assert_eq!(
                    link.map(|(j, _)| j),
                    expected,
                    "{} face {i} edge {e}",
                    record["label"]
                );
                if let Some((j, f)) = *link {
                    assert_eq!(actual[j][f], Some((i, e)));
                    assert_eq!(faces[i][e], faces[j][(f + 1) % 4]);
                    assert_eq!(faces[i][(e + 1) % 4], faces[j][f]);
                }
            }
        }
    }
}

#[test]
fn original_mixed_adjacency_retains_full_segment_indices() {
    let assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let interface = &assembly.contact_interfaces[1];
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/mixed_neighbors_reference.json"
    ))
    .unwrap();
    let reference = &fixture["records"][0];
    assert_eq!(reference["label"], "original_mixed_active_order");
    let active: Vec<_> = interface
        .segments
        .iter()
        .enumerate()
        .filter(|(_, s)| s.stiffness > 0.)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(active.len(), 1048);
    let mut shell_links = 0;
    let mut shell_free = 0;
    for (k, &i) in active.iter().enumerate() {
        let segment = &interface.segments[i];
        for e in 0..4 {
            assert_eq!(
                segment.nodes[e],
                reference["faces"][k][e].as_u64().unwrap() as usize
            );
            let expected = reference["expected_neighbors"][k][e]
                .as_u64()
                .map(|j| active[j as usize]);
            assert_eq!(interface.segment_neighbors[i][e].map(|(j, _)| j), expected);
            if matches!(segment.face, tetra_material::ContactFace::ShellElement(_)) {
                if expected.is_some() {
                    shell_links += 1;
                } else {
                    shell_free += 1;
                }
            }
        }
    }
    assert!(shell_links > 0 && shell_free > 0);
}

#[test]
fn free_edge_normals_match_source_difference_precision_and_original_boundaries() {
    use sonium_fem::physics::solid::contact::type25_normals::free_edge_normal;
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/free_normals_reference.json"
    ))
    .unwrap();
    assert_eq!(fixture["records"].as_array().unwrap().len(), 33);
    for row in fixture["records"].as_array().unwrap() {
        let points = std::array::from_fn(|i| {
            std::array::from_fn(|j| row["endpoints"][i][j].as_f64().unwrap())
        });
        let normal = std::array::from_fn(|i| row["normal"][i].as_f64().unwrap() as f32);
        let expected = std::array::from_fn(|i| row["expected"][i].as_f64().unwrap() as f32);
        assert_eq!(
            free_edge_normal(points, normal).unwrap(),
            expected,
            "{}",
            row["label"]
        );
        if row["label"] == "difference_before_cast" {
            assert_ne!(expected, [0.; 3]);
        }
    }
    assert!(free_edge_normal([[f64::NAN; 3]; 2], [0.; 3]).is_err());
    assert!(free_edge_normal([[0.; 3], [f64::MAX; 3]], [0., 0., 1.]).is_err());
}

#[test]
fn original_shell_edge_normals_include_all_free_boundaries() {
    let assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let interface = &assembly.contact_interfaces[1];
    let actual = interface.shell_edge_normals(&assembly.position).unwrap();
    let face = interface.shell_normals(&assembly.position).unwrap();
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/free_normals_reference.json"
    ))
    .unwrap();
    let mut free_count = 0;
    for (i, segment) in interface.segments.iter().enumerate() {
        if segment.prepared.segment_type == 0 {
            continue;
        }
        for e in 0..4 {
            if let Some((j, f)) = interface.segment_neighbors[i][e] {
                assert_eq!(actual[i][e], actual[j][f]);
            } else {
                free_count += 1;
                let row = fixture["records"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|r| {
                        r["label"] == "original_free_edge"
                            && r["edge"] == e
                            && (0..4)
                                .all(|k| r["face"][k].as_u64() == Some(segment.nodes[k] as u64))
                    })
                    .unwrap();
                let expected: [f32; 3] =
                    std::array::from_fn(|j| row["expected"][j].as_f64().unwrap() as f32);
                assert_eq!(actual[i][e], expected);
                let dot: f32 = (0..3).map(|k| actual[i][e][k] * face[i][e][k]).sum();
                assert!(dot.abs() < 1e-6);
            }
        }
    }
    assert_eq!(free_count, 28);
}

#[test]
fn contact_vertex_mapping_matches_source_selected_and_alternative_joins() {
    use sonium_fem::physics::solid::contact::type25_vertices::contact_vertices;
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/vertices_reference.json"
    ))
    .unwrap();
    for row in fixture["records"].as_array().unwrap() {
        let faces: Vec<[usize; 4]> = row["faces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| std::array::from_fn(|i| f[i].as_u64().unwrap() as usize))
            .collect();
        let neighbors: Vec<_> = row["neighbors"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(i, r)| {
                std::array::from_fn(|e| {
                    r[e].as_u64().map(|j| {
                        let j = j as usize;
                        let f = (0..4)
                            .find(|&f| {
                                !(f == 2 && faces[j][2] == faces[j][3])
                                    && faces[i][e] == faces[j][(f + 1) % 4]
                                    && faces[i][(e + 1) % 4] == faces[j][f]
                            })
                            .unwrap();
                        (j, f)
                    })
                })
            })
            .collect();
        let alternatives: Vec<[Vec<usize>; 4]> = row["alternatives"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                std::array::from_fn(|e| {
                    r[e].as_array()
                        .unwrap()
                        .iter()
                        .map(|j| j.as_u64().unwrap() as usize)
                        .collect()
                })
            })
            .collect();
        let actual = contact_vertices(&faces, &neighbors, &alternatives).unwrap();
        assert_eq!(
            actual.count,
            row["expected_count"].as_u64().unwrap() as usize,
            "{}",
            row["label"]
        );
        for (i, vertices) in actual.segments.iter().enumerate() {
            for e in 0..4 {
                assert_eq!(
                    vertices[e],
                    row["expected_vertices"][i][e].as_u64().unwrap() as usize,
                    "{} {i} {e}",
                    row["label"]
                );
            }
        }
        if row["label"] == "corner_only_disconnected" {
            assert_ne!(actual.segments[0][0], actual.segments[1][0]);
        }
        if row["label"] == "single_shell" {
            for a in actual.segments[0] {
                assert!(!actual.segments[1].contains(&a));
            }
        }
    }
    let faces = [[1, 2, 3, 3]];
    let alternatives = [std::array::from_fn(|_| Vec::new())];
    assert!(contact_vertices(&faces, &[], &alternatives).is_err());
    let mut neighbors = [[None; 4]];
    neighbors[0][0] = Some((9, 0));
    assert!(contact_vertices(&faces, &neighbors, &alternatives).is_err());
    neighbors[0][0] = None;
    neighbors[0][2] = Some((0, 2));
    assert!(contact_vertices(&faces, &neighbors, &alternatives).is_err());
}

#[test]
fn original_shell_vertex_fans_match_source_and_keep_sides_separate() {
    let assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    assert_eq!(
        assembly.contact_interfaces[0]
            .shell_contact_vertices()
            .unwrap()
            .vertices
            .count,
        0
    );
    let interface = &assembly.contact_interfaces[1];
    let mapped = interface.shell_contact_vertices().unwrap();
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/vertices_reference.json"
    ))
    .unwrap();
    let reference = fixture["records"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["label"] == "original_shell_fans")
        .unwrap();
    assert_eq!(mapped.segment_indices.len(), 360);
    assert_eq!(
        mapped.vertices.count,
        reference["expected_count"].as_u64().unwrap() as usize
    );
    for (j, &i) in mapped.segment_indices.iter().enumerate() {
        let segment = &interface.segments[i];
        for e in 0..4 {
            assert_eq!(
                segment.nodes[e],
                reference["faces"][j][e].as_u64().unwrap() as usize
            );
            assert_eq!(
                mapped.vertices.segments[j][e],
                reference["expected_vertices"][j][e].as_u64().unwrap() as usize
            );
        }
        let opposite = segment.prepared.segment_type.unsigned_abs() as usize - 1;
        let other = mapped
            .segment_indices
            .iter()
            .position(|&k| k == opposite)
            .unwrap();
        for vertex in mapped.vertices.segments[j] {
            assert!(!mapped.vertices.segments[other].contains(&vertex));
        }
    }
}

#[test]
fn boundary_vertex_slots_match_source_counts_order_and_junction_limits() {
    use sonium_fem::physics::solid::contact::type25_boundaries::{
        BoundaryFace, assemble_free_boundaries, update_free_boundaries,
    };
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/boundaries_reference.json"
    ))
    .unwrap();
    for row in fixture["records"].as_array().unwrap() {
        let positions = serde_json::from_value(row["positions"].clone()).unwrap();
        let faces: Vec<_> = row["faces"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(i, n)| BoundaryFace {
                nodes: serde_json::from_value(n.clone()).unwrap(),
                vertices: serde_json::from_value(row["vertices"][i].clone()).unwrap(),
                active: row["active"][i].as_bool().unwrap(),
                free_edges: serde_json::from_value(row["free_edges"][i].clone()).unwrap(),
                normals: serde_json::from_value(row["normals"][i].clone()).unwrap(),
            })
            .collect();
        let count = row["vertex_count"].as_u64().unwrap() as usize;
        let previous: Vec<[[f32; 3]; 2]> =
            serde_json::from_value(row["previous_corners"].clone()).unwrap();
        let actual = update_free_boundaries(&faces, count, &positions, &previous).unwrap();
        let counts: Vec<usize> = serde_json::from_value(row["expected_counts"].clone()).unwrap();
        let corners: Vec<[[f32; 3]; 2]> =
            serde_json::from_value(row["expected_corners"].clone()).unwrap();
        let edges: Vec<[[f32; 3]; 4]> =
            serde_json::from_value(row["expected_edges"].clone()).unwrap();
        assert_eq!(actual.counts, counts, "{}", row["label"]);
        assert_eq!(actual.corners, corners, "{}", row["label"]);
        assert_eq!(actual.edges, edges, "{}", row["label"]);
        let mut invalid = faces.clone();
        invalid[0].vertices[0] = count;
        assert!(assemble_free_boundaries(&invalid, count, &positions).is_err());
        if row["label"] == "more_than_two_boundaries" {
            assert_eq!(actual.counts[0], 4);
            assert_eq!(actual.corners[0], [[0.; 3]; 2]);
        }
    }
}

#[test]
fn original_shell_corner_slots_match_source_and_edge_stage() {
    let assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let interface = &assembly.contact_interfaces[1];
    let actual = interface.shell_boundaries(&assembly.position).unwrap();
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/boundaries_reference.json"
    ))
    .unwrap();
    let row = &fixture["records"][0];
    let counts: Vec<usize> = serde_json::from_value(row["expected_counts"].clone()).unwrap();
    let corners: Vec<[[f32; 3]; 2]> =
        serde_json::from_value(row["expected_corners"].clone()).unwrap();
    assert_eq!(actual.boundaries.counts, counts);
    assert_eq!(actual.boundaries.corners, corners);
    assert_eq!(actual.mapping.vertices.count, 376);
    let edges = interface.shell_edge_normals(&assembly.position).unwrap();
    let mut free = 0;
    for (j, &i) in actual.mapping.segment_indices.iter().enumerate() {
        for e in 0..4 {
            if interface.segment_neighbors[i][e].is_none() {
                free += 1;
                assert_eq!(edges[i][e], actual.boundaries.edges[j][e]);
            }
        }
    }
    assert_eq!(free, 28);
    assert_eq!(actual.boundaries.counts.iter().sum::<usize>(), 56);
}

#[test]
fn shell_boundary_corrections_match_all_source_shape_modes() {
    use sonium_fem::physics::solid::contact::type25_shell_boundary::{
        BoundaryCorrection, ShellBoundaryInput, correct_shell_boundary,
    };
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/shell_boundary_reference.json"
    ))
    .unwrap();
    assert_eq!(fixture["records"].as_array().unwrap().len(), 197);
    for (i, row) in fixture["records"].as_array().unwrap().iter().enumerate() {
        let vector = |key: &str| serde_json::from_value::<[f64; 3]>(row[key].clone()).unwrap();
        let input = ShellBoundaryInput {
            shape: row["shape"].as_u64().unwrap() as u8,
            secondary: vector("secondary"),
            closest: vector("closest"),
            plane_projection: vector("plane_projection"),
            face_normal: vector("face_normal"),
            boundary_normal: vector("boundary_normal"),
            plane_depth: row["plane_depth"].as_f64().unwrap(),
            boundary_distance: row["boundary_distance"].as_f64().unwrap(),
            gap: row["gap"].as_f64().unwrap(),
            secondary_gap: row["secondary_gap"].as_f64().unwrap(),
            initial: BoundaryCorrection {
                normal: serde_json::from_value(row["initial"]["normal"].clone()).unwrap(),
                penetration: row["initial"]["penetration"].as_f64().unwrap(),
            },
        };
        let actual = correct_shell_boundary(input).unwrap();
        for j in 0..3 {
            assert!(
                (actual.normal[j] - row["expected"]["normal"][j].as_f64().unwrap()).abs() < 2e-14,
                "case {i} component {j}"
            );
        }
        assert!(
            (actual.penetration - row["expected"]["penetration"].as_f64().unwrap()).abs() < 2e-14,
            "case {i} penetration"
        );
        assert!(correct_shell_boundary(ShellBoundaryInput { shape: 0, ..input }).is_err());
        assert!(
            correct_shell_boundary(ShellBoundaryInput {
                gap: f64::NAN,
                ..input
            })
            .is_err()
        );
    }
}

#[test]
fn quadrilateral_general_geometry_matches_source_on_warped_and_planar_faces() {
    use sonium_fem::physics::solid::contact::type25_quad_geometry::{
        QuadGeometryInput, quadrilateral_geometry,
    };
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/quad_geometry_reference.json"
    ))
    .unwrap();
    for (i, row) in fixture["records"].as_array().unwrap().iter().enumerate() {
        let input = QuadGeometryInput {
            vertices: serde_json::from_value(row["vertices"].clone()).unwrap(),
            secondary: serde_json::from_value(row["secondary"].clone()).unwrap(),
            subtriangle: row["subtriangle"].as_u64().unwrap() as usize,
            projected_coordinates: serde_json::from_value(row["coordinates"].clone()).unwrap(),
            nodal_gaps: serde_json::from_value(row["nodal_gaps"].clone()).unwrap(),
            secondary_gap: row["secondary_gap"].as_f64().unwrap(),
            maximum_gap: row["maximum_gap"].as_f64().unwrap(),
            shell: row["shell"].as_bool().unwrap(),
            has_neighbor: row["neighbor"].as_bool().unwrap(),
            edge_bisector: serde_json::from_value(row["bisector"].clone()).unwrap(),
        };
        let actual = quadrilateral_geometry(input).unwrap();
        let r = &row["expected"];
        for (key, values) in [
            ("normal", actual.contact.normal.as_slice()),
            ("weights", actual.contact.weights.as_slice()),
            ("face_normal", actual.face_normal.as_slice()),
        ] {
            for (j, &v) in values.iter().enumerate() {
                assert!(
                    (v - r[key][j].as_f64().unwrap()).abs() < 3e-14,
                    "case {i} {key} {j}"
                );
            }
        }
        for (key, v) in [
            ("penetration", actual.contact.penetration),
            ("distance", actual.contact.distance),
            ("gap", actual.contact.gap),
            ("plane_depth", actual.plane_depth),
        ] {
            assert!(
                (v - r[key].as_f64().unwrap()).abs() < 3e-14,
                "case {i} {key}"
            );
        }
        assert!((actual.contact.weights.iter().sum::<f64>() - 1.).abs() < 1e-14);
        assert!(
            quadrilateral_geometry(QuadGeometryInput {
                subtriangle: 4,
                ..input
            })
            .is_err()
        );
    }
}

#[test]
fn quadrilateral_boundary_geometry_matches_combined_source_pipeline() {
    use sonium_fem::physics::solid::contact::type25_quad_boundary::{
        QuadBoundaryInput, quadrilateral_contact,
    };
    use sonium_fem::physics::solid::contact::type25_quad_geometry::QuadGeometryInput;
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/quad_boundary_reference.json"
    ))
    .unwrap();
    for (i, row) in fixture["records"].as_array().unwrap().iter().enumerate() {
        let input = QuadGeometryInput {
            vertices: serde_json::from_value(row["vertices"].clone()).unwrap(),
            secondary: serde_json::from_value(row["secondary"].clone()).unwrap(),
            subtriangle: row["subtriangle"].as_u64().unwrap() as usize,
            projected_coordinates: serde_json::from_value(row["coordinates"].clone()).unwrap(),
            nodal_gaps: serde_json::from_value(row["nodal_gaps"].clone()).unwrap(),
            secondary_gap: row["secondary_gap"].as_f64().unwrap(),
            maximum_gap: row["maximum_gap"].as_f64().unwrap(),
            shell: row["shell"].as_bool().unwrap(),
            has_neighbor: row["neighbor"].as_bool().unwrap(),
            edge_bisector: serde_json::from_value(row["bisector"].clone()).unwrap(),
        };
        let boundary = QuadBoundaryInput {
            geometry: input,
            shape: row["shape"].as_u64().unwrap() as u8,
            corners: serde_json::from_value(row["corners"].clone()).unwrap(),
        };
        let actual = quadrilateral_contact(boundary).unwrap();
        let r = &row["expected"];
        for (key, values) in [
            ("normal", actual.contact.normal.as_slice()),
            ("weights", actual.contact.weights.as_slice()),
            ("face_normal", actual.face_normal.as_slice()),
        ] {
            for (j, &v) in values.iter().enumerate() {
                assert!(
                    (v - r[key][j].as_f64().unwrap()).abs() < 3e-14,
                    "case {i} {key} {j}"
                );
            }
        }
        for (key, v) in [
            ("penetration", actual.contact.penetration),
            ("distance", actual.contact.distance),
            ("gap", actual.contact.gap),
            ("plane_depth", actual.plane_depth),
        ] {
            assert!(
                (v - r[key].as_f64().unwrap()).abs() < 3e-14,
                "case {i} {key}"
            );
        }
        assert!((actual.contact.weights.iter().sum::<f64>() - 1.).abs() < 1e-14);
        assert!(
            quadrilateral_contact(QuadBoundaryInput {
                geometry: QuadGeometryInput {
                    subtriangle: 4,
                    ..input
                },
                ..boundary
            })
            .is_err()
        );
    }
}

#[test]
fn original_shell_sampling_connects_gaps_sides_and_boundary_geometry() {
    use sonium_fem::physics::solid::contact::type25_quad_geometry::{
        QuadGeometryInput, quadrilateral_geometry,
    };
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let segment = assembly.contact_interfaces[1]
        .segments
        .iter()
        .find(|s| s.prepared.segment_type > 0)
        .unwrap();
    let front = segment.global_segment;
    let reverse = segment.prepared.segment_type as usize;
    let points = segment.nodes.map(|n| assembly.position[&n]);
    let center: [f64; 3] =
        std::array::from_fn(|k| 0.25 * (points[0][k] + points[1][k] + points[2][k] + points[3][k]));
    let probe = quadrilateral_geometry(QuadGeometryInput {
        vertices: points,
        secondary: center,
        subtriangle: 0,
        projected_coordinates: [0., 0.],
        nodal_gaps: [0.75; 4],
        secondary_gap: 0.,
        maximum_gap: 10.,
        shell: true,
        has_neighbor: false,
        edge_bisector: [0.; 3],
    })
    .unwrap();
    let secondary = *assembly.solid_contact_stiffness.keys().next().unwrap();
    let point = std::array::from_fn(|k| center[k] + 0.1 * probe.face_normal[k]);
    assembly.position.insert(secondary, point);
    let sample = tetra_material::ShellSample {
        interface_id: 2,
        global_segment: front,
        secondary_node: secondary,
        subtriangle: 0,
        projected_coordinates: [0., 0.],
        maximum_gap: 10.,
    };
    let a = assembly.sample_shell(sample).unwrap();
    let projected = assembly
        .project_and_sample_shell(2, front, secondary, 10.)
        .unwrap()
        .unwrap();
    assert_eq!(projected.subtriangle, 0);
    assert_eq!(projected.projection.closest_coordinates, [0., 0.]);
    assert_eq!(projected.geometry, a);
    let admission = assembly
        .admit_shell(2, front, secondary, 10., false, [false; 2])
        .unwrap();
    assert_eq!(admission.subtriangles, [Some(0), None]);
    assert_eq!(admission.projection.triangles[0], projected.projection);
    assert_eq!(admission.gaps, [0.75; 4]);
    let suppressed = assembly
        .admit_shell(2, front, secondary, 10., true, [false; 2])
        .unwrap();
    assert_eq!(suppressed.subtriangles, [None; 2]);
    let crossing = assembly
        .admit_shell(2, front, secondary, 10., true, [false, true])
        .unwrap();
    assert_eq!(crossing.subtriangles, [Some(0), Some(0)]);
    assert!(
        assembly
            .admit_shell(2, reverse, secondary, 10., false, [false; 2])
            .is_err()
    );
    assert!(
        assembly
            .admit_shell(
                2,
                front,
                assembly.prescribed_translation.master,
                10.,
                false,
                [false; 2]
            )
            .is_err()
    );
    // Current point is 0.1 above the front; positive normal velocity reconstructs
    // a previous point below it, so the source detects a reverse-side crossing.
    assembly
        .velocity
        .insert(secondary, probe.face_normal.map(|v| 0.2 * v));
    let (crossings, swept) = assembly
        .sweep_and_admit_shell(2, front, secondary, 10., 1., true)
        .unwrap();
    assert_eq!(crossings, [false, true]);
    assert_eq!(swept, crossing);
    assert!(
        assembly
            .sweep_and_admit_shell(2, front, secondary, 10., -1., false)
            .is_err()
    );
    let selected = assembly
        .new_shell_impact(2, front, secondary, 10., 1., true)
        .unwrap()
        .unwrap();
    assert_eq!(selected.local_segment, reverse);
    assert_eq!(selected.subtriangle, 1);
    assert_eq!(selected.coordinates, [0., 0.]);
    assert!((selected.penetration - 0.85).abs() < 1e-12);
    assembly.velocity.insert(secondary, [0.; 3]);
    assert!(
        assembly
            .new_shell_impact(2, front, secondary, 10., 1., true)
            .unwrap()
            .is_none()
    );
    let b = assembly
        .sample_shell(tetra_material::ShellSample {
            global_segment: reverse,
            ..sample
        })
        .unwrap();
    assert!((a.contact.gap - 0.75).abs() < 1e-14);
    assert!((a.contact.penetration - 0.65).abs() < 1e-12);
    assert!((b.contact.penetration - 0.85).abs() < 1e-12);
    assert_eq!(a.contact.weights, [0.25; 4]);
    assert!(
        assembly
            .sample_shell(tetra_material::ShellSample {
                subtriangle: 4,
                ..sample
            })
            .is_err()
    );
    assert!(
        assembly
            .sample_shell(tetra_material::ShellSample {
                secondary_node: assembly.prescribed_translation.master,
                ..sample
            })
            .is_err()
    );
}

#[test]
fn quad_projections_and_retained_subtriangles_match_source() {
    use sonium_fem::physics::solid::contact::type25_quad_projection::project_quadrilateral;
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/quad_projection_reference.json"
    ))
    .unwrap();
    assert_eq!(fixture["records"].as_array().unwrap().len(), 231);
    for (i, row) in fixture["records"].as_array().unwrap().iter().enumerate() {
        let vertices = serde_json::from_value(row["vertices"].clone()).unwrap();
        let point = serde_json::from_value(row["point"].clone()).unwrap();
        let actual = project_quadrilateral(vertices, point).unwrap();
        assert_eq!(
            actual.retained_subtriangle,
            row["selected"].as_u64().map(|i| i as usize),
            "case {i}"
        );
        for j in 0..4 {
            let p = actual.triangles[j];
            let values = [
                p.plane_coordinates[0],
                p.plane_coordinates[1],
                p.closest_coordinates[0],
                p.closest_coordinates[1],
                p.squared_distance,
                actual.plane_depths[j],
            ];
            for (k, &v) in values.iter().enumerate() {
                assert!(
                    (v - row["expected"][j][k].as_f64().unwrap()).abs() < 5e-14,
                    "case {i} triangle {j} value {k}"
                );
            }
        }
    }
    assert!(project_quadrilateral([[0.; 3]; 4], [0.; 3]).is_err());
    assert!(project_quadrilateral([[f64::NAN; 3]; 4], [0.; 3]).is_err());
}

#[test]
fn new_impact_sides_match_source_arbitration() {
    use sonium_fem::physics::solid::contact::type25_selection::{ImpactSide, select_impact_side};
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/sides_reference.json"
    ))
    .unwrap();
    for row in fixture["records"].as_array().unwrap() {
        let input = &row["input"];
        let side = |index: usize| {
            let subtriangle = input[index].as_u64().unwrap() as u8;
            (subtriangle != 0).then(|| ImpactSide {
                local_segment: if index == 0 { 7 } else { 19 },
                subtriangle,
                penetration: input[index + 2].as_f64().unwrap(),
                coordinates: [
                    [0.1, 0.2, 0.3, 0.4][usize::from(subtriangle - 1)],
                    [0.8, 0.6, 0.4, 0.2][usize::from(subtriangle - 1)],
                ],
                far: if index == 0 { 1 } else { 2 },
            })
        };
        let actual = select_impact_side(side(0), side(1)).unwrap();
        let expected = &row["expected"];
        if expected[0].as_f64().unwrap() == 0. {
            assert_eq!(actual, None, "{input}");
        } else {
            let actual = actual.unwrap();
            assert_eq!(
                f64::from(actual.subtriangle),
                expected[0].as_f64().unwrap(),
                "{input}"
            );
            assert_eq!(actual.local_segment as f64, expected[1].as_f64().unwrap());
            assert_eq!(actual.penetration, expected[2].as_f64().unwrap());
            assert_eq!(
                actual.coordinates,
                [expected[3].as_f64().unwrap(), expected[4].as_f64().unwrap()]
            );
            assert_eq!(f64::from(actual.far), expected[5].as_f64().unwrap());
        }
    }
    let valid = ImpactSide {
        local_segment: 1,
        subtriangle: 1,
        penetration: 0.1,
        coordinates: [0.2, 0.3],
        far: 0,
    };
    for invalid in [
        ImpactSide {
            penetration: f64::NAN,
            ..valid
        },
        ImpactSide {
            penetration: -0.1,
            ..valid
        },
        ImpactSide {
            local_segment: 0,
            ..valid
        },
        ImpactSide {
            subtriangle: 0,
            ..valid
        },
        ImpactSide {
            subtriangle: 5,
            ..valid
        },
        ImpactSide {
            coordinates: [f64::INFINITY, 0.],
            ..valid
        },
        ImpactSide { far: 4, ..valid },
    ] {
        assert!(select_impact_side(Some(invalid), Some(valid)).is_err());
        assert!(select_impact_side(Some(valid), Some(invalid)).is_err());
    }
}

#[test]
fn new_quad_admission_matches_original_projection_and_gap_blocks() {
    use sonium_fem::physics::solid::contact::type25_quad_projection::{
        QuadAdmissionInput, admit_quadrilateral,
    };
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/admission_reference.json"
    ))
    .unwrap();
    for row in fixture["records"].as_array().unwrap() {
        let input = QuadAdmissionInput {
            vertices: serde_json::from_value(row["vertices"].clone()).unwrap(),
            point: serde_json::from_value(row["point"].clone()).unwrap(),
            nodal_gaps: serde_json::from_value(row["nodal_gaps"].clone()).unwrap(),
            secondary_gap: row["secondary_gap"].as_f64().unwrap(),
            maximum_gap: row["maximum_gap"].as_f64().unwrap(),
            minimum_radius: row["minimum_radius"].as_f64().unwrap(),
            gap_increment: row["gap_increment"].as_f64().unwrap(),
            shell: row["shell"].as_bool().unwrap(),
            positive_stiffness: row["positive_stiffness"].as_bool().unwrap(),
            negative_contact_status: row["negative_contact_status"].as_bool().unwrap(),
            intersections: serde_json::from_value(row["intersections"].clone()).unwrap(),
        };
        let actual = admit_quadrilateral(input).unwrap();
        let expected: [Option<usize>; 2] =
            serde_json::from_value(row["subtriangles"].clone()).unwrap();
        assert_eq!(actual.subtriangles, expected, "{input:?}");
        let expected: [[bool; 4]; 2] = serde_json::from_value(row["in_gap"].clone()).unwrap();
        assert_eq!(actual.in_gap, expected, "{input:?}");
        for (gap, expected) in actual
            .gaps
            .iter()
            .zip(row["gap_squared"].as_array().unwrap())
        {
            assert!(
                (gap * gap - expected.as_f64().unwrap()).abs() < 3e-14,
                "{input:?}"
            );
        }
        for invalid in [
            QuadAdmissionInput {
                secondary_gap: -1.,
                ..input
            },
            QuadAdmissionInput {
                minimum_radius: f64::NAN,
                ..input
            },
            QuadAdmissionInput {
                maximum_gap: f64::INFINITY,
                ..input
            },
            QuadAdmissionInput {
                gap_increment: f64::INFINITY,
                ..input
            },
            QuadAdmissionInput {
                nodal_gaps: [f64::MAX; 4],
                ..input
            },
            QuadAdmissionInput {
                shell: false,
                intersections: [false, true],
                ..input
            },
        ] {
            assert!(admit_quadrilateral(invalid).is_err());
        }
    }
}

#[test]
fn swept_shell_intersections_match_original_routine() {
    use sonium_fem::physics::solid::contact::type25_intersection::{
        ShellSweep, shell_intersections,
    };
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/intersection_reference.json"
    ))
    .unwrap();
    for row in fixture["records"].as_array().unwrap() {
        let sweep = ShellSweep {
            current: serde_json::from_value(row["current"].clone()).unwrap(),
            previous: serde_json::from_value(row["previous"].clone()).unwrap(),
            current_point: serde_json::from_value(row["current_point"].clone()).unwrap(),
            previous_point: serde_json::from_value(row["previous_point"].clone()).unwrap(),
            triangle: row["triangle"].as_bool().unwrap(),
        };
        let expected: [bool; 2] = serde_json::from_value(row["expected"].clone()).unwrap();
        assert_eq!(shell_intersections(sweep).unwrap(), expected, "{sweep:?}");
        assert!(
            shell_intersections(ShellSweep {
                current_point: [f64::NAN; 3],
                ..sweep
            })
            .is_err()
        );
        assert!(
            shell_intersections(ShellSweep {
                current: [
                    [f64::MAX, 0., 0.],
                    [-f64::MAX, 0., 0.],
                    [0., f64::MAX, 0.],
                    [0., f64::MAX, 0.]
                ],
                ..sweep
            })
            .is_err()
        );
    }
}

#[test]
fn new_quad_penetration_and_filters_match_combined_source_blocks() {
    use sonium_fem::physics::solid::contact::{
        type25_quad_impact::{ImpactBoundary, new_quadrilateral_impact},
        type25_quad_projection::QuadAdmissionInput,
    };
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/quad_impact_reference.json"
    ))
    .unwrap();
    for (index, row) in fixture["records"].as_array().unwrap().iter().enumerate() {
        let input = QuadAdmissionInput {
            vertices: serde_json::from_value(row["vertices"].clone()).unwrap(),
            point: serde_json::from_value(row["point"].clone()).unwrap(),
            nodal_gaps: serde_json::from_value(row["nodal_gaps"].clone()).unwrap(),
            secondary_gap: row["secondary_gap"].as_f64().unwrap(),
            maximum_gap: row["maximum_gap"].as_f64().unwrap(),
            minimum_radius: row["minimum_radius"].as_f64().unwrap(),
            gap_increment: row["gap_increment"].as_f64().unwrap(),
            shell: row["shell"].as_bool().unwrap(),
            positive_stiffness: row["positive_stiffness"].as_bool().unwrap(),
            negative_contact_status: row["negative_contact_status"].as_bool().unwrap(),
            intersections: serde_json::from_value(row["intersections"].clone()).unwrap(),
        };
        let boundaries: [ImpactBoundary; 2] = std::array::from_fn(|side| {
            let b = &row["boundaries"][side];
            ImpactBoundary {
                neighbors: serde_json::from_value(b["neighbors"].clone()).unwrap(),
                normals: serde_json::from_value(b["normals"].clone()).unwrap(),
                corners: serde_json::from_value(b["corners"].clone()).unwrap(),
            }
        });
        let actual = new_quadrilateral_impact(
            input,
            boundaries,
            row["repeated_intersection"].as_bool().unwrap(),
        )
        .unwrap();
        let subtriangles: [Option<usize>; 2] =
            serde_json::from_value(row["subtriangles"].clone()).unwrap();
        let far: [u8; 2] = serde_json::from_value(row["far"].clone()).unwrap();
        let penetration: [f64; 2] = serde_json::from_value(row["penetration"].clone()).unwrap();
        assert_eq!(actual.admission.subtriangles, subtriangles, "case {index}");
        assert_eq!(actual.far, far, "case {index}: {input:?}");
        for side in 0..2 {
            assert!(
                (actual.penetration[side] - penetration[side]).abs() < 5e-14,
                "case {index}: actual {actual:?}, expected {penetration:?}"
            );
        }
        let mut invalid = boundaries;
        invalid[0].normals[0][0] = f64::NAN;
        assert!(new_quadrilateral_impact(input, invalid, false).is_err());
    }
}

#[test]
fn solid_sweeps_and_missed_crossings_match_original_routines() {
    use sonium_fem::physics::solid::contact::type25_intersection::{
        ShellSweep, solid_intersection,
    };
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../decks/type25_original/solid_intersection_reference.json"
    ))
    .unwrap();
    let mut repeated_count = 0;
    for row in fixture["records"].as_array().unwrap() {
        let sweep = ShellSweep {
            current: serde_json::from_value(row["current"].clone()).unwrap(),
            previous: serde_json::from_value(row["previous"].clone()).unwrap(),
            current_point: serde_json::from_value(row["current_point"].clone()).unwrap(),
            previous_point: serde_json::from_value(row["previous_point"].clone()).unwrap(),
            triangle: row["triangle"].as_bool().unwrap(),
        };
        let status = row["negative_contact_status"].as_bool().unwrap();
        let actual = solid_intersection(sweep, status).unwrap();
        let expected: [bool; 3] = serde_json::from_value(row["expected"].clone()).unwrap();
        assert_eq!(
            [actual.intersects, actual.repeated],
            expected[..2],
            "{sweep:?}, status={status}"
        );
        if actual.repeated {
            repeated_count += 1;
        }
        // Negative status suppresses only fallback, not a genuine primary crossing.
        assert_eq!(
            solid_intersection(sweep, true).unwrap().intersects,
            expected[2]
        );
    }
    assert!(repeated_count > 20);
}

#[test]
fn original_solid_sweep_connects_current_motion_and_contact_status() {
    use sonium_fem::physics::solid::contact::type25_intersection::SolidIntersection;
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let segment = assembly.contact_interfaces[0]
        .segments
        .iter()
        .find(|s| s.stiffness > 0.)
        .unwrap();
    let global = segment.global_segment;
    let nodes = segment.nodes;
    for node in nodes {
        assembly.velocity.insert(node, [0.; 3]);
    }
    let p = nodes.map(|n| assembly.position[&n]);
    let a: [f64; 3] = std::array::from_fn(|k| p[0][k] - p[2][k]);
    let b: [f64; 3] = std::array::from_fn(|k| p[1][k] - p[2][k]);
    let normal = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let length = normal.iter().map(|v| v * v).sum::<f64>().sqrt();
    let normal = normal.map(|v| v / length);
    let center: [f64; 3] = std::array::from_fn(|k| (p[0][k] + p[1][k] + p[2][k]) / 3.);
    let secondary = *assembly
        .solid_contact_stiffness
        .keys()
        .find(|n| !nodes.contains(n))
        .unwrap();
    assembly.position.insert(
        secondary,
        std::array::from_fn(|k| center[k] - 0.1 * normal[k]),
    );
    assembly
        .velocity
        .insert(secondary, normal.map(|v| -0.2 * v));
    assert_eq!(
        assembly
            .sweep_solid(1, global, secondary, 1., true)
            .unwrap(),
        SolidIntersection {
            intersects: true,
            repeated: false
        }
    );
    assembly.velocity.insert(secondary, [0.; 3]);
    assert_eq!(
        assembly
            .sweep_solid(1, global, secondary, 1., false)
            .unwrap(),
        SolidIntersection {
            intersects: true,
            repeated: true
        }
    );
    assert_eq!(
        assembly
            .sweep_solid(1, global, secondary, 1., true)
            .unwrap(),
        SolidIntersection {
            intersects: false,
            repeated: false
        }
    );
    assert!(
        assembly
            .sweep_solid(1, global, nodes[0], 1., false)
            .is_err()
    );
    assert!(
        assembly
            .sweep_solid(1, global, secondary, -1., false)
            .is_err()
    );
}
