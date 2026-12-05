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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/selection_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/membership_reference.json"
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
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tetra4/model.json"
    ))
    .unwrap();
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/main_gap_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/rigid_center_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/gap_exclusion_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/fixed_shell_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/nodal_stiffness_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/stiffness_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/history_reference.json"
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
            half_damping_force: number(2),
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
            assert_eq!(h.half_damping_force, expected[2].as_f64().unwrap());
            // PENE_OLD slot 4 is not represented in this nonadhesive force kernel.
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
    assert_eq!(
        model.states.iter().filter(|s| s.stress == [0.; 6]).count(),
        72
    );
    for s in model.states.iter().filter(|s| s.stress != [0.; 6]) {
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
    assert_eq!(
        model
            .states
            .iter()
            .filter(|s| s.failure.activity() == 0.8)
            .count(),
        648
    );
    assert_eq!(
        model
            .states
            .iter()
            .filter(|s| s.failure.activity() == 1.)
            .count(),
        72
    );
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
    assert_eq!(
        model
            .states
            .iter()
            .filter(|s| s.failure.activity() == 0.)
            .count(),
        648
    );
    assert_eq!(
        model
            .states
            .iter()
            .filter(|s| s.failure.activity() == 1.)
            .count(),
        72
    );
    assert!(model.surface.exposed_faces().count() > 0);
    assert!(model.surface.exposed_faces().all(|face| {
        face.nodes
            .iter()
            .all(|node| model.prescribed_translation.slaves.contains(node))
    }));
    let work: Vec<_> = model
        .states
        .iter()
        .map(|state| state.internal_work)
        .collect();
    assert!(
        model
            .assemble(0.1, 1.3)
            .unwrap()
            .values()
            .flatten()
            .all(|f| *f == 0.)
    );
    // The original full transient reports zero stress after deletion, while
    // retaining the work accumulated before that element became inactive.
    for (state, work) in model.states.iter().zip(work) {
        assert_eq!(state.stress, [0.; 6]);
        assert_eq!(state.internal_work, work);
    }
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
        * (1.21 * rate * length + 0.05 * ((1.333 * 35. + 70. / 3.) / 2.7e-6_f64).sqrt());
    assert_eq!(
        model
            .states
            .iter()
            .filter(|s| s.bulk_pressure == 0.)
            .count(),
        72
    );
    for s in model.states.iter().filter(|s| s.bulk_pressure != 0.) {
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tet_kinematics_reference.json"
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
    let model: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tetra4/model.json"
    ))
    .unwrap();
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/law2_solid_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/johnson_failure_reference.json"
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
            include_str!(
                "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/model.json"
            ),
            164,
            216,
        ),
        (
            include_str!(
                "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tetra4/model.json"
            ),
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/normal_force_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/offset_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/friction_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/geometry_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/normals_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/neighbors_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/projection_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/cones_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/sliding_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/secondary_gap_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/segments_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tetra_faces_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/starter_segments_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/activation_orientation_reference.json"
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
    let model: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tetra4/model.json"
    ))
    .unwrap();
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
    let model: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tetra4/model.json"
    ))
    .unwrap();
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/neighbor_repair_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/neighbors_reference.json"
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
    let model: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tetra4/model.json"
    ))
    .unwrap();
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
    let model: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tetra4/model.json"
    ))
    .unwrap();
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
    let model: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tetra4/model.json"
    ))
    .unwrap();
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/shell_normals_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/shell_normals_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/mixed_neighbors_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/mixed_neighbors_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/free_normals_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/free_normals_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/vertices_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/vertices_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/boundaries_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/boundaries_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/shell_boundary_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/quad_geometry_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/quad_boundary_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/quad_projection_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/sides_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/admission_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/intersection_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/quad_impact_reference.json"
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
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/solid_intersection_reference.json"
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
    let impact = assembly
        .new_solid_impact(1, global, secondary, 10., 1., true)
        .unwrap()
        .unwrap();
    assert_eq!(impact.local_segment, global);
    assert_eq!(impact.subtriangle, 1);
    assert!((impact.penetration - 0.1).abs() < 1e-12);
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
    // The repeated-intersection high-penetration cutoff rejects this stationary point.
    assert!(
        assembly
            .new_solid_impact(1, global, secondary, 10., 1., false)
            .unwrap()
            .is_none()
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

#[test]
fn new_triangle_admission_penetration_and_filters_match_source() {
    use sonium_fem::physics::solid::contact::{
        type25_quad_impact::ImpactBoundary,
        type25_triangle_impact::{TriangleImpactInput, new_triangle_impact},
    };
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/triangle_impact_reference.json"
    ))
    .unwrap();
    for (index, row) in fixture["records"].as_array().unwrap().iter().enumerate() {
        let input = TriangleImpactInput {
            vertices: serde_json::from_value(serde_json::json!(
                row["vertices"].as_array().unwrap()[..3]
            ))
            .unwrap(),
            point: serde_json::from_value(row["point"].clone()).unwrap(),
            nodal_gaps: serde_json::from_value(serde_json::json!(
                row["nodal_gaps"].as_array().unwrap()[..3]
            ))
            .unwrap(),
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
        let actual = new_triangle_impact(
            input,
            boundaries,
            row["repeated_intersection"].as_bool().unwrap(),
        )
        .unwrap();
        let subtriangles: [Option<usize>; 2] =
            serde_json::from_value(row["subtriangles"].clone()).unwrap();
        let far: [u8; 2] = serde_json::from_value(row["far"].clone()).unwrap();
        let penetration: [f64; 2] = serde_json::from_value(row["penetration"].clone()).unwrap();
        assert_eq!(
            actual.admitted,
            subtriangles.map(|x| x.is_some()),
            "case {index}"
        );
        assert_eq!(actual.far, far, "case {index}: {input:?}");
        for side in 0..2 {
            assert!(
                (actual.penetration[side] - penetration[side]).abs() < 5e-14,
                "case {index}: actual {actual:?}, expected {penetration:?}"
            );
        }
        let mut invalid = boundaries;
        invalid[0].normals[0][0] = f64::NAN;
        assert!(new_triangle_impact(input, invalid, false).is_err());
    }
}

#[test]
fn solid_vertex_alternatives_and_full_maps_match_starter() {
    use sonium_fem::physics::solid::contact::type25_vertices::{
        contact_vertices, solid_vertex_alternatives,
    };
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/solid_vertices_reference.json"
    ))
    .unwrap();
    for row in fixture["records"].as_array().unwrap() {
        let faces: Vec<[usize; 4]> = serde_json::from_value(row["faces"].clone()).unwrap();
        let solid: Vec<bool> = serde_json::from_value(row["solid"].clone()).unwrap();
        let internal: Vec<bool> = serde_json::from_value(row["internal"].clone()).unwrap();
        let links: Vec<[Option<usize>; 4]> =
            serde_json::from_value(row["neighbors"].clone()).unwrap();
        let neighbors: Vec<_> = links
            .iter()
            .enumerate()
            .map(|(i, ns)| {
                std::array::from_fn(|edge| {
                    ns[edge].map(|j| {
                        let reverse = (0..4)
                            .find(|&e| {
                                !(e == 2 && faces[j][2] == faces[j][3])
                                    && faces[i][edge] == faces[j][(e + 1) % 4]
                                    && faces[i][(edge + 1) % 4] == faces[j][e]
                            })
                            .unwrap();
                        (j, reverse)
                    })
                })
            })
            .collect();
        let actual = solid_vertex_alternatives(&faces, &solid, &internal, &neighbors).unwrap();
        let expected: Vec<[Vec<usize>; 4]> =
            serde_json::from_value(row["expected_alternatives"].clone()).unwrap();
        assert_eq!(actual, expected, "{}", row["label"]);
        let vertices = contact_vertices(&faces, &neighbors, &actual).unwrap();
        let expected: Vec<[usize; 4]> =
            serde_json::from_value(row["expected_vertices"].clone()).unwrap();
        assert_eq!(
            vertices.count,
            row["expected_count"].as_u64().unwrap() as usize
        );
        assert_eq!(vertices.segments, expected, "{}", row["label"]);
    }
}

#[test]
fn original_full_contact_vertices_persist_through_erosion() {
    use std::collections::BTreeMap;
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/engine_topology_reference.json"
    ))
    .unwrap();
    let mut mappings = Vec::new();
    let mut originals = Vec::new();
    for (i, interface) in assembly.contact_interfaces.iter().enumerate() {
        let rows = fixture["interfaces"][(i + 1).to_string()]
            .as_array()
            .unwrap();
        let expected: Vec<[usize; 4]> = rows
            .iter()
            .map(|row| serde_json::from_value(row["vertices"].clone()).unwrap())
            .collect();
        assert_eq!(interface.contact_vertices.segments, expected);
        assert_eq!(
            interface.contact_vertices.count,
            expected.iter().flatten().max().unwrap() + 1
        );
        for (index, row) in rows.iter().enumerate() {
            let expected: [Option<usize>; 4] =
                serde_json::from_value(row["neighbors"].clone()).unwrap();
            assert_eq!(
                interface.segment_neighbors[index].map(|n| n.map(|(face, _)| face)),
                expected
            );
        }
        originals.push(interface.contact_vertices.clone());
        mappings.push(
            interface
                .segments
                .iter()
                .enumerate()
                .map(|(j, s)| {
                    s.nodes
                        .into_iter()
                        .zip(interface.contact_vertex_ids(j).unwrap())
                        .collect::<BTreeMap<_, _>>()
                })
                .collect::<Vec<_>>(),
        );
    }
    let model: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tetra4/model.json"
    ))
    .unwrap();
    let ids: Vec<_> = model["elements"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["kind"] == "TETRA4")
        .take(20)
        .map(|e| e["id"].as_u64().unwrap() as usize)
        .collect();
    let update = assembly.erode_elements(&ids).unwrap();
    assert!(!update.activated.is_empty());
    for (i, interface) in assembly.contact_interfaces.iter().enumerate() {
        assert_eq!(interface.contact_vertices, originals[i]);
        for (j, segment) in interface.segments.iter().enumerate() {
            let mapped = interface.contact_vertex_ids(j).unwrap();
            for (k, node) in segment.nodes.iter().enumerate() {
                assert_eq!(mapped[k], mappings[i][j][node]);
            }
        }
    }
}

#[test]
fn original_full_boundary_states_follow_geometry_and_erosion() {
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let model: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tetra4/model.json"
    ))
    .unwrap();
    let ids: Vec<_> = model["elements"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["kind"] == "TETRA4")
        .map(|e| e["id"].as_u64().unwrap() as usize)
        .collect();
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/full_boundaries_reference.json"
    ))
    .unwrap();
    let mut records = Vec::new();
    for stage in 0..3 {
        if stage == 1 {
            assembly.erode_elements(&ids[..20]).unwrap();
        }
        if stage == 2 {
            assembly.erode_elements(&ids).unwrap();
        }
        for interface in &assembly.contact_interfaces {
            let faces = interface.boundary_faces(&assembly.position).unwrap();
            let state = interface.boundary_snapshot(&assembly.position).unwrap();
            if interface.id == 1 && stage == 0 {
                assert!(state.counts.iter().all(|&v| v == 0));
            }
            if interface.id == 1 && stage == 2 {
                assert!(state.counts.iter().all(|&v| v == 0));
                assert_eq!(state.corners, interface.boundary_corners);
            }
            records.push(serde_json::json!({
                "label":format!("stage_{stage}_interface_{}",interface.id),
                "positions":assembly.position,
                "faces":faces.iter().map(|f|f.nodes).collect::<Vec<_>>(),
                "vertices":faces.iter().map(|f|f.vertices).collect::<Vec<_>>(),
                "vertex_count":interface.contact_vertices.count,
                "free_edges":faces.iter().map(|f|f.free_edges).collect::<Vec<_>>(),
                "active":faces.iter().map(|f|f.active).collect::<Vec<_>>(),
                "normals":faces.iter().map(|f|f.normals).collect::<Vec<_>>(),
                "previous_corners":interface.boundary_corners,
                "native_counts":state.counts,"native_corners":state.corners,"native_edges":state.edges,
            }));
        }
        assembly.refresh_contact_boundaries().unwrap();
    }
    if let Ok(path) = std::env::var("TYPE25_BOUNDARY_CAPTURE") {
        std::fs::write(
            path,
            serde_json::to_vec_pretty(&serde_json::json!({"records":&records})).unwrap(),
        )
        .unwrap();
    }
    for (actual, expected) in records.iter().zip(reference["records"].as_array().unwrap()) {
        let counts: Vec<usize> =
            serde_json::from_value(expected["expected_counts"].clone()).unwrap();
        let actual_counts: Vec<usize> =
            serde_json::from_value(actual["native_counts"].clone()).unwrap();
        let corners: Vec<[[f32; 3]; 2]> =
            serde_json::from_value(expected["expected_corners"].clone()).unwrap();
        let actual_corners: Vec<[[f32; 3]; 2]> =
            serde_json::from_value(actual["native_corners"].clone()).unwrap();
        let edges: Vec<[[f32; 3]; 4]> =
            serde_json::from_value(expected["expected_edges"].clone()).unwrap();
        let actual_edges: Vec<[[f32; 3]; 4]> =
            serde_json::from_value(actual["native_edges"].clone()).unwrap();
        assert_eq!(actual_counts, counts, "{}", expected["label"]);
        assert_eq!(actual_corners, corners, "{}", expected["label"]);
        assert_eq!(actual_edges, edges, "{}", expected["label"]);
    }
    // Ensure interface one's proposed refresh would actually change its state.
    assembly.contact_interfaces[0].segments[0].stiffness = 1.;
    assembly.contact_interfaces[0]
        .boundary_corners
        .fill([[123.; 3]; 2]);
    assert_ne!(
        assembly.contact_interfaces[0]
            .boundary_snapshot(&assembly.position)
            .unwrap()
            .corners,
        assembly.contact_interfaces[0].boundary_corners
    );
    // A failure in interface two cannot commit a partially refreshed interface one.
    let previous: Vec<_> = assembly
        .contact_interfaces
        .iter()
        .map(|i| i.boundary_corners.clone())
        .collect();
    let node = assembly.fixed_shells.faces[0].nodes[0];
    let position = assembly.position.remove(&node).unwrap();
    assert!(assembly.refresh_contact_boundaries().is_err());
    for (i, old) in assembly.contact_interfaces.iter().zip(previous) {
        assert_eq!(i.boundary_corners, old);
    }
    assembly.position.insert(node, position);
}

#[test]
fn original_shell_secondary_can_contact_a_solid_face() {
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let segment = assembly.contact_interfaces[1]
        .segments
        .iter()
        .find(|s| matches!(s.face, tetra_material::ContactFace::SolidSlot(_)) && s.stiffness > 0.)
        .unwrap();
    let global = segment.global_segment;
    let p = segment.nodes.map(|n| assembly.position[&n]);
    let a: [f64; 3] = std::array::from_fn(|k| p[0][k] - p[2][k]);
    let b: [f64; 3] = std::array::from_fn(|k| p[1][k] - p[2][k]);
    let normal = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let length = normal.iter().map(|x| x * x).sum::<f64>().sqrt();
    let normal = normal.map(|x| x / length);
    let secondary = assembly.fixed_shells.faces[0].nodes[0];
    assembly.position.insert(
        secondary,
        std::array::from_fn(|k| (p[0][k] + p[1][k] + p[2][k]) / 3. + 0.1 * normal[k]),
    );
    assembly.refresh_contact_boundaries().unwrap();
    let impact = assembly
        .new_solid_impact(2, global, secondary, 10., 0., false)
        .unwrap()
        .unwrap();
    assert!((impact.penetration - 0.65).abs() < 1e-12);
    let geometry = assembly
        .sample_solid(2, global, secondary, impact.coordinates, 10.)
        .unwrap();
    assert!((geometry.gap - 0.75).abs() < 1e-14);
    assert!((geometry.penetration - impact.penetration).abs() < 1e-12);
    assert!((geometry.weights.iter().sum::<f64>() - 1.).abs() < 1e-14);
    for (actual, expected) in geometry.normal.iter().zip(normal) {
        assert!((actual - expected).abs() < 1e-12);
    }
}

#[test]
fn triangle_force_boundary_geometry_matches_source() {
    use sonium_fem::physics::solid::contact::{
        type25_geometry::SolidTriangleInput,
        type25_triangle_boundary::{TriangleBoundaryInput, triangular_contact},
    };
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/triangle_boundary_reference.json"
    ))
    .unwrap();
    for (i, row) in fixture["records"].as_array().unwrap().iter().enumerate() {
        let bisector: [f64; 3] = serde_json::from_value(row["bisector"].clone()).unwrap();
        let actual = triangular_contact(TriangleBoundaryInput {
            geometry: SolidTriangleInput {
                vertices: serde_json::from_value(serde_json::json!(
                    row["vertices"].as_array().unwrap()[..3]
                ))
                .unwrap(),
                secondary: serde_json::from_value(row["secondary"].clone()).unwrap(),
                projected_coordinates: serde_json::from_value(row["coordinates"].clone()).unwrap(),
                nodal_gaps: serde_json::from_value(serde_json::json!(
                    row["nodal_gaps"].as_array().unwrap()[..3]
                ))
                .unwrap(),
                maximum_gap: row["maximum_gap"].as_f64().unwrap(),
                edge_bisectors: [bisector; 3],
            },
            secondary_gap: row["secondary_gap"].as_f64().unwrap(),
            shell: row["shell"].as_bool().unwrap(),
            neighbors: serde_json::from_value(row["neighbors"].clone()).unwrap(),
            corners: serde_json::from_value(serde_json::json!(
                row["corners"].as_array().unwrap()[..3]
            ))
            .unwrap(),
            shape: row["shape"].as_u64().unwrap() as u8,
        })
        .unwrap();
        let expected = &row["expected"];
        for (actual, expected) in actual
            .normal
            .iter()
            .zip(expected["normal"].as_array().unwrap())
        {
            assert!(
                (actual - expected.as_f64().unwrap()).abs() < 5e-14,
                "normal case {i}: {row}"
            );
        }
        for (value, key) in [
            (actual.penetration, "penetration"),
            (actual.gap, "gap"),
            (actual.distance, "distance"),
        ] {
            assert!(
                (value - expected[key].as_f64().unwrap()).abs() < 5e-14,
                "{key} case {i}: {value} vs {}",
                expected[key]
            );
        }
        for (actual, expected) in actual
            .weights
            .iter()
            .zip(expected["weights"].as_array().unwrap())
        {
            assert!(
                (actual - expected.as_f64().unwrap()).abs() < 5e-14,
                "weights case {i}"
            );
        }
    }
}

#[test]
fn original_rest_self_contact_has_no_new_owners() {
    let assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let queries: Vec<_> = assembly.contact_interfaces[0]
        .secondary
        .keys()
        .map(|&secondary_node| tetra_material::NewImpactQuery {
            interface_id: 1,
            secondary_node,
            maximum_gap: 1e30,
            previous_dt: 0.,
            negative_contact_status: false,
        })
        .collect();
    assert_eq!(queries.len(), 220);
    assert!(
        assembly
            .new_impact_owners(&queries)
            .unwrap()
            .iter()
            .all(|v| v.is_none())
    );
}

#[test]
fn original_owner_search_resolves_ties_and_deleted_faces() {
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let first = assembly.contact_interfaces[0]
        .segments
        .iter()
        .position(|s| s.stiffness > 0.)
        .unwrap();
    let first_nodes = assembly.contact_interfaces[0].segments[first].nodes;
    let second = assembly.contact_interfaces[0]
        .segments
        .iter()
        .position(|s| s.stiffness > 0. && s.nodes.iter().all(|n| !first_nodes.contains(n)))
        .unwrap();
    let second_nodes = assembly.contact_interfaces[0].segments[second].nodes;
    let secondary = *assembly.contact_interfaces[0]
        .secondary
        .keys()
        .find(|n| !first_nodes.contains(n) && !second_nodes.contains(n))
        .unwrap();
    for (i, segment) in assembly.contact_interfaces[0]
        .segments
        .iter_mut()
        .enumerate()
    {
        if i != first && i != second {
            segment.stiffness = 0.;
        }
    }
    assembly.contact_interfaces[0]
        .segment_neighbors
        .fill([None; 4]);
    for nodes in [first_nodes, second_nodes] {
        for (node, point) in nodes[..3]
            .iter()
            .zip([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        {
            assembly.position.insert(*node, point);
            assembly.velocity.insert(*node, [0.; 3]);
        }
    }
    assembly.position.insert(secondary, [0.2, 0.2, -0.1]);
    assembly.velocity.insert(secondary, [0., 0., -0.2]);
    let query = tetra_material::NewImpactQuery {
        interface_id: 1,
        secondary_node: secondary,
        maximum_gap: 1e30,
        previous_dt: 1.,
        negative_contact_status: true,
    };
    let winner = assembly.new_impact_owners(&[query]).unwrap()[0].unwrap();
    let high = first.max(second);
    let low = first.min(second);
    assert_eq!(winner.local_segment, high + 1);
    assert!((winner.penetration - 0.1).abs() < 1e-14);
    assembly.contact_interfaces[0].segments[high].stiffness = 0.;
    assert_eq!(
        assembly.new_impact_owners(&[query]).unwrap()[0]
            .unwrap()
            .local_segment,
        low + 1
    );
    assembly.contact_interfaces[0].segments[low].stiffness = 0.;
    assert!(assembly.new_impact_owners(&[query]).unwrap()[0].is_none());
    assert!(
        assembly
            .new_impact_owners(&[tetra_material::NewImpactQuery {
                secondary_node: assembly.prescribed_translation.master,
                ..query
            }])
            .is_err()
    );
}

#[test]
fn retained_candidate_geometry_and_filters_match_source() {
    use sonium_fem::physics::solid::contact::{
        type25_quad_impact::ImpactBoundary,
        type25_retained::{RetainedInput, retained_candidate},
    };
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/retained_reference.json"
    ))
    .unwrap();
    let mut accepted = [0; 2];
    let mut rejected = [0; 2];
    for (index, row) in fixture["records"].as_array().unwrap().iter().enumerate() {
        let b = &row["boundary"];
        let input = RetainedInput {
            vertices: serde_json::from_value(row["vertices"].clone()).unwrap(),
            point: serde_json::from_value(row["point"].clone()).unwrap(),
            triangle: row["triangle"].as_bool().unwrap(),
            nodal_gaps: serde_json::from_value(row["nodal_gaps"].clone()).unwrap(),
            secondary_gap: row["secondary_gap"].as_f64().unwrap(),
            maximum_gap: row["maximum_gap"].as_f64().unwrap(),
            minimum_radius: row["minimum_radius"].as_f64().unwrap(),
            gap_increment: row["gap_increment"].as_f64().unwrap(),
            shell_contact: row["shell_contact"].as_bool().unwrap(),
            positive_stiffness: row["positive_stiffness"].as_bool().unwrap(),
            sliding_vertices: serde_json::from_value(row["sliding_vertices"].clone()).unwrap(),
            blocked_axes: serde_json::from_value(row["blocked_axes"].clone()).unwrap(),
            boundary: ImpactBoundary {
                neighbors: serde_json::from_value(b["neighbors"].clone()).unwrap(),
                normals: serde_json::from_value(b["normals"].clone()).unwrap(),
                corners: serde_json::from_value(b["corners"].clone()).unwrap(),
            },
        };
        let result = retained_candidate(input).unwrap();
        let selected: Option<usize> = serde_json::from_value(row["subtriangle"].clone()).unwrap();
        assert_eq!(result.map(|x| x.subtriangle), selected, "case {index}");
        if let Some(actual) = result {
            assert_eq!(
                u64::from(actual.far),
                row["far"].as_u64().unwrap(),
                "case {index}: {input:?}"
            );
            let coordinates: [f64; 2] = serde_json::from_value(row["coordinates"].clone()).unwrap();
            for (a, b) in [
                (actual.penetration, row["penetration"].as_f64().unwrap()),
                (
                    actual.projection.squared_distance,
                    row["squared_distance"].as_f64().unwrap(),
                ),
                (actual.projection.closest_coordinates[0], coordinates[0]),
                (actual.projection.closest_coordinates[1], coordinates[1]),
            ] {
                assert!((a - b).abs() < 5e-14, "case {index}: {a} != {b}, {input:?}");
            }
            if actual.penetration > 0. {
                accepted[usize::from(input.triangle)] += 1;
            }
            if actual.far == 2 {
                rejected[usize::from(input.triangle)] += 1;
            }
        }
        assert!(
            retained_candidate(RetainedInput {
                gap_increment: f64::NAN,
                ..input
            })
            .is_err()
        );
    }
    assert!(accepted.iter().all(|&n| n > 100), "{accepted:?}");
    assert!(rejected.iter().all(|&n| n > 10), "{rejected:?}");
}

#[test]
fn original_sliding_search_rejects_disconnected_faces_and_invalid_owner() {
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let first = assembly.contact_interfaces[0]
        .segments
        .iter()
        .position(|s| s.stiffness > 0.)
        .unwrap();
    let first_nodes = assembly.contact_interfaces[0].segments[first].nodes;
    let second = assembly.contact_interfaces[0]
        .segments
        .iter()
        .position(|s| s.stiffness > 0. && s.nodes.iter().all(|n| !first_nodes.contains(n)))
        .unwrap();
    let second_nodes = assembly.contact_interfaces[0].segments[second].nodes;
    let secondary = *assembly.contact_interfaces[0]
        .secondary
        .keys()
        .find(|n| !first_nodes.contains(n) && !second_nodes.contains(n))
        .unwrap();
    for (i, segment) in assembly.contact_interfaces[0]
        .segments
        .iter_mut()
        .enumerate()
    {
        if i != first && i != second {
            segment.stiffness = 0.;
        }
    }
    assembly.contact_interfaces[0]
        .segment_neighbors
        .fill([None; 4]);
    for nodes in [first_nodes, second_nodes] {
        for (node, point) in nodes[..3]
            .iter()
            .zip([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        {
            assembly.position.insert(*node, point);
            assembly.velocity.insert(*node, [0.; 3]);
        }
    }
    assembly.position.insert(secondary, [0.2, 0.2, -0.1]);
    assembly.velocity.insert(secondary, [0., 0., -0.2]);
    use sonium_fem::physics::solid::contact::type25_selection::SlidingCandidate;
    let query = tetra_material::RetainedQuery {
        interface_id: 1,
        secondary_node: secondary,
        maximum_gap: 1e30,
        retained: SlidingCandidate {
            global_segment: first + 1,
            local_segment: first + 1,
            subtriangle: 1,
            distance_squared: 0.01,
        },
        previous_vertices: assembly.contact_interfaces[0]
            .contact_vertex_ids(first)
            .unwrap()
            .map(Some),
    };
    let result = assembly.sliding_owners(&[query]).unwrap()[0];
    assert_eq!(result.selected, query.retained);
    assert!(result.replacement.is_none());
    assert!((result.selected.distance_squared - 0.01).abs() < 1e-14);
    let tight = tetra_material::RetainedQuery {
        previous_vertices: [None; 4],
        retained: SlidingCandidate {
            distance_squared: 0.009,
            ..query.retained
        },
        ..query
    };
    let result = assembly.sliding_owners(&[tight]).unwrap()[0];
    assert_eq!(result.selected, tight.retained);
    assert!(result.replacement.is_none());
    let invalid = tetra_material::RetainedQuery {
        previous_vertices: [Some(usize::MAX); 4],
        ..query
    };
    assert!(assembly.sliding_owners(&[invalid]).is_err());
    let invalid = tetra_material::RetainedQuery {
        secondary_node: assembly.prescribed_translation.master,
        ..query
    };
    assert!(assembly.sliding_owners(&[invalid]).is_err());
    assembly.contact_interfaces[0].segments[first].stiffness = 0.;
    assert!(assembly.sliding_owners(&[query]).is_err());
}

#[test]
fn original_sliding_search_excludes_opposite_shell_owner() {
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
    use sonium_fem::physics::solid::contact::type25_selection::SlidingCandidate;
    for segment in &mut assembly.contact_interfaces[1].segments {
        if segment.global_segment != front && segment.global_segment != reverse {
            segment.stiffness = 0.;
        }
    }
    assembly.contact_interfaces[1]
        .segment_neighbors
        .fill([None; 4]);
    let query = tetra_material::RetainedQuery {
        interface_id: 2,
        secondary_node: secondary,
        maximum_gap: 10.,
        retained: SlidingCandidate {
            global_segment: front,
            local_segment: front,
            subtriangle: 1,
            distance_squared: 0.02,
        },
        previous_vertices: assembly.contact_interfaces[1]
            .contact_vertex_ids(front - 1)
            .unwrap()
            .map(Some),
    };
    let previous = assembly.previous_owner(query).unwrap();
    assert!(!previous.requires_sliding);
    let candidate = previous.candidate.unwrap();
    assert!((candidate.projection.squared_distance - 0.01).abs() < 1e-12);
    assert!((candidate.penetration - 0.65).abs() < 1e-12);
    let changed = assembly
        .previous_owner(tetra_material::RetainedQuery {
            retained: SlidingCandidate {
                subtriangle: 2,
                ..query.retained
            },
            ..query
        })
        .unwrap();
    assert!(changed.requires_sliding);
    assert_eq!(changed.candidate.unwrap().subtriangle, 0);
    let prepared = assembly.prepare_previous_owner(query).unwrap();
    assert_eq!(prepared.vertices, [None; 4]);
    assert!((prepared.distance_squared - 0.01).abs() < 1e-12);
    let prepared = assembly
        .prepare_previous_owner(tetra_material::RetainedQuery {
            retained: SlidingCandidate {
                subtriangle: 2,
                ..query.retained
            },
            ..query
        })
        .unwrap();
    assert_eq!(prepared.vertices, query.previous_vertices);
    let result = assembly.sliding_owners(&[query]).unwrap()[0];
    assert_eq!(result.selected, query.retained);
    assert!(result.replacement.is_none());
}

#[test]
fn original_contact_forces_use_history_and_scatter_fixed_shell_reactions() {
    use sonium_fem::physics::solid::contact::type25_quad_geometry::{
        QuadGeometryInput, quadrilateral_geometry,
    };
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let segment = assembly.contact_interfaces[1]
        .segments
        .iter()
        .find(|s| s.prepared.segment_type > 0)
        .unwrap();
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
    use sonium_fem::physics::solid::contact::{
        type25_normal::ImpactKind, type25_pair::PreviousImpact,
    };
    let mut histories = std::collections::BTreeMap::new();
    let sample = tetra_material::ShellSample {
        interface_id: 2,
        global_segment: reverse,
        secondary_node: secondary,
        subtriangle: 0,
        projected_coordinates: [0., 0.],
        maximum_gap: 10.,
    };
    let mut selected = tetra_material::SelectedContact {
        sample,
        impact: ImpactKind::New,
    };
    let step = tetra_material::ContactStep {
        dt: 0.001,
        velocity_dt: 0.001,
        startup: false,
    };
    let initial = assembly
        .contact_forces(&[selected], step, &mut histories)
        .unwrap();
    assert!(initial.nodal.values().flatten().all(|&x| x == 0.));
    assert!(
        (histories[&(2, secondary)]
            .history()
            .normal
            .penetration_offset
            - 0.85)
            .abs()
            < 1e-12
    );
    histories
        .get_mut(&(2, secondary))
        .unwrap()
        .prepare_cycle(PreviousImpact::Retained);
    selected.impact = ImpactKind::Existing;
    assembly.position.insert(
        secondary,
        std::array::from_fn(|k| point[k] + 0.005 * probe.face_normal[k]),
    );
    assembly
        .velocity
        .insert(secondary, probe.face_normal.map(|x| 5. * x));
    let result = assembly
        .contact_forces(&[selected], step, &mut histories)
        .unwrap();
    let main_stiffness = assembly.contact_interfaces[1].segments[reverse - 1].stiffness;
    let secondary_stiffness = assembly.solid_contact_stiffness[&secondary];
    let stiffness = main_stiffness * secondary_stiffness / (main_stiffness + secondary_stiffness);
    let main_mass: f64 = assembly.contact_interfaces[1].segments[reverse - 1]
        .nodes
        .iter()
        .map(|n| 0.25 * assembly.fixed_shells.nodal_mass[n])
        .sum();
    let secondary_mass = assembly.mass[&secondary];
    let damping =
        0.05 * (stiffness * main_mass * secondary_mass / (main_mass + secondary_mass)).sqrt();
    let normal = probe.face_normal.map(|x| -x);
    let force = result.nodal[&secondary];
    let magnitude: f64 = (0..3).map(|k| force[k] * normal[k]).sum();
    assert!(
        (magnitude - (0.5 * stiffness * 0.005 + 5. * damping)).abs() < 1e-10,
        "{magnitude}"
    );
    assert!((result.elastic_energy - 0.25 * stiffness * 0.005_f64.powi(2)).abs() < 1e-11);
    for k in 0..3 {
        assert!(result.nodal.values().map(|f| f[k]).sum::<f64>().abs() < 1e-12);
    }
    assert!((result.normal_dissipation_rate - 25. * damping).abs() < 1e-11);
    assert_eq!(result.nodal.len(), 5);
    for node in assembly.contact_interfaces[1].segments[reverse - 1].nodes {
        assert!(assembly.fixed_shells.nodal_mass.contains_key(&node));
        for k in 0..3 {
            assert!((result.nodal[&node][k] + 0.25 * force[k]).abs() < 1e-12);
        }
    }
    let saved = histories.clone();
    assert!(
        assembly
            .contact_forces(&[selected, selected], step, &mut histories)
            .is_err()
    );
    assert_eq!(histories, saved);
    histories
        .get_mut(&(2, secondary))
        .unwrap()
        .prepare_cycle(PreviousImpact::Deleted);
    let saved = histories.clone();
    assert!(
        assembly
            .contact_forces(&[selected], step, &mut histories)
            .is_err()
    );
    assert_eq!(histories, saved);
    histories
        .get_mut(&(2, secondary))
        .unwrap()
        .prepare_cycle(PreviousImpact::None);
    selected.impact = ImpactKind::New;
    let restarted = assembly
        .contact_forces(&[selected], step, &mut histories)
        .unwrap();
    assert!(restarted.nodal.values().flatten().all(|&x| x == 0.));
}

#[test]
fn original_solid_contact_scatter_handles_triangle_alias_and_friction() {
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let first = assembly.contact_interfaces[0]
        .segments
        .iter()
        .position(|s| s.stiffness > 0.)
        .unwrap();
    let first_nodes = assembly.contact_interfaces[0].segments[first].nodes;
    let second = assembly.contact_interfaces[0]
        .segments
        .iter()
        .position(|s| s.stiffness > 0. && s.nodes.iter().all(|n| !first_nodes.contains(n)))
        .unwrap();
    let second_nodes = assembly.contact_interfaces[0].segments[second].nodes;
    let secondary = *assembly.contact_interfaces[0]
        .secondary
        .keys()
        .find(|n| !first_nodes.contains(n) && !second_nodes.contains(n))
        .unwrap();
    for (i, segment) in assembly.contact_interfaces[0]
        .segments
        .iter_mut()
        .enumerate()
    {
        if i != first && i != second {
            segment.stiffness = 0.;
        }
    }
    assembly.contact_interfaces[0]
        .segment_neighbors
        .fill([None; 4]);
    for nodes in [first_nodes, second_nodes] {
        for (node, point) in nodes[..3]
            .iter()
            .zip([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        {
            assembly.position.insert(*node, point);
            assembly.velocity.insert(*node, [0.; 3]);
        }
    }
    assembly.position.insert(secondary, [0.2, 0.2, -0.1]);
    assembly.velocity.insert(secondary, [0., 0., -0.2]);
    use sonium_fem::physics::solid::contact::{
        type25_normal::ImpactKind, type25_pair::PreviousImpact,
    };
    let side = assembly
        .new_solid_impact(1, first + 1, secondary, 10., 1., true)
        .unwrap()
        .unwrap();
    let mut selected = tetra_material::SelectedContact {
        sample: tetra_material::ShellSample {
            interface_id: 1,
            global_segment: first + 1,
            secondary_node: secondary,
            subtriangle: 0,
            projected_coordinates: side.coordinates,
            maximum_gap: 10.,
        },
        impact: ImpactKind::New,
    };
    let step = tetra_material::ContactStep {
        dt: 0.001,
        velocity_dt: 0.001,
        startup: false,
    };
    let mut histories = std::collections::BTreeMap::new();
    assembly
        .contact_forces(&[selected], step, &mut histories)
        .unwrap();
    histories
        .get_mut(&(1, secondary))
        .unwrap()
        .prepare_cycle(PreviousImpact::Retained);
    selected.impact = ImpactKind::Existing;
    assembly.position.insert(secondary, [0.2, 0.2, -0.11]);
    assembly.velocity.insert(secondary, [1., 0., -10.]);
    let result = assembly
        .contact_forces(&[selected], step, &mut histories)
        .unwrap();
    assert_eq!(result.nodal.len(), 4);
    assert!(result.nodal[&secondary][0] < 0.);
    assert!(result.nodal[&secondary][2] > 0.);
    for k in 0..3 {
        assert!(result.nodal.values().map(|f| f[k]).sum::<f64>().abs() < 1e-12);
    }
    let force = result.nodal[&secondary];
    let normal_force = force[2];
    assert!(force[0].abs() <= 0.2 * normal_force + 1e-12);
    assert!(result.normal_dissipation_rate > 0.);
    assert!(result.friction_source_work > 0.);
    assert_eq!(result.pairs[0].main_force[3], [0.; 3]);
    let geometry = assembly
        .sample_solid(1, first + 1, secondary, side.coordinates, 10.)
        .unwrap();
    for (k, node) in first_nodes[..3].iter().enumerate() {
        for d in 0..3 {
            assert!((result.nodal[node][d] + geometry.weights[k] * force[d]).abs() < 1e-12);
        }
    }
}

#[test]
fn previous_owner_geometry_and_sliding_flags_match_source() {
    use sonium_fem::physics::solid::contact::{
        type25_quad_impact::ImpactBoundary,
        type25_retained::{RetainedInput, prepare_sliding_vertices, previous_owner_geometry},
    };
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/previous_owner_reference.json"
    ))
    .unwrap();
    let mut accepted = [0; 2];
    let mut rejected = [0; 2];
    for (index, row) in fixture["records"].as_array().unwrap().iter().enumerate() {
        let b = &row["boundary"];
        let input = RetainedInput {
            vertices: serde_json::from_value(row["vertices"].clone()).unwrap(),
            point: serde_json::from_value(row["point"].clone()).unwrap(),
            triangle: row["triangle"].as_bool().unwrap(),
            nodal_gaps: serde_json::from_value(row["nodal_gaps"].clone()).unwrap(),
            secondary_gap: row["secondary_gap"].as_f64().unwrap(),
            maximum_gap: row["maximum_gap"].as_f64().unwrap(),
            minimum_radius: row["minimum_radius"].as_f64().unwrap(),
            gap_increment: row["gap_increment"].as_f64().unwrap(),
            shell_contact: row["shell_contact"].as_bool().unwrap(),
            positive_stiffness: row["positive_stiffness"].as_bool().unwrap(),
            sliding_vertices: serde_json::from_value(row["sliding_vertices"].clone()).unwrap(),
            blocked_axes: serde_json::from_value(row["blocked_axes"].clone()).unwrap(),
            boundary: ImpactBoundary {
                neighbors: serde_json::from_value(b["neighbors"].clone()).unwrap(),
                normals: serde_json::from_value(b["normals"].clone()).unwrap(),
                corners: serde_json::from_value(b["corners"].clone()).unwrap(),
            },
        };
        let previous = row["previous_subtriangle"].as_u64().unwrap() as usize;
        let state = previous_owner_geometry(input, previous).unwrap();
        assert_eq!(
            state.requires_sliding,
            row["requires_sliding"].as_bool().unwrap(),
            "case {index}"
        );
        let flags: [u8; 4] = serde_json::from_value(row["rejection_flags"].clone()).unwrap();
        assert_eq!(state.rejection_flags, flags, "case {index}");
        let penetrations: [f64; 4] = serde_json::from_value(row["penetrations"].clone()).unwrap();
        for (actual, expected) in state.penetrations.iter().zip(penetrations) {
            assert!((actual - expected).abs() < 5e-14, "case {index}");
        }

        let vertices = if input.triangle {
            [10, 21, 32, 32]
        } else {
            [10, 21, 32, 43]
        };
        let prepared = prepare_sliding_vertices(state, input.triangle, previous, vertices).unwrap();
        let expected: [Option<usize>; 4] =
            serde_json::from_value(row["prepared_vertices"].clone()).unwrap();
        assert_eq!(prepared.vertices, expected, "case {index}");
        assert!(
            (prepared.distance_squared - row["sliding_distance"].as_f64().unwrap()).abs() < 5e-14,
            "case {index}"
        );
        let result = state.candidate;
        let selected: Option<usize> = serde_json::from_value(row["subtriangle"].clone()).unwrap();
        assert_eq!(result.map(|x| x.subtriangle), selected, "case {index}");
        if let Some(actual) = result {
            assert_eq!(
                u64::from(actual.far),
                row["far"].as_u64().unwrap(),
                "case {index}: {input:?}"
            );
            let coordinates: [f64; 2] = serde_json::from_value(row["coordinates"].clone()).unwrap();
            for (a, b) in [
                (actual.penetration, row["penetration"].as_f64().unwrap()),
                (
                    actual.projection.squared_distance,
                    row["squared_distance"].as_f64().unwrap(),
                ),
                (actual.projection.closest_coordinates[0], coordinates[0]),
                (actual.projection.closest_coordinates[1], coordinates[1]),
            ] {
                assert!((a - b).abs() < 5e-14, "case {index}: {a} != {b}, {input:?}");
            }
            if actual.penetration > 0. {
                accepted[usize::from(input.triangle)] += 1;
            }
            if actual.far == 2 {
                rejected[usize::from(input.triangle)] += 1;
            }
        }
        assert!(previous_owner_geometry(input, 4).is_err());
    }
    assert!(accepted.iter().all(|&n| n > 100), "{accepted:?}");
    assert!(rejected.iter().all(|&n| n > 10), "{rejected:?}");
}

#[test]
fn original_sliding_search_crosses_a_marked_shared_edge() {
    use sonium_fem::physics::solid::contact::type25_selection::SlidingCandidate;
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let interface = &assembly.contact_interfaces[0];
    let first = (0..interface.segments.len())
        .find(|&i| {
            interface.segments[i].stiffness > 0. && interface.segment_neighbors[i][0].is_some()
        })
        .unwrap();
    let first_nodes = interface.segments[first].nodes;
    // Locate the reverse edge by connectivity rather than assuming neighbor handle layout.
    let first_ids = interface.contact_vertex_ids(first).unwrap();
    let second = interface.segment_neighbors[first][0].unwrap().0;
    let second_nodes = interface.segments[second].nodes;
    let other = *second_nodes
        .iter()
        .find(|n| !first_nodes.contains(n))
        .unwrap();
    let secondary = *interface
        .secondary
        .keys()
        .find(|n| !first_nodes.contains(n) && !second_nodes.contains(n))
        .unwrap();
    for (i, segment) in assembly.contact_interfaces[0]
        .segments
        .iter_mut()
        .enumerate()
    {
        if i != first && i != second {
            segment.stiffness = 0.;
        }
    }
    for (i, neighbors) in assembly.contact_interfaces[0]
        .segment_neighbors
        .iter_mut()
        .enumerate()
    {
        for neighbor in neighbors {
            if (i != first && i != second)
                || neighbor.is_some_and(|(j, _)| j != first && j != second)
            {
                *neighbor = None;
            }
        }
    }
    for (node, point) in first_nodes[..3]
        .iter()
        .zip([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    {
        assembly.position.insert(*node, point);
    }
    assembly.position.insert(other, [0., -1., 0.]);
    assembly.position.insert(secondary, [0.2, -0.2, -0.1]);
    let mut query = tetra_material::RetainedQuery {
        interface_id: 1,
        secondary_node: secondary,
        maximum_gap: 10.,
        retained: SlidingCandidate {
            global_segment: first + 1,
            local_segment: first + 1,
            subtriangle: 1,
            distance_squared: 1.,
        },
        previous_vertices: [None; 4],
    };
    let previous = assembly.previous_owner(query).unwrap();
    assert!(previous.requires_sliding);
    let preparation = assembly.prepare_previous_owner(query).unwrap();
    assert_eq!(
        preparation.vertices,
        [Some(first_ids[0]), Some(first_ids[1]), None, None]
    );
    query.previous_vertices = preparation.vertices;
    query.retained.distance_squared = preparation.distance_squared;
    let selected = assembly.sliding_owners(&[query]).unwrap()[0];
    assert_eq!(selected.selected.local_segment, second + 1);
    assert!((selected.replacement.unwrap().penetration - 0.1).abs() < 1e-12);
    assert!((selected.selected.distance_squared - 0.01).abs() < 1e-12);
    query.previous_vertices = [None; 4];
    let selected = assembly.sliding_owners(&[query]).unwrap()[0];
    assert_eq!(selected.selected, query.retained);
    assert!(selected.replacement.is_none());
    for segment in &mut assembly.contact_interfaces[1].segments {
        segment.stiffness = 0.;
    }
    assembly.contact_interfaces[1]
        .segment_neighbors
        .fill([None; 4]);
    let mut state = tetra_material::ContactCycleState::default();
    state.owners.insert(
        (1, secondary),
        tetra_material::ShellSample {
            interface_id: 1,
            secondary_node: secondary,
            global_segment: first + 1,
            subtriangle: 0,
            projected_coordinates: [0.6, 0.2],
            maximum_gap: 10.,
        },
    );
    let result = assembly
        .contact_cycle(
            &[tetra_material::ContactCycleQuery {
                interface_id: 1,
                secondary_node: secondary,
                maximum_gap: 10.,
            }],
            tetra_material::ContactStep {
                dt: 0.001,
                velocity_dt: 0.001,
                startup: false,
            },
            0.001,
            &mut state,
        )
        .unwrap();
    assert_eq!(state.owners[&(1, secondary)].global_segment, second + 1);
    assert_eq!(result.selected.len(), 1);
    assert_eq!(
        result.selected[0].impact,
        sonium_fem::physics::solid::contact::type25_normal::ImpactKind::Existing
    );
    assert!(result.released.is_empty() && result.deleted.is_empty());
}

#[test]
fn sliding_candidate_sequences_match_source_filters_and_order() {
    use sonium_fem::physics::solid::contact::type25_selection::{SlidingFace, sliding_candidates};
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/sliding_candidates_reference.json"
    ))
    .unwrap();
    let mut nonempty = 0;
    for (index, row) in fixture["records"].as_array().unwrap().iter().enumerate() {
        let faces: Vec<_> = row["faces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| SlidingFace {
                global_segment: f["global_segment"].as_u64().unwrap() as usize,
                nodes: serde_json::from_value(f["nodes"].clone()).unwrap(),
                vertices: serde_json::from_value(f["vertices"].clone()).unwrap(),
                stiffness: f["stiffness"].as_f64().unwrap(),
                opposite: serde_json::from_value(f["opposite"].clone()).unwrap(),
                excluded: f["excluded"].as_bool().unwrap(),
            })
            .collect();
        let count = row["vertex_count"].as_u64().unwrap() as usize;
        let marked = serde_json::from_value(row["marked"].clone()).unwrap();
        let owner = row["owner"].as_u64().unwrap() as usize;
        let secondary = row["secondary_node"].as_u64().unwrap() as usize;
        let expected: Vec<usize> = serde_json::from_value(row["candidates"].clone()).unwrap();
        let actual = sliding_candidates(&faces, count, marked, owner, secondary).unwrap();
        assert_eq!(actual, expected, "case {index}");
        nonempty += usize::from(!actual.is_empty());
        assert!(sliding_candidates(&faces, count, [Some(count); 4], owner, secondary).is_err());
        assert!(sliding_candidates(&faces, count, marked, faces.len(), secondary).is_err());
    }
    assert!(nonempty > 100);
}

#[test]
fn original_contact_cycle_seeds_retains_deletes_and_reenters_atomically() {
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let first = assembly.contact_interfaces[0]
        .segments
        .iter()
        .position(|s| s.stiffness > 0.)
        .unwrap();
    let first_nodes = assembly.contact_interfaces[0].segments[first].nodes;
    let second = assembly.contact_interfaces[0]
        .segments
        .iter()
        .position(|s| s.stiffness > 0. && s.nodes.iter().all(|n| !first_nodes.contains(n)))
        .unwrap();
    let second_nodes = assembly.contact_interfaces[0].segments[second].nodes;
    let secondary = *assembly.contact_interfaces[0]
        .secondary
        .keys()
        .find(|n| !first_nodes.contains(n) && !second_nodes.contains(n))
        .unwrap();
    for (i, segment) in assembly.contact_interfaces[0]
        .segments
        .iter_mut()
        .enumerate()
    {
        if i != first && i != second {
            segment.stiffness = 0.;
        }
    }
    assembly.contact_interfaces[0]
        .segment_neighbors
        .fill([None; 4]);
    for nodes in [first_nodes, second_nodes] {
        for (node, point) in nodes[..3]
            .iter()
            .zip([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        {
            assembly.position.insert(*node, point);
            assembly.velocity.insert(*node, [0.; 3]);
        }
    }
    assembly.position.insert(secondary, [0.2, 0.2, -0.1]);
    assembly.velocity.insert(secondary, [0., 0., -0.2]);
    use sonium_fem::physics::solid::contact::type25_normal::ImpactKind;
    // Isolate this controlled contact geometry from the unused cross interface.
    for segment in &mut assembly.contact_interfaces[1].segments {
        segment.stiffness = 0.;
    }
    assembly.contact_interfaces[1]
        .segment_neighbors
        .fill([None; 4]);
    let mut state = tetra_material::ContactCycleState::default();
    state.negative_initial_contacts.insert((1, secondary));
    let query = tetra_material::ContactCycleQuery {
        interface_id: 1,
        secondary_node: secondary,
        maximum_gap: 10.,
    };
    let step = tetra_material::ContactStep {
        dt: 0.001,
        velocity_dt: 0.001,
        startup: false,
    };
    let first_cycle = assembly
        .contact_cycle(&[query], step, 1., &mut state)
        .unwrap();
    assert_eq!(first_cycle.selected.len(), 1);
    assert_eq!(first_cycle.selected[0].impact, ImpactKind::New);
    assert_eq!(
        state.owners[&(1, secondary)].global_segment,
        first.max(second) + 1
    );
    assert!(
        first_cycle
            .forces
            .nodal
            .values()
            .flatten()
            .all(|&x| x == 0.)
    );
    assembly.position.insert(secondary, [0.2, 0.2, -0.11]);
    assembly.velocity.insert(secondary, [0., 0., -10.]);
    let retained = assembly
        .contact_cycle(&[query], step, 0.001, &mut state)
        .unwrap();
    assert_eq!(retained.selected[0].impact, ImpactKind::Existing);
    assert!(retained.forces.nodal[&secondary][2] > 0.);
    assert!(!state.negative_initial_contacts.contains(&(1, secondary)));
    let owner = state.owners[&(1, secondary)].global_segment - 1;
    let deleted_stiffness = assembly.contact_interfaces[0].segments[owner].stiffness;
    assembly.contact_interfaces[0].segments[owner].stiffness = 0.;
    assembly.position.insert(secondary, [0.2, 0.2, -0.1]);
    assembly.velocity.insert(secondary, [0., 0., -0.2]);
    let deleted = assembly
        .contact_cycle(&[query], step, 1., &mut state)
        .unwrap();
    assert_eq!(deleted.deleted, vec![(1, secondary)]);
    assert!(deleted.selected.is_empty() && deleted.forces.nodal.is_empty());
    assert!(!state.owners.contains_key(&(1, secondary)));
    assert!(!state.histories[&(1, secondary)].eligible());
    let reentered = assembly
        .contact_cycle(&[query], step, 1., &mut state)
        .unwrap();
    assert_eq!(reentered.selected.len(), 1);
    assert_eq!(reentered.selected[0].impact, ImpactKind::New);
    assert_eq!(
        state.owners[&(1, secondary)].global_segment,
        first.min(second) + 1
    );
    assert!(state.histories[&(1, secondary)].eligible());
    assert!(reentered.forces.nodal.values().flatten().all(|&x| x == 0.));
    // Leaving the lower face must not admit an unrelated new face in this cycle.
    assembly.contact_interfaces[0].segments[owner].stiffness = deleted_stiffness;
    for node in assembly.contact_interfaces[0].segments[owner].nodes[..3].iter() {
        assembly.position.get_mut(node).unwrap()[2] = 0.2;
    }
    assembly.position.insert(secondary, [0.2, 0.2, 0.1]);
    assembly.velocity.insert(secondary, [0., 0., -0.2]);
    assert!(
        assembly
            .new_solid_impact(1, owner + 1, secondary, 10., 1., false)
            .unwrap()
            .is_some()
    );
    let lost = assembly
        .contact_cycle(&[query], step, 1., &mut state)
        .unwrap();
    assert_eq!(lost.released, vec![(1, secondary)]);
    assert!(lost.selected.is_empty());
    assert!(!state.owners.contains_key(&(1, secondary)));
    assert_eq!(
        *state.histories[&(1, secondary)].history(),
        Default::default()
    );
    let next = assembly
        .contact_cycle(&[query], step, 1., &mut state)
        .unwrap();
    assert_eq!(next.selected.len(), 1);
    assert_eq!(next.selected[0].impact, ImpactKind::New);
    assert_eq!(state.owners[&(1, secondary)].global_segment, owner + 1);
    // Fail after boundary refresh and history rollover: every mutation must roll back.
    let boundary = assembly.contact_interfaces[0]
        .boundary_snapshot(&assembly.position)
        .unwrap();
    let vertex = boundary.counts.iter().position(|&n| n != 0).unwrap();
    assembly.contact_interfaces[0].boundary_corners[vertex][0][0] = 123.;
    let saved_boundaries = assembly
        .contact_interfaces
        .each_ref()
        .map(|i| i.boundary_corners.clone());
    assert_ne!(
        assembly.contact_interfaces[0]
            .boundary_snapshot(&assembly.position)
            .unwrap()
            .corners,
        saved_boundaries[0]
    );
    let saved = state.clone();
    assembly.velocity.remove(&secondary);
    assert!(
        assembly
            .contact_cycle(&[query], step, 1., &mut state)
            .is_err()
    );
    assert_eq!(state, saved);
    for (interface, boundary) in assembly.contact_interfaces.iter().zip(saved_boundaries) {
        assert_eq!(interface.boundary_corners, boundary);
    }
}

#[test]
fn original_starter_state_matches_finalization_and_seeds_startup_force_history() {
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let first = assembly.contact_interfaces[0]
        .segments
        .iter()
        .position(|s| s.stiffness > 0.)
        .unwrap();
    let first_nodes = assembly.contact_interfaces[0].segments[first].nodes;
    let second = assembly.contact_interfaces[0]
        .segments
        .iter()
        .position(|s| s.stiffness > 0. && s.nodes.iter().all(|n| !first_nodes.contains(n)))
        .unwrap();
    let second_nodes = assembly.contact_interfaces[0].segments[second].nodes;
    let secondary = *assembly.contact_interfaces[0]
        .secondary
        .keys()
        .find(|n| !first_nodes.contains(n) && !second_nodes.contains(n))
        .unwrap();
    for (i, segment) in assembly.contact_interfaces[0]
        .segments
        .iter_mut()
        .enumerate()
    {
        if i != first && i != second {
            segment.stiffness = 0.;
        }
    }
    assembly.contact_interfaces[0]
        .segment_neighbors
        .fill([None; 4]);
    for nodes in [first_nodes, second_nodes] {
        for (node, point) in nodes[..3]
            .iter()
            .zip([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        {
            assembly.position.insert(*node, point);
            assembly.velocity.insert(*node, [0.; 3]);
        }
    }
    assembly.position.insert(secondary, [0.2, 0.2, -0.1]);
    assembly.velocity.insert(secondary, [0., 0., -0.2]);
    use sonium_fem::physics::solid::contact::type25_normal::ImpactKind;
    for segment in &mut assembly.contact_interfaces[1].segments {
        segment.stiffness = 0.;
    }
    assembly.contact_interfaces[1]
        .segment_neighbors
        .fill([None; 4]);
    let sample = tetra_material::ShellSample {
        interface_id: 1,
        secondary_node: secondary,
        global_segment: first + 1,
        subtriangle: 0,
        projected_coordinates: [0.6, 0.2],
        maximum_gap: 10.,
    };
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/starter_state_reference.json"
    ))
    .unwrap();
    for row in fixture["records"].as_array().unwrap() {
        let contact = tetra_material::StarterContact {
            sample,
            penetration_offset: row["offset"].as_f64().unwrap(),
        };
        let state = assembly.initialize_contact_state(&[contact]).unwrap();
        let retained = row["owner"][0].as_i64().unwrap() != 0;
        assert_eq!(state.owners.contains_key(&(1, secondary)), retained);
        assert_eq!(
            !state.negative_initial_contacts.is_empty(),
            row["negative_status"].as_bool().unwrap()
        );
        if retained {
            assert_eq!(
                state.histories[&(1, secondary)]
                    .history()
                    .normal
                    .penetration_offset,
                row["retained_offset"].as_f64().unwrap()
            );
            assert_eq!(
                state.histories[&(1, secondary)]
                    .history()
                    .normal
                    .current
                    .stiffness,
                0.
            );
        } else {
            assert!(state.histories.is_empty());
        }
    }
    let contact = tetra_material::StarterContact {
        sample,
        penetration_offset: 0.1,
    };
    assert!(
        assembly
            .initialize_contact_state(&[contact, contact])
            .is_err()
    );
    assert!(
        assembly
            .initialize_contact_state(&[tetra_material::StarterContact {
                penetration_offset: -0.1,
                ..contact
            }])
            .is_err()
    );
    let mut state = assembly.initialize_contact_state(&[contact]).unwrap();
    let query = tetra_material::ContactCycleQuery {
        interface_id: 1,
        secondary_node: secondary,
        maximum_gap: 10.,
    };
    let first_step = tetra_material::ContactStep {
        dt: 0.001,
        velocity_dt: 0.001,
        startup: true,
    };
    let initial = assembly
        .contact_cycle(&[query], first_step, 0., &mut state)
        .unwrap();
    assert_eq!(initial.selected.len(), 1);
    assert_eq!(initial.selected[0].impact, ImpactKind::Existing);
    assert!(
        initial
            .forces
            .nodal
            .values()
            .flatten()
            .all(|&x| x.abs() < 1e-12)
    );
    assert!(
        state.histories[&(1, secondary)]
            .history()
            .normal
            .current
            .stiffness
            > 0.
    );
    assembly.position.insert(secondary, [0.2, 0.2, -0.105]);
    assembly.velocity.insert(secondary, [0., 0., -5.]);
    let next = assembly
        .contact_cycle(
            &[query],
            tetra_material::ContactStep {
                startup: false,
                ..first_step
            },
            0.001,
            &mut state,
        )
        .unwrap();
    assert!(next.forces.nodal[&secondary][2] > 0.);
}

#[test]
fn original_startup_state_matches_actual_starter_and_rejects_changed_geometry() {
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/original_startup_reference.json"
    ))
    .unwrap();
    assert_eq!(
        reference["original_deck_sha256"],
        "d2483e05ab18c3be1010f116967c126338258ddd9e8212a09ddd76d785aa65e0"
    );
    assert_eq!(reference["results"]["original"]["errors"], 0);
    assert_eq!(reference["results"]["original"]["warnings"], 0);
    assert_eq!(
        reference["results"]["overlap_control"]["initial_overlap_reports"],
        serde_json::json!([220])
    );
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let state = assembly.initialize_original_contact_state().unwrap();
    assert_eq!(state, tetra_material::ContactCycleState::default());
    let node = *assembly.solid_contact_stiffness.keys().next().unwrap();
    let original = assembly.position[&node];
    assembly.position.get_mut(&node).unwrap()[0] += 0.01;
    assert!(assembly.initialize_original_contact_state().is_err());
    assembly.position.insert(node, original);
    let gap = assembly.fixed_shells.faces[0].main_nodal_gaps;
    assembly.fixed_shells.faces[0].main_nodal_gaps = [50.; 4];
    assert!(assembly.initialize_original_contact_state().is_err());
    assembly.fixed_shells.faces[0].main_nodal_gaps = gap;
    assembly.contact_interfaces[0].segments[0].stiffness = 0.;
    assert!(assembly.initialize_original_contact_state().is_err());
}

#[test]
fn original_first_contact_cycle_starts_without_forces() {
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let mut state = assembly.initialize_original_contact_state().unwrap();
    let queries: Vec<_> = assembly
        .contact_interfaces
        .iter()
        .flat_map(|interface| {
            interface
                .secondary
                .keys()
                .map(|&node| tetra_material::ContactCycleQuery {
                    interface_id: interface.id,
                    secondary_node: node,
                    maximum_gap: 1e30,
                })
        })
        .collect();
    assert_eq!(queries.len(), 628);
    let output = assembly
        .contact_cycle(
            &queries,
            tetra_material::ContactStep {
                dt: 1e-4,
                velocity_dt: 1e-4,
                startup: true,
            },
            0.,
            &mut state,
        )
        .unwrap();
    assert!(state.owners.is_empty());
    assert!(output.forces.nodal.values().flatten().all(|&x| x == 0.));
    assert_eq!(output.forces.elastic_energy, 0.);
    assert!(output.released.is_empty() && output.deleted.is_empty());
    assert!(state.negative_initial_contacts.is_empty());
}

#[test]
fn shooting_secondaries_clear_owners_preserve_history_and_cannot_reimpact() {
    use sonium_fem::physics::solid::contact::type25_pair::{PairHistory, SecondaryHistory};
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/shooting_reference.json"
    ))
    .unwrap();
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let secondary = *assembly.contact_interfaces[0]
        .secondary
        .keys()
        .next()
        .unwrap();
    let segment = assembly.contact_interfaces[0]
        .segments
        .iter()
        .position(|s| s.stiffness > 0. && !s.nodes.contains(&secondary))
        .unwrap();
    let mut history = PairHistory {
        previous_friction: [1., 2., 3.],
        current_friction: [4., 5., 6.],
        ..PairHistory::default()
    };
    history.normal.penetration_offset = 0.125;
    history.normal.current.stiffness = 123.;
    history.normal.previous.stiffness = 456.;
    let history = SecondaryHistory::new(history);
    for row in fixture["records"].as_array().unwrap() {
        // This API consumes finalized shooting tags. Signed stiffness stages
        // are source evidence, not an implicit native TAGOFF3N implementation.
        let retired = row["finalized"].as_f64().unwrap() == 0.;
        let mut state = tetra_material::ContactCycleState::default();
        for interface_id in [1, 2] {
            let key = (interface_id, secondary);
            state.histories.insert(key, history);
            state.negative_initial_contacts.insert(key);
            if row["owner"].as_i64().unwrap() > 0 {
                state.owners.insert(
                    key,
                    tetra_material::ShellSample {
                        interface_id,
                        secondary_node: secondary,
                        global_segment: segment + 1,
                        subtriangle: 0,
                        projected_coordinates: [0.6, 0.2],
                        maximum_gap: 10.,
                    },
                );
            }
        }
        let before = state.clone();
        assert!(
            assembly
                .finalize_shooting_secondaries(&[secondary, usize::MAX], &mut state)
                .is_err()
        );
        assert_eq!(state, before);
        if retired {
            assembly
                .finalize_shooting_secondaries(&[secondary, secondary], &mut state)
                .unwrap();
        }
        for interface_id in [1, 2] {
            let key = (interface_id, secondary);
            assert_eq!(
                state.owners.contains_key(&key),
                row["final_owner"][0].as_i64().unwrap() > 0
            );
            assert_eq!(state.histories[&key], history);
        }
        assert_eq!(
            state.negative_initial_contacts,
            before.negative_initial_contacts
        );
        if retired {
            let saved = state.clone();
            let queries: Vec<_> = [1, 2]
                .map(|interface_id| tetra_material::ContactCycleQuery {
                    interface_id,
                    secondary_node: secondary,
                    maximum_gap: 10.,
                })
                .into();
            // Missing dynamic data would fail an admitted pair. Retired nodes
            // must skip both retained/new search and force evaluation repeatedly.
            let velocity = assembly.velocity.remove(&secondary).unwrap();
            for _ in 0..2 {
                let output = assembly
                    .contact_cycle(
                        &queries,
                        tetra_material::ContactStep {
                            dt: 1e-4,
                            velocity_dt: 1e-4,
                            startup: false,
                        },
                        1e-4,
                        &mut state,
                    )
                    .unwrap();
                assert!(output.selected.is_empty() && output.forces.pairs.is_empty());
                assert!(output.deleted.is_empty() && output.released.is_empty());
                assert_eq!(state, saved);
            }
            assembly.velocity.insert(secondary, velocity);
        }
    }
}

#[test]
fn original_shooting_tags_match_source_through_deletion_and_fading() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/nodal_tags_reference.json"
    ))
    .unwrap();
    let model: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tetra4/model.json"
    ))
    .unwrap();
    let ids: Vec<_> = model["elements"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["kind"] == "TETRA4")
        .map(|e| e["id"].as_u64().unwrap() as usize)
        .collect();
    let failure =
        JohnsonExplicitFailure::new(JohnsonCookDamage::new(0.1, 0.1, -0.1, 0., 0., 1e-20), 0.)
            .unwrap();
    for row in fixture["records"].as_array().unwrap() {
        let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
        let mut removed = Vec::new();
        for (i, value) in row["activity"].as_array().unwrap().iter().enumerate() {
            let activity = value.as_f64().unwrap();
            if activity == 0. {
                removed.push(ids[i]);
            } else if activity < 1. {
                failure
                    .advance(
                        &mut assembly.states[i].failure,
                        [1., 0., 0., 0., 0., 0.],
                        1.,
                        0.,
                        0.,
                        0.,
                    )
                    .unwrap();
                assert_eq!(assembly.states[i].failure.activity(), activity);
            }
        }
        assembly.erode_elements(&removed).unwrap();
        let mut state = tetra_material::ContactCycleState::default();
        let shooting = assembly
            .finalize_original_shooting_nodes(&mut state)
            .unwrap();
        assert_eq!(
            serde_json::json!(shooting),
            row["shooting"],
            "{}",
            row["name"]
        );
        assert_eq!(state.shooting_secondaries.len(), 2 * shooting.len());
        // Rigid slaves are not exempt from loss of element support, while
        // fixed shell nodes retain their independent shell support.
        if row["name"] == "all_deleted" || row["name"] == "all_fading" {
            assert!(
                assembly
                    .prescribed_translation
                    .slaves
                    .iter()
                    .all(|n| shooting.contains(n))
            );
            assert_eq!(shooting.len(), 220);
        }
        let saved = state.clone();
        assert_eq!(
            assembly
                .finalize_original_shooting_nodes(&mut state)
                .unwrap(),
            shooting
        );
        assert_eq!(state, saved);
    }
}

#[test]
fn material_deletion_schedules_fading_contact_cleanup_and_retries_failed_cycle() {
    let source: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tag_schedule_reference.json"
    ))
    .unwrap();
    for row in source["records"].as_array().unwrap() {
        let scheduled = row["pending"] == 1
            || (row["old"].as_f64().unwrap() > 0. && row["new"].as_f64().unwrap() == 0.);
        assert_eq!(scheduled, row["scheduled"] == 1);
    }
    let failure =
        JohnsonExplicitFailure::new(JohnsonCookDamage::new(0.1, 0.1, -0.1, 0., 0., 1e-20), 0.)
            .unwrap();
    let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
    let mut state = assembly.initialize_original_contact_state().unwrap();
    let step = tetra_material::ContactStep {
        dt: 1e-5,
        velocity_dt: 1e-5,
        startup: false,
    };
    for material in &mut assembly.states {
        failure
            .advance(
                &mut material.failure,
                [1., 0., 0., 0., 0., 0.],
                1.,
                0.,
                0.,
                0.,
            )
            .unwrap();
    }
    assembly.assemble(step.dt, 0.).unwrap();
    assembly
        .contact_cycle(&[], step, step.dt, &mut state)
        .unwrap();
    assert!(state.shooting_secondaries.is_empty());
    assert_eq!(assembly.last_contact_erosion.removed_elements, 0);
    // One zero transition schedules a pass that also removes contact faces
    // belonging to every still-fading element, without deleting their material.
    while assembly.states[0].failure.activity() >= f64::from(0.1_f32) {
        failure
            .advance(&mut assembly.states[0].failure, [0.; 6], 0., 0., 0., 0.)
            .unwrap();
    }
    assembly.assemble(step.dt, 0.).unwrap();
    assert_eq!(assembly.states[0].failure.activity(), 0.);
    assert!(assembly.states[1].failure.activity() > 0.);
    assert_eq!(assembly.last_contact_erosion.removed_elements, 720);
    assert!(assembly.solid_contact_faces().is_empty());
    let before = state.clone();
    assert!(
        assembly
            .contact_cycle(
                &[],
                tetra_material::ContactStep { dt: 0., ..step },
                step.dt,
                &mut state
            )
            .is_err()
    );
    assert_eq!(state, before);
    assembly
        .contact_cycle(&[], step, step.dt, &mut state)
        .unwrap();
    assert_eq!(state.shooting_secondaries.len(), 440);
    let before = state.clone();
    assembly.assemble(step.dt, 0.).unwrap();
    assert_eq!(assembly.last_contact_erosion.removed_elements, 0);
    assembly
        .contact_cycle(&[], step, step.dt, &mut state)
        .unwrap();
    assert_eq!(state, before);
}

#[test]
fn original_motion_matches_source_free_update_and_balances_constraint_impulses() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/motion_reference.json"
    ))
    .unwrap();
    for row in fixture["records"].as_array().unwrap() {
        let mut assembly = tetra_material::TetraMaterialAssembly::original().unwrap();
        let free = *assembly
            .solid_contact_stiffness
            .keys()
            .find(|n| !assembly.prescribed_translation.slaves.contains(n))
            .unwrap();
        let slave = assembly.prescribed_translation.slaves[0];
        let shell = *assembly.fixed_shells.nodal_mass.keys().next().unwrap();
        let vector =
            |name: &str| std::array::from_fn::<_, 3, _>(|d| row[name][d].as_f64().unwrap());
        assembly.position.insert(free, vector("position"));
        assembly.velocity.insert(free, vector("velocity"));
        assembly.mass.insert(free, row["mass"].as_f64().unwrap());
        let forces = std::collections::BTreeMap::from([
            (free, vector("force")),
            (slave, [2., -3., 4.]),
            (shell, [-5., 6., -7.]),
        ]);
        let dt = row["dt2"].as_f64().unwrap();
        let velocity_dt = row["dt12"].as_f64().unwrap();
        let initial_slave = assembly.position[&slave];
        let initial_shell = assembly.position[&shell];
        let balance = assembly
            .advance_original_motion(&forces, dt, velocity_dt, dt)
            .unwrap();
        for d in 0..3 {
            assert!((assembly.position[&free][d] - vector("new_position")[d]).abs() < 1e-14);
            assert!((assembly.velocity[&free][d] - vector("new_velocity")[d]).abs() < 1e-14);
            assert_eq!(
                balance.constraint_impulses[&shell][d],
                -velocity_dt * forces[&shell][d]
            );
            let target_velocity = if d == 0 { -2.5 } else { 0. };
            assert_eq!(
                balance.constraint_impulses[&slave][d],
                assembly.mass[&slave] * target_velocity - velocity_dt * forces[&slave][d]
            );
            assert_eq!(
                assembly.position[&slave][d],
                initial_slave[d] + dt * target_velocity
            );
        }
        assert_eq!(assembly.position[&shell], initial_shell);
        assert!(!balance.constraint_impulses.contains_key(&free));
        let residual = balance.kinetic_after
            - balance.kinetic_before
            - balance.force_work
            - balance.constraint_work;
        assert!(residual.abs() < 1e-12, "{residual}");
        assert!(balance.constraint_work > 0.); // Includes prescribed startup kinetic energy.
        let old_position = assembly.position.clone();
        assembly.velocity.remove(&free);
        let old_velocity = assembly.velocity.clone();
        assert!(
            assembly
                .advance_original_motion(&forces, dt, velocity_dt, 2. * dt)
                .is_err()
        );
        assert_eq!(assembly.position, old_position);
        assert_eq!(assembly.velocity, old_velocity);
    }
}

#[test]
fn original_coupled_transient_moves_free_nodes_and_poisoned_runs_cannot_resume() {
    let mut simulation = tetra_material::OriginalTetraTransient::new().unwrap();
    assert!(simulation.step(0.).is_err());
    assert_eq!(simulation.time, 0.);
    let first = simulation.step(1e-5).unwrap();
    assert_eq!(first.force_time, 0.);
    assert!(first.contact.selected.is_empty());
    assert_eq!(first.internal_work, 0.);
    assert!((first.motion.kinetic_after - first.motion.constraint_work).abs() < 1e-14);
    let initial_free: Vec<_> = simulation
        .assembly
        .solid_contact_stiffness
        .keys()
        .filter(|node| {
            !simulation
                .assembly
                .prescribed_translation
                .slaves
                .contains(node)
        })
        .map(|&node| (node, simulation.assembly.position[&node]))
        .collect();
    let second = simulation.step(1e-5).unwrap();
    assert_eq!(second.force_time, 1e-5);
    assert!(second.internal_work > 0.);
    assert!(
        initial_free
            .iter()
            .any(|(node, position)| simulation.assembly.position[node] != *position)
    );
    assert_eq!(simulation.time, 2e-5);
    // A late motion failure follows successful contact/material mutation.
    // Restoring the missing value must not allow reuse of that partial step.
    let node = initial_free[0].0;
    let mass = simulation.assembly.mass.remove(&node).unwrap();
    assert!(simulation.step(1e-5).is_err());
    simulation.assembly.mass.insert(node, mass);
    assert!(simulation.step(1e-5).unwrap_err().contains("cannot resume"));
    assert_eq!(simulation.time, 2e-5);
}

#[test]
fn original_tetra_main_stiffness_uses_starter_collapsed_brick_volume() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/tetra_contact_volume_reference.json"
    ))
    .unwrap();
    // The original impacted faces have area 12.5 and physical owner volume
    // 125/6. Actual VOLINT on that T4's collapsed brick returns 31.25.
    let case = &fixture["cases"][1];
    assert!((case["physical_volume"].as_f64().unwrap() - 125. / 6.).abs() < 1e-12);
    let volume = case["contact_volume"].as_f64().unwrap();
    let expected = (70. / 3.) * 12.5 * 12.5 / volume;
    let model = tetra_material::TetraMaterialAssembly::original().unwrap();
    let interface = model.contact_interfaces.iter().find(|i| i.id == 2).unwrap();
    for segment in [217, 1347] {
        assert!((interface.segments[segment - 1].stiffness - expected).abs() < 1e-12);
    }
}

#[test]
fn original_startup_material_and_motion_match_actual_engine_after_rigid_exclusion() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/material_startup_reference.json"
    ))
    .unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let dt = case["dt"].as_f64().unwrap();
        let mut simulation = tetra_material::OriginalTetraTransient::new().unwrap();
        let startup = simulation.step(dt).unwrap();
        let expected_work = &case["force_time_external_work_first_three"];
        assert!(
            (startup.force_time_external_work - expected_work[0].as_f64().unwrap()).abs() < 1e-12
        );
        let output = simulation.step(dt).unwrap();
        assert!(
            (output.force_time_external_work - expected_work[1].as_f64().unwrap()).abs() < 1e-12
        );
        assert_eq!(output.force_time, dt);
        assert_eq!(output.contact_friction_work, 0.);
        assert_eq!(output.contact_damping_work, 0.);
        assert!(
            (output.force_time_kinetic - case["force_time_kinetic"].as_f64().unwrap()).abs()
                < 1e-12
        );
        for id in [162, 163, 165, 168] {
            let state = simulation.assembly.material_state(id).unwrap();
            let expected = &case["material"][id.to_string()];
            for (d, name) in ["SX", "SY", "SZ", "SXY", "SYZ", "SXZ"]
                .into_iter()
                .enumerate()
            {
                assert!(
                    (state.stress[d] - expected[name].as_f64().unwrap()).abs() < 1e-12,
                    "element {id} {name}"
                );
            }
            assert!(
                (state.bulk_pressure - expected["BULK"].as_f64().unwrap()).abs() < 1e-12,
                "element {id} bulk"
            );
        }
        for node in [13, 14, 170] {
            for (d, name) in ["VX", "VY", "VZ"].into_iter().enumerate() {
                assert!(
                    (simulation.assembly.velocity[&node][d]
                        - case["nodes"][node.to_string()][name].as_f64().unwrap())
                    .abs()
                        < 1e-10,
                    "node {node} {name}"
                );
            }
        }
        // Fully rigid tetrahedra retain mass/contact presence but never enter
        // the deformable constitutive loop or its volume-smoothing support.
        assert_eq!(
            simulation.assembly.material_state(174).unwrap().stress,
            [0.; 6]
        );
        let third = simulation.step(dt).unwrap();
        assert!(
            (third.force_time_external_work - expected_work[2].as_f64().unwrap()).abs() < 1e-12
        );
    }
}

#[test]
fn original_transient_accepts_endpoint_clock_roundoff_but_not_an_extra_step() {
    for roundoff in [-5e-12, 2e-12] {
        let mut simulation = tetra_material::OriginalTetraTransient::new().unwrap();
        simulation.time = 5. - 1e-4 + roundoff;
        simulation.step(1e-4).unwrap();
        assert_eq!(simulation.time, 5.);
        assert!(simulation.step(1e-4).is_err());
        assert_eq!(simulation.time, 5.);
    }
    let mut simulation = tetra_material::OriginalTetraTransient::new().unwrap();
    simulation.time = 5. - 1e-4;
    assert!(simulation.step(2e-4).is_err());
    assert_eq!(simulation.time, 5. - 1e-4);
}
