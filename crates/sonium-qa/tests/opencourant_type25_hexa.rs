//! Original hexahedral model prerequisites; not a full transient parity claim.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/type25_hexa_model.rs"]
mod model;

#[path = "../bin/support/type25_ha8.rs"]
mod ha8;

#[path = "../bin/support/type25_ha8_frame.rs"]
mod frame;

#[path = "../bin/support/type25_ha8_material.rs"]
mod material;

#[path = "../bin/support/type25_ha8_failure.rs"]
mod failure;

#[path = "../bin/support/type25_hexa_assembly.rs"]
mod assembly;

#[path = "../bin/support/type25_hexa_contact.rs"]
mod contact;

#[path = "../bin/support/type25_hexa_forces.rs"]
mod forces;

#[test]
fn shared_edge_full_impact_and_global_selection_match_compiled_source_exactly() {
    use sonium_fem::physics::solid::contact::{
        type25_quad_impact::{ImpactBoundary, new_quadrilateral_impact},
        type25_quad_projection::QuadAdmissionInput,
        type25_selection::{NewImpactCandidate, NewImpactSelection},
    };
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_first_shared_edge_impact_reference.json"
    ))
    .unwrap();
    let mut records = fixture["records"].as_array().unwrap().clone();
    assert_eq!(records.len(), 20);
    let finer: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_finer_first_shared_edge_impact_reference.json"
    ))
    .unwrap();
    assert_eq!(finer["records"].as_array().unwrap().len(), 6);
    records.extend(finer["records"].as_array().unwrap().iter().cloned());
    for row in records {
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
        let boundaries = std::array::from_fn(|i| ImpactBoundary {
            neighbors: serde_json::from_value(row["boundaries"][i]["neighbors"].clone()).unwrap(),
            normals: serde_json::from_value(row["boundaries"][i]["normals"].clone()).unwrap(),
            corners: serde_json::from_value(row["boundaries"][i]["corners"].clone()).unwrap(),
        });
        let actual = new_quadrilateral_impact(
            input,
            boundaries,
            row["repeated_intersection"].as_bool().unwrap(),
        )
        .unwrap();
        assert_eq!(
            actual.admission.subtriangles,
            serde_json::from_value::<[Option<usize>; 2]>(row["subtriangles"].clone()).unwrap()
        );
        assert_eq!(
            actual.penetration,
            serde_json::from_value::<[f64; 2]>(row["penetration"].clone()).unwrap()
        );
        assert_eq!(
            actual.far,
            serde_json::from_value::<[u8; 2]>(row["far"].clone()).unwrap()
        );
    }
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_first_shared_edge_selection_reference.json"
    ))
    .unwrap();
    let mut cases = fixture["records"].as_array().unwrap().clone();
    assert_eq!(cases.len(), 10);
    let finer: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_finer_first_shared_edge_selection_reference.json"
    ))
    .unwrap();
    assert_eq!(finer["records"].as_array().unwrap().len(), 3);
    cases.extend(finer["records"].as_array().unwrap().iter().cloned());
    for row in cases {
        let mut reduction = NewImpactSelection::default();
        for (candidate, expected) in row["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .zip(row["expected"].as_array().unwrap())
        {
            reduction
                .consider(NewImpactCandidate {
                    global_segment: candidate[0].as_u64().unwrap() as usize,
                    local_segment: candidate[1].as_u64().unwrap() as usize,
                    subtriangle: candidate[2].as_u64().unwrap() as u8,
                    penetration: candidate[3].as_f64().unwrap(),
                })
                .unwrap();
            let actual = reduction.selected().unwrap();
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
                actual.penetration,
                expected["penetration"].as_f64().unwrap()
            );
        }
        if row["candidates"].as_array().unwrap().is_empty() {
            assert!(reduction.selected().is_none());
        }
    }
}

#[test]
fn first_shared_edge_projections_preserve_compiled_source_distance_ties() {
    use sonium_fem::physics::solid::contact::type25_quad_projection::project_quadrilateral;
    use std::collections::BTreeMap;
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_first_shared_edge_projection_reference.json"
    ))
    .unwrap();
    let records = fixture["records"].as_array().unwrap();
    assert_eq!(records.len(), 20);
    let mut split = BTreeMap::<String, Vec<(usize, f64, f64)>>::new();
    for row in records {
        let vertices = serde_json::from_value(row["vertices"].clone()).unwrap();
        let point = serde_json::from_value(row["point"].clone()).unwrap();
        let actual = project_quadrilateral(vertices, point).unwrap();
        let selected = row["selected"].as_u64().map(|v| v as usize);
        assert_eq!(actual.retained_subtriangle, selected);
        for (i, projection) in actual.triangles.iter().enumerate() {
            let values = [
                projection.plane_coordinates[0],
                projection.plane_coordinates[1],
                projection.closest_coordinates[0],
                projection.closest_coordinates[1],
                projection.squared_distance,
                actual.plane_depths[i],
            ];
            for (j, value) in values.into_iter().enumerate() {
                let expected = row["expected"][i][j].as_f64().unwrap();
                assert!(
                    (value - expected).abs() < 1e-13,
                    "cycle{} segment{} field{i}/{j}",
                    row["cycle"],
                    row["segment"]
                );
            }
        }
        if row["cycle"] == 5630 {
            let i = selected.unwrap();
            split
                .entry(row["state_kind"].as_str().unwrap().to_owned())
                .or_default()
                .push((
                    row["segment"].as_u64().unwrap() as usize,
                    actual.triangles[i].squared_distance,
                    row["expected"][i][4].as_f64().unwrap(),
                ));
        }
    }
    for pair in split.values_mut() {
        pair.sort_by_key(|p| p.0);
        assert_eq!(pair.len(), 2);
        assert_eq!(
            pair[0].1.total_cmp(&pair[1].1),
            pair[0].2.total_cmp(&pair[1].2)
        );
    }
}

#[test]
fn all_original_bricks_have_complete_ha8_integration() {
    let model = model::original().unwrap();
    let mut volume = 0.;
    for brick in &model.bricks {
        let points = ha8::points(&brick.geometry.coords).unwrap();
        let velocity = brick.geometry.coords.map(|x| [x[0], 2. * x[1], -x[2]]);
        for point in &points {
            volume += point.volume;
            for (actual, expected) in point.rate(&velocity).iter().zip([1., 2., -1., 0., 0., 0.]) {
                assert!((actual - expected).abs() < 1e-12, "brick {}", brick.id);
            }
        }
        assert!(
            (points.iter().map(|p| p.volume).sum::<f64>() - brick.geometry.volume).abs() < 1e-10
        );
    }
    assert!((volume - 15000.).abs() < 1e-8);
}

#[test]
fn original_brick_faces_reproduce_extracted_boundary() {
    use sonium_fem::physics::solid::contact::type25_segments::brick_surface_faces;
    use std::collections::{BTreeMap, BTreeSet};
    let model = model::original().unwrap();
    let mut counts: BTreeMap<[usize; 4], usize> = BTreeMap::new();
    let mut faces = Vec::new();
    for brick in &model.bricks {
        for face in brick_surface_faces(brick.nodes).unwrap() {
            let mut key = face;
            key.sort_unstable();
            *counts.entry(key).or_default() += 1;
            faces.push((brick.id, key));
        }
    }
    assert_eq!(faces.len(), 720);
    assert!(counts.values().all(|&c| c <= 2));
    let exterior: BTreeSet<_> = faces
        .into_iter()
        .filter(|(_, key)| counts[key] == 1)
        .collect();
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/model.json"
    ))
    .unwrap();
    let expected: BTreeSet<(usize, [usize; 4])> = fixture["initial_solid_boundary"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| {
            let mut nodes: Vec<usize> = entry["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| n.as_u64().unwrap() as usize)
                .collect();
            nodes.sort_unstable();
            (
                entry["element"].as_u64().unwrap() as usize,
                nodes.try_into().unwrap(),
            )
        })
        .collect();
    assert_eq!(exterior.len(), 164);
    assert_eq!(exterior, expected);
    // Degenerate bricks keep the first occurrence of each node per face.
    let collapsed = brick_surface_faces([1, 2, 3, 4, 5, 5, 5, 5]).unwrap();
    assert!(collapsed.iter().all(|f| f[2] == f[3] || f[3] != f[0]));
    assert!(brick_surface_faces([0, 2, 3, 4, 5, 6, 7, 8]).is_err());
}

#[path = "../bin/support/type25_hexa_search.rs"]
mod search;

#[path = "../bin/support/type25_hexa_stage.rs"]
mod stage;

#[path = "../bin/support/type25_hexa_transient.rs"]
mod transient;
