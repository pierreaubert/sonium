//! Original hexahedral model prerequisites; not a full transient parity claim.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/type25_hexa_model.rs"]
mod model;

#[path = "../bin/support/type25_ha8.rs"]
mod ha8;

#[path = "../bin/support/type25_ha8_frame.rs"]
mod frame;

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
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../decks/type25_original/hexa8/model.json")).unwrap();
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
