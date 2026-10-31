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
