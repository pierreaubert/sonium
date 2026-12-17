//! Deterministic adversarial fuzz regression tests for `sonium-sim-jlr`.
//!
//! Exercises NaN, Inf, zero, negative, and malformed JSON inputs across
//! `JlrGeometry::classify`, `JlrGeometry::voxel_annulus_area_mm2`, `CaseConfig`,
//! and `OperatingPoint`, verifying safe outputs or graceful errors with zero panics.

// Rust guideline compliant 2026-10-09

use sonium_sim_jlr::case::{CaseConfig, OperatingPoint};
use sonium_sim_jlr::geometry::JlrGeometry;
use sonium_sim_jlr::lbm::Cell;

#[test]
fn adversarial_geometry_coordinates_never_panic_or_leak_fluid() {
    let geom = JlrGeometry::default();

    // Non-finite coordinates must classify as Solid, never Fluid or panic.
    for &(x, y, z) in &[
        (f64::NAN, 0.0, 500.0),
        (0.0, f64::NAN, 500.0),
        (0.0, 0.0, f64::NAN),
        (f64::INFINITY, 0.0, 500.0),
        (0.0, f64::NEG_INFINITY, 500.0),
        (0.0, 0.0, f64::INFINITY),
        (0.0, 0.0, -100.0),
    ] {
        assert_eq!(
            geom.classify(x, y, z),
            Cell::Solid,
            "non-finite/out-of-bounds ({x}, {y}, {z}) must be Solid"
        );
    }

    // Non-finite rotation_deg must classify as Solid.
    let mut bad_rot = geom.clone();
    bad_rot.rotation_deg = f64::NAN;
    assert_eq!(bad_rot.classify(10.0, 10.0, 500.0), Cell::Solid);

    // Degenerate / empty grids in voxel_annulus_area_mm2 must return 0.0 without panicking.
    assert_eq!(geom.voxel_annulus_area_mm2(&[], 0, 0, 1.5), 0.0);
    assert_eq!(geom.voxel_annulus_area_mm2(&[], 4, 4, 1.5), 0.0);
    assert_eq!(
        geom.voxel_annulus_area_mm2(&[Cell::Fluid; 16], 4, 4, 0.0),
        0.0
    );
    assert_eq!(
        geom.voxel_annulus_area_mm2(&[Cell::Fluid; 16], 4, 4, -2.0),
        0.0
    );
    assert_eq!(
        geom.voxel_annulus_area_mm2(&[Cell::Fluid; 16], 4, 4, f64::NAN),
        0.0
    );
}

#[test]
fn malformed_jlr_json_inputs_fail_without_panicking() {
    for payload in [
        "",
        "{}",
        "null",
        "[]",
        "{\"dx_mm\": \"bad\"}",
        "{\"specific_power_kw_m3\": \"high\"}",
    ] {
        assert!(serde_json::from_str::<CaseConfig>(payload).is_err());
        assert!(serde_json::from_str::<OperatingPoint>(payload).is_err());
    }
}
