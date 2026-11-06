//! Verify physical inputs reach the actual model without changing numerical controls.

// Rust guideline compliant 2026-10-09

use sonium_sim_speaker_modeling::{
    resolved_acoustics::ResolvedAcousticConfig,
    whole_geometry::{apply, capture},
};
use sonium_speaker_contract::whole_geometry::Geometry;
#[test]
fn default_geometry_is_the_actual_existing_template_and_edits_are_atomic() {
    let original = ResolvedAcousticConfig::default();
    assert_eq!(capture(&original), Geometry::default());
    let mut config = original.clone();
    let mut geometry = Geometry::default();
    geometry.cavity_depth_m = 0.11;
    geometry.enclosure_radius_m = 0.085;
    geometry.baffle_radius_m = 0.105;
    geometry.baffle_half_thickness_m = 0.005;
    geometry.enclosure_bottom_thickness_m = 0.009;
    geometry.port_inner_radius_m = 0.056;
    geometry.port_outer_radius_m = 0.061;
    geometry.port_end_correction_m = 0.006;
    apply(&geometry, &mut config).unwrap();
    assert_eq!(capture(&config), geometry);
    let mut restored = config.clone();
    apply(&Geometry::default(), &mut restored).unwrap();
    assert_eq!(format!("{restored:?}"), format!("{original:?}"));
    let expected = format!("{config:?}");
    geometry.cavity_depth_m = 0.2;
    assert!(apply(&geometry, &mut config).is_err());
    assert_eq!(format!("{config:?}"), expected);
    // Canonical geometry fits the default domain but must also fit this actual one.
    geometry.cavity_depth_m = 0.11;
    config.lower_pml_start_m = -0.1;
    let expected = format!("{config:?}");
    assert!(apply(&geometry, &mut config).is_err());
    assert_eq!(format!("{config:?}"), expected);
}
