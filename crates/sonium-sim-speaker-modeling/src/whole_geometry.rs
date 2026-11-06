//! Apply canonical enclosure dimensions to the actual resolved physical model.

// Rust guideline compliant 2026-10-09

use crate::resolved_acoustics::ResolvedAcousticConfig;
use sonium_speaker_contract::whole_geometry::Geometry;

/// Capture the actual geometry independently of its requested representation.
pub fn capture(config: &ResolvedAcousticConfig) -> Geometry {
    Geometry {
        schema_version: 1,
        enclosure_radius_m: config.enclosure_radius_m,
        cavity_depth_m: config.cavity_depth_m,
        baffle_radius_m: config.baffle_radius_m,
        baffle_half_thickness_m: config.baffle_half_thickness_m,
        enclosure_bottom_thickness_m: config.enclosure_bottom_thickness_m,
        port_inner_radius_m: config.port_inner_radius_m,
        port_outer_radius_m: config.port_outer_radius_m,
        port_end_correction_m: config.port_end_correction_m,
    }
}

/// Apply physical inputs while preserving all numerical/domain/medium settings.
///
/// # Errors
/// Rejects invalid canonical geometry or a combination refused by the actual model.
pub fn apply(geometry: &Geometry, config: &mut ResolvedAcousticConfig) -> Result<(), String> {
    geometry.validate()?;
    let mut candidate = config.clone();
    candidate.enclosure_radius_m = geometry.enclosure_radius_m;
    candidate.cavity_depth_m = geometry.cavity_depth_m;
    candidate.baffle_radius_m = geometry.baffle_radius_m;
    candidate.baffle_half_thickness_m = geometry.baffle_half_thickness_m;
    candidate.enclosure_bottom_thickness_m = geometry.enclosure_bottom_thickness_m;
    candidate.port_inner_radius_m = geometry.port_inner_radius_m;
    candidate.port_outer_radius_m = geometry.port_outer_radius_m;
    candidate.port_end_correction_m = geometry.port_end_correction_m;
    candidate.validate().map_err(|e| e.to_string())?;
    *config = candidate;
    Ok(())
}
