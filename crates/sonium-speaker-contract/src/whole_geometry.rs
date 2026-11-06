//! Physical dimensions of the current axisymmetric resolved enclosure template.
//!
//! One annular opening and a flat 52.5 mm radius diaphragm are supported. These
//! dimensions do not describe paired round ports, curved drivers or a JBL cabinet.

// Rust guideline compliant 2026-10-09

use serde::{Deserialize, Serialize};

/// Editable physical dimensions, independent of discretization and solver controls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Geometry {
    pub schema_version: u32,
    pub enclosure_radius_m: f64,
    pub cavity_depth_m: f64,
    pub baffle_radius_m: f64,
    pub baffle_half_thickness_m: f64,
    pub enclosure_bottom_thickness_m: f64,
    pub port_inner_radius_m: f64,
    pub port_outer_radius_m: f64,
    pub port_end_correction_m: f64,
}

impl Default for Geometry {
    fn default() -> Self {
        // Preserve the existing ResolvedAcousticConfig template exactly. Tests
        // compare these physical values with the executor's original defaults.
        Self {
            schema_version: 1,
            enclosure_radius_m: 0.08,
            cavity_depth_m: 0.1,
            baffle_radius_m: 0.1,
            baffle_half_thickness_m: 0.004,
            enclosure_bottom_thickness_m: 0.008,
            port_inner_radius_m: 0.055,
            port_outer_radius_m: 0.06,
            port_end_correction_m: 0.005,
        }
    }
}

impl Geometry {
    /// Validate dimensions against the existing diaphragm and fixed physical exterior.
    ///
    /// The current whole-speaker producer fixes diaphragm radius at 0.0525 m and
    /// the radial/upper/lower exterior boundaries at 0.16 m. Enlarging these is a
    /// separate domain study, never an automatic response to a geometry edit.
    ///
    /// # Errors
    /// Rejects unsupported versions, nonfinite/nonpositive sizes, invalid radial
    /// ordering, negative end correction and an enclosure outside the exterior.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1
            || [
                self.enclosure_radius_m,
                self.cavity_depth_m,
                self.baffle_radius_m,
                self.baffle_half_thickness_m,
                self.enclosure_bottom_thickness_m,
                self.port_inner_radius_m,
                self.port_outer_radius_m,
            ]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
            || !self.port_end_correction_m.is_finite()
            || self.port_end_correction_m < 0.
        {
            return Err(
                "Resolved geometry requires version 1 and finite physical dimensions".into(),
            );
        }
        if !(0.0525 < self.port_inner_radius_m
            && self.port_inner_radius_m < self.port_outer_radius_m
            && self.port_outer_radius_m < self.enclosure_radius_m
            && self.enclosure_radius_m <= self.baffle_radius_m
            && self.baffle_radius_m < 0.16)
        {
            return Err("Resolved radii must order fixed diaphragm < port inner < port outer < enclosure <= baffle < fixed exterior".into());
        }
        if self.cavity_depth_m + self.baffle_half_thickness_m + self.enclosure_bottom_thickness_m
            >= 0.16
            || self.baffle_half_thickness_m >= 0.16
        {
            return Err("Resolved enclosure must fit inside the fixed upper/lower exterior".into());
        }
        Ok(())
    }
}
