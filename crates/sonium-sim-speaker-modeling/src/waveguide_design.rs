//! Product-owned body-fitted waveguide geometry.
//!
//! The speaker simulator has a mesh-native waveguide configuration, but the
//! product model must own the geometry and the driver identity it belongs to.
//! Keeping this contract in the modeling crate prevents a simulator-side
//! waveguide from becoming an untracked second source of truth.

// Rust guideline compliant 2026-10-09

use serde::{Deserialize, Serialize};

/// Default hard-plastic waveguide specific impedance (Pa·s/m).
pub const DEFAULT_WAVEGUIDE_SPECIFIC_IMPEDANCE_PA_S_PER_M: f64 = 2.5e6;

fn default_waveguide_specific_impedance() -> f64 {
    DEFAULT_WAVEGUIDE_SPECIFIC_IMPEDANCE_PA_S_PER_M
}

/// Serializable waveguide geometry attached to one product driver.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProductWaveguideDesign {
    /// Exact [`ProductDriver`](crate::ProductDriver) ID receiving the guide.
    pub driver_id: String,
    /// Optional identified phase-plug geometry; consumers must explicitly support it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_plug: Option<PhasePlugDesign>,
    /// Control points `[t, radius_m]` for the horizontal profile.
    pub horizontal_spline: Vec<[f64; 2]>,
    /// Control points `[t, radius_m]` for the vertical profile.
    pub vertical_spline: Vec<[f64; 2]>,
    /// Guide depth measured from the baffle toward the driver (m).
    pub depth_m: f64,
    /// Constant specific acoustic impedance of the guide surface (Pa·s/m).
    #[serde(default = "default_waveguide_specific_impedance")]
    pub surface_specific_impedance_pa_s_per_m: f64,
}

impl ProductWaveguideDesign {
    /// Validate geometry and its terminal aperture radius.
    pub fn validate_for_aperture(&self, aperture_radius_m: f64) -> Result<(), String> {
        if self.driver_id.trim().is_empty() {
            return Err("waveguide driver id must not be blank".into());
        }
        if !self.depth_m.is_finite() || self.depth_m <= 0.0 {
            return Err("waveguide depth must be finite positive".into());
        }
        if !self.surface_specific_impedance_pa_s_per_m.is_finite()
            || self.surface_specific_impedance_pa_s_per_m <= 0.0
        {
            return Err("waveguide surface impedance must be finite positive".into());
        }
        if !aperture_radius_m.is_finite() || aperture_radius_m <= 0.0 {
            return Err("waveguide aperture radius must be finite positive".into());
        }
        if let Some(plug) = &self.phase_plug {
            plug.validate(self.depth_m)?;
        }
        validate_spline("horizontal", &self.horizontal_spline, aperture_radius_m)?;
        validate_spline("vertical", &self.vertical_spline, aperture_radius_m)?;
        Ok(())
    }
}

fn validate_spline(name: &str, points: &[[f64; 2]], aperture_radius_m: f64) -> Result<(), String> {
    if points.len() < 2 {
        return Err(format!("waveguide {name} spline needs at least two points"));
    }

    for (index, &[t, radius_m]) in points.iter().enumerate() {
        if !t.is_finite() || !radius_m.is_finite() || radius_m <= 0.0 {
            return Err(format!(
                "waveguide {name} spline point {index} must be finite with positive radius"
            ));
        }
        if !(0.0..=1.0).contains(&t) {
            return Err(format!(
                "waveguide {name} spline parameter {index} must be in [0, 1]"
            ));
        }
        if index > 0 && t <= points[index - 1][0] {
            return Err(format!(
                "waveguide {name} spline parameters must be strictly increasing"
            ));
        }
    }

    if points[0][0].abs() > 1.0e-12 || (points[points.len() - 1][0] - 1.0).abs() > 1.0e-12 {
        return Err(format!(
            "waveguide {name} spline must start at t=0 and end at t=1"
        ));
    }

    let terminal_radius_m = points[points.len() - 1][1];
    let tolerance = aperture_radius_m.abs().max(1.0) * 1.0e-12;
    if (terminal_radius_m - aperture_radius_m).abs() > tolerance {
        return Err(format!(
            "waveguide {name} spline must end at the driver aperture radius"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_waveguide() -> ProductWaveguideDesign {
        ProductWaveguideDesign {
            phase_plug: None,
            driver_id: "tweeter".into(),
            horizontal_spline: vec![[0.0, 0.05], [0.5, 0.03], [1.0, 0.013]],
            vertical_spline: vec![[0.0, 0.04], [0.5, 0.025], [1.0, 0.013]],
            depth_m: 0.025,
            surface_specific_impedance_pa_s_per_m: DEFAULT_WAVEGUIDE_SPECIFIC_IMPEDANCE_PA_S_PER_M,
        }
    }

    #[test]
    fn old_guide_json_retains_its_bytes_and_unknown_geometry_is_rejected() {
        let guide = valid_waveguide();
        let raw = serde_json::to_string(&guide).unwrap();
        assert!(!raw.contains("phase_plug"));
        let decoded: ProductWaveguideDesign = serde_json::from_str(&raw).unwrap();
        assert_eq!(serde_json::to_string(&decoded).unwrap(), raw);
        let mut value = serde_json::to_value(&guide).unwrap();
        value["unsupported_plug"] = serde_json::json!({"radius":0.01});
        assert!(serde_json::from_value::<ProductWaveguideDesign>(value).is_err());
    }

    #[test]
    fn central_body_has_a_continuous_tip_and_straight_cone_limit() {
        let mut plug = PhasePlugDesign {
            tip_z_m: 0.003,
            mouth_radius_m: 0.01,
            exponential_growth: 0.,
            minimum_clearance_m: 0.001,
            source_travel_m: 0.001,
            annular_ring: None,
        };
        assert_eq!(plug.radius_at(0.002, 0.03).unwrap(), 0.);
        assert_eq!(plug.radius_at(0.003, 0.03).unwrap(), 0.);
        assert!((plug.radius_at(0.0165, 0.03).unwrap() - 0.005).abs() < 1e-15);
        assert_eq!(plug.radius_at(0.03, 0.03).unwrap(), 0.01);
        plug.exponential_growth = 2.;
        assert!(plug.radius_at(0.0165, 0.03).unwrap() < 0.005);
        plug.source_travel_m = 0.01;
        assert!(plug.validate(0.03).is_err());
    }

    #[test]
    fn validates_and_round_trips() {
        let waveguide = valid_waveguide();
        waveguide
            .validate_for_aperture(0.013)
            .expect("valid product waveguide");
        let encoded = serde_json::to_string(&waveguide).expect("serialize waveguide");
        let decoded: ProductWaveguideDesign =
            serde_json::from_str(&encoded).expect("deserialize waveguide");
        assert_eq!(decoded, waveguide);
    }

    #[test]
    fn rejects_identity_and_profile_tampering() {
        let mut waveguide = valid_waveguide();
        waveguide.driver_id.clear();
        assert!(waveguide.validate_for_aperture(0.013).is_err());

        let mut waveguide = valid_waveguide();
        waveguide.horizontal_spline[1][0] = 0.0;
        assert!(waveguide.validate_for_aperture(0.013).is_err());

        let mut waveguide = valid_waveguide();
        waveguide.vertical_spline[2][1] *= 1.01;
        assert!(waveguide.validate_for_aperture(0.013).is_err());

        let mut waveguide = valid_waveguide();
        waveguide.surface_specific_impedance_pa_s_per_m = f64::NAN;
        assert!(waveguide.validate_for_aperture(0.013).is_err());
    }
}

/// Rigid central exponential body and optional tapered annular ring.
///
/// Axial coordinates run from the planar source at zero toward the mouth at
/// guide depth. These are assumed design variables, not dimensions from JBL.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhasePlugDesign {
    /// Axial location of the central body's zero-radius tip, in meters.
    pub tip_z_m: f64,
    /// Central body radius at the guide mouth, in meters.
    pub mouth_radius_m: f64,
    /// Dimensionless exponential growth; zero is the straight-cone limit.
    pub exponential_growth: f64,
    /// Required fluid gap and source travel clearance, in meters.
    pub minimum_clearance_m: f64,
    /// Maximum positive source travel reserved toward the plug, in meters.
    pub source_travel_m: f64,
    /// Optional floating tapered annular body; supports require a 3D model.
    pub annular_ring: Option<PhasePlugRing>,
}

/// Linear inner/outer profiles of an annular solid between two axial stations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhasePlugRing {
    /// Ring rear/front positions, measured from the planar source, in meters.
    pub axial_bounds_m: [f64; 2],
    /// Inner radii at the rear/front stations, in meters.
    pub inner_radius_m: [f64; 2],
    /// Outer radii at the rear/front stations, in meters.
    pub outer_radius_m: [f64; 2],
}

impl PhasePlugDesign {
    /// Checks finite dimensions and positive source clearance before meshing.
    ///
    /// # Errors
    /// Rejects invalid shape parameters, travel, axial extent or ring thickness.
    pub fn validate(&self, depth_m: f64) -> Result<(), String> {
        let values = [
            depth_m,
            self.tip_z_m,
            self.mouth_radius_m,
            self.minimum_clearance_m,
        ];
        if values.iter().any(|v| !v.is_finite() || *v <= 0.)
            || !self.exponential_growth.is_finite()
            || self.exponential_growth.abs() > 20.
            || !self.source_travel_m.is_finite()
            || self.source_travel_m < 0.
            || self.tip_z_m < self.minimum_clearance_m + self.source_travel_m
            || self.tip_z_m >= depth_m
        {
            return Err("Phase plug requires positive dimensions, finite growth within ±20, and tip clearance beyond source travel".into());
        }
        if let Some(ring) = &self.annular_ring {
            let [a, b] = ring.axial_bounds_m;
            if !a.is_finite()
                || !b.is_finite()
                || a < self.minimum_clearance_m + self.source_travel_m
                || b >= depth_m
                || a >= b
                || ring
                    .inner_radius_m
                    .iter()
                    .chain(&ring.outer_radius_m)
                    .any(|v| !v.is_finite() || *v <= 0.)
                || (0..2).any(|i| ring.outer_radius_m[i] <= ring.inner_radius_m[i])
            {
                return Err("Phase-plug ring requires positive thickness/radii, ordered interior axial bounds and source clearance".into());
            }
        }
        Ok(())
    }

    /// Evaluates the central-body radius on a previously validated axial interval.
    ///
    /// # Errors
    /// Rejects invalid designs or positions outside the guide.
    pub fn radius_at(&self, z_m: f64, depth_m: f64) -> Result<f64, String> {
        self.validate(depth_m)?;
        if !z_m.is_finite() || z_m < 0. || z_m > depth_m {
            return Err("Phase-plug position must be within the guide".into());
        }
        let t = ((z_m - self.tip_z_m) / (depth_m - self.tip_z_m)).max(0.);
        let shape = if self.exponential_growth.abs() < 1e-8 {
            t
        } else {
            (self.exponential_growth * t).exp_m1() / self.exponential_growth.exp_m1()
        };
        Ok(self.mouth_radius_m * shape)
    }
}
