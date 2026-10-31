//! Solid-face stiffness initialization and IGSTI=5 candidate combination.
//!
//! Geometry/material lookup supplies reference area, volume and bulk modulus.
//! Internal segments retain the source's negative marker until exposed. These
//! functions do not infer secondary stiffness or activate deleted segments.

// Rust guideline compliant 2026-02-21
/// One solid owner's contribution to a main segment's reference stiffness.
#[derive(Debug, Clone, Copy)]
pub struct SolidOwner {
    pub volume: f64,
    pub bulk_modulus: f64,
    pub fill_fraction: f64,
}

/// Element contributions used by ASSTIFI to initialize one node's stiffness.
#[derive(Debug, Clone, Copy, Default)]
pub struct NodalContributions {
    /// Sum of element reference volumes apportioned to this node.
    pub solid_volume: f64,
    /// Sum of apportioned reference volume times fill fraction and bulk modulus.
    pub bulk_volume: f64,
    /// Sum of shell Young's modulus times thickness at this node.
    pub shell_modulus_thickness: f64,
    pub shell_count: usize,
    /// Preassembled beam, spring, or other supported contributions.
    pub other_stiffness: f64,
}

impl NodalContributions {
    /// Calculates equivalent nodal stiffness from assembled reference contributions.
    ///
    /// Linear tetrahedra apportion one quarter of their volume per node, and
    /// linear bricks one eighth. This is reference initialization; erosion
    /// and interface scaling are separate operations. Shell contributions use
    /// their arithmetic average, not a sum or solid-volume weighting.
    ///
    /// # Errors
    /// Rejects nonfinite/negative contributions and arithmetic overflow.
    pub fn stiffness(self) -> Result<f64, &'static str> {
        if [
            self.solid_volume,
            self.bulk_volume,
            self.shell_modulus_thickness,
            self.other_stiffness,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.)
        {
            return Err("invalid TYPE25 nodal stiffness contributions");
        }
        // ASSTIFI uses EM30 for zero-volume nodes and a double THIRD exponent.
        let bulk = self.bulk_volume / self.solid_volume.max(1e-30);
        let mut stiffness = self.other_stiffness + bulk * (2. * self.solid_volume).powf(1. / 3.);
        if self.shell_count > 0 {
            stiffness += self.shell_modulus_thickness / self.shell_count as f64;
        }
        if !stiffness.is_finite() {
            return Err("TYPE25 nodal stiffness overflow");
        }
        Ok(stiffness)
    }
}

/// Initializes a linear solid face, averaging and marking two-owner internal faces.
///
/// Implements I25GAPM for ordinary linear solids, with nonnegative STFAC and
/// caller-resolved material modulus. Higher-order element multipliers, shell
/// overlays, and negative STFAC overrides require separate setup paths.
///
/// # Errors
/// Rejects nonfinite/negative inputs, zero area/volume and arithmetic overflow.
pub fn solid_face_stiffness(
    area: f64,
    scale: f64,
    first: SolidOwner,
    second: Option<SolidOwner>,
) -> Result<f64, &'static str> {
    if !area.is_finite() || area <= 0. || !scale.is_finite() || scale < 0. {
        return Err("invalid TYPE25 solid face area or scale");
    }
    let contribution = |owner: SolidOwner| {
        if !owner.volume.is_finite()
            || owner.volume <= 0.
            || !owner.bulk_modulus.is_finite()
            || owner.bulk_modulus < 0.
            || !owner.fill_fraction.is_finite()
            || owner.fill_fraction < 0.
        {
            return Err("invalid TYPE25 solid stiffness owner");
        }
        let stiffness =
            scale * owner.fill_fraction * area * area * owner.bulk_modulus / owner.volume;
        if !stiffness.is_finite() {
            return Err("TYPE25 solid stiffness overflow");
        }
        Ok(stiffness)
    };
    let first = contribution(first)?;
    let result = if let Some(second) = second {
        -0.5 * (contribution(second)? + first)
    } else {
        first
    };
    if !result.is_finite() {
        return Err("TYPE25 internal face stiffness overflow");
    }
    Ok(result)
}

/// Combines an active main face and signed secondary stiffness using IGSTI=5.
///
/// The result precedes the force kernel's factor of one half. Secondary signs
/// mark state and are removed as in I25COR3; negative internal main faces must
/// be exposed by topology handling before they can participate.
///
/// # Errors
/// Rejects nonfinite inputs, inactive negative main stiffness and overflow.
pub fn harmonic_candidate_stiffness(main: f64, secondary: f64) -> Result<f64, &'static str> {
    if !main.is_finite() || main < 0. || !secondary.is_finite() {
        return Err("invalid TYPE25 active candidate stiffness");
    }
    let secondary = secondary.abs();
    // I25COR3 uses double-precision EM30 to protect its denominator.
    let result = main * secondary / (main + secondary).max(1e-30);
    if !result.is_finite() || !(main + secondary).is_finite() {
        return Err("TYPE25 candidate stiffness overflow");
    }
    Ok(result)
}
