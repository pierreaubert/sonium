//! Ordinary LAW19 triangle membrane viscosity and reported work.
//!
//! Follows MULAWC after the material update for active, undamaged shells
//! with AREL=0. Old shell stress includes the previous numerical stress.
//! This operator does not update the constitutive material history.

// Rust guideline compliant 2026-02-21

#[derive(Debug, Clone, Copy)]
pub(crate) struct Parameters {
    pub(crate) area: f64,
    pub(crate) thickness: f64,
    pub(crate) density: f64,
    pub(crate) sound_speed: f64,
    pub(crate) damping: f64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Response {
    /// Updated physical plus numerical stress `[xx, yy, xy, yz, zx]`.
    pub(crate) stress: [f64; 5],
    pub(crate) coefficient: f64,
    /// Source old/new shell work, including previous and current numerical stress.
    pub(crate) work: f64,
}

impl Parameters {
    /// Adds membrane viscosity and computes the source's reported membrane work.
    ///
    /// `old_stress` is the preceding complete shell force stress, including its
    /// numerical contribution. `material_stress` is the new constitutive stress
    /// before numerical viscosity. Both use `[xx, yy, xy, yz, zx]` ordering.
    ///
    /// # Errors
    /// Rejects nonfinite inputs, negative time steps or damping, nonpositive
    /// geometry/material scales, and overflowing results.
    pub(crate) fn update(
        self,
        old_stress: [f64; 5],
        material_stress: [f64; 5],
        increment: [f64; 5],
        dt: f64,
    ) -> Result<Response, String> {
        if [self.area, self.thickness, self.density, self.sound_speed]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
            || !self.damping.is_finite()
            || self.damping < 0.
            || !dt.is_finite()
            || dt < 0.
            || old_stress
                .iter()
                .chain(&material_stress)
                .chain(&increment)
                .any(|v| !v.is_finite())
        {
            return Err("invalid TR3 viscosity inputs".into());
        }
        // Preserve constant_mod's ONEP414 arithmetic; this is not sqrt(2).
        let factor = ((1. + 0.4) + 0.01 + 0.004) * self.damping;
        // MULAWC regularizes inverse time at dt^2=EM20, including time zero.
        let inverse = dt / (dt * dt).max(1e-20);
        let coefficient = factor * self.sound_speed * self.area.sqrt() * inverse * self.density;
        let [xx, yy, xy, _, _] = increment;
        let mut stress = material_stress;
        stress[0] += coefficient * (xx + 0.5 * yy);
        stress[1] += coefficient * (yy + 0.5 * xx);
        stress[2] += coefficient * xy * (1. / 3.);
        let mut work = old_stress[0] * increment[0]
            + old_stress[1] * increment[1]
            + old_stress[2] * increment[2]
            + old_stress[3] * increment[3]
            + old_stress[4] * increment[4];
        // Keep the source's left-to-right sum across old and new contractions.
        work = work
            + stress[0] * increment[0]
            + stress[1] * increment[1]
            + stress[2] * increment[2]
            + stress[3] * increment[3]
            + stress[4] * increment[4];
        work = work * 0.5 * (self.area * self.thickness);
        if !coefficient.is_finite() || !work.is_finite() || stress.iter().any(|v| !v.is_finite()) {
            return Err("overflowing TR3 viscosity/work".into());
        }
        Ok(Response {
            stress,
            coefficient,
            work,
        })
    }
}
