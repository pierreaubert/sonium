//! Single-airbag MVOLUDT correction after the global mechanical/gas minimum.
//!
//! This is distinct from AIRBAGA1's standalone gas timestep. RESOL applies this
//! correction before the global timestep growth bound and maximum timestep.

// Rust guideline compliant 2026-10-09
#[derive(Debug, Clone, Copy)]
pub(crate) struct Parameters {
    pub(crate) gamma: f64,
    pub(crate) viscosity: f64,
    pub(crate) pressure: f64,
    /// Working volume minus the initial volume allowance, matching MVOLUDT.
    pub(crate) volume: f64,
    pub(crate) area: f64,
    pub(crate) surface_density: f64,
}

impl Parameters {
    /// Corrects a candidate timestep for one admitted monitored airbag volume.
    ///
    /// The source uses sqrt(1+viscosity), not sqrt(1+viscosity squared).
    /// Zero surface density preserves the candidate through the source's
    /// DTX=DTY branch. Original LEAK cards have positive surface density.
    ///
    /// # Errors
    /// Rejects invalid physical inputs or a nonpositive/nonfinite corrected timestep.
    pub(crate) fn evaluate(self, candidate: f64) -> Result<f64, String> {
        if [candidate, self.gamma, self.pressure, self.volume]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
            || [self.viscosity, self.area, self.surface_density]
                .iter()
                .any(|v| !v.is_finite() || *v < 0.)
        {
            return Err("invalid monitored-volume timestep inputs".into());
        }
        if self.surface_density == 0. {
            return Ok(candidate);
        }
        let dty = ((1. + self.viscosity).sqrt() - self.viscosity).min(1.);
        let dtx = (1.
            + candidate * candidate * self.gamma * self.pressure * self.area
                / self.volume
                / self.surface_density)
            .sqrt()
            .max(1.);
        let timestep = candidate * dty / dtx;
        if !timestep.is_finite() || timestep <= 0. {
            return Err("nonphysical monitored-volume timestep".into());
        }
        Ok(timestep)
    }
}
