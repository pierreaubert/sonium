//! Observed active frozen-reference TR3 element timestep and stiffness limits.
//!
//! This is C3DT3 with NODADT0, IDTMINS0, IDTMIN7=2, DTMIN7=0,
//! G_DT1, JSMS0, MTN19, IGTYP9, OFF1, OFFG2, ALPE1 and zero offset.
//! Deletion, nodal timestep control and mass scaling are outside this operator.

// Rust guideline compliant 2026-02-21

/// Original input timestep factor after the source's single-precision setting.
pub(crate) const ORIGINAL_FACTOR: f64 = 0.9_f32 as f64;
#[derive(Debug, Clone, Copy)]
pub(crate) struct Parameters {
    pub(crate) length: f64,
    pub(crate) area: f64,
    pub(crate) thickness: f64,
    pub(crate) damping: f64,
    pub(crate) sound_speed: f64,
    pub(crate) a11: f64,
    pub(crate) factor: f64,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Response {
    pub(crate) viscosity_factor: f64,
    pub(crate) adjusted_length: f64,
    pub(crate) dt: f64,
    pub(crate) translation_stiffness: f64,
    pub(crate) rotation_stiffness: f64,
}
impl Parameters {
    /// Evaluates the active ordinary triangle timestep and stiffness branch.
    ///
    /// # Errors
    /// Rejects nonpositive/nonfinite geometric or material scales, negative
    /// damping, and nonfinite or underflowed derived limits.
    pub(crate) fn evaluate(self) -> Result<Response, String> {
        if [
            self.length,
            self.area,
            self.thickness,
            self.sound_speed,
            self.a11,
            self.factor,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
            || !self.damping.is_finite()
            || self.damping < 0.
        {
            return Err("invalid active TR3 timestep inputs".into());
        }
        let viscosity_factor = (1. + self.damping * self.damping).sqrt() - self.damping;
        let adjusted_length = self.length * viscosity_factor;
        let dt = self.factor * adjusted_length / self.sound_speed;
        let stiffness = self.area * self.thickness * self.a11 / (adjusted_length * adjusted_length);
        // Source ZEP81 is the stiffness factor; preserve its two multiplications.
        let stiffness = 0.81 * 0.81 * stiffness;
        if [viscosity_factor, adjusted_length, dt, stiffness]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err("invalid derived TR3 timestep/stiffness".into());
        }
        Ok(Response {
            viscosity_factor,
            adjusted_length,
            dt,
            translation_stiffness: stiffness,
            rotation_stiffness: 0.,
        })
    }
}
