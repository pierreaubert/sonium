//! Selected CDLEN3/CDT3 timestep and stiffness for active ordinary quad shells.
//!
//! Covers IHBE4/INVSTR110, frozen geometry, element timesteps, no mass scaling,
//! zero deletion threshold and unit area ratio. Nodal timestep and deletion
//! evolution belong to other caller branches.

// Rust guideline compliant 2026-02-21

pub(crate) const ORIGINAL_FACTOR: f64 = 0.9_f32 as f64;
#[derive(Debug, Clone, Copy)]
pub(crate) struct Parameters {
    pub(crate) local: [f64; 6],
    pub(crate) area: f64,
    pub(crate) thickness: f64,
    pub(crate) processed_young: f64,
    pub(crate) sound_speed: f64,
    pub(crate) damping: f64,
    pub(crate) membrane_hourglass: f64,
    pub(crate) flexural_hourglass: f64,
    pub(crate) factor: f64,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Response {
    pub(crate) length: f64,
    pub(crate) viscosity_factor: f64,
    pub(crate) adjusted_length: f64,
    pub(crate) dt: f64,
    pub(crate) translation_stiffness: f64,
    pub(crate) rotation_stiffness: f64,
}
impl Parameters {
    /// Computes the original characteristic length, element timestep and stiffness.
    ///
    /// # Errors
    /// Rejects invalid input scales, degenerate reference geometry or nonfinite limits.
    pub(crate) fn evaluate(self) -> Result<Response, String> {
        if [
            self.area,
            self.thickness,
            self.processed_young,
            self.sound_speed,
            self.factor,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
            || [
                self.damping,
                self.membrane_hourglass,
                self.flexural_hourglass,
            ]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.)
            || self.local.iter().any(|v| !v.is_finite())
        {
            return Err("invalid ordinary quad timestep inputs".into());
        }
        let [x2, y2, x3, y3, x4, y4] = self.local;
        let a1 = x2 * x2 + y2 * y2;
        let a2 = (x3 - x2) * (x3 - x2) + (y3 - y2) * (y3 - y2);
        let a6 = x3 * x3 + y3 * y3;
        let a3 = (x4 - x3) * (x4 - x3) + (y4 - y3) * (y4 - y3);
        let a4 = x4 * x4 + y4 * y4;
        let a5 = (x4 - x2) * (x4 - x2) + (y4 - y2) * (y4 - y2);
        if [a1, a2, a3, a4, a5, a6]
            .iter()
            .any(|v| !v.is_finite() || *v <= 1e-20)
        {
            return Err("degenerate ordinary quad timestep geometry".into());
        }
        let minimum = a1.min(a2).min(a4).min(a3.min(a5).min(a6));
        let dynamic = self.area * self.area / a5.max(a6).max(1e-20);
        let mut length2 = dynamic.max(minimum);
        let hg = self.membrane_hourglass.max(self.flexural_hourglass);
        if hg > 0. {
            let hourglass = 0.5 * (minimum + length2) / hg;
            if hourglass < length2 {
                length2 = hourglass;
            }
        }
        let length = length2.sqrt();
        let viscosity_factor = (1. + self.damping * self.damping).sqrt() - self.damping;
        let adjusted_length = length * viscosity_factor;
        let dt = self.factor * adjusted_length / self.sound_speed;
        let volume = self.thickness * self.area;
        let stiffness =
            0.5 * volume * self.processed_young / (adjusted_length * adjusted_length).max(1e-20);
        let stiffness = 0.81 * stiffness;
        if [length, viscosity_factor, adjusted_length, dt, stiffness]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err("nonfinite ordinary quad timestep/stiffness".into());
        }
        Ok(Response {
            length,
            viscosity_factor,
            adjusted_length,
            dt,
            translation_stiffness: stiffness,
            rotation_stiffness: 0.,
        })
    }
}
