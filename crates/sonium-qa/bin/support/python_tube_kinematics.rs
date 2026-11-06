//! Composed instantaneous QEPH projection, base strains, and drilling strains.
//!
//! Generalized forces are fully integrated and conjugate to the 25 rate rows.
//! Finite-step correction, constitutive stabilization, and global frame updates
//! remain separate; this operator alone is not a complete transient element.

// Rust guideline compliant 2026-10-09
#[derive(Debug)]
pub struct Operators {
    pub area: f64,
    /// Rows: constant strain (8), base hourglass (6), drilling spin (1),
    /// drilling ksi (5), drilling eta (5). Columns are six DOFs per node.
    pub matrix: [[f64; 24]; 25],
}
impl Operators {
    /// Composes the original tube operators with drilling disabled (ISROT=0).
    ///
    /// # Errors
    /// Rejects invalid local geometry or nonfinite composed operators.
    pub fn new(local: [[f64; 3]; 4]) -> Result<Self, String> {
        Self::with_drilling(local, false)
    }
    /// Composes instantaneous operators with an explicit processed drilling flag.
    ///
    /// # Errors
    /// Rejects invalid local geometry or nonfinite operators.
    pub fn with_drilling(local: [[f64; 3]; 4], drilling_enabled: bool) -> Result<Self, String> {
        let projector = super::projection::Projector::new(local)?;
        let rest = projector.apply([0.; 24])?;
        // CZCORP5 explicitly sets Z1 to zero below its warp threshold.
        let base_local = if rest.warped {
            local
        } else {
            local.map(|p| [p[0], p[1], 0.])
        };
        let base = super::qeph::Operators::new(base_local)?;
        let drilling = if drilling_enabled {
            Some(super::drilling::Operators::new(base_local)?)
        } else {
            None
        };
        let mut out = Self {
            area: base.area,
            matrix: [[0.; 24]; 25],
        };
        // Flat ISROT0 projection is identity on all base strain rows. Copy
        // those rows directly instead of applying them to24 unit vectors.
        if !rest.warped && !drilling_enabled {
            out.matrix[..8].copy_from_slice(&base.constant);
            out.matrix[8..14].copy_from_slice(&base.hourglass);
            if out.matrix.iter().flatten().any(|v| !v.is_finite()) {
                return Err("nonfinite composed QEPH operator".into());
            }
            return Ok(out);
        }
        for dof in 0..24 {
            let mut v = [0.; 24];
            v[dof] = 1.;
            let projection = projector.apply(v)?;
            let r = base.rates(projection.velocity)?;
            let d = if let Some(drilling) = &drilling {
                drilling.rates(projection.velocity, projection.drilling, r.hourglass)?
            } else {
                super::drilling::Rates {
                    membrane: [0.; 3],
                    spin: 0.,
                    ksi: [0.; 5],
                    eta: [0.; 5],
                }
            };
            let mut c = r.constant;
            for i in 0..3 {
                c[i] += d.membrane[i];
            }
            let rates = c
                .into_iter()
                .chain(r.hourglass)
                .chain([d.spin])
                .chain(d.ksi)
                .chain(d.eta);
            for (row, value) in out.matrix.iter_mut().zip(rates) {
                row[dof] = value;
            }
        }
        if out.matrix.iter().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite composed QEPH operator".into());
        }
        Ok(out)
    }
    /// Evaluates all generalized rates from local nodal velocities.
    ///
    /// # Errors
    /// Rejects nonfinite input or output.
    pub fn rates(&self, velocity: [f64; 24]) -> Result<[f64; 25], String> {
        if velocity.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite QEPH velocity".into());
        }
        let result = self
            .matrix
            .each_ref()
            .map(|row| row.iter().zip(velocity).map(|(b, v)| b * v).sum::<f64>());
        if result.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite QEPH rate".into());
        }
        Ok(result)
    }
    /// Maps integrated generalized forces to work-conjugate local nodal forces.
    ///
    /// # Errors
    /// Rejects nonfinite input or output.
    pub fn forces(&self, generalized: [f64; 25]) -> Result<[f64; 24], String> {
        if generalized.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite QEPH generalized force".into());
        }
        let result = std::array::from_fn(|i| {
            self.matrix
                .iter()
                .zip(generalized)
                .map(|(b, f)| b[i] * f)
                .sum::<f64>()
        });
        if result.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite QEPH nodal force".into());
        }
        Ok(result)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    const WARPED: [[f64; 3]; 4] = [
        [-2., -1., 0.3],
        [2.4, -1.2, -0.3],
        [1.9, 1.3, 0.3],
        [-2.3, 0.9, -0.3],
    ];
    #[test]
    fn original_processed_flag_disables_drilling_terms() {
        let local = WARPED.map(|p| [p[0], p[1], 0.]);
        let op = Operators::new(local).unwrap();
        let enabled = Operators::with_drilling(local, true).unwrap();
        let mut velocity = [0.; 24];
        velocity[5] = 1.;
        assert!(op.rates(velocity).unwrap().iter().all(|v| *v == 0.));
        assert!(
            enabled
                .rates(velocity)
                .unwrap()
                .iter()
                .any(|v| v.abs() > 1e-6)
        );
        assert!(op.matrix[14..].iter().flatten().all(|v| *v == 0.));
    }
    #[test]
    fn all_six_rigid_modes_have_zero_generalized_strain() {
        for local in [WARPED, WARPED.map(|p| [p[0], p[1], 0.])] {
            let op = Operators::new(local).unwrap();
            for mode in 0..6 {
                let mut v = [0.; 24];
                for i in 0..4 {
                    if mode < 3 {
                        v[6 * i + mode] = 1.;
                    } else {
                        let omega = std::array::from_fn(|j| f64::from(j == mode - 3));
                        v[6 * i..6 * i + 3].copy_from_slice(&super::super::cross(omega, local[i]));
                        v[6 * i + 3..6 * i + 6].copy_from_slice(&omega);
                    }
                }
                let rates = op.rates(v).unwrap();
                assert!(
                    rates.iter().all(|v| v.abs() < 1e-12),
                    "mode {mode}: {rates:?}"
                );
            }
        }
    }
    #[test]
    fn composed_transpose_preserves_work_and_force_moment_balance() {
        let op = Operators::new(WARPED).unwrap();
        let velocity = std::array::from_fn(|i| (i as f64 * 0.7).sin());
        let generalized = std::array::from_fn(|i| (i as f64 * 0.3).cos());
        let rates = op.rates(velocity).unwrap();
        let forces = op.forces(generalized).unwrap();
        let nodal: f64 = forces.iter().zip(velocity).map(|(f, v)| f * v).sum();
        let reduced: f64 = rates.iter().zip(generalized).map(|(r, f)| r * f).sum();
        assert!((nodal - reduced).abs() < 1e-12 * nodal.abs().max(1.));
        let mut force = [0.; 3];
        let mut moment = [0.; 3];
        for i in 0..4 {
            let arm = super::super::cross(WARPED[i], std::array::from_fn(|j| forces[6 * i + j]));
            for j in 0..3 {
                force[j] += forces[6 * i + j];
                moment[j] += arm[j] + forces[6 * i + 3 + j];
            }
        }
        assert!(force.iter().chain(&moment).all(|v| v.abs() < 1e-12));
        assert!(op.rates([f64::NAN; 24]).is_err());
        assert!(op.forces([f64::NAN; 25]).is_err());
    }
}
