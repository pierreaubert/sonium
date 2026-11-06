//! Independent element stress, nodal-force and hourglass work contractions.

// Rust guideline compliant 2026-10-09
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub(crate) struct Terms {
    pub(crate) elements: usize,
    pub(crate) material_reported: f64,
    pub(crate) hourglass_reported: f64,
    pub(crate) membrane_strain_work: f64,
    pub(crate) material_nodal_work: f64,
    pub(crate) hourglass_nodal_work: f64,
    pub(crate) total_nodal_work: f64,
    pub(crate) material_quadrature: f64,
    pub(crate) geometry_defect: f64,
    pub(crate) hourglass_frame_defect: f64,
    pub(crate) reporting_closure: f64,
    pub(crate) force_split_rounding: f64,
}
pub(crate) struct Input<'a> {
    pub(crate) old_stress: [f64; 5],
    pub(crate) stress: [f64; 5],
    pub(crate) increment: [f64; 5],
    pub(crate) volume: f64,
    pub(crate) dt: f64,
    pub(crate) velocity: &'a [[f64; 3]],
    pub(crate) angular: &'a [[f64; 3]],
    pub(crate) force: &'a [f64],
    pub(crate) material_force: &'a [f64],
    pub(crate) hourglass_force: &'a [f64],
    pub(crate) material_reported: f64,
    pub(crate) hourglass_reported: f64,
}
impl Terms {
    /// Evaluates independent tensor and force contractions for one element update.
    ///
    /// # Errors
    /// Rejects incomplete or nonfinite fields and a changed material work convention.
    pub(crate) fn evaluate(i: Input<'_>) -> Result<Self, String> {
        let count = i.velocity.len();
        if !matches!(count, 3 | 4)
            || i.angular.len() != count
            || i.force.len() != 6 * count
            || i.material_force.len() != 6 * count
            || i.hourglass_force.len() != 6 * count
            || !i.volume.is_finite()
            || i.volume <= 0.
            || !i.dt.is_finite()
            || i.dt < 0.
            || i.old_stress
                .iter()
                .chain(&i.stress)
                .chain(&i.increment)
                .chain(i.force)
                .chain(i.material_force)
                .chain(i.hourglass_force)
                .chain(i.velocity.iter().flatten())
                .chain(i.angular.iter().flatten())
                .any(|v| !v.is_finite())
        {
            return Err("invalid complete shell work-conjugacy fields".into());
        }
        let work = |force: &[f64]| -> f64 {
            force
                .as_chunks::<6>()
                .0
                .iter()
                .enumerate()
                .map(|(n, f)| {
                    (0..3)
                        .map(|a| f[a] * i.velocity[n][a] + f[a + 3] * i.angular[n][a])
                        .sum::<f64>()
                })
                .sum::<f64>()
                * i.dt
        };
        let strain = i
            .stress
            .into_iter()
            .zip(i.increment)
            .map(|(s, e)| s * e)
            .sum::<f64>()
            * i.volume;
        let quadrature = i
            .old_stress
            .into_iter()
            .zip(i.stress)
            .zip(i.increment)
            .map(|((old, new), e)| 0.5 * (old - new) * e)
            .sum::<f64>()
            * i.volume;
        let trapezoid = i
            .old_stress
            .into_iter()
            .zip(i.stress)
            .zip(i.increment)
            .map(|((old, new), e)| 0.5 * (old + new) * e)
            .sum::<f64>()
            * i.volume;
        let material = work(i.material_force);
        let hg = work(i.hourglass_force);
        let total = work(i.force);
        let out = Self {
            elements: 1,
            material_reported: i.material_reported,
            hourglass_reported: i.hourglass_reported,
            membrane_strain_work: strain,
            material_nodal_work: material,
            hourglass_nodal_work: hg,
            total_nodal_work: total,
            material_quadrature: quadrature,
            geometry_defect: strain - material,
            hourglass_frame_defect: i.hourglass_reported - hg,
            reporting_closure: i.material_reported - trapezoid,
            force_split_rounding: total - material - hg,
        };
        let scale = trapezoid.abs().max(1.);
        if out.values().into_iter().any(|v| !v.is_finite())
            || out.reporting_closure.abs() / scale > 2e-12
        {
            return Err("independent shell stress-work reporting does not close".into());
        }
        Ok(out)
    }
    pub(crate) fn add(&mut self, r: Self) {
        self.elements += r.elements;
        self.material_reported += r.material_reported;
        self.hourglass_reported += r.hourglass_reported;
        self.membrane_strain_work += r.membrane_strain_work;
        self.material_nodal_work += r.material_nodal_work;
        self.hourglass_nodal_work += r.hourglass_nodal_work;
        self.total_nodal_work += r.total_nodal_work;
        self.material_quadrature += r.material_quadrature;
        self.geometry_defect += r.geometry_defect;
        self.hourglass_frame_defect += r.hourglass_frame_defect;
        self.reporting_closure += r.reporting_closure;
        self.force_split_rounding += r.force_split_rounding;
    }
    pub(crate) fn values(self) -> [f64; 11] {
        [
            self.material_reported,
            self.hourglass_reported,
            self.membrane_strain_work,
            self.material_nodal_work,
            self.hourglass_nodal_work,
            self.total_nodal_work,
            self.material_quadrature,
            self.geometry_defect,
            self.hourglass_frame_defect,
            self.reporting_closure,
            self.force_split_rounding,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn linear_elastic_bar_has_analytic_energy_and_visible_stress_quadrature() {
        let velocity = [[1., 0., 0.], [0.; 3], [0.; 3]];
        let angular = [[0.; 3]; 3];
        let mut force = [0.; 18];
        force[0] = 0.6;
        // E=20, epsilon=0.1, volume=3: sigma=2 and U=0.3.
        let input = || Input {
            old_stress: [0.; 5],
            stress: [2., 0., 0., 0., 0.],
            increment: [0.1, 0., 0., 0., 0.],
            volume: 3.,
            dt: 1.,
            velocity: &velocity,
            angular: &angular,
            force: &force,
            material_force: &force,
            hourglass_force: &[0.; 18],
            material_reported: 0.3,
            hourglass_reported: 0.,
        };
        let terms = Terms::evaluate(input()).unwrap();
        assert!((terms.membrane_strain_work - 0.6).abs() < 1e-14);
        assert!((terms.material_quadrature + 0.3).abs() < 1e-14);
        assert!(terms.geometry_defect.abs() < 1e-14);
        let mut bad = input();
        bad.material_reported = 0.;
        assert!(Terms::evaluate(bad).is_err());
        let mut bad = input();
        bad.volume = f64::NAN;
        assert!(Terms::evaluate(bad).is_err());
    }
}
