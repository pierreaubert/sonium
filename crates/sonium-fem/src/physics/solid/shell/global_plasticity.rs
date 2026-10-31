//! Global membrane/bending plasticity for rate-independent isotropic shells.
//!
//! The radial LAW2 branch with zero thickness integration points couples
//! membrane stress and normalized bending moments in one yield surface. It
//! does not replace thickness quadrature with an arbitrary point count.

// Rust guideline compliant 2026-02-21

use super::crash::ShellResultants;

/// Parameters of a global radial isotropic shell section.
#[derive(Clone, Copy, Debug)]
pub struct GlobalShellPlasticity {
    young: f64,
    poisson: f64,
    thickness: f64,
    yield_initial: f64,
    hardening: f64,
    exponent: f64,
    cap: f64,
}

/// State and independent work counters of a globally integrated shell.
#[derive(Clone, Copy, Debug, Default)]
pub struct GlobalShellState {
    /// Membrane stresses in local XX, YY, XY order.
    pub stress: [f64; 3],
    /// Bending resultants divided by squared thickness.
    pub normalized_moment: [f64; 3],
    /// Transverse shear stresses in local XZ, YZ order.
    pub transverse_stress: [f64; 2],
    /// Accumulated equivalent plastic strain.
    pub plastic_strain: f64,
    /// Accumulated membrane and transverse-shear work density.
    pub membrane_work: f64,
    /// Accumulated bending work density.
    pub bending_work: f64,
    /// Accumulated irreversible membrane/bending work density.
    pub plastic_work: f64,
}

impl GlobalShellPlasticity {
    /// Construct a rate-independent global radial shell section.
    ///
    /// Hardening is `min(a + b * plastic_strain.powf(n), cap)`. This branch
    /// excludes temperature effects, rate effects, damage, thickness evolution,
    /// and the alternative iterative coupled return.
    ///
    /// # Errors
    /// Rejects nonphysical or nonfinite parameters.
    pub fn new(
        young: f64,
        poisson: f64,
        thickness: f64,
        a: f64,
        b: f64,
        n: f64,
        cap: f64,
    ) -> Result<Self, String> {
        if ![young, poisson, thickness, a, b, n, cap]
            .iter()
            .all(|v| v.is_finite())
            || young <= 0.
            || poisson <= -1.0
            || poisson >= 0.5
            || thickness <= 0.
            || a <= 0.
            || b < 0.
            || n <= 0.
            || n > 1.
            || cap <= 0.
        {
            return Err("invalid global shell plasticity parameters".into());
        }
        Ok(Self {
            young,
            poisson,
            thickness,
            yield_initial: a,
            hardening: b,
            exponent: n,
            cap,
        })
    }

    fn elastic(&self, strain: [f64; 3]) -> [f64; 3] {
        let a = self.young / (1. - self.poisson * self.poisson);
        [
            a * (strain[0] + self.poisson * strain[1]),
            a * (strain[1] + self.poisson * strain[0]),
            self.young / (2. * (1. + self.poisson)) * strain[2],
        ]
    }
    fn compliance(&self, stress: [f64; 3]) -> [f64; 3] {
        [
            (stress[0] - self.poisson * stress[1]) / self.young,
            (stress[1] - self.poisson * stress[0]) / self.young,
            2. * (1. + self.poisson) * stress[2] / self.young,
        ]
    }

    /// Advance the global radial return and accumulate trapezoidal section work.
    ///
    /// Inputs are local engineering membrane/shear increments and curvature
    /// increments. Stored tensors must already be transported into this frame.
    /// Returns physical force and moment resultants per unit width.
    /// For a changing element volume, weight each work-density increment by
    /// that step's volume when accumulating the element's physical work.
    ///
    /// # Errors
    /// Rejects nonfinite increments/state or arithmetic overflow without committing.
    pub fn update(
        &self,
        state: &mut GlobalShellState,
        membrane: [f64; 3],
        curvature: [f64; 3],
        shear: [f64; 2],
    ) -> Result<ShellResultants, String> {
        if !membrane
            .iter()
            .chain(curvature.iter())
            .chain(shear.iter())
            .chain(state.stress.iter())
            .chain(state.normalized_moment.iter())
            .chain(state.transverse_stress.iter())
            .chain(
                [
                    state.plastic_strain,
                    state.membrane_work,
                    state.bending_work,
                    state.plastic_work,
                ]
                .iter(),
            )
            .all(|v| v.is_finite())
            || state.plastic_strain < 0.
        {
            return Err("invalid global shell increment or state".into());
        }
        let old = *state;
        let mut next = old;
        let elastic = self.elastic(membrane);
        let bending = self.elastic(curvature);
        for d in 0..3 {
            next.stress[d] += elastic[d];
            next.normalized_moment[d] += bending[d] * self.thickness / 12.;
        }
        let vm2 = |s: [f64; 3]| s[0] * s[0] + s[1] * s[1] - s[0] * s[1] + 3. * s[2] * s[2];
        let equivalent = (vm2(next.stress) + 16. * vm2(next.normalized_moment)).sqrt();
        let yield_stress = (self.yield_initial
            + self.hardening * old.plastic_strain.powf(self.exponent))
        .min(self.cap);
        let scale = if equivalent > yield_stress {
            yield_stress / equivalent
        } else {
            1.
        };
        for d in 0..3 {
            next.stress[d] *= scale;
            next.normalized_moment[d] *= scale;
        }
        let ds = std::array::from_fn(|d| next.stress[d] - old.stress[d]);
        let dm = std::array::from_fn(|d| next.normalized_moment[d] - old.normalized_moment[d]);
        let cs = self.compliance(ds);
        let cm = self.compliance(dm);
        let stress_sum: [f64; 3] = std::array::from_fn(|d| next.stress[d] + old.stress[d]);
        let moment_sum: [f64; 3] =
            std::array::from_fn(|d| next.normalized_moment[d] + old.normalized_moment[d]);
        let membrane_work = dot(stress_sum, membrane);
        let bending_work = self.thickness * dot(moment_sum, curvature);
        let elastic_work = dot(stress_sum, cs) + 12. * dot(moment_sum, cm);
        let plastic_work = 0.5 * (membrane_work + bending_work - elastic_work).max(0.);
        next.plastic_strain += plastic_work / yield_stress;
        next.plastic_work += plastic_work;
        next.membrane_work += 0.5 * membrane_work;
        next.bending_work += 0.5 * bending_work;
        let shear_modulus = (5. / 6.) * self.young / (2. * (1. + self.poisson));
        for (d, increment) in shear.into_iter().enumerate() {
            next.transverse_stress[d] += shear_modulus * increment;
            next.membrane_work +=
                0.5 * (old.transverse_stress[d] + next.transverse_stress[d]) * increment;
        }
        if !next
            .stress
            .iter()
            .chain(next.normalized_moment.iter())
            .chain(next.transverse_stress.iter())
            .chain(
                [
                    next.plastic_strain,
                    next.membrane_work,
                    next.bending_work,
                    next.plastic_work,
                ]
                .iter(),
            )
            .all(|v| v.is_finite())
        {
            return Err("global shell response overflow".into());
        }
        let result = ShellResultants {
            membrane: next.stress.map(|s| s * self.thickness),
            bending: next
                .normalized_moment
                .map(|m| m * self.thickness * self.thickness),
            shear: next.transverse_stress.map(|s| s * self.thickness),
        };
        *state = next;
        Ok(result)
    }
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn global_shell_elastic_work_and_plate_bending() {
        let law = GlobalShellPlasticity::new(210e9, 0.3, 0.0045, 1e12, 0., 1., 1e12).unwrap();
        let mut s = GlobalShellState::default();
        let k = 0.001;
        let r = law
            .update(&mut s, [1e-6, 0., 0.], [k, 0., 0.], [2e-6, 0.])
            .unwrap();
        let rigidity = 210e9 * 0.0045_f64.powi(3) / (12. * (1. - 0.3_f64.powi(2)));
        assert!((r.bending[0] / (rigidity * k) - 1.).abs() < 1e-12);
        let work = 0.5 * (r.membrane[0] * 1e-6 + r.bending[0] * k + r.shear[0] * 2e-6) / 0.0045;
        assert!(((s.membrane_work + s.bending_work) / work - 1.).abs() < 1e-12);
        assert!(s.plastic_strain < 1e-18);
        law.update(&mut s, [-1e-6, 0., 0.], [-k, 0., 0.], [-2e-6, 0.])
            .unwrap();
        assert!(
            s.stress
                .iter()
                .chain(s.normalized_moment.iter())
                .all(|v| v.abs() < 1e-10)
        );
        assert!((s.membrane_work + s.bending_work).abs() < 1e-12);
    }
    #[test]
    fn global_shell_coupled_yield_and_plastic_work() {
        let law = GlobalShellPlasticity::new(210e9, 0.3, 0.0045, 300e6, 0., 1., 300e6).unwrap();
        let mut s = GlobalShellState::default();
        for _ in 0..20 {
            law.update(&mut s, [0.0002, -0.00006, 0.0001], [0.1, 0., 0.], [0.; 2])
                .unwrap();
        }
        let vm2 = |a: [f64; 3]| a[0] * a[0] + a[1] * a[1] - a[0] * a[1] + 3. * a[2] * a[2];
        assert!(
            ((vm2(s.stress) + 16. * vm2(s.normalized_moment)).sqrt() / 300e6 - 1.).abs() < 1e-12
        );
        assert!(s.plastic_strain > 0.);
        assert!((s.plastic_work / (300e6 * s.plastic_strain) - 1.).abs() < 1e-12);
        let old = s;
        assert!(
            law.update(&mut s, [f64::NAN, 0., 0.], [0.; 3], [0.; 2])
                .is_err()
        );
        assert_eq!(s.plastic_strain, old.plastic_strain);
    }
}
