//! Coupled original tube section and QEPH stabilization in a fixed local frame.
//!
//! This component advances all five points and returns local nodal forces.
//! Finite-step velocity correction precedes projection; frame transport belongs
//! to the driver.

// Rust guideline compliant 2026-02-21
use super::{failure, kinematics, material, section, stabilization};

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct State {
    pub section: section::Section,
    pub stabilization: stabilization::State,
    pub material_work: f64,
    pub plastic_work: f64,
}
#[derive(Debug, Clone, Copy)]
pub struct Increment {
    pub local: [[f64; 3]; 4],
    pub velocity: [f64; 24],
    pub dt: f64,
    pub time: f64,
    pub characteristic_length: f64,
}
impl State {
    /// Advances all material, failure and hourglass states in the current frame.
    ///
    /// # Errors
    /// Rejects invalid geometry, kinematics or constitutive updates without mutation.
    pub fn advance(
        &mut self,
        material: &material::Material,
        failure: &failure::Failure,
        input: Increment,
    ) -> Result<[f64; 24], String> {
        let op = kinematics::Operators::new(input.local)?;
        let corrected = super::step::correct(input.local, input.velocity, input.dt)?;
        let rates = op.rates(corrected)?;
        let mut next = self.clone();
        next.section.advance(
            material,
            failure,
            section::Increment {
                membrane: std::array::from_fn(|i| rates[i] * input.dt),
                curvature: std::array::from_fn(|i| rates[5 + i] * input.dt),
                transverse: [rates[3] * input.dt, rates[4] * input.dt],
                characteristic_length: input.characteristic_length,
                time: input.time,
                dt: input.dt,
            },
        )?;
        let forces = stabilization::Stabilization::original(input.local)?.advance(
            &mut next.stabilization,
            stabilization::Increment {
                rate: std::array::from_fn(|i| rates[8 + i]),
                dt: input.dt,
                // CZFINTCE multiplies VSTRE by THK0 and MSTRE by THK0².
                membrane: next.section.membrane.map(|v| v / 3.),
                bending: next.section.bending.map(|v| v / 9.),
                yield_stress: next.section.yield_stress,
                plastic_factor: next.section.plastic_factor,
                active: next.section.deleted_at.is_none(),
            },
        )?;
        let mut generalized = [0.; 25];
        for i in 0..3 {
            generalized[i] = op.area * next.section.membrane[i];
            generalized[5 + i] = op.area * next.section.bending[i];
        }
        for i in 0..2 {
            generalized[3 + i] = op.area * next.section.transverse[i];
        }
        for i in 0..6 {
            generalized[8 + i] = forces.elastic[i] + forces.damping[i];
        }
        let nodal = op.forces(generalized)?;
        next.material_work += op.area * (next.section.work_per_area - self.section.work_per_area);
        next.plastic_work +=
            op.area * (next.section.plastic_work_per_area - self.section.plastic_work_per_area);
        if !next.material_work.is_finite() || !next.plastic_work.is_finite() {
            return Err("nonfinite tube element work".into());
        }
        *self = next;
        Ok(nodal)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    const LOCAL: [[f64; 3]; 4] = [[-2., -1., 0.], [2., -1., 0.], [2., 1., 0.], [-2., 1., 0.]];
    fn laws() -> (material::Material, failure::Failure) {
        let model = super::super::Model::original().unwrap();
        (
            material::Material::original(&model).unwrap(),
            failure::Failure::original(&model).unwrap(),
        )
    }
    fn increment(velocity: [f64; 24]) -> Increment {
        Increment {
            local: LOCAL,
            velocity,
            dt: 1e-7,
            time: 1e-7,
            characteristic_length: 5.,
        }
    }
    #[test]
    fn membrane_patch_has_expected_forces_and_work() {
        let (m, f) = laws();
        let mut s = State::default();
        let mut v = [0.; 24];
        for i in 0..4 {
            v[6 * i] = 100. * LOCAL[i][0];
            v[6 * i + 1] = -30. * LOCAL[i][1];
        }
        let nodal = s.advance(&m, &f, increment(v)).unwrap();
        for i in 0..4 {
            assert!((nodal[6 * i] - 6.3 * LOCAL[i][0].signum()).abs() < 1e-12);
            assert!(nodal[6 * i + 1..6 * i + 6].iter().all(|v| v.abs() < 1e-12));
        }
        assert!((s.material_work - 8. * 0.5 * 6.3 * 1e-5).abs() < 1e-15);
        assert!(s.stabilization.stress.iter().all(|v| v.abs() < 1e-12));
    }
    #[test]
    fn hourglass_motion_couples_to_stabilization_with_work_balance() {
        let (m, f) = laws();
        let mut s = State::default();
        let mut v = [0.; 24];
        for (i, sign) in [1., -1., 1., -1.].into_iter().enumerate() {
            v[6 * i] = 100. * sign;
        }
        let nodal = s.advance(&m, &f, increment(v)).unwrap();
        let work: f64 = nodal
            .iter()
            .zip(v)
            .map(|(force, velocity)| force * velocity * 1e-7)
            .sum();
        let expected =
            2. * s.stabilization.internal_work.iter().sum::<f64>() + s.stabilization.damping_work;
        assert!((work - expected).abs() < 1e-12);
        assert!(s.material_work.abs() < 1e-14);
        assert!(s.stabilization.damping_work > 0.);
    }
    #[test]
    fn failed_update_does_not_partially_commit() {
        let (m, f) = laws();
        let mut s = State::default();
        let before = serde_json::to_value(&s).unwrap();
        let mut input = increment([0.; 24]);
        input.dt = -1.;
        assert!(s.advance(&m, &f, input).is_err());
        assert_eq!(serde_json::to_value(&s).unwrap(), before);
    }
}
