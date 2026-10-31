//! Coupled extensive convection and intensive material-history rezoning.
//!
//! Density and energy use ACONV2 transfers. Stress, plastic strain, and
//! temperature use AREZO2 with a common frozen snapshot and current volumes.
//! This stage is separate from constitutive updates and nodal time integration.

// Rust guideline compliant 2026-02-21
use super::{material::State, transport::Transport};

#[derive(Debug, Clone, serde::Serialize)]
pub struct Cells {
    pub mass: Vec<f64>,
    pub internal_energy: Vec<f64>,
    pub material: Vec<State>,
}

impl Cells {
    /// Transports all original material fields using one frozen spatial snapshot.
    ///
    /// `self` contains current extensive and material values; `frozen` supplies
    /// pre-stage neighbor fields. Density is mass divided by the frozen volume.
    ///
    /// # Errors
    /// Rejects incomplete/nonfinite states, nonpositive mass, or negative plasticity.
    pub fn transport(
        &self,
        frozen: &Self,
        operator: &Transport,
        old_volumes: &[f64],
        new_volumes: &[f64],
        fluxes: &[f64],
        dt: f64,
    ) -> Result<Self, String> {
        let n = operator.element_ids.len();
        self.validate(n)?;
        frozen.validate(n)?;
        if old_volumes.len() != n
            || new_volumes.len() != n
            || old_volumes
                .iter()
                .chain(new_volumes)
                .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err("invalid state transport volume".into());
        }
        let density: Vec<_> = frozen
            .mass
            .iter()
            .zip(old_volumes)
            .map(|(m, v)| m / v)
            .collect();
        let energy_density: Vec<_> = frozen
            .internal_energy
            .iter()
            .zip(old_volumes)
            .map(|(e, v)| e / v)
            .collect();
        let mass = operator.advance(&self.mass, &density, fluxes, dt, 1.)?;
        let internal_energy =
            operator.advance(&self.internal_energy, &energy_density, fluxes, dt, 1.)?;
        let mut material = self.material.clone();
        for channel in 0..8 {
            let read = |s: &State| match channel {
                0..=5 => s.stress[channel],
                6 => s.plastic_strain,
                _ => s.temperature,
            };
            let current: Vec<_> = self.material.iter().map(read).collect();
            let previous: Vec<_> = frozen.material.iter().map(read).collect();
            let rezoned = operator.rezone(&current, &previous, new_volumes, fluxes, dt, 1.)?;
            for (s, v) in material.iter_mut().zip(rezoned) {
                match channel {
                    0..=5 => s.stress[channel] = v,
                    6 => s.plastic_strain = v,
                    _ => s.temperature = v,
                };
            }
        }
        let next = Self {
            mass,
            internal_energy,
            material,
        };
        next.validate(n)?;
        Ok(next)
    }

    fn validate(&self, n: usize) -> Result<(), String> {
        if self.mass.len() != n
            || self.internal_energy.len() != n
            || self.material.len() != n
            || self.mass.iter().any(|v| !v.is_finite() || *v <= 0.)
            || self.internal_energy.iter().any(|v| !v.is_finite())
            || self.material.iter().any(|s| {
                s.stress.iter().any(|v| !v.is_finite())
                    || !s.plastic_strain.is_finite()
                    || s.plastic_strain < 0.
                    || !s.temperature.is_finite()
            })
        {
            return Err("invalid transported cell state".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::Model;
    #[test]
    fn full_mesh_transport_conserves_extensive_fields_and_preserves_uniform_history() {
        let m = Model::original().unwrap();
        let op = Transport::new(&m).unwrap();
        let x: Vec<_> = op.node_ids.iter().map(|id| m.nodes[id]).collect();
        let volume = op.volumes(&x).unwrap();
        let v: Vec<_> = x.iter().map(|p| [0., 0.01 * p[1], -0.02 * p[2]]).collect();
        let flux = op.fluxes(&x, &v, &vec![[0.; 3]; x.len()]).unwrap();
        let cells = Cells {
            mass: volume.iter().map(|v| 8.93 * v).collect(),
            internal_energy: volume.iter().map(|v| 2. * v).collect(),
            material: vec![
                State {
                    stress: [1., 2., 3., 0.4, 0., 0.],
                    plastic_strain: 0.2,
                    temperature: 350.
                };
                volume.len()
            ],
        };
        let next = cells
            .transport(&cells, &op, &volume, &volume, &flux, 0.001)
            .unwrap();
        assert!((cells.mass.iter().sum::<f64>() - next.mass.iter().sum::<f64>()).abs() < 1e-13);
        assert!(
            (cells.internal_energy.iter().sum::<f64>() - next.internal_energy.iter().sum::<f64>())
                .abs()
                < 1e-13
        );
        for s in next.material {
            assert_eq!(s.stress, cells.material[0].stress);
            assert_eq!(s.plastic_strain, 0.2);
            assert_eq!(s.temperature, 350.);
        }
    }
    #[test]
    fn original_upwind_default_keeps_a_plastic_front_nonnegative() {
        let m = Model::original().unwrap();
        let op = Transport::new(&m).unwrap();
        let x: Vec<_> = op.node_ids.iter().map(|id| m.nodes[id]).collect();
        let volume = op.volumes(&x).unwrap();
        let v = vec![[0., 0., 1.]; x.len()];
        let flux = op.fluxes(&x, &v, &vec![[0.; 3]; x.len()]).unwrap();
        let cells = Cells {
            mass: volume.clone(),
            internal_energy: vec![0.; volume.len()],
            material: (0..volume.len())
                .map(|i| State {
                    plastic_strain: if i % 2 == 0 { 0.1 } else { 0. },
                    ..State::default()
                })
                .collect(),
        };
        let next = cells
            .transport(&cells, &op, &volume, &volume, &flux, 0.0001)
            .unwrap();
        assert!(
            next.material
                .iter()
                .all(|s| s.plastic_strain >= 0. && s.plastic_strain <= 0.1)
        );
    }

    #[test]
    fn frozen_fields_do_not_erase_local_constitutive_increment() {
        let m = Model::original().unwrap();
        let op = Transport::new(&m).unwrap();
        let x: Vec<_> = op.node_ids.iter().map(|id| m.nodes[id]).collect();
        let volume = op.volumes(&x).unwrap();
        let frozen = Cells {
            mass: volume.clone(),
            internal_energy: vec![0.; volume.len()],
            material: vec![State::default(); volume.len()],
        };
        let mut current = frozen.clone();
        current.material[0].stress[3] = 0.5;
        current.material[0].plastic_strain = 0.01;
        current.internal_energy[0] = 0.3;
        let v = vec![[0., 0., 1.]; x.len()];
        let flux = op.fluxes(&x, &v, &v).unwrap();
        let next = current
            .transport(&frozen, &op, &volume, &volume, &flux, 0.001)
            .unwrap();
        assert_eq!(next.material[0].stress[3], 0.5);
        assert_eq!(next.material[0].plastic_strain, 0.01);
        assert_eq!(next.internal_energy[0], 0.3);
        current.mass.pop();
        assert!(
            current
                .transport(&frozen, &op, &volume, &volume, &flux, 0.001)
                .is_err()
        );
    }
}
