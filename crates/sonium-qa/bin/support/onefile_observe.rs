//! Native onefile node and part observations without external-history inputs.
//!
//! Velocities are the stored staggered velocities. The history mapper must
//! account for output timing before comparing them to external TH records.

// Rust guideline compliant 2026-02-21
use super::{NodeFields, State};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Debug, Default, Clone, PartialEq, Serialize)]
pub struct Part {
    pub mass: f64,
    pub translational_kinetic: f64,
    pub momentum: [f64; 3],
    pub internal: f64,
    pub hourglass: f64,
    pub plastic_work: f64,
}

#[derive(Debug, Serialize)]
pub struct Observation {
    pub section_1: [f64; 9],
    /// Cumulative normal xyz then tangential xyz impulses for walls 850–853.
    pub wall_impulses: [[f64; 6]; 4],
    /// THCOQ's default eleven fields in their original order for shell 544.
    pub shell_544: [f64; 11],
    pub parts: [Part; 3],
    pub mass: f64,
    pub translational_kinetic: f64,
    /// Nodal-inertia energy at the stored staggered angular velocities.
    pub rotational_kinetic: f64,
    pub momentum: [f64; 3],
    pub node_displacement: BTreeMap<usize, [f64; 3]>,
    pub node_velocity: BTreeMap<usize, [f64; 3]>,
}

impl State {
    /// Captures CBILAN's part observations before rigid-wall velocity changes.
    ///
    /// # Errors
    /// Rejects invalid physical state through the normal observation checks.
    pub fn capture_part_history(&mut self) -> Result<(), String> {
        self.pre_wall_parts = None;
        self.pre_wall_parts = Some(self.observe()?.parts);
        Ok(())
    }

    /// Observes global energies at ECRIT's centered time before motion updates.
    ///
    /// Node histories and part observations retain their stored velocities.
    /// Call after acceleration constraints and before the velocity update.
    ///
    /// # Errors
    /// Rejects missing/nonfinite accelerations or an invalid previous interval.
    pub fn observe_centered_globals(
        &self,
        acceleration: &NodeFields<6>,
        previous_dt: f64,
    ) -> Result<Observation, String> {
        if !previous_dt.is_finite() || previous_dt < 0. {
            return Err("invalid onefile observation interval".into());
        }
        let mut observation = self.observe()?;
        observation.translational_kinetic = 0.;
        observation.rotational_kinetic = 0.;
        observation.momentum = [0.; 3];
        for (&node, velocity) in self.velocity.iter() {
            let a = acceleration
                .get(&node)
                .ok_or("missing observation acceleration")?;
            if a.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite observation acceleration".into());
            }
            // Preserve physical slave masses, without adding rigid-master mass.
            let mass = self.model.shell_nodal_mass[&node]
                + if node == 850 {
                    self.acceleration_mass[&850][0]
                } else {
                    0.
                };
            for d in 0..3 {
                let v = velocity[d] + 0.5 * previous_dt * a[d];
                let omega = velocity[d + 3] + 0.5 * previous_dt * a[d + 3];
                observation.translational_kinetic += 0.5 * mass * v * v;
                observation.momentum[d] += mass * v;
                observation.rotational_kinetic +=
                    0.5 * self.acceleration_mass[&node][d + 3] * omega * omega;
            }
        }
        Ok(observation)
    }

    /// Observes original parts and TH nodes using physical element masses.
    ///
    /// The rigid master's aggregate acceleration mass is not additional
    /// physical mass. Its slaves retain their physical shell mass. The moving
    /// wall's mass belongs to global totals, not to any shell part.
    ///
    /// # Errors
    /// Rejects nonfinite kinematics or inconsistent original total mass.
    pub fn observe(&self) -> Result<Observation, String> {
        if self
            .velocity
            .values()
            .flatten()
            .chain(self.position.values().flatten())
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite onefile observation".into());
        }
        let mut parts: [Part; 3] = std::array::from_fn(|_| Part::default());
        for (i, q) in self.model.quads.iter().enumerate() {
            let part = &mut parts[q.part - 1];
            let masses = self.geometry[i].lumped_masses(0.0079);
            for (slot, n) in q.nodes.iter().enumerate() {
                let m = masses[6 * slot];
                part.mass += m;
                for d in 0..3 {
                    part.momentum[d] += m * self.velocity[n][d];
                    part.translational_kinetic += 0.5 * m * self.velocity[n][d].powi(2);
                }
            }
            part.internal += self.internal_energy[i];
            part.hourglass += self.hourglass_work[i];
            part.plastic_work += self.plastic_work[i];
        }
        let wall_mass = self.acceleration_mass[&850][0];
        let mass = parts.iter().map(|p| p.mass).sum::<f64>() + wall_mass;
        if (mass - self.model.total_mass).abs() > 1e-7 {
            return Err("onefile observation mass mismatch".into());
        }
        let momentum = std::array::from_fn(|d| {
            parts.iter().map(|p| p.momentum[d]).sum::<f64>() + wall_mass * self.velocity[&850][d]
        });
        let translational_kinetic = parts.iter().map(|p| p.translational_kinetic).sum::<f64>()
            + (0..3)
                .map(|d| 0.5 * wall_mass * self.velocity[&850][d].powi(2))
                .sum::<f64>();
        let node_displacement = [1, 17, 33]
            .into_iter()
            .map(|n| {
                (
                    n,
                    std::array::from_fn(|d| self.position[&n][d] - self.model.nodes[&n][d]),
                )
            })
            .collect();
        // ECRIT uses nodal IN, not CBILAN's separate part inertia estimate.
        // The external half-step velocity centering is not applied here.
        let rotational_kinetic = self
            .acceleration_mass
            .iter()
            .map(|(node, mass)| {
                (3..6)
                    .map(|d| 0.5 * mass[d] * self.velocity[node][d].powi(2))
                    .sum::<f64>()
            })
            .sum();
        let node_velocity = [1, 17, 33]
            .into_iter()
            .map(|n| (n, std::array::from_fn(|d| self.velocity[&n][d])))
            .collect();
        let shell = self
            .model
            .quads
            .iter()
            .position(|q| q.id == 544)
            .ok_or("missing original TH shell 544")?;
        let r = self.previous[shell];
        let thickness = self.geometry[shell].thickness;
        // HM_READ_THGROU's DEF selects WWA 1,2,3,6,7,8,9,10,11,13,14:
        // membrane, bending, energies, active flag, and plastic-strain extrema.
        // CFINT3 multiplies stored FOR by t and MOM by t².
        let (plastic_min, plastic_max) = self.layers[shell]
            .states
            .iter()
            .map(|state| state.equiv_plastic_strain.abs())
            .fold((f64::INFINITY, 0_f64), |(lo, hi), v| (lo.min(v), hi.max(v)));
        let shell_544 = [
            r.membrane[0] / thickness,
            r.membrane[1] / thickness,
            r.membrane[2] / thickness,
            r.bending[0] / thickness.powi(2),
            r.bending[1] / thickness.powi(2),
            r.bending[2] / thickness.powi(2),
            self.internal_energy[shell] - self.bending_energy[shell],
            self.bending_energy[shell],
            1.,
            plastic_min,
            plastic_max,
        ];
        Ok(Observation {
            section_1: self.section_history,
            wall_impulses: self.wall_history,
            shell_544,
            parts: self.pre_wall_parts.clone().unwrap_or(parts),
            mass,
            translational_kinetic,
            rotational_kinetic,
            momentum,
            node_displacement,
            node_velocity,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn part_history_retains_pre_wall_kinematics_while_node_history_tracks_projection() {
        let mut s = State::original().unwrap();
        s.position.insert(17, [479.9, 0., 0.]);
        s.velocity.insert(17, [2., 3., 0., 0., 0., 0.]);
        let before = s.observe().unwrap().parts;
        s.capture_part_history().unwrap();
        let mut a = s.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
        s.project_stationary_walls(&mut a, 0.1, 0.1).unwrap();
        let observed = s.observe_centered_globals(&a, 0.1).unwrap();
        assert_eq!(observed.parts, before);
        assert_eq!(observed.node_velocity[&17], [0., 3., 0.]);
        s.pre_wall_parts = None;
        assert_ne!(s.observe().unwrap().parts, before);
    }
    #[test]
    fn centered_global_energy_uses_half_previous_interval_without_changing_node_history() {
        let s = State::original().unwrap();
        let mut a: NodeFields<6> = s.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
        a.get_mut(&850).unwrap()[0] = 2.;
        a.get_mut(&17).unwrap()[0] = 3.;
        let observed = s.observe_centered_globals(&a, 0.2).unwrap();
        let node_mass = s.model.shell_nodal_mass[&17];
        let expected = 0.5 * 500000. * 10.2_f64.powi(2) + 0.5 * node_mass * 0.3_f64.powi(2);
        assert!((observed.translational_kinetic - expected).abs() < 1e-8);
        assert!((observed.momentum[0] - (5100000. + 0.3 * node_mass)).abs() < 1e-8);
        assert_eq!(observed.node_velocity[&17], [0.; 3]);
        assert_eq!(s.velocity[&850][0], 10.);
        assert_eq!(
            s.observe_centered_globals(&a, 0.)
                .unwrap()
                .translational_kinetic,
            25000000.
        );
        assert!(s.observe_centered_globals(&a, -0.1).is_err());
        let incomplete = s
            .model
            .nodes
            .keys()
            .take(850)
            .map(|&n| (n, [0.; 6]))
            .collect();
        assert!(s.observe_centered_globals(&incomplete, 0.2).is_err());
    }
    #[test]
    fn initial_observation_counts_wall_once_and_keeps_original_part_masses() {
        let s = State::original().unwrap();
        let o = s.observe().unwrap();
        assert_eq!(o.shell_544, [0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0.]);
        assert_eq!(o.translational_kinetic, 25_000_000.);
        assert_eq!(o.rotational_kinetic, 0.);
        assert_eq!(o.momentum, [5_000_000., 0., 0.]);
        assert!((o.mass - 500927.9833954136).abs() < 1e-7);
        assert!((o.parts[0].mass - o.parts[2].mass).abs() < 1e-10);
        assert!(o.parts.iter().all(|p| p.translational_kinetic == 0.));
        assert_eq!(o.node_displacement.len(), 3);
        assert!(o.node_displacement.values().flatten().all(|&v| v == 0.));
    }
    #[test]
    fn uniform_angular_velocity_uses_original_numerical_shell_inertia() {
        let mut s = State::original().unwrap();
        for v in s.velocity.values_mut() {
            *v = [0., 0., 0., 2., -1., 3.];
        }
        // Prescribed kinematics for the inertia identity, not admissible BCs.
        // Four nodal inertias sum to rho*t*A*(t²/12+A/9): physical thickness
        // inertia plus the explicit shell's numerical stabilization inertia.
        let expected: f64 = s
            .geometry
            .iter()
            .map(|g| {
                0.5 * 0.0079
                    * g.thickness
                    * g.area
                    * (g.thickness.powi(2) / 12. + g.area / 9.)
                    * 14.
            })
            .sum();
        let o = s.observe().unwrap();
        assert!((o.rotational_kinetic - expected).abs() < 1e-10 * expected);
        assert_eq!(o.translational_kinetic, 0.);
    }

    #[test]
    fn translating_all_nodes_counts_no_extra_rigid_master_mass() {
        let mut s = State::original().unwrap();
        for v in s.velocity.values_mut() {
            *v = [2., -1., 3., 0., 0., 0.];
        }
        // This is an observation identity on prescribed kinematics, not an
        // admissible motion of the constrained original crash model.
        let o = s.observe().unwrap();
        assert!((o.translational_kinetic - 7. * o.mass).abs() < 1e-7);
        for (d, v) in [2., -1., 3.].into_iter().enumerate() {
            assert!((o.momentum[d] - v * o.mass).abs() < 1e-7);
        }
    }

    #[test]
    fn shell_history_splits_bending_work_from_membrane_work() {
        let mut s = State::original().unwrap();
        let i = s.model.quads.iter().position(|q| q.id == 544).unwrap();
        let q = &s.model.quads[i];
        let g = &s.geometry[i];
        // Prescribe a local linear rotation field on this original planar
        // element. The native shell update must produce positive bending work.
        for (slot, n) in q.nodes.iter().enumerate() {
            let speed = 1e-4 * g.local[slot].0;
            for d in 0..3 {
                s.velocity.get_mut(n).unwrap()[3 + d] = speed * g.ey[d];
            }
        }
        s.shell_forces(1e-4).unwrap();
        let observed = s.observe().unwrap().shell_544;
        assert!(observed[7] > 0.);
        assert!((observed[6] + observed[7] - s.internal_energy[i]).abs() < 1e-14);
        assert!(observed[3..6].iter().any(|v| v.abs() > 0.));
    }
}
