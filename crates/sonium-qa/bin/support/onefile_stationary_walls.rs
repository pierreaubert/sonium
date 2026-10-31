//! Original stationary wall search and sequential nodal projection.
//!
//! Starter selects candidates from reference coordinates at signed gaps between
//! zero and Dsearch=500. All 851 nodes qualify. Integration must separately
//! preserve the source ordering of rigid-body and boundary constraints.

// Rust guideline compliant 2026-02-21
use super::State;
use sonium_fem::physics::solid::contact::kinematic_wall::{CurvedWall, PlaneWall, WallStep};
use std::collections::BTreeMap;

impl State {
    /// Returns original stationary wall candidate lists in deck order.
    pub fn stationary_wall_candidates(&self) -> [Vec<usize>; 3] {
        let mut candidates: [Vec<usize>; 3] = std::array::from_fn(|_| Vec::new());
        for (&node, p) in &self.model.nodes {
            let gaps = [
                ((p[0] - 320.).powi(2) + (p[1] - 80.).powi(2) + p[2].powi(2)).sqrt() - 50.,
                ((p[0] - 400.).powi(2) + (p[1] + 140.).powi(2)).sqrt() - 40.,
                480. - p[0],
            ];
            for (list, gap) in candidates.iter_mut().zip(gaps) {
                if (0. ..=500.).contains(&gap) {
                    list.push(node);
                }
            }
        }
        candidates
    }

    /// Projects stationary walls and returns their current impulses.
    ///
    /// Uses hash-pinned card geometry and all candidates, including zero-mass
    /// nodes. Rotations remain unchanged. A failed cycle must be abandoned.
    ///
    /// # Errors
    /// Rejects incomplete/nonfinite accelerations or invalid projection data.
    pub fn project_stationary_walls(
        &mut self,
        acceleration: &mut BTreeMap<usize, [f64; 6]>,
        dt: f64,
        velocity_dt: f64,
    ) -> Result<[[f64; 3]; 3], String> {
        if acceleration.keys().ne(self.model.nodes.keys())
            || acceleration.values().flatten().any(|x| !x.is_finite())
        {
            return Err("invalid stationary-wall acceleration map".into());
        }
        let mut impulses = [[0.; 3]; 3];
        let previous_dt = 2. * velocity_dt - dt;
        if !previous_dt.is_finite() || previous_dt < 0. {
            return Err("invalid stationary-wall previous interval".into());
        }
        for (wall, nodes) in self.stationary_wall_candidates().into_iter().enumerate() {
            for n in nodes {
                let step = WallStep {
                    position: self.position[&n],
                    velocity: std::array::from_fn(|d| self.velocity[&n][d]),
                    acceleration: std::array::from_fn(|d| acceleration[&n][d]),
                    mass: self.acceleration_mass[&n][0],
                    dt,
                    velocity_dt,
                };
                let result = match wall {
                    0 => CurvedWall::Sphere {
                        center: [320., 80., 0.],
                        radius: 50.,
                    }
                    .project(step),
                    1 => CurvedWall::Cylinder {
                        point: [400., -140., 0.],
                        axis: [0., 0., 1.],
                        radius: 40.,
                    }
                    .project(step),
                    _ => PlaneWall {
                        point: [480., 0., 0.],
                        normal: [-1., 0., 0.],
                        friction: 0.2,
                    }
                    .project(step),
                }?;
                // RGWALS/RGWALC/RGWALL accumulate -DT1/(2*DT12) v·Jn.
                // For unfiltered plane friction, RGWALL additionally uses the
                // post-projection velocity dotted with the tangential impulse.
                // Keep this source reporting convention separate from a physical
                // kinetic-energy loss calculation (especially for sticking).
                if result.contact {
                    // Independent discrete kinetic loss at the velocity-update
                    // phase, using the projection's effective nodal mass.
                    // Keep the sign: projection energy creation must remain
                    // visible. Later rigid/BC projection is a separate audit.
                    let loss = 0.5
                        * step.mass
                        * (0..3)
                            .map(|d| {
                                let before = step.velocity[d] + velocity_dt * step.acceleration[d];
                                let after =
                                    result.velocity[d] + velocity_dt * result.acceleration[d];
                                (before - after) * (before + after)
                            })
                            .sum::<f64>();
                    self.stationary_wall_predicted_kinetic_loss[wall] += loss;
                    let normal_work: f64 = (0..3)
                        .filter(|&d| wall != 2 || d == 0)
                        .map(|d| step.velocity[d] * result.wall_impulse[d])
                        .sum();
                    let tangent_work = if wall == 2 {
                        result.velocity[1] * result.wall_impulse[1]
                            + result.velocity[2] * result.wall_impulse[2]
                    } else {
                        0.
                    };
                    self.stationary_wall_reported_work[wall] -=
                        0.5 * previous_dt / velocity_dt * normal_work + tangent_work;
                }
                self.velocity.get_mut(&n).unwrap()[..3].copy_from_slice(&result.velocity);
                acceleration.get_mut(&n).unwrap()[..3].copy_from_slice(&result.acceleration);
                for d in 0..3 {
                    impulses[wall][d] += result.wall_impulse[d];
                }
            }
        }
        Ok(impulses)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_search_keeps_all_nodes_and_initial_obstacles_are_separated() {
        let mut s = State::original().unwrap();
        for nodes in s.stationary_wall_candidates() {
            assert_eq!(nodes, s.model.nodes.keys().copied().collect::<Vec<_>>());
        }
        let mut a = s.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
        let before = s.velocity.clone();
        assert_eq!(
            s.project_stationary_walls(&mut a, 1e-4, 1e-4).unwrap(),
            [[0.; 3]; 3]
        );
        assert_eq!(s.velocity, before);
        assert_eq!(s.stationary_wall_reported_work, [0.; 3]);
        assert_eq!(s.stationary_wall_predicted_kinetic_loss, [0.; 3]);
        s.position.get_mut(&1).unwrap()[0] = 10000.;
        assert!(
            s.stationary_wall_candidates()
                .iter()
                .all(|v| v.contains(&1))
        );
    }
    #[test]
    fn sphere_contact_preserves_tangent_and_accounts_for_impulse() {
        let mut s = State::original().unwrap();
        let mass = s.acceleration_mass[&1][0];
        s.position.insert(1, [269.9, 80., 0.]);
        s.velocity.insert(1, [2., 0.3, 0., 0., 0., 0.]);
        let mut a = s.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
        let impulse = s.project_stationary_walls(&mut a, 0.1, 0.1).unwrap();
        assert_eq!(s.velocity[&1][0], 0.);
        assert_eq!(s.velocity[&1][1], 0.3);
        assert!((impulse[0][0] - 2. * mass).abs() < 1e-12);
        assert_eq!(impulse[1..], [[0.; 3]; 2]);
        assert!((s.stationary_wall_reported_work[0] + 2. * mass).abs() < 1e-12);
        assert!((s.stationary_wall_predicted_kinetic_loss[0] - 2. * mass).abs() < 1e-12);
    }

    #[test]
    fn plane_sliding_reports_source_normal_and_tangential_work() {
        let mut s = State::original().unwrap();
        let mass = s.acceleration_mass[&1][0];
        s.position.insert(1, [479.9, 0., 0.]);
        s.velocity.insert(1, [2., 3., 0., 0., 0., 0.]);
        let mut a = s.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
        let impulses = s.project_stationary_walls(&mut a, 0.1, 0.1).unwrap();
        assert!((impulses[2][0] - 2. * mass).abs() < 1e-12);
        assert!((impulses[2][1] - 0.4 * mass).abs() < 1e-12);
        assert!((s.stationary_wall_reported_work[2] + 3.2 * mass).abs() < 1e-12);
        assert!((s.stationary_wall_predicted_kinetic_loss[2] - 3.12 * mass).abs() < 1e-12);
    }

    #[test]
    fn sticking_wall_loss_includes_tangential_kinetic_energy() {
        let mut s = State::original().unwrap();
        let mass = s.acceleration_mass[&1][0];
        s.position.insert(1, [479.9, 0., 0.]);
        s.velocity.insert(1, [2., 0.1, 0., 0., 0., 0.]);
        let mut a = s.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
        s.project_stationary_walls(&mut a, 0.1, 0.1).unwrap();
        assert_eq!(&s.velocity[&1][..3], &[0.; 3]);
        assert!((s.stationary_wall_predicted_kinetic_loss[2] - 2.005 * mass).abs() < 1e-12);
        assert!((s.stationary_wall_reported_work[2] + 2. * mass).abs() < 1e-12);
    }
}
