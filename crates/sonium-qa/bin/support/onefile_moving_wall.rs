//! Original finite moving-wall coupling to the translation-only rigid body.
//!
//! Force adjustment precedes acceleration reduction; contact follows it. The
//! stored reaction affects the next cycle. Stationary walls and self-contact
//! remain separate operations and are required before full transient parity.

// Rust guideline compliant 2026-02-21
use super::State;
use sonium_fem::physics::solid::contact::{
    kinematic_wall::WallStep, moving_wall::TranslatingParallelogram,
};
use std::collections::BTreeMap;

impl State {
    /// Applies the preceding moving-wall reaction before reducing nodal forces.
    ///
    /// # Errors
    /// Rejects invalid force maps or nonfinite wall reactions.
    pub fn acceleration_with_wall_reaction(
        &self,
        force: &BTreeMap<usize, [f64; 6]>,
    ) -> Result<BTreeMap<usize, [f64; 6]>, String> {
        if force.keys().ne(self.model.nodes.keys()) {
            return Err("incomplete onefile wall force map".into());
        }
        let mut adjusted = force.clone();
        let master = adjusted.get_mut(&850).unwrap();
        let corrected = self.moving_reaction.master_force(
            [master[0], master[1], master[2]],
            self.acceleration_mass[&850][0],
        )?;
        master[..3].copy_from_slice(&corrected);
        self.constrained_acceleration(&adjusted)
    }

    /// Projects the rigid master against the original translating finite wall.
    ///
    /// The caller supplies DT2, DT12, DT1 and the preceding wall predictor's
    /// normal velocity. Returns the impulse delivered to wall 850 this cycle.
    ///
    /// # Errors
    /// Rejects invalid acceleration maps, geometry, or timestep data.
    pub fn project_moving_wall(
        &mut self,
        acceleration: &mut BTreeMap<usize, [f64; 6]>,
        dt: f64,
        velocity_dt: f64,
        previous_dt: f64,
        previous_normal_velocity: f64,
    ) -> Result<[f64; 3], String> {
        if acceleration.keys().ne(self.model.nodes.keys())
            || acceleration.values().flatten().any(|x| !x.is_finite())
            || self.model.node_groups[&8] != [851]
        {
            return Err("invalid original moving-wall candidates or accelerations".into());
        }
        let wall = TranslatingParallelogram {
            origin: self.position[&850],
            // Adjacent corners relative to master 850 in the hash-pinned deck.
            edges: [[0., 100., 0.], [0., -100., 100.]],
            velocity: std::array::from_fn(|d| {
                self.velocity[&850][d] + velocity_dt * acceleration[&850][d]
            }),
            previous_normal_velocity,
            previous_dt,
        };
        let projected = wall.project(WallStep {
            position: self.position[&851],
            velocity: std::array::from_fn(|d| self.velocity[&851][d]),
            acceleration: std::array::from_fn(|d| acceleration[&851][d]),
            mass: self.rigid_mass,
            dt,
            velocity_dt,
        })?;
        self.moving_reaction.record(
            projected.wall_impulse,
            if projected.contact {
                self.rigid_mass
            } else {
                0.
            },
            velocity_dt,
        )?;
        // The rigid body's aggregate mass is used once; slave masses must not
        // also be counted. Pair with the delayed wall reaction in prepare_step.
        self.moving_wall_predicted_kinetic_work[1] += 0.5
            * self.rigid_mass
            * (0..3)
                .map(|d| {
                    let before = self.velocity[&851][d] + velocity_dt * acceleration[&851][d];
                    let after = projected.velocity[d] + velocity_dt * projected.acceleration[d];
                    (after - before) * (after + before)
                })
                .sum::<f64>();
        // RGWALP uses the pre-projection velocity relative to the wall
        // predictor, including the penetration-repair contribution to impulse.
        // This is its reported WFEXT convention, not an invented energy repair.
        let relative_impulse_power: f64 = (0..3)
            .map(|d| (self.velocity[&851][d] - wall.velocity[d]) * projected.wall_impulse[d])
            .sum();
        self.moving_wall_reported_work -= 0.5 * previous_dt / velocity_dt * relative_impulse_power;
        self.velocity.get_mut(&851).unwrap()[..3].copy_from_slice(&projected.velocity);
        acceleration.get_mut(&851).unwrap()[..3].copy_from_slice(&projected.acceleration);
        Ok(projected.wall_impulse)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_wall_pushes_whole_body_and_delays_master_reaction() {
        let mut s = State::original().unwrap();
        let force = s.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
        let mut a = s.acceleration_with_wall_reaction(&force).unwrap();
        let impulse = s
            .project_moving_wall(&mut a, 1e-4, 1e-4, 1e-4, 10.)
            .unwrap();
        assert!((impulse[0] + 10. * s.rigid_mass).abs() < 1e-12);
        assert_eq!(a[&850], [0.; 6]);
        assert_eq!(s.velocity[&850][0], 10.);
        assert!((s.moving_wall_reported_work + 50. * s.rigid_mass).abs() < 1e-10);
        assert!((s.moving_wall_predicted_kinetic_work[1] - 50. * s.rigid_mass).abs() < 1e-10);
        s.correct_rigid_acceleration(&mut a, 1e-4).unwrap();
        for n in &s.model.node_groups[&9] {
            assert_eq!(s.velocity[n][0] + 1e-4 * a[n][0], 10.);
        }
        let next = s.acceleration_with_wall_reaction(&force).unwrap();
        let expected = impulse[0] / (1e-4 * (500000. + s.rigid_mass));
        assert!((next[&850][0] - expected).abs() < 1e-12);
        // Separation replaces the delayed reaction rather than retaining it.
        s.position.get_mut(&851).unwrap()[0] = 1.;
        let previous_work = s.moving_wall_reported_work;
        let previous_kinetic_work = s.moving_wall_predicted_kinetic_work;
        let mut zero = s.constrained_acceleration(&force).unwrap();
        assert_eq!(
            s.project_moving_wall(&mut zero, 1e-4, 1e-4, 1e-4, 10.)
                .unwrap(),
            [0.; 3]
        );
        assert_eq!(
            s.acceleration_with_wall_reaction(&force).unwrap()[&850],
            [0.; 6]
        );
        assert_eq!(s.moving_wall_reported_work, previous_work);
        assert_eq!(s.moving_wall_predicted_kinetic_work, previous_kinetic_work);
    }
}
