//! Explicit onefile cycle with force, wall, rigid and motion operations in order.

// Rust guideline compliant 2026-02-21
use super::{State, onefile_self_contact::ContactAccounting};
use std::collections::BTreeMap;

#[derive(Debug)]
pub struct PreparedStep {
    pub acceleration: BTreeMap<usize, [f64; 6]>,
    pub report: StepAccounting,
    dt: f64,
    velocity_dt: f64,
}

#[derive(Debug)]
pub struct StepAccounting {
    pub contact: ContactAccounting,
    pub wall_impulses: [[f64; 3]; 4],
    pub wall_predictor: f64,
}

impl State {
    /// Accumulates original RGWALT/THKIN normal and tangential impulse fields.
    fn record_wall_impulses(&mut self, impulses: [[f64; 3]; 4]) {
        for (wall, impulse) in impulses.into_iter().enumerate() {
            // Original walls 850/851/852 are frictionless. Wall 853 has normal
            // [-1,0,0], so its y/z impulses are exclusively tangential.
            for (d, value) in impulse.into_iter().enumerate() {
                let slot = if wall == 3 && d > 0 { 3 + d } else { d };
                self.wall_history[wall][slot] += value;
            }
        }
    }
    /// Prepares forces and constraints at the original pre-motion output phase.
    ///
    /// `previous_dt` advances constitutive history over the preceding motion;
    /// the velocity interval is their arithmetic mean. `dt` advances positions.
    /// The returned wall predictor becomes the next cycle's previous wall speed.
    /// Source startup uses previous_dt=0; its unstressed shell force is zero.
    /// Capture part history only when this cycle will emit a history record.
    /// This operation supplies no parity verdict.
    ///
    /// # Errors
    /// Rejects invalid intervals, failed force/contact updates, or nonfinite
    /// motion. Errors abort evolution and must not be retried on mutated state.
    pub fn prepare_step(
        &mut self,
        dt: f64,
        previous_dt: f64,
        previous_wall_velocity: f64,
        capture_parts: bool,
    ) -> Result<PreparedStep, String> {
        if !dt.is_finite()
            || dt <= 0.
            || !previous_dt.is_finite()
            || previous_dt < 0.
            || (previous_dt == 0. && self.completed_steps != 0)
        {
            return Err("invalid onefile integration interval".into());
        }
        let velocity_dt = 0.5 * (dt + previous_dt);
        let mut force = if previous_dt == 0. {
            self.model.nodes.keys().map(|&n| (n, [0.; 6])).collect()
        } else {
            self.shell_forces(previous_dt)?
        };
        let contact = self.add_self_contact(&mut force)?;
        self.contact_work.record(&contact, previous_dt)?;
        self.record_section(velocity_dt)?;
        if capture_parts {
            self.capture_part_history()?;
        }
        let mut acceleration = self.acceleration_with_wall_reaction(&force)?;
        // Independently measure the delayed reaction's predictor-energy change
        // on physical wall mass. It is an internal transfer, not external work
        // or automatically a dissipative loss. Original master 850 is free.
        let wall_mass = self.acceleration_mass[&850][0];
        self.moving_wall_predicted_kinetic_work[0] += 0.5
            * wall_mass
            * (0..3)
                .map(|d| {
                    let before = self.velocity[&850][d] + velocity_dt * force[&850][d] / wall_mass;
                    let after = self.velocity[&850][d] + velocity_dt * acceleration[&850][d];
                    (after - before) * (after + before)
                })
                .sum::<f64>();
        let wall_predictor = self.velocity[&850][0] + velocity_dt * acceleration[&850][0];
        let moving = self.project_moving_wall(
            &mut acceleration,
            dt,
            velocity_dt,
            previous_dt,
            previous_wall_velocity,
        )?;
        let stationary = self.project_stationary_walls(&mut acceleration, dt, velocity_dt)?;
        self.correct_rigid_acceleration(&mut acceleration, velocity_dt)?;
        self.record_wall_impulses([moving, stationary[0], stationary[1], stationary[2]]);
        Ok(PreparedStep {
            acceleration,
            dt,
            velocity_dt,
            report: StepAccounting {
                contact,
                wall_impulses: [moving, stationary[0], stationary[1], stationary[2]],
                wall_predictor,
            },
        })
    }

    /// Advances motion using a prepared cycle after any history output.
    ///
    /// # Errors
    /// Rejects nonfinite constrained motion.
    pub fn complete_step(&mut self, prepared: PreparedStep) -> Result<StepAccounting, String> {
        let PreparedStep {
            acceleration,
            dt,
            velocity_dt,
            report,
        } = prepared;
        for (&node, velocity) in &mut self.velocity {
            for d in 0..6 {
                velocity[d] += velocity_dt * acceleration[&node][d];
            }
        }
        // Original fixed supports and the sole free rigid translation.
        self.project_constraints()?;
        for (&node, position) in &mut self.position {
            for d in 0..3 {
                position[d] += dt * self.velocity[&node][d];
            }
        }
        self.project_constraints()?;
        self.completed_steps += 1;
        self.pre_wall_parts = None;
        Ok(report)
    }

    #[cfg(test)]
    fn advance(
        &mut self,
        dt: f64,
        previous_dt: f64,
        previous_wall_velocity: f64,
    ) -> Result<StepAccounting, String> {
        let prepared = self.prepare_step(dt, previous_dt, previous_wall_velocity, true)?;
        self.complete_step(prepared)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn history_sampling_cadence_preserves_motion_and_work() {
        let mut dense = State::original().unwrap();
        let mut sparse = State::original().unwrap();
        let mut previous_wall_velocity = 10.;
        for step in 0..32 {
            let previous_dt = if step == 0 { 0. } else { 1e-4 };
            let a = dense
                .prepare_step(1e-4, previous_dt, previous_wall_velocity, true)
                .unwrap();
            let b = sparse
                .prepare_step(1e-4, previous_dt, previous_wall_velocity, step % 7 == 0)
                .unwrap();
            assert_eq!(a.acceleration, b.acceleration);
            assert_eq!(a.report.contact, b.report.contact);
            assert_eq!(a.report.wall_impulses, b.report.wall_impulses);
            assert_eq!(a.report.wall_predictor, b.report.wall_predictor);
            previous_wall_velocity = a.report.wall_predictor;
            dense.complete_step(a).unwrap();
            sparse.complete_step(b).unwrap();
            assert_eq!(dense.position, sparse.position);
            assert_eq!(dense.velocity, sparse.velocity);
            assert_eq!(dense.internal_energy, sparse.internal_energy);
            assert_eq!(dense.plastic_work, sparse.plastic_work);
            assert_eq!(dense.hourglass_work, sparse.hourglass_work);
            assert_eq!(
                dense.moving_wall_reported_work,
                sparse.moving_wall_reported_work
            );
            assert_eq!(
                dense.stationary_wall_reported_work,
                sparse.stationary_wall_reported_work
            );
            assert_eq!(
                dense.observe().unwrap().parts,
                sparse.observe().unwrap().parts
            );
            assert!(dense.pre_wall_parts.is_none());
            assert!(sparse.pre_wall_parts.is_none());
        }
    }

    #[test]
    fn output_phase_commits_shell_history_without_advancing_positions() {
        let mut s = State::original().unwrap();
        let prepared = s.prepare_step(1e-4, 0., 10., true).unwrap();
        assert_eq!(s.position, s.model.nodes);
        assert_eq!(s.completed_steps, 0);
        let first = s.complete_step(prepared).unwrap();
        let positions = s.position.clone();
        let prepared = s
            .prepare_step(1e-4, 1e-4, first.wall_predictor, true)
            .unwrap();
        assert_eq!(s.position, positions);
        assert_eq!(s.completed_steps, 1);
        let observed = s
            .observe_centered_globals(&prepared.acceleration, 1e-4)
            .unwrap();
        assert_eq!(observed.node_displacement[&1], [0.; 3]);
        assert_eq!(observed.wall_impulses, s.wall_history);
        // Dropping the prepared endpoint does not perform another motion step.
        drop(prepared);
        assert_eq!(s.position, positions);
        assert_eq!(s.completed_steps, 1);
    }

    #[test]
    fn wall_history_accumulates_normal_and_tangential_impulses_separately() {
        let mut s = State::original().unwrap();
        let impulses = [[-2., 0., 0.], [1., 2., 3.], [4., 5., 0.], [6., -7., 8.]];
        s.record_wall_impulses(impulses);
        s.record_wall_impulses(impulses);
        assert_eq!(s.wall_history[0], [-4., 0., 0., 0., 0., 0.]);
        assert_eq!(s.wall_history[1], [2., 4., 6., 0., 0., 0.]);
        assert_eq!(s.wall_history[2], [8., 10., 0., 0., 0., 0.]);
        assert_eq!(s.wall_history[3], [12., 0., 0., 0., -14., 16.]);
        // A separated cycle preserves the accumulated THKIN history.
        s.record_wall_impulses([[0.; 3]; 4]);
        assert_eq!(s.observe().unwrap().wall_impulses[3], s.wall_history[3]);
    }
    #[test]
    fn source_startup_delays_wall_contact_until_second_cycle() {
        let mut s = State::original().unwrap();
        let first = s.advance(1e-4, 0., 10.).unwrap();
        assert_eq!(first.wall_impulses, [[0.; 3]; 4]);
        assert_eq!(s.position[&851], s.model.nodes[&851]);
        assert_eq!(s.position[&850][0], 0.001);
        let second = s.advance(1e-4, 1e-4, first.wall_predictor).unwrap();
        assert!(second.wall_impulses[0][0] < 0.);
        assert!((s.position[&851][0] - 0.002).abs() < 1e-14);
        assert_eq!(s.completed_steps, 2);
        assert!(s.advance(1e-4, 0., second.wall_predictor).is_err());
    }
    #[test]
    fn initial_cycle_pushes_rigid_body_without_premature_shell_strain() {
        let mut s = State::original().unwrap();
        let report = s.advance(1e-4, 1e-4, 10.).unwrap();
        assert_eq!(report.contact.active_pairs, 0);
        assert_eq!(report.wall_predictor, 10.);
        assert!((report.wall_impulses[0][0] + 10. * s.rigid_mass).abs() < 1e-12);
        assert_eq!(report.wall_impulses[1..], [[0.; 3]; 3]);
        for n in &s.model.node_groups[&9] {
            assert!((s.position[n][0] - s.model.nodes[n][0] - 0.001).abs() < 1e-12);
            assert_eq!(s.velocity[n][0], 10.);
        }
        assert_eq!(s.internal_energy.iter().sum::<f64>(), 0.);
        let next = s.advance(1e-4, 1e-4, report.wall_predictor).unwrap();
        assert!(s.internal_energy.iter().sum::<f64>() > 0.);
        assert!(next.wall_predictor < 10.);
    }
}
