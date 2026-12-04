//! Explicit onefile cycle with force, wall, rigid and motion operations in order.

// Rust guideline compliant 2026-02-21
use super::{NodeFields, State, onefile_self_contact::ContactAccounting};

#[derive(Debug)]
pub struct PreparedStep {
    pub acceleration: NodeFields<6>,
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
        self.contact_velocity_elapsed = previous_dt;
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
        let reaction_work = 0.5
            * wall_mass
            * (0..3)
                .map(|d| {
                    let before = self.velocity[&850][d] + velocity_dt * force[&850][d] / wall_mass;
                    let after = self.velocity[&850][d] + velocity_dt * acceleration[&850][d];
                    (after - before) * (after + before)
                })
                .sum::<f64>();
        self.moving_wall_predicted_kinetic_work[0] += reaction_work;
        // Snapshot the free predictor before any wall mutates stored velocities.
        // This audit spans the whole correction sequence, including later rigid
        // and fixed-DOF corrections which can undo an individual wall's work.
        let before_velocity: Vec<[f64; 6]> = self.velocity.values().copied().collect();
        let before_projection: Vec<[f64; 6]> = self
            .velocity
            .iter()
            .map(|(n, v)| std::array::from_fn(|d| v[d] + velocity_dt * acceleration[n][d]))
            .collect();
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
        let projection_work =
            self.predictor_projection_work(&before_projection, &acceleration, velocity_dt);
        if !projection_work.is_finite() || !reaction_work.is_finite() {
            return Err("nonfinite onefile constraint work".into());
        }
        self.wall_constraint_predictor_work += reaction_work + projection_work;
        self.record_constraint_physical_work(&before_velocity, &force, &acceleration, previous_dt)?;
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

    // Ideal acceleration constraints need not dissipate energy. Their physical
    // power is the reaction dotted with the actual motion, not the kinetic loss
    // of a fictitious unconstrained velocity predictor. Explicit velocity jumps
    // are measured separately at the same centered observation epoch.
    fn record_constraint_physical_work(
        &mut self,
        before: &[[f64; 6]],
        force: &NodeFields<6>,
        acceleration: &NodeFields<6>,
        previous_dt: f64,
    ) -> Result<(), String> {
        let mut work = 0.;
        for ((&node, velocity), before) in self.velocity.iter().zip(before) {
            for d in 0..6 {
                let mass = if d < 3 {
                    self.model.shell_nodal_mass[&node]
                        + if node == 850 {
                            self.acceleration_mass[&850][0]
                        } else {
                            0.
                        }
                } else {
                    self.acceleration_mass[&node][d]
                };
                let fixed = self.model.fixed_dofs.contains(&(node, d));
                let a = if fixed { 0. } else { acceleration[&node][d] };
                let after = if fixed { 0. } else { velocity[d] };
                let reaction = mass * a - force[&node][d];
                // The stored velocity is the actual preceding drift velocity.
                work += 0.5
                    * previous_dt
                    * (self.previous_constraint_force[&node][d] + reaction)
                    * before[d];
                // K(v_after+h*a/2)-K(v_before+h*a/2), evaluated without
                // subtracting two large kinetic energies.
                work += 0.5 * mass * (after - before[d]) * (after + before[d] + previous_dt * a);
                self.previous_constraint_force.get_mut(&node).unwrap()[d] = reaction;
            }
        }
        if !work.is_finite() {
            return Err("nonfinite physical constraint work".into());
        }
        self.constraint_physical_work += work;
        Ok(())
    }

    // Compare the same physical masses before and after the complete wall/
    // rigid/BC sequence. `before` follows this state's ordered node map.
    fn predictor_projection_work(
        &self,
        before: &[[f64; 6]],
        acceleration: &NodeFields<6>,
        velocity_dt: f64,
    ) -> f64 {
        self.velocity
            .iter()
            .zip(before)
            .map(|((&n, velocity), before)| {
                (0..6)
                    .map(|d| {
                        let after = if self.model.fixed_dofs.contains(&(n, d)) {
                            0.
                        } else {
                            velocity[d] + velocity_dt * acceleration[&n][d]
                        };
                        // The aggregate master mass is used by the solver, while
                        // physical energy lives on its slaves. Master 851 has no
                        // physical mass of its own. Wall master 850 does.
                        let mass = if d < 3 {
                            self.model.shell_nodal_mass[&n]
                                + if n == 850 {
                                    self.acceleration_mass[&850][0]
                                } else {
                                    0.
                                }
                        } else {
                            self.acceleration_mass[&n][d]
                        };
                        0.5 * mass * (after - before[d]) * (after + before[d])
                    })
                    .sum::<f64>()
            })
            .sum()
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
        for (&node, velocity) in self.velocity.iter_mut() {
            for d in 0..6 {
                velocity[d] += velocity_dt * acceleration[&node][d];
            }
        }
        // Original fixed supports and the sole free rigid translation.
        self.project_constraints()?;
        for (&node, position) in self.position.iter_mut() {
            for d in 0..3 {
                position[d] += dt * self.velocity[&node][d];
            }
        }
        self.project_constraints()?;
        self.completed_steps += 1;
        self.previous_acceleration = acceleration;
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
    #[ignore = "Runs the calibrated full-mesh regression through first self-contact"]
    fn calibrated_original_contact_trajectory_is_stable() {
        use std::io::{BufRead, BufReader};

        fn same_numbers(actual: &serde_json::Value, expected: &serde_json::Value) {
            use serde_json::Value;
            match (actual, expected) {
                (Value::Number(a), Value::Number(b)) => {
                    let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
                    assert!((a - b).abs() <= 1e-12 * (1. + b.abs()), "{a} != {b}");
                }
                (Value::Array(a), Value::Array(b)) => {
                    assert_eq!(a.len(), b.len());
                    for (a, b) in a.iter().zip(b) {
                        same_numbers(a, b);
                    }
                }
                (Value::Object(a), Value::Object(b)) => {
                    assert!(a.keys().eq(b.keys()));
                    for (key, a) in a {
                        same_numbers(a, &b[key]);
                    }
                }
                _ => assert_eq!(actual, expected),
            }
        }

        // The prior native snapshot used the wrong quadratic damping and
        // unrounded moment weights. Keep it as historical evidence, but freeze
        // this source-calibrated trajectory for future order/storage changes.
        // Its matched-timestep external check covers all111 physical histories;
        // neither that check nor this regression proves temporal convergence.
        let bytes = include_bytes!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/onefile_rad/native_source_calibrated_endpoint_coarse.jsonl.gz"
        );
        let mut reference = BufReader::new(flate2::read::GzDecoder::new(bytes.as_slice())).lines();
        let metadata: serde_json::Value =
            serde_json::from_str(&reference.next().unwrap().unwrap()).unwrap();
        let mut s = State::original().unwrap();
        assert_eq!(
            metadata["type7_quadratic_damping_ratio"],
            State::TYPE7_QUADRATIC_DAMPING_RATIO
        );
        assert_eq!(
            metadata["shell_npt3_rule"],
            serde_json::json!(
                s.layers[0]
                    .points
                    .iter()
                    .map(|p| [p.z, p.weight, p.moment_weight])
                    .collect::<Vec<_>>()
            )
        );
        let mut previous_wall_velocity = 10.;
        let mut maximum_pairs = 0;
        for step in 0..=41000 {
            let previous_dt = if step == 0 { 0. } else { 1e-4 };
            let capture = step % 10 == 0;
            let prepared = s
                .prepare_step(1e-4, previous_dt, previous_wall_velocity, capture)
                .unwrap();
            maximum_pairs = maximum_pairs.max(prepared.report.contact.active_pairs);
            if capture {
                let row: serde_json::Value =
                    serde_json::from_str(&reference.next().unwrap().unwrap()).unwrap();
                assert_eq!(row["step"], step);
                let observation = s
                    .observe_centered_globals(&prepared.acceleration, previous_dt)
                    .unwrap();
                same_numbers(
                    &serde_json::to_value(observation).unwrap(),
                    &row["observation"],
                );
                same_numbers(
                    &serde_json::json!(s.contact_work),
                    &row["contact_work_diagnostic"],
                );
                same_numbers(
                    &serde_json::json!(s.wall_constraint_predictor_work),
                    &row["wall_constraint_predictor_work"],
                );
                same_numbers(
                    &serde_json::json!(s.constraint_physical_work),
                    &row["constraint_physical_work"],
                );
            }
            if step < 41000 {
                previous_wall_velocity = s.complete_step(prepared).unwrap().wall_predictor;
            }
        }
        assert!(maximum_pairs > 0);
    }

    #[test]
    fn rigid_correction_restores_a_slave_after_stationary_wall_projection() {
        let mut s = State::original().unwrap();
        s.velocity.get_mut(&851).unwrap()[0] = 2.;
        s.project_constraints().unwrap();
        // One physical rigid slave hits the sphere. The subsequent rigid
        // correction restores its master-prescribed speed, undoing that loss.
        s.position.insert(1, [269.9, 80., 0.]);
        let before: Vec<_> = s.velocity.values().copied().collect();
        let mut acceleration = s.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
        s.project_stationary_walls(&mut acceleration, 0.1, 0.1)
            .unwrap();
        assert!(s.stationary_wall_predicted_kinetic_loss[0] > 0.);
        s.correct_rigid_acceleration(&mut acceleration, 0.1)
            .unwrap();
        assert!(
            s.predictor_projection_work(&before, &acceleration, 0.1)
                .abs()
                < 1e-10
        );
    }
    #[test]
    fn ideal_rigid_acceleration_projection_has_zero_physical_work() {
        let mut state = State::original().unwrap();
        let body = state.model.node_groups[&9].clone();
        for node in &body {
            state.velocity.get_mut(node).unwrap()[0] = 3.;
        }
        state.velocity.get_mut(&851).unwrap()[0] = 3.;
        state.project_constraints().unwrap();
        let before: Vec<_> = state.velocity.values().copied().collect();
        let mut force: NodeFields<6> = state.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
        force.get_mut(&body[0]).unwrap()[0] = 100.;
        force.get_mut(&body[1]).unwrap()[0] = -100.;
        let acceleration = state.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
        state
            .record_constraint_physical_work(&before, &force, &acceleration, 0.1)
            .unwrap();
        assert!(state.constraint_physical_work.abs() < 1e-12);
        let free_predictor: Vec<_> = state
            .velocity
            .iter()
            .map(|(&n, v)| {
                std::array::from_fn(|d| {
                    v[d] + if d < 3 && state.model.shell_nodal_mass[&n] > 0. {
                        0.1 * force[&n][d] / state.model.shell_nodal_mass[&n]
                    } else {
                        0.
                    }
                })
            })
            .collect();
        assert!(state.predictor_projection_work(&free_predictor, &acceleration, 0.1) < 0.);
    }

    #[test]
    fn instantaneous_wall_velocity_projection_has_its_actual_kinetic_work() {
        let mut state = State::original().unwrap();
        let before: Vec<_> = state.velocity.values().copied().collect();
        state.velocity.get_mut(&850).unwrap()[0] = 8.;
        let force = state.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
        let acceleration = state.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
        state
            .record_constraint_physical_work(&before, &force, &acceleration, 0.1)
            .unwrap();
        assert_eq!(
            state.constraint_physical_work,
            0.5 * 500000. * (8_f64.powi(2) - 10_f64.powi(2))
        );
    }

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
        assert!(s.position.iter().eq(s.model.nodes.iter()));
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
        // Startup leaves a 0.001 penetration. The second cycle's projection
        // repairs it with a 20-unit predictor: 10 wall speed + 0.001 / dt.
        // Physical slave masses contribute; the master adds no extra mass.
        assert!(
            (s.wall_constraint_predictor_work - 200. * s.rigid_mass).abs() < 1e-8,
            "work={}, mass={}",
            s.wall_constraint_predictor_work,
            s.rigid_mass
        );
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
