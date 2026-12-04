//! Coupled original HA8 contact, material/failure and constrained motion stepping.

// Rust guideline compliant 2026-10-09
use super::{
    assembly::{Assembly, MotionBalance},
    forces::Step,
    search::{CycleOutput, Query},
    stage::ContactStage,
};
use std::collections::BTreeMap;

/// Original full model and source-staggered cycle clocks.
#[derive(Debug)]
pub struct Transient {
    pub assembly: Assembly,
    pub contact: ContactStage,
    pub time: f64,
    previous_dt: f64,
    previous_velocity_dt: f64,
    external_work: f64,
    pending_external_work: f64,
    friction_work: f64,
    damping_work: f64,
    failed: bool,
    finished: bool,
    interface_history: [f64; 6],
    rigid_history: [f64; 9],
    // Opt-in stage timers (SONIUM_HEXA_PROFILE); zero-cost when disabled.
    profile: bool,
    profile_ns: [u128; 3],
    profile_steps: u64,
}

/// Force-time observations and following constrained motion update.
#[derive(Debug)]
pub struct Observation {
    pub force_time: f64,
    pub kinetic: f64,
    pub internal_energy: f64,
    pub external_work: f64,
    pub friction_work: f64,
    pub damping_work: f64,
    pub motion: MotionBalance,
    pub contact: CycleOutput,
    /// Complete force-time resultant before the constrained motion update.
    pub nodal_forces: BTreeMap<usize, [f64; 3]>,
    pub newly_deleted: Vec<usize>,
    /// Original TH/INTER default normal and friction main-side impulses.
    pub interface_history: [f64; 6],
    /// Original TH/RBODY default force/moment impulses and rotation integrals.
    pub rigid_history: [f64; 9],
}

/// Completed contact and material stage before the motion kick.
struct ForceStage {
    contact: CycleOutput,
    forces: BTreeMap<usize, [f64; 3]>,
    internal_energy: f64,
    newly_deleted: Vec<usize>,
}

#[derive(Debug, Clone, Copy)]
struct Adaptive {
    maximum: f64,
    damage: Option<f64>,
}

impl Transient {
    /// Initializes original rest geometry and its externally verified empty overlaps.
    ///
    /// # Errors
    /// Rejects invalid original mesh, mass, constraints or material initialization.
    pub fn original() -> Result<Self, String> {
        Ok(Self {
            assembly: Assembly::original()?,
            contact: ContactStage::default(),
            time: 0.,
            previous_dt: 0.,
            previous_velocity_dt: 0.,
            external_work: 0.,
            pending_external_work: 0.,
            friction_work: 0.,
            damping_work: 0.,
            failed: false,
            finished: false,
            interface_history: [0.; 6],
            rigid_history: [0.; 9],
            profile: std::env::var_os("SONIUM_HEXA_PROFILE").is_some(),
            profile_ns: [0; 3],
            profile_steps: 0,
        })
    }

    /// Advances the original contact/material/motion cycle with an explicit interval.
    ///
    /// Contact runs before material on the current configuration. Material and
    /// contact receive completed intervals; motion uses the mean old/new interval.
    /// Fatal constitutive/contact errors invalidate this driver to prevent reuse
    /// of a partially completed cycle. Invalid requested intervals change nothing.
    ///
    /// # Errors
    /// Rejects nonpositive/nonfinite intervals, END5 overrun, prior failure or
    /// nonfinite contact/material/motion results.
    pub fn step(&mut self, dt: f64) -> Result<Observation, String> {
        let next_time = self.time + dt;
        if self.failed
            || self.finished
            || !dt.is_finite()
            || dt <= 0.
            || next_time <= self.time
            || next_time > 5.
        {
            return Err("invalid original HA8 transient interval or failed driver".into());
        }
        let result = self.step_inner(dt, next_time, None);
        if result.is_err() {
            self.failed = true;
        }
        result
    }

    /// Returns the exact integration interval used by the preceding drift.
    pub(crate) fn completed_interval(&self) -> f64 {
        self.previous_dt
    }

    /// Advances with independent damage-based refinement of the next interval.
    ///
    /// The original material and fading visits remain unchanged. The event floor
    /// is maximum_dt/65536; both controls halve between refinement levels.
    /// Growth is limited to the source's factor 1.1 after a refined event.
    ///
    /// # Errors
    /// Rejects invalid controls, exhausted END, prior failure, or failed dynamics.
    pub fn step_adaptive(&mut self, maximum_dt: f64, end: f64) -> Result<Observation, String> {
        self.adaptive_step(maximum_dt, end, None)
    }

    /// Resolves plastic damage throughout loading using independently computed native rates.
    ///
    /// This predicts the next interval from the preceding positive damage
    /// increment. The original stress, damage, fading and motion laws remain.
    ///
    /// # Errors
    /// Rejects invalid resolution, timestep, END, or failing physical operators.
    pub fn step_adaptive_damage(
        &mut self,
        maximum_dt: f64,
        end: f64,
        increment_limit: f64,
    ) -> Result<Observation, String> {
        if !increment_limit.is_finite() || !(0. < increment_limit && increment_limit <= 1.) {
            return Err("finite HA8 damage increment in (0,1] required".into());
        }
        self.adaptive_step(maximum_dt, end, Some(increment_limit))
    }

    fn adaptive_step(
        &mut self,
        maximum_dt: f64,
        end: f64,
        damage: Option<f64>,
    ) -> Result<Observation, String> {
        let dt = maximum_dt.min(end - self.time);
        if self.failed
            || self.finished
            || !maximum_dt.is_finite()
            || maximum_dt <= 0.
            || !end.is_finite()
            || end > 5.
            || end <= self.time
            || self.time + dt <= self.time
        {
            return Err("invalid adaptive HA8 controls or failed driver".into());
        }
        let result = self.step_inner(
            dt,
            self.time + dt,
            Some(Adaptive {
                maximum: maximum_dt,
                damage,
            }),
        );
        if result.is_err() {
            self.failed = true;
        }
        result
    }

    fn force_stage(&mut self, startup_dt: f64) -> Result<ForceStage, String> {
        let startup = self.previous_dt == 0.;
        let queries: Vec<_> = self
            .assembly
            .contact
            .secondary_stiffness
            .keys()
            .map(|&secondary| Query {
                secondary,
                maximum_gap: 1e30,
                previous_dt: self.previous_dt,
                negative_contact_status: false,
            })
            .collect();
        let profile_t0 = self.profile.then(std::time::Instant::now);
        let contact = self.contact.cycle(
            &mut self.assembly,
            &queries,
            Step {
                dt: if startup {
                    startup_dt
                } else {
                    self.previous_dt
                },
                velocity_dt: self.previous_velocity_dt,
                startup,
            },
        )?;
        if let Some(t0) = profile_t0 {
            self.profile_ns[0] += t0.elapsed().as_nanos();
        }
        let mut forces = BTreeMap::new();
        let mut internal_energy = 0.;
        let mut newly_deleted = Vec::new();
        if !startup {
            let profile_t1 = self.profile.then(std::time::Instant::now);
            let material = self.assembly.assemble(self.previous_dt, self.time)?;
            if let Some(t1) = profile_t1 {
                self.profile_ns[1] += t1.elapsed().as_nanos();
            }
            forces = material.nodal;
            internal_energy = material.internal_energy;
            newly_deleted = material.newly_deleted;
            self.contact.schedule(&material.contact_erosion);
        }
        contact.forces.add_to(&mut forces)?;
        for d in 0..3 {
            self.interface_history[d] += contact.forces.normal_impulse[d];
            self.interface_history[d + 3] += contact.forces.friction_impulse[d];
        }
        let center = self.assembly.model.positions[&self.assembly.model.master];
        for node in &self.assembly.model.slaves {
            let force = forces.get(node).copied().unwrap_or([0.; 3]);
            let position = self
                .assembly
                .model
                .positions
                .get(node)
                .ok_or("missing HA8 rigid history coordinate")?;
            let arm: [f64; 3] = std::array::from_fn(|d| position[d] - center[d]);
            let moment = [
                arm[1] * force[2] - arm[2] * force[1],
                arm[2] * force[0] - arm[0] * force[2],
                arm[0] * force[1] - arm[1] * force[0],
            ];
            for d in 0..3 {
                // RGBODFP integrates original total slave force/moment over DT1.
                // Constrained angular velocity is zero, so FS(7:9) stays zero.
                self.rigid_history[d] += force[d] * self.previous_dt;
                self.rigid_history[d + 3] += moment[d] * self.previous_dt;
            }
        }
        if self
            .interface_history
            .iter()
            .chain(&self.rigid_history)
            .any(|v| !v.is_finite())
        {
            return Err("HA8 interface/rigid history overflow".into());
        }
        Ok(ForceStage {
            contact,
            forces,
            internal_energy,
            newly_deleted,
        })
    }

    /// Evaluates the final force-time state without advancing beyond the endpoint.
    ///
    /// Completes contact and constitutive histories at the current positive time.
    /// Source FIXVEL carry uses the original imposed-displacement feedback;
    /// physical motion work is zero because no subsequent kick/drift is performed.
    /// This consumes the driver: later steps or repeated finalization are rejected.
    ///
    /// # Errors
    /// Rejects rest-time, failed/already finished drivers or force-stage errors.
    pub fn finish(&mut self) -> Result<Observation, String> {
        if self.failed || self.finished || self.previous_dt <= 0. {
            return Err("invalid HA8 final force-time evaluation".into());
        }
        let result = self.finish_inner();
        if result.is_err() {
            self.failed = true;
        }
        result
    }

    fn finish_inner(&mut self) -> Result<Observation, String> {
        let ForceStage {
            contact,
            forces,
            internal_energy,
            newly_deleted,
        } = self.force_stage(self.previous_dt)?;
        let kinetic = self
            .assembly
            .kinetic_at_force_time(&forces, self.previous_dt)?;
        // Preview only the next imposed kick for FIXVEL DW. No position or
        // displacement state advances beyond the endpoint. Source function
        // rounding can create tiny accelerations even for this linear card.
        let imposed = self.assembly.imposed_velocity(
            self.previous_dt,
            self.previous_dt,
            self.time + self.previous_dt,
        )?;
        let mut work_rate = 0.;
        for node in &self.assembly.model.slaves {
            let force = forces.get(node).copied().unwrap_or([0.; 3]);
            let old = self
                .assembly
                .velocity
                .get(node)
                .ok_or("missing HA8 final slave velocity")?;
            let mass = *self
                .assembly
                .model
                .mass
                .get(node)
                .ok_or("missing HA8 final slave mass")?;
            for d in 0..3 {
                let constraint_force = mass * ((imposed[d] - old[d]) / self.previous_dt) - force[d];
                work_rate += 0.25 * constraint_force * (old[d] + imposed[d]);
            }
        }
        let external_work =
            self.external_work + self.pending_external_work + self.previous_dt * work_rate;
        let friction_work = self.friction_work + contact.forces.friction_source_work;
        let damping_work = self.damping_work + contact.forces.normal_source_work;
        if [external_work, friction_work, damping_work]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err("HA8 final work overflow".into());
        }
        self.finished = true;
        if self.profile {
            eprintln!(
                "HEXA_PROFILE steps={} contact_s={:.3} material_s={:.3} motion_s={:.3} contact_clone_s={:.3} contact_refresh_s={:.3} contact_cycle_s={:.3}",
                self.profile_steps,
                self.profile_ns[0] as f64 / 1e9,
                self.profile_ns[1] as f64 / 1e9,
                self.profile_ns[2] as f64 / 1e9,
                self.contact.profile_ns[0] as f64 / 1e9,
                self.contact.profile_ns[1] as f64 / 1e9,
                self.contact.profile_ns[2] as f64 / 1e9,
            );
            let (ns, n) = super::search::profile_snapshot();
            eprintln!(
                "HEXA_CYCLE_PROFILE clone_s={:.3} retained_s={:.3} bounds_s={:.3} newowner_s={:.3} forces_s={:.3} queries={} retained_calls={} new_queries={} new_impact_calls={}",
                ns[0] as f64 / 1e9,
                ns[1] as f64 / 1e9,
                ns[2] as f64 / 1e9,
                ns[3] as f64 / 1e9,
                ns[4] as f64 / 1e9,
                n[0],
                n[1],
                n[2],
                n[3],
            );
        }
        Ok(Observation {
            force_time: self.time,
            kinetic,
            internal_energy,
            external_work,
            friction_work,
            damping_work,
            motion: MotionBalance::default(),
            contact,
            newly_deleted,
            interface_history: self.interface_history,
            nodal_forces: forces,
            rigid_history: self.rigid_history,
        })
    }

    fn step_inner(
        &mut self,
        dt: f64,
        next_time: f64,
        adaptive: Option<Adaptive>,
    ) -> Result<Observation, String> {
        let ForceStage {
            contact,
            forces,
            internal_energy,
            newly_deleted,
        } = self.force_stage(dt)?;
        let (dt, next_time) = if let Some(controls) = adaptive {
            let maximum = controls.maximum;
            let floor = maximum / 65536.;
            let proposal = self
                .assembly
                .failure
                .iter()
                .map(|state| {
                    let limit = state.interval_limit();
                    controls
                        .damage
                        .map_or(limit, |damage| limit.min(state.damage_interval(damage)))
                        .max(floor)
                })
                .fold(maximum, f64::min);
            let growth = if self.previous_dt > 0. {
                1.1 * self.previous_dt
            } else {
                maximum
            };
            let interval = dt.min(proposal).min(growth);
            let epoch = self.time + interval;
            if !interval.is_finite() || interval <= 0. || epoch <= self.time {
                return Err("unrepresentable adaptive HA8 interval".into());
            }
            (interval, epoch)
        } else {
            (dt, next_time)
        };
        let profile_t2 = self.profile.then(std::time::Instant::now);
        let kinetic = self
            .assembly
            .kinetic_at_force_time(&forces, self.previous_dt)?;
        let velocity_dt = 0.5 * (self.previous_dt + dt);
        let motion = self
            .assembly
            .advance_motion(&forces, dt, velocity_dt, next_time)?;
        if let Some(t2) = profile_t2 {
            self.profile_ns[2] += t2.elapsed().as_nanos();
            self.profile_steps += 1;
        }
        // FIXVEL external work is source-staggered; the physical constraint
        // impulse work remains independently available in the motion ledger.
        let work_rate = motion.constraint_work / (self.previous_dt + dt);
        let external_work =
            self.external_work + self.pending_external_work + self.previous_dt * work_rate;
        let pending_external_work = dt * work_rate;
        let friction_work = self.friction_work + contact.forces.friction_source_work;
        let damping_work = self.damping_work + contact.forces.normal_source_work;
        if [
            external_work,
            pending_external_work,
            friction_work,
            damping_work,
        ]
        .iter()
        .any(|v| !v.is_finite())
        {
            return Err("original HA8 transient work overflow".into());
        }
        let force_time = self.time;
        self.time = next_time;
        self.previous_dt = dt;
        self.previous_velocity_dt = velocity_dt;
        self.external_work = external_work;
        self.pending_external_work = pending_external_work;
        self.friction_work = friction_work;
        self.damping_work = damping_work;
        Ok(Observation {
            force_time,
            kinetic,
            internal_energy,
            external_work,
            friction_work,
            damping_work,
            motion,
            contact,
            newly_deleted,
            interface_history: self.interface_history,
            nodal_forces: forces,
            rigid_history: self.rigid_history,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn damage_resolution_rejects_bad_controls_without_poisoning_the_driver() {
        let mut state = Transient::original().unwrap();
        for limit in [0., -1., 1.1, f64::NAN, f64::INFINITY] {
            assert!(state.step_adaptive_damage(1e-5, 5., limit).is_err());
            assert_eq!(state.time, 0.);
        }
        assert!(state.step_adaptive_damage(1e-5, 5., 1e-6).is_ok());
    }

    #[test]
    fn adaptive_startup_preserves_original_dynamics_before_damage() {
        let mut uniform = Transient::original().unwrap();
        let mut adaptive = Transient::original().unwrap();
        for _ in 0..16 {
            let a = uniform.step(1e-5).unwrap();
            let b = adaptive.step_adaptive(1e-5, 5.).unwrap();
            assert_eq!(uniform.time, adaptive.time);
            assert_eq!(
                uniform.assembly.model.positions,
                adaptive.assembly.model.positions
            );
            assert_eq!(uniform.assembly.velocity, adaptive.assembly.velocity);
            assert_eq!(a.internal_energy, b.internal_energy);
            assert_eq!(a.external_work, b.external_work);
            assert_eq!(a.interface_history, b.interface_history);
            assert_eq!(a.rigid_history, b.rigid_history);
            assert_eq!(a.nodal_forces, b.nodal_forces);
        }
        let time = adaptive.time;
        for (cap, end) in [(f64::NAN, 5.), (0., 5.), (1e-5, time), (1e-5, 6.)] {
            assert!(adaptive.step_adaptive(cap, end).is_err());
            assert_eq!(adaptive.time, time);
        }
        assert!(adaptive.step_adaptive(1e-5, 5.).is_ok());
    }

    #[test]
    fn adaptive_fading_floor_halves_with_independent_controls() {
        for maximum in [1e-5, 5e-6] {
            let mut state = Transient::original().unwrap();
            state.assembly.failure[0]
                .advance([[0.; 6]; 8], [1.; 8], maximum, 0.)
                .unwrap();
            state.step_adaptive(maximum, 5.).unwrap();
            assert_eq!(state.time, maximum / 65536.);
        }
    }

    #[test]
    fn coupled_original_startup_matches_source_both_time_levels() {
        let source: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_assembly_startup_reference.json"
        ))
        .unwrap();
        for level in ["coarse", "fine"] {
            let case = &source["cases"][level];
            let dt = case["meta"]["dt"].as_f64().unwrap();
            let mut driver = Transient::original().unwrap();
            for (cycle, sample) in case["samples"].as_array().unwrap().iter().enumerate() {
                let observation = driver.step(dt).unwrap();
                assert!((observation.force_time - cycle as f64 * dt).abs() < 1e-15);
                if cycle == 0 {
                    for id in [81, 79, 41, 277] {
                        let i = driver
                            .assembly
                            .model
                            .bricks
                            .iter()
                            .position(|b| b.id == id)
                            .unwrap();
                        assert!(
                            (driver.assembly.material[i].averages.density
                                - sample["elements"][id.to_string()]["DENS"].as_f64().unwrap())
                            .abs()
                                < 1e-16
                        );
                    }
                }
                assert!(observation.contact.selected.is_empty());
                assert!(observation.newly_deleted.is_empty());
                assert_eq!(observation.friction_work, 0.);
                assert_eq!(observation.damping_work, 0.);
                assert!(observation.external_work.is_finite());
                assert!(
                    (observation.motion.kinetic_after
                        - observation.motion.kinetic_before
                        - observation.motion.force_work
                        - observation.motion.constraint_work)
                        .abs()
                        < 1e-14
                );
                if cycle > 0 {
                    assert!(
                        (observation.internal_energy
                            - sample["global_values"][0].as_f64().unwrap())
                        .abs()
                            < 1e-12
                    );
                    assert!(
                        (observation.kinetic - sample["global_values"][1].as_f64().unwrap()).abs()
                            < 1e-12
                    );
                }
            }
            let time = driver.time;
            let positions = driver.assembly.model.positions.clone();
            assert!(driver.step(f64::NAN).is_err());
            assert!(driver.step(5.).is_err());
            assert_eq!(driver.time, time);
            assert_eq!(driver.assembly.model.positions, positions);
            assert!(driver.step(dt).is_ok());
        }
    }
    #[test]
    fn final_force_evaluation_matches_next_cycle_without_moving_endpoint() {
        let mut a = Transient::original().unwrap();
        let mut b = Transient::original().unwrap();
        assert!(a.finish().is_err());
        for dt in [1e-4, 7e-5, 5e-5] {
            a.step(dt).unwrap();
            b.step(dt).unwrap();
        }
        let positions = a.assembly.model.positions.clone();
        let velocity = a.assembly.velocity.clone();
        let final_state = a.finish().unwrap();
        let following = b.step(8e-5).unwrap();
        assert_eq!(final_state.force_time, following.force_time);
        assert_eq!(final_state.kinetic, following.kinetic);
        assert_eq!(final_state.internal_energy, following.internal_energy);
        assert_eq!(final_state.nodal_forces, following.nodal_forces);
        assert!((final_state.external_work - following.external_work).abs() < 1e-14);
        assert_eq!(final_state.friction_work, following.friction_work);
        assert_eq!(final_state.damping_work, following.damping_work);
        assert_eq!(final_state.interface_history, following.interface_history);
        assert_eq!(final_state.rigid_history, following.rigid_history);
        assert_eq!(a.assembly.model.positions, positions);
        assert_eq!(a.assembly.velocity, velocity);
        assert!(a.finish().is_err());
        assert!(a.step(1e-4).is_err());
    }
    #[test]
    fn default_interface_rigid_and_work_startup_match_original_engine() {
        let source: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_history_startup_reference.json"
        ))
        .unwrap();
        for level in ["coarse", "fine"] {
            let mut driver = Transient::original().unwrap();
            let case = &source["cases"][level];
            let dt = case["meta"]["dt"].as_f64().unwrap();
            let samples = case["samples"].as_array().unwrap();
            for (i, row) in samples.iter().enumerate() {
                let out = if i + 1 == samples.len() {
                    driver.finish().unwrap()
                } else {
                    driver.step(dt).unwrap()
                };
                for (actual, expected) in
                    out.interface_history.iter().chain(&out.rigid_history).zip(
                        row["interface_history"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .chain(row["rigid_history"].as_array().unwrap()),
                    )
                {
                    let want = expected.as_f64().unwrap();
                    assert!(
                        (actual - want).abs() < 1e-12 * (1. + want.abs()),
                        "{level} cycle{i}: {actual} != {want}"
                    );
                }
                assert!(
                    (out.external_work - row["global_values"][8].as_f64().unwrap()).abs() < 1e-12
                );
            }
        }
    }
}
