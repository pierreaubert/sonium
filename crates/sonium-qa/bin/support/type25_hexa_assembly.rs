//! Full original HA8 mesh force assembly and constrained nodal motion.
//!
//! Material and motion remain separate so TYPE25 contact can run in its source
//! position before the material update. Material zero transitions update the
//! persistent contact topology for the next cycle. The caller supplies contact
//! forces and applies scheduled nodal-tag updates. This component
//! does not assert full transient parity without those contact operations.

// Rust guideline compliant 2026-02-21
use super::{
    contact::{ErosionUpdate, Topology},
    failure::ElementFailure,
    material::ElementState,
    model::{self, Model},
};
use std::collections::BTreeMap;

type Forces = BTreeMap<usize, [f64; 3]>;

/// Original mesh with independent material histories at all eight brick points.
#[derive(Debug)]
pub struct Assembly {
    pub model: Model,
    pub velocity: BTreeMap<usize, [f64; 3]>,
    pub material: Vec<ElementState>,
    pub failure: Vec<ElementFailure>,
    pub contact: Topology,
    constrained_reference: BTreeMap<usize, [f64; 3]>,
    imposed_displacement: f64,
}

#[cfg(test)]
mod tests {
    use super::super::{frame::Frame, ha8};
    use super::*;
    use sonium_fem::physics::solid::nonlinear_solid::{hex_jacobian, hex_shape_derivatives};

    #[test]
    fn zero_transitions_schedule_all_fading_contact_removals_and_later_tag_refresh() {
        let mut state = Assembly::original().unwrap();
        let first = state
            .model
            .bricks
            .iter()
            .position(|b| b.part == 1 && !b.rigid)
            .unwrap();
        let second = state
            .model
            .bricks
            .iter()
            .position(|b| b.part == 2 && !b.rigid)
            .unwrap();
        let stress = [[3., 0., 0., 0., 0., 0.]; 8];
        let mut increment = [0.; 8];
        increment[0] = 0.3;
        state.failure[first]
            .advance(stress, increment, 1., 0.)
            .unwrap();
        increment = [0.; 8];
        increment[7] = 0.3;
        state.failure[second]
            .advance(stress, increment, 1., 0.)
            .unwrap();
        assert!(state.failure[first].activity() > 0. && state.failure[second].activity() > 0.);
        let mass = state.model.mass.clone();
        let first_id = state.model.bricks[first].id;
        let second_id = state.model.bricks[second].id;
        let result = state.assemble(1e-4, 1e-4).unwrap();
        assert_eq!(result.newly_deleted, vec![first_id]);
        assert!(state.failure[second].activity() > 0.);
        assert_eq!(result.contact_erosion.removed, 2);
        assert!(result.contact_erosion.refresh_nodal_tags);
        assert!(
            state.contact.deleted.contains(&first_id) && state.contact.deleted.contains(&second_id)
        );
        let result = state.assemble(1e-4, 2e-4).unwrap();
        assert_eq!(result.newly_deleted, vec![second_id]);
        assert_eq!(result.contact_erosion.removed, 0);
        assert!(result.contact_erosion.refresh_nodal_tags);
        let result = state.assemble(1e-4, 3e-4).unwrap();
        assert!(result.newly_deleted.is_empty());
        assert!(!result.contact_erosion.refresh_nodal_tags);
        assert_eq!(state.model.mass, mass);
    }

    #[test]
    fn original_mesh_startup_matches_original_engine_material_and_nodal_motion() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_assembly_startup_reference.json"
        ))
        .unwrap();
        for level in ["coarse", "fine"] {
            let case = &fixture["cases"][level];
            let dt = case["meta"]["dt"].as_f64().unwrap();
            let mut state = Assembly::original().unwrap();
            let initial = state.model.positions.clone();
            let startup = state
                .advance_motion(&Forces::new(), dt, 0.5 * dt, dt)
                .unwrap();
            assert_eq!(startup.kinetic_before, 0.);
            assert!((startup.kinetic_after - startup.constraint_work).abs() < 1e-14);
            for cycle in 1..case["samples"].as_array().unwrap().len() {
                let reference = &case["samples"][cycle];
                for n in [13, 14, 170] {
                    let expected = &reference["nodes"][n.to_string()];
                    for (d, name) in ["VX", "VY", "VZ"].into_iter().enumerate() {
                        let want = expected[name].as_f64().unwrap();
                        assert!(
                            (state.velocity[&n][d] - want).abs() < 1e-10,
                            "{level} cycle{cycle} node{n} {name}: {} != {want}",
                            state.velocity[&n][d]
                        );
                    }
                    for (d, name) in ["DX", "DY", "DZ"].into_iter().enumerate() {
                        let want = expected[name].as_f64().unwrap();
                        assert!(
                            (state.model.positions[&n][d] - initial[&n][d] - want).abs() < 1e-11,
                            "{level} cycle{cycle} node{n} {name}"
                        );
                    }
                }
                let response = state.assemble(dt, cycle as f64 * dt).unwrap();
                assert!(response.newly_deleted.is_empty());
                for id in [81, 79, 41, 277] {
                    let i = state.model.bricks.iter().position(|b| b.id == id).unwrap();
                    let material = &state.material[i];
                    let expected = &reference["elements"][id.to_string()];
                    let coords = state.model.bricks[i]
                        .nodes
                        .map(|n| state.model.positions[&n]);
                    let frame = Frame::new(&coords).unwrap();
                    let global_stress = frame.global_stress(material.averages.stress);
                    for (d, name) in ["SX", "SY", "SZ", "SXY", "SYZ", "SXZ"]
                        .into_iter()
                        .enumerate()
                    {
                        let want = expected[name].as_f64().unwrap();
                        assert!(
                            (global_stress[d] - want).abs() < 1e-12,
                            "{level} cycle{cycle} brick{id} {name}: {} != {want}",
                            global_stress[d]
                        );
                    }
                    assert!(
                        (material.averages.density - expected["DENS"].as_f64().unwrap()).abs()
                            < 1e-16
                    );
                    let local =
                        coords.map(|x| frame.local(std::array::from_fn(|d| x[d] - coords[7][d])));
                    let (_, det, _) = hex_jacobian(&local, &hex_shape_derivatives(&[0.; 3]));
                    let ops = ha8::points(&local).unwrap();
                    let bulk: f64 = material
                        .points
                        .iter()
                        .zip(ops)
                        .map(|(p, op)| p.bulk_pressure * op.volume / (8. * det))
                        .sum();
                    assert!(
                        (bulk - expected["BULK"].as_f64().unwrap()).abs() < 1e-12,
                        "{level} cycle{cycle} brick{id} bulk {bulk}"
                    );
                    assert!((8. * det - expected["VOL"].as_f64().unwrap()).abs() < 1e-10);
                }
                assert!(
                    (response.internal_energy - reference["global_values"][0].as_f64().unwrap())
                        .abs()
                        < 1e-12,
                    "{level} cycle{cycle} internal energy {}",
                    response.internal_energy
                );
                let kinetic = state.kinetic_at_force_time(&response.nodal, dt).unwrap();
                assert!(
                    (kinetic - reference["global_values"][1].as_f64().unwrap()).abs() < 1e-12,
                    "{level} cycle{cycle} kinetic {kinetic}"
                );
                for (i, b) in state
                    .model
                    .bricks
                    .iter()
                    .enumerate()
                    .filter(|(_, b)| b.rigid)
                {
                    assert!(state.material[i].points.iter().all(|p| p.stress == [0.; 6]));
                    assert_eq!(state.failure[i].activity(), 1., "rigid brick{}", b.id);
                }
                state
                    .advance_motion(&response.nodal, dt, dt, (cycle + 1) as f64 * dt)
                    .unwrap();
            }
        }
    }

    #[test]
    fn original_motion_closes_impulse_work_without_duplicating_rigid_mass() {
        let mut state = Assembly::original().unwrap();
        let mass = state.model.mass.clone();
        assert_eq!(state.model.positions[&170], state.model.rigid_center);
        let forces: Forces = state
            .model
            .positions
            .keys()
            .map(|&n| (n, [n as f64 * 1e-4, 0.03, -0.02]))
            .collect();
        let balance = state.advance_motion(&forces, 1e-4, 5e-5, 1e-4).unwrap();
        assert!(
            (balance.kinetic_after
                - balance.kinetic_before
                - balance.force_work
                - balance.constraint_work)
                .abs()
                < 1e-13
        );
        assert_eq!(state.model.mass, mass);
        assert_eq!(balance.constraint_impulses.len(), 229);
        assert!(
            state
                .model
                .fixed
                .iter()
                .all(|n| state.velocity[n] == [0.; 3])
        );
        assert!(
            state
                .model
                .slaves
                .iter()
                .all(|n| state.velocity[n] == [-2.5, 0., 0.])
        );
        let before = state.model.positions.clone();
        let velocity = state.velocity.clone();
        let displacement = state.imposed_displacement;
        let mut invalid = forces;
        invalid.insert(
            *state.model.positions.last_key_value().unwrap().0,
            [f64::NAN; 3],
        );
        assert!(state.advance_motion(&invalid, 1e-4, 1e-4, 2e-4).is_err());
        assert!(state.kinetic_at_force_time(&invalid, 1e-4).is_err());
        assert_eq!(state.model.positions, before);
        assert_eq!(state.velocity, velocity);
        assert_eq!(state.imposed_displacement, displacement);
    }

    #[test]
    fn original_imposed_master_feedback_and_incremental_slave_motion_are_bit_exact() {
        let reference: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_imposed_motion_reference.json"
        ))
        .unwrap();
        let rows = reference["records"].as_array().unwrap();
        assert_eq!(rows.len(), 6001);
        let dt = reference["dt"].as_f64().unwrap();
        let mut state = Assembly::original().unwrap();
        assert_eq!(
            state.model.positions[&14][0],
            rows[0]["slave14_x"].as_f64().unwrap()
        );
        for (i, row) in rows.iter().enumerate().skip(1) {
            state
                .advance_motion(
                    &Forces::new(),
                    dt,
                    if i == 1 { 0.5 * dt } else { dt },
                    row["time"].as_f64().unwrap(),
                )
                .unwrap();
            assert_eq!(
                state.velocity[&state.model.master][0],
                row["master_velocity"].as_f64().unwrap(),
                "velocity cycle{i}"
            );
            assert_eq!(
                state.model.positions[&14][0],
                row["slave14_x"].as_f64().unwrap(),
                "position cycle{i}"
            );
        }
        let before = state.imposed_displacement;
        assert!(state.advance_motion(&Forces::new(), 0., dt, 1.2).is_err());
        assert_eq!(state.imposed_displacement, before);
    }

    #[test]
    fn failed_late_brick_cannot_commit_earlier_material_or_damage() {
        let mut state = Assembly::original().unwrap();
        state
            .advance_motion(&Forces::new(), 1e-4, 5e-5, 1e-4)
            .unwrap();
        let last = state.model.bricks.iter().rposition(|b| !b.rigid).unwrap();
        for n in state.model.bricks[last].nodes {
            state.model.positions.insert(n, [0.; 3]);
        }
        let before = state.material.clone();
        let failure = state.failure.clone();
        assert!(state.assemble(1e-4, 1e-4).is_err());
        assert_eq!(state.failure, failure);
        for (a, b) in state.material.iter().zip(before) {
            assert_eq!(a.averages.stress, b.averages.stress);
            for (a, b) in a.points.iter().zip(b.points) {
                assert_eq!(a.stress, b.stress);
                assert_eq!(a.volume.specific_energy, b.volume.specific_energy);
            }
        }
    }
}

/// Material assembly before contact forces and constrained motion are added.
#[derive(Debug)]
pub struct MaterialForces {
    pub nodal: Forces,
    pub internal_energy: f64,
    pub newly_deleted: Vec<usize>,
    pub contact_erosion: ErosionUpdate,
}

/// Independent impulse/work observations for one constrained motion update.
#[derive(Debug, Default)]
pub struct MotionBalance {
    pub kinetic_before: f64,
    pub kinetic_after: f64,
    pub force_work: f64,
    pub constraint_work: f64,
    pub constraint_impulses: Forces,
}

impl Assembly {
    /// Loads every original brick, obstacle shell, slave and free translation.
    ///
    /// The massless master is relocated to the slave mass center, as INIRBY
    /// does for the original ICoG=0 setting. All initial velocities are zero.
    /// Fully rigid bricks retain mass/contact presence and skip constitutive work.
    ///
    /// # Errors
    /// Rejects malformed original geometry, masses or material initialization.
    pub fn original() -> Result<Self, String> {
        let mut model = model::original()?;
        model.positions.insert(model.master, model.rigid_center);
        let velocity = model.positions.keys().map(|&n| (n, [0.; 3])).collect();
        let constrained_reference = model
            .fixed
            .iter()
            .chain(&model.slaves)
            .copied()
            .chain(std::iter::once(model.master))
            .map(|n| (n, model.positions[&n]))
            .collect();
        let material = model
            .bricks
            .iter()
            .map(|b| ElementState::new(&b.geometry.coords))
            .collect::<Result<Vec<_>, _>>()?;
        let failure = vec![ElementFailure::default(); model.bricks.len()];
        let contact = Topology::new(&model)?;
        Ok(Self {
            model,
            velocity,
            material,
            failure,
            contact,
            constrained_reference,
            imposed_displacement: 0.,
        })
    }

    /// Advances deformable HA8 bricks and scatters their global restoring forces.
    ///
    /// `dt` is the completed displacement interval, not the upcoming interval.
    /// Current-cycle deletion forces remain present. All point histories commit
    /// together only after every brick and nodal sum succeeds. Nodal mass is
    /// retained after deletion. Contact topology is a separate caller operation.
    ///
    /// # Errors
    /// Rejects invalid time, interval, missing nodes or failed material updates.
    pub fn assemble(&mut self, dt: f64, time: f64) -> Result<MaterialForces, String> {
        if !dt.is_finite() || dt <= 0. || !time.is_finite() || !(0. ..=5.).contains(&time) {
            return Err("invalid original HA8 material interval".into());
        }
        // Brick advances are independent given the frozen nodal state;
        // evaluate in parallel and scatter serially in brick order so
        // nodal sums and the energy total keep their source order.
        // The first error in brick order wins, as in the serial loop.
        type BrickResult = Option<
            Result<
                (
                    ElementState,
                    ElementFailure,
                    super::material::Response,
                    super::failure::FailureUpdate,
                ),
                String,
            >,
        >;
        let evaluated: Vec<BrickResult> = {
            use rayon::prelude::*;
            self.model
                .bricks
                .par_iter()
                .with_min_len(8)
                .enumerate()
                .map(|(i, brick)| {
                    if brick.rigid {
                        return None;
                    }
                    let mut coordinates = [[0.; 3]; 8];
                    let mut velocity = [[0.; 3]; 8];
                    for (j, n) in brick.nodes.into_iter().enumerate() {
                        let Some(&coordinate) = self.model.positions.get(&n) else {
                            return Some(Err("missing HA8 material coordinate".to_string()));
                        };
                        coordinates[j] = coordinate;
                        let Some(&vel) = self.velocity.get(&n) else {
                            return Some(Err("missing HA8 material velocity".to_string()));
                        };
                        velocity[j] = vel;
                    }
                    let mut state = self.material[i].clone();
                    let mut failure = self.failure[i];
                    Some(
                        state
                            .advance_with_failure(&coordinates, &velocity, dt, &mut failure, time)
                            .map(|(response, update)| (state, failure, response, update))
                            .map_err(|e| format!("HA8 brick {}: {e}", brick.id)),
                    )
                })
                .collect()
        };
        let mut material = self.material.clone();
        let mut failure = self.failure.clone();
        let mut nodal: Forces = self.model.positions.keys().map(|&n| (n, [0.; 3])).collect();
        let mut internal_energy = 0.;
        let mut newly_deleted = Vec::new();
        for ((i, brick), item) in self.model.bricks.iter().enumerate().zip(evaluated) {
            let Some(item) = item else { continue };
            let (state, fail, response, update) = item?;
            material[i] = state;
            failure[i] = fail;
            for (j, n) in brick.nodes.into_iter().enumerate() {
                let force = nodal.get_mut(&n).ok_or("missing HA8 force node")?;
                for (d, f) in force.iter_mut().enumerate() {
                    *f += response.force[j][d];
                }
            }
            internal_energy += response.internal_energy;
            if update.newly_deleted {
                newly_deleted.push(brick.id);
            }
        }
        if !internal_energy.is_finite() || nodal.values().flatten().any(|f| !f.is_finite()) {
            return Err("HA8 assembly overflow".into());
        }
        let contact_erosion = if newly_deleted.is_empty() {
            ErosionUpdate::default()
        } else {
            let activity = self
                .model
                .bricks
                .iter()
                .zip(&failure)
                .map(|(b, s)| (b.id, s.activity()))
                .collect();
            self.contact.apply_failure_transitions(
                &activity,
                &newly_deleted,
                &self.model.positions,
            )?
        };
        self.material = material;
        self.failure = failure;
        Ok(MaterialForces {
            nodal,
            internal_energy,
            newly_deleted,
            contact_erosion,
        })
    }

    /// Evaluates source ECRIT kinetic energy at the force clock.
    ///
    /// Free velocities are centered with half the preceding displacement interval.
    /// Slave masses account for rigid inertia once; the master stays massless.
    ///
    /// # Errors
    /// Rejects invalid intervals, missing state, nonfinite forces or overflow.
    pub fn kinetic_at_force_time(
        &self,
        forces: &Forces,
        previous_dt: f64,
    ) -> Result<f64, &'static str> {
        if !previous_dt.is_finite()
            || previous_dt < 0.
            || forces.keys().any(|n| !self.model.positions.contains_key(n))
            || forces.values().flatten().any(|f| !f.is_finite())
        {
            return Err("invalid HA8 kinetic input");
        }
        let mut kinetic = 0.;
        for (&n, &mass) in &self.model.mass {
            if !mass.is_finite() || mass < 0. {
                return Err("invalid HA8 kinetic mass");
            }
            let mut velocity = *self
                .velocity
                .get(&n)
                .ok_or("missing HA8 kinetic velocity")?;
            if self.model.free.contains(&n) {
                if !mass.is_finite() || mass <= 0. {
                    return Err("invalid HA8 free mass");
                }
                let force = forces.get(&n).copied().unwrap_or([0.; 3]);
                for d in 0..3 {
                    velocity[d] += 0.5 * previous_dt * (force[d] * (1. / mass));
                }
            }
            kinetic += 0.5 * mass * velocity.iter().map(|v| v * v).sum::<f64>();
        }
        if !kinetic.is_finite() {
            return Err("nonfinite HA8 kinetic energy");
        }
        Ok(kinetic)
    }

    /// Previews original FIXVEL displacement feedback and the following master kick.
    ///
    /// Original FUNCT1 is y=x on[0,1], with Scale_x10 and Scale_y-25.
    /// Keep source function scaling, displacement difference and kick arithmetic;
    /// replacing them by exact constant velocity changes the discrete trajectory.
    ///
    /// # Errors
    /// Rejects invalid clocks, unsupported function time or nonfinite state.
    pub fn imposed_velocity(
        &self,
        dt: f64,
        velocity_dt: f64,
        next_time: f64,
    ) -> Result<[f64; 3], &'static str> {
        if !dt.is_finite()
            || dt <= 0.
            || !velocity_dt.is_finite()
            || velocity_dt <= 0.
            || !next_time.is_finite()
            || !(0. ..=10.).contains(&next_time)
        {
            return Err("invalid HA8 imposed-motion preview");
        }
        let old = self
            .velocity
            .get(&self.model.master)
            .ok_or("missing HA8 master velocity")?[0];
        let target_displacement = (next_time * 0.1) * (-25.);
        let target_velocity = (target_displacement - self.imposed_displacement) / dt;
        let acceleration = (target_velocity - old) / velocity_dt;
        let velocity = old + velocity_dt * acceleration;
        if !velocity.is_finite() {
            return Err("HA8 imposed-motion overflow");
        }
        Ok([velocity, 0., 0.])
    }

    /// Advances staggered motion and applies the original prescribed translation.
    ///
    /// `dt` is displacement DT2; `velocity_dt` is DT12. All shell obstacles
    /// stay fixed; rigid slaves/master translate at -2.5 mm/ms with no rotation.
    /// Constraint impulse work is reported separately from material energy.
    ///
    /// # Errors
    /// Invalid inputs, incomplete state or overflow leave nodal state unchanged.
    pub fn advance_motion(
        &mut self,
        forces: &Forces,
        dt: f64,
        velocity_dt: f64,
        next_time: f64,
    ) -> Result<MotionBalance, &'static str> {
        if !dt.is_finite()
            || dt <= 0.
            || !velocity_dt.is_finite()
            || velocity_dt <= 0.
            || !next_time.is_finite()
            || !(0. ..=5.).contains(&next_time)
            || forces.keys().any(|n| !self.model.positions.contains_key(n))
        {
            return Err("invalid HA8 motion interval");
        }
        let imposed_velocity = self.imposed_velocity(dt, velocity_dt, next_time)?;
        let imposed_displacement = self.imposed_displacement + dt * imposed_velocity[0];
        if !imposed_displacement.is_finite() {
            return Err("HA8 imposed displacement overflow");
        }
        let mut updates = Vec::with_capacity(self.model.positions.len());
        let mut balance = MotionBalance::default();
        for (&n, &position) in &self.model.positions {
            let old = *self.velocity.get(&n).ok_or("missing HA8 motion velocity")?;
            let mass = *self.model.mass.get(&n).ok_or("missing HA8 motion mass")?;
            let force = forces.get(&n).copied().unwrap_or([0.; 3]);
            let reference = self.constrained_reference.get(&n);
            if !mass.is_finite()
                || mass < 0.
                || (mass == 0. && reference.is_none())
                || position
                    .into_iter()
                    .chain(old)
                    .chain(force)
                    .any(|v| !v.is_finite())
            {
                return Err("invalid HA8 nodal state");
            }
            let (new_position, velocity) = if let Some(&reference) = reference {
                if self.model.fixed.contains(&n) {
                    (reference, [0.; 3])
                } else {
                    // Source rigid velocities inherit the prescribed master;
                    // DRIFT advances their current positions incrementally.
                    (
                        std::array::from_fn(|d| position[d] + dt * imposed_velocity[d]),
                        imposed_velocity,
                    )
                }
            } else {
                let velocity =
                    std::array::from_fn(|d| old[d] + velocity_dt * (force[d] * (1. / mass)));
                (
                    std::array::from_fn(|d| position[d] + dt * velocity[d]),
                    velocity,
                )
            };
            let impulse = std::array::from_fn::<_, 3, _>(|d| {
                mass * (velocity[d] - old[d]) - velocity_dt * force[d]
            });
            for d in 0..3 {
                let mean = 0.5 * (old[d] + velocity[d]);
                balance.kinetic_before += 0.5 * mass * old[d] * old[d];
                balance.kinetic_after += 0.5 * mass * velocity[d] * velocity[d];
                balance.force_work += velocity_dt * force[d] * mean;
                if reference.is_some() {
                    balance.constraint_work += impulse[d] * mean;
                }
            }
            if reference.is_some() {
                balance.constraint_impulses.insert(n, impulse);
            }
            if new_position
                .into_iter()
                .chain(velocity)
                .chain(impulse)
                .any(|v| !v.is_finite())
            {
                return Err("HA8 motion overflow");
            }
            updates.push((n, new_position, velocity));
        }
        if [
            balance.kinetic_before,
            balance.kinetic_after,
            balance.force_work,
            balance.constraint_work,
        ]
        .into_iter()
        .any(|x| !x.is_finite())
        {
            return Err("HA8 work overflow");
        }
        self.imposed_displacement = imposed_displacement;
        for (n, position, velocity) in updates {
            self.model.positions.insert(n, position);
            self.velocity.insert(n, velocity);
        }
        Ok(balance)
    }
}
