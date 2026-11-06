//! Complete original shell/spring/tie/contact spatial transient dynamics.
//!
//! This diagnostic driver starts from virgin physical inputs and advances all
//! declared nodes. Selected rotational inertia follows DTNODAMS. Unsupported
//! translational AMS activation is rejected. Full history/refinement/work qualification
//! remains the responsibility of the separate case gate.

// Rust guideline compliant 2026-10-09
#[expect(
    dead_code,
    reason = "Shared section representation includes other material branches."
)]
#[path = "boxbeam_material.rs"]
mod base_material;
#[path = "auto_selection_contact.rs"]
mod contact;
#[path = "auto_selection_spring_frame.rs"]
mod frame;
#[path = "auto_selection_history.rs"]
pub(crate) mod history;
#[path = "auto_selection_spring_loads.rs"]
mod loads;
#[path = "auto_selection_material.rs"]
mod material;
#[path = "auto_selection_model.rs"]
pub(crate) mod model;
#[path = "auto_selection_tie_transfer.rs"]
mod native;
#[expect(
    dead_code,
    reason = "Reuse source principal inertia; these grips have prescribed rotation."
)]
#[path = "idel_rigid.rs"]
mod rigid;
#[path = "ams_rotation.rs"]
mod rotation;
#[path = "auto_selection_shell.rs"]
mod shell;
#[path = "auto_selection_shells.rs"]
mod shells;
#[path = "auto_selection_spring.rs"]
mod spring;
#[path = "auto_selection_springs.rs"]
mod springs;
#[path = "auto_selection_ties.rs"]
mod ties;
#[expect(
    dead_code,
    reason = "Reuse QEPH geometry/operators; tube-specific transient remains separate."
)]
#[path = "python_tube.rs"]
mod tube;
#[path = "auto_selection_work.rs"]
pub(crate) mod work;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy)]
pub(crate) struct Controls {
    pub(crate) maximum_dt: f64,
    pub(crate) target: f64,
    pub(crate) factor: f64,
}
#[derive(Debug)]
pub(crate) struct State {
    pub(crate) model: model::Model,
    pub(crate) node_ids: Vec<i64>,
    pub(crate) position: Vec<[f64; 3]>,
    pub(crate) velocity: Vec<[f64; 6]>,
    pub(crate) displacement: Vec<[f64; 6]>,
    pub(crate) mass: Vec<f64>,
    pub(crate) inertia: Vec<f64>,
    relative_inertia: Vec<f64>,
    pub(crate) time: f64,
    pub(crate) previous_dt: f64,
    pub(crate) cycle: usize,
    shell: shells::System,
    spring: springs::System,
    tie: ties::System,
    contact: contact::Contact,
    initial: Vec<[f64; 3]>,
    body: Vec<(usize, Vec<usize>)>,
    rigid_slaves: BTreeSet<usize>,
    tied_secondaries: BTreeSet<usize>,
    fixed: BTreeSet<(usize, usize)>,
    driven: BTreeSet<usize>,
}
#[derive(Debug)]
pub(crate) struct Step {
    pub(crate) position: Vec<[f64; 3]>,
    pub(crate) velocity: Vec<[f64; 6]>,
    pub(crate) displacement: Vec<[f64; 6]>,
    pub(crate) acceleration: Vec<[f64; 6]>,
    pub(crate) force: Vec<[f64; 6]>,
    pub(crate) reaction: Vec<[f64; 6]>,
    pub(crate) mass: Vec<f64>,
    pub(crate) inertia: Vec<f64>,
    relative_inertia: Vec<f64>,
    pub(crate) added_inertia: f64,
    pub(crate) dt: f64,
    pub(crate) shell_energy: [f64; 2],
    pub(crate) shell_damping: f64,
    pub(crate) plastic_work: f64,
    pub(crate) spring_energy: f64,
    pub(crate) contact_energy: f64,
    pub(crate) contact_dissipation: f64,
    pub(crate) contact_friction_work: f64,
    pub(crate) contact_pairs: usize,
    pub(crate) spring_force: Vec<[f64; 6]>,
    pub(crate) spring_displacement: Vec<[f64; 6]>,
    pub(crate) spring_active: Vec<f64>,
    shell: shells::System,
    spring: springs::System,
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn function(points: &[[f64; 2]], time: f64) -> f64 {
    let i = points
        .partition_point(|p| p[0] <= time)
        .saturating_sub(1)
        .min(points.len() - 2);
    let [a, b] = points[i];
    let [c, d] = points[i + 1];
    b + (time - a) * ((d - b) / (c - a))
}
impl State {
    /// Runs a complete trajectory on the existing element worker pool.
    ///
    /// Keeping the driver on a worker avoids a main-thread handoff at every
    /// element assembly. Element results still accumulate in physical order.
    pub(crate) fn run_trajectory<R: Send>(self, run: impl FnOnce(Self) -> R + Send) -> R {
        if let Some(pool) = self.shell.pool.clone() {
            pool.install(|| run(self))
        } else {
            run(self)
        }
    }

    /// Initializes all original spatial DOFs and virgin element histories.
    ///
    /// # Errors
    /// Rejects unsupported physical inputs, contacts, ties or rigid constraints.
    pub(crate) fn original() -> Result<Self, String> {
        let model = model::Model::original()?;
        let node_ids = model.nodes.keys().copied().collect::<Vec<_>>();
        let slots = node_ids
            .iter()
            .enumerate()
            .map(|(i, id)| (*id, i))
            .collect::<BTreeMap<_, _>>();
        let position = node_ids
            .iter()
            .map(|id| model.nodes[id].position)
            .collect::<Vec<_>>();
        let mass = node_ids.iter().map(|id| model.nodes[id].mass).collect();
        let mut inertia = node_ids
            .iter()
            .map(|id| model.nodes[id].inertia)
            .collect::<Vec<_>>();
        let shell = shells::System::virgin(&model)?;
        let spring = springs::System::virgin(&model, &position)?;
        let tie = ties::System::original(&model)?;
        if tie
            .connections
            .iter()
            .any(|c| ![6, 7].contains(&c.interface))
        {
            return Err("changed original tied-interface identities".into());
        }
        let contact = contact::Contact::original(&model)?;
        if shell.node_ids != node_ids
            || spring.node_ids != node_ids
            || tie.node_ids != node_ids
            || contact.node_ids != node_ids
        {
            return Err("inconsistent complete native node ordering".into());
        }
        let fixed = model
            .fixed
            .iter()
            .map(|(id, d)| (slots[id], *d))
            .collect::<BTreeSet<_>>();
        let driven = model
            .driven
            .iter()
            .map(|id| slots[id])
            .collect::<BTreeSet<_>>();
        let mut body = Vec::new();
        let mut rigid_slaves = BTreeSet::new();
        for grip in model.grips.values() {
            let primary = slots[&grip.master];
            if (0..6)
                .any(|d| !fixed.contains(&(primary, d)) && !(d == 0 && driven.contains(&primary)))
            {
                return Err("unsupported free original rigid-grip motion".into());
            }
            let members = grip.members.iter().map(|id| slots[id]).collect::<Vec<_>>();
            let mut tensor = [[0.; 3]; 3];
            for &i in &members {
                let node = &model.nodes[&node_ids[i]];
                let r = std::array::from_fn::<_, 3, _>(|d| node.position[d] - grip.center[d]);
                let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                for a in 0..3 {
                    for b in 0..3 {
                        tensor[a][b] += node.mass * ((if a == b { r2 } else { 0. }) - r[a] * r[b])
                            + if a == b { node.inertia } else { 0. };
                    }
                }
            }
            inertia[primary] = rigid::principal(tensor)?
                .moments
                .into_iter()
                .fold(f64::INFINITY, f64::min);
            for i in &members {
                if !rigid_slaves.insert(*i) {
                    return Err("overlapping original rigid bodies".into());
                }
            }
            body.push((primary, members));
        }
        let tied_secondaries = tie.connections.iter().map(|c| c.secondary).collect();
        Ok(Self {
            model,
            node_ids,
            initial: position.clone(),
            position,
            velocity: vec![[0.; 6]; 786],
            displacement: vec![[0.; 6]; 786],
            mass,
            inertia,
            relative_inertia: vec![0.; 786],
            time: 0.,
            previous_dt: 0.,
            cycle: 0,
            shell,
            spring,
            tie,
            contact,
            body,
            rigid_slaves,
            tied_secondaries,
            fixed,
            driven,
        })
    }
    /// Computes every force, constrained kick and drift without changing state.
    ///
    /// # Errors
    /// Rejects invalid controls, nonfinite or incomplete states, failed physical
    /// updates, and a translational AMS activation not implemented here.
    pub(crate) fn evaluate(&self, c: Controls) -> Result<Step, String> {
        if [c.maximum_dt, c.target, c.factor]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
            || self.time > self.model.end
            || self.position.len() != 786
            || self.velocity.len() != 786
            || self.displacement.len() != 786
            || self.mass.len() != 786
            || self.inertia.len() != 786
        {
            return Err("invalid original full transient state/controls".into());
        }
        let mut shell = self.shell.clone();
        let sh = shell.advance(&self.position, &self.velocity, self.previous_dt)?;
        let mut spring = self.spring.clone();
        let sp = spring.advance(&self.position, &self.velocity, self.previous_dt)?;
        if sh.evaluated_shells != 322 || sp.evaluated_springs != 7 || sp.inactive_springs > 7 {
            return Err("incomplete original element evolution".into());
        }
        let co = self.contact.evaluate(
            &self.position,
            &self.velocity,
            self.previous_dt,
            c.target,
            c.factor,
        )?;
        if co.couplings.iter().any(|(_, v)| *v != 0.) {
            return Err(
                "original transient activates unsupported nonlocal contact AMS mass".into(),
            );
        }
        let mut force = vec![[0.; 6]; 786];
        let mut stiffness = sh.stiffness.clone();
        for i in 0..786 {
            for d in 0..6 {
                force[i][d] = -sh.resisting[i][d] + sp.acting[i][d] + co.force[i][d];
            }
            for d in 0..2 {
                stiffness[i][d] += sp.stiffness[i][d];
            }
            stiffness[i][0] += co.stiffness[i];
        }
        let tied = self.tie.assemble(ties::Input {
            positions: &self.position,
            force: &force,
            mass: &self.mass,
            inertia: &self.inertia,
            stiffness: &stiffness,
        })?;
        force = tied.force;
        stiffness = tied.stiffness;
        let mut mass = tied.mass;
        let mut inertia = tied.inertia;
        for (primary, members) in &self.body {
            for &i in members {
                let r = std::array::from_fn::<_, 3, _>(|d| {
                    self.position[i][d] - self.position[*primary][d]
                });
                let torque = cross(r, std::array::from_fn(|d| force[i][d]));
                for d in 0..3 {
                    force[*primary][d] += force[i][d];
                    force[*primary][d + 3] += force[i][d + 3] + torque[d];
                }
                mass[*primary] += mass[i];
                mass[i] = 0.;
                inertia[i] = 0.;
                stiffness[*primary][0] += stiffness[i][0];
                stiffness[*primary][1] +=
                    stiffness[i][1] + stiffness[i][0] * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
            }
        }
        let mut dt = c.maximum_dt.min(co.kinematic_dt);
        if self.time < self.model.end {
            dt = dt.min(self.model.end - self.time);
        }
        if let Some(bound) = co.timestep {
            dt = dt.min(bound);
        }
        // This case's refined source trajectories have no added mass. Admit
        // that regime explicitly and reject any target requiring augmentation.
        for ((q, old), _) in self
            .model
            .shells
            .iter()
            .zip(&self.shell.states)
            .zip(&shell.states)
        {
            let corners = q.nodes.map(|id| {
                self.position[self
                    .node_ids
                    .binary_search(&id)
                    .expect("admitted shell node")]
            });
            let f = tube::frame::Frame::new(corners)?;
            let k = tube::mass_scaling::stiffness(f.local, f.area, old.section.thickness)?;
            let nodal_mass = self.model.density * self.model.thickness * q.area / 4.;
            let bound =
                c.factor * (2. * nodal_mass / k.iter().map(|k| k[0]).fold(0., f64::max)).sqrt();
            if bound < c.target * (1. - 1e-12) {
                return Err(format!(
                    "shell{} activates unsupported selected AMS mass: bound{bound},target{}",
                    q.id, c.target
                ));
            }
            dt = dt.min(bound);
        }
        let mut relative_inertia = self.relative_inertia.clone();
        let mut added_inertia = 0.;
        for i in 0..786 {
            if self.rigid_slaves.contains(&i) || self.tied_secondaries.contains(&i) {
                continue;
            }
            // DTNODAMS processes selected primary-node inertia even when
            // prescribed rotations keep the actual angular motion zero.
            if inertia[i] > 0. && stiffness[i][1] > 1e-20 {
                let r = rotation::update(
                    rotation::Node {
                        inertia: inertia[i],
                        stiffness: stiffness[i][1],
                        relative_added: relative_inertia[i],
                    },
                    c.target,
                    c.factor,
                )?;
                inertia[i] = r.inertia;
                relative_inertia[i] = r.relative_added;
                added_inertia += r.added;
                dt = dt.min(r.timestep);
            }
        }
        let kick = 0.5 * (self.previous_dt + dt);
        if !dt.is_finite() || dt <= 0. || !kick.is_finite() || kick <= 0. {
            return Err("invalid original constrained timestep".into());
        }
        let mut acceleration = vec![[0.; 6]; 786];
        let mut reaction = vec![[0.; 6]; 786];
        let mut velocity = self.velocity.clone();
        for i in 0..786 {
            if self.rigid_slaves.contains(&i) || self.tied_secondaries.contains(&i) {
                continue;
            }
            for d in 0..6 {
                let m = if d < 3 { mass[i] } else { inertia[i] };
                let prescribed = if self.fixed.contains(&(i, d)) {
                    Some(0.)
                } else if d == 0 && self.driven.contains(&i) {
                    Some(
                        (function(&self.model.functions[&1], self.time + dt)
                            - self.displacement[i][0])
                            / dt,
                    )
                } else {
                    None
                };
                acceleration[i][d] = if let Some(v) = prescribed {
                    (v - self.velocity[i][d]) / kick
                } else if m > 0. {
                    force[i][d] / m
                } else if force[i][d] == 0. {
                    0.
                } else {
                    return Err(format!(
                        "force on massless independent node{} axis{d}",
                        self.node_ids[i]
                    ));
                };
                velocity[i][d] += kick * acceleration[i][d];
                if prescribed.is_some() {
                    reaction[i][d] = m * acceleration[i][d] - force[i][d];
                }
            }
        }
        let projected =
            self.tie
                .project(&self.position, &tied.matrices, &velocity, &acceleration)?;
        velocity = projected.velocity;
        acceleration = projected.acceleration;
        for (primary, members) in &self.body {
            for &i in members {
                velocity[i] = velocity[*primary];
                acceleration[i] = acceleration[*primary];
            }
        }
        let mut displacement = self.displacement.clone();
        let mut position = self.position.clone();
        for i in 0..786 {
            for d in 0..6 {
                displacement[i][d] += dt * velocity[i][d];
            }
            for d in 0..3 {
                position[i][d] = self.initial[i][d] + displacement[i][d];
            }
        }
        if position
            .iter()
            .flatten()
            .chain(velocity.iter().flatten())
            .chain(displacement.iter().flatten())
            .chain(acceleration.iter().flatten())
            .chain(reaction.iter().flatten())
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite original coupled trajectory".into());
        }
        let spring_force = spring.states.iter().map(|s| s.constitutive.force).collect();
        let spring_displacement = spring
            .states
            .iter()
            .map(|s| s.constitutive.displacement)
            .collect();
        let spring_active = spring
            .states
            .iter()
            .map(|s| s.constitutive.active)
            .collect();
        Ok(Step {
            position,
            velocity,
            displacement,
            acceleration,
            force,
            reaction,
            mass,
            inertia,
            relative_inertia,
            added_inertia,
            dt,
            shell_energy: sh.energy,
            shell_damping: sh.damping_work,
            plastic_work: sh.plastic_work,
            spring_energy: sp.energy,
            contact_energy: co.elastic_energy,
            contact_dissipation: co.normal_dissipation,
            contact_friction_work: co.friction_work,
            contact_pairs: co.active_pairs,
            spring_force,
            spring_displacement,
            spring_active,
            shell,
            spring,
        })
    }
    /// Commits an already validated complete physical candidate.
    pub(crate) fn commit(&mut self, step: Step) {
        self.shell = step.shell;
        self.spring = step.spring;
        self.position = step.position;
        self.velocity = step.velocity;
        self.displacement = step.displacement;
        self.mass = step.mass;
        self.inertia = step.inertia;
        self.relative_inertia = step.relative_inertia;
        self.previous_dt = step.dt;
        self.time += step.dt;
        self.cycle += 1;
    }
}
