//! Independent BOXBEAM shell/contact dynamics with nonlocal AMS acceleration.
//!
//! Reads original physical input cards once. Every subsequent force, inertia,
//! acceleration, velocity, and position comes from native evolving state.

// Rust guideline compliant 2026-10-09
#[path = "boxbeam_shells.rs"]
pub(crate) mod shells;
use shells::model;
#[path = "boxbeam_contact.rs"]
pub(crate) mod contact;
#[path = "ams_mass.rs"]
pub(crate) mod mass;
#[path = "ams_rotation.rs"]
pub(crate) mod rotation;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Controls {
    pub(crate) maximum_dt: f64,
    pub(crate) target: f64,
    pub(crate) factor: f64,
    pub(crate) tolerance: f64,
}
#[derive(Debug)]
pub(crate) struct State {
    pub(crate) shells: shells::State,
    pub(crate) contact: contact::Contact,
    pub(crate) position: BTreeMap<i64, [f64; 3]>,
    pub(crate) velocity: BTreeMap<i64, [f64; 6]>,
    pub(crate) displacement: BTreeMap<i64, [f64; 6]>,
    pub(crate) inertia: BTreeMap<i64, f64>,
    pub(crate) relative_inertia: BTreeMap<i64, f64>,
    pub(crate) time: f64,
    pub(crate) previous_dt: f64,
    pub(crate) cycle: usize,
}
#[derive(Debug)]
pub(crate) struct Step {
    pub(crate) shells: shells::Assembly,
    pub(crate) contact: contact::Assembly,
    pub(crate) mass: mass::Mass,
    pub(crate) solution: mass::Solution,
    pub(crate) force: BTreeMap<i64, [f64; 6]>,
    pub(crate) nodal_stiffness: BTreeMap<i64, [f64; 2]>,
    pub(crate) acceleration: BTreeMap<i64, [f64; 6]>,
    pub(crate) inertia: BTreeMap<i64, f64>,
    pub(crate) relative_inertia: BTreeMap<i64, f64>,
    pub(crate) added_inertia: f64,
    pub(crate) position: BTreeMap<i64, [f64; 3]>,
    pub(crate) velocity: BTreeMap<i64, [f64; 6]>,
    pub(crate) displacement: BTreeMap<i64, [f64; 6]>,
    pub(crate) dt: f64,
}

impl State {
    /// Initializes all physical nodes and virgin shell/contact histories.
    ///
    /// Original imposed velocity is applied by the constrained first kick.
    /// Initial force/contact evaluation therefore sees zero nodal velocities.
    ///
    /// # Errors
    /// Rejects changed physical inputs or unsupported model/contact controls.
    pub(crate) fn original() -> Result<Self, String> {
        let shells = shells::State::original()?;
        let contact = contact::Contact::from_model(&shells.model)?;
        let position = shells
            .model
            .nodes
            .iter()
            .map(|(&id, n)| (id, n.position))
            .collect();
        let velocity = shells.model.nodes.keys().map(|&id| (id, [0.; 6])).collect();
        let displacement = shells.model.nodes.keys().map(|&id| (id, [0.; 6])).collect();
        let inertia = shells
            .model
            .nodes
            .iter()
            .map(|(&id, n)| (id, n.inertia))
            .collect();
        let relative_inertia = shells.model.nodes.keys().map(|&id| (id, 0.)).collect();
        Ok(Self {
            shells,
            contact,
            position,
            velocity,
            displacement,
            inertia,
            relative_inertia,
            time: 0.,
            previous_dt: 0.,
            cycle: 0,
        })
    }

    /// Computes a complete candidate step without changing committed state.
    ///
    /// Shells use the completed timestep. Selected rotational inertia and the
    /// nonlocal shell/contact mass are updated before constrained acceleration.
    /// The velocity kick spans half the completed plus next timesteps; drift
    /// uses the next timestep. Prescribed acceleration enforces original motion.
    ///
    /// # Errors
    /// Rejects invalid controls/states, force or inertia failure, failed PCG,
    /// and nonfinite or nonadvancing integration results.
    pub(crate) fn evaluate(&self, controls: Controls) -> Result<Step, String> {
        if [
            controls.maximum_dt,
            controls.target,
            controls.factor,
            controls.tolerance,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
            || controls.tolerance >= 1.
            || !self.time.is_finite()
            || self.time < 0.
            || !self.previous_dt.is_finite()
            || self.previous_dt < 0.
            || self.inertia.keys().ne(self.shells.model.nodes.keys())
            || self.relative_inertia.keys().ne(self.inertia.keys())
            || self.displacement.keys().ne(self.inertia.keys())
            || self.displacement.values().flatten().any(|v| !v.is_finite())
        {
            return Err("invalid BOXBEAM native integration controls or history".into());
        }
        let model = &self.shells.model;
        let shells = self.shells.evaluate(
            &self.position,
            &self.velocity,
            shells::Controls {
                dt: self.previous_dt,
                target: controls.target,
                factor: controls.factor,
            },
        )?;
        let contact = self.contact.evaluate(
            model,
            &self.position,
            &self.velocity,
            self.previous_dt,
            controls.target,
            controls.factor,
        )?;
        let mut dt = controls.maximum_dt.min(shells.timestep);
        if let Some(limit) = contact.timestep {
            dt = dt.min(limit);
        }
        let mut inertia = BTreeMap::new();
        let mut relative_inertia = BTreeMap::new();
        let mut added_inertia = 0.;
        let mut nodal_stiffness: BTreeMap<_, _> =
            model.nodes.keys().map(|&id| (id, [0.; 2])).collect();
        // Ordinary CUPDT3 contributes each element STI/STIR to all four
        // corners. These are not the FAC-weighted QBAT CUPDTN3 coefficients.
        for (&id, quad) in &model.quads {
            for node in quad.nodes {
                let sum = nodal_stiffness
                    .get_mut(&node)
                    .ok_or("unknown BOXBEAM stiffness node")?;
                for (value, element) in sum.iter_mut().zip(shells.stiffness[&id]) {
                    *value += element;
                }
            }
        }
        for (&id, value) in &contact.stiffness {
            nodal_stiffness
                .get_mut(&id)
                .ok_or("unknown contact stiffness node")?[0] += value;
        }
        for &id in model.nodes.keys() {
            let step = rotation::update(
                rotation::Node {
                    inertia: self.inertia[&id],
                    stiffness: nodal_stiffness[&id][1],
                    relative_added: self.relative_inertia[&id],
                },
                controls.target,
                controls.factor,
            )?;
            inertia.insert(id, step.inertia);
            relative_inertia.insert(id, step.relative_added);
            added_inertia += step.added;
            dt = dt.min(step.timestep);
        }
        let kick = 0.5 * (self.previous_dt + dt);
        if !dt.is_finite()
            || dt <= 0.
            || !kick.is_finite()
            || kick <= 0.
            || !added_inertia.is_finite()
        {
            return Err("invalid BOXBEAM native integration timestep".into());
        }
        let mut force = shells.force.clone();
        for (&id, load) in &contact.force {
            for (slot, value) in force
                .get_mut(&id)
                .ok_or("missing native contact force node")?[..3]
                .iter_mut()
                .zip(load)
            {
                *slot += value;
            }
        }
        let physical = model.nodes.iter().map(|(&id, n)| (id, n.mass)).collect();
        // The original empty /AMS selection includes every physical node.
        let selected = model.nodes.keys().map(|&id| (id, true)).collect();
        let quads: Vec<_> = model
            .quads
            .iter()
            .map(|(&id, q)| mass::Quad {
                nodes: q.nodes,
                increment: shells.elements[&id].mass_increment,
                enabled: true,
            })
            .collect();
        let couplings: Vec<_> = contact
            .couplings
            .iter()
            .map(|&(nodes, increment)| mass::Coupling { nodes, increment })
            .collect();
        let mass = mass::Mass::from_quads_and_couplings(&physical, &selected, &quads, &couplings)?;
        let translational = force
            .iter()
            .map(|(&id, f)| (id, [f[0], f[1], f[2]]))
            .collect();
        let mut prescribed = BTreeMap::new();
        for &(id, axis) in &model.fixed {
            if axis < 3 {
                prescribed.entry(id).or_insert([None; 3])[axis] = Some(0.);
            }
        }
        for &id in &model.driven {
            let acceleration = (model.imposed_velocity - self.velocity[&id][2]) / kick;
            prescribed.entry(id).or_insert([None; 3])[2] = Some(acceleration);
        }
        let solution = mass.solve(&translational, &prescribed, controls.tolerance)?;
        let mut acceleration = BTreeMap::new();
        let mut position = BTreeMap::new();
        let mut velocity = BTreeMap::new();
        let mut displacement = BTreeMap::new();
        for &id in model.nodes.keys() {
            let mut a = [0.; 6];
            a[..3].copy_from_slice(&solution.acceleration[&id]);
            for axis in 3..6 {
                a[axis] = if model.fixed.contains(&(id, axis)) {
                    0.
                } else {
                    force[&id][axis] / inertia[&id]
                };
            }
            let old_velocity = &self.velocity[&id];
            let old_position = &self.position[&id];
            let old_displacement = &self.displacement[&id];
            let v: [f64; 6] = std::array::from_fn(|i| old_velocity[i] + kick * a[i]);
            let x: [f64; 3] = std::array::from_fn(|i| old_position[i] + dt * v[i]);
            let d: [f64; 6] = std::array::from_fn(|i| old_displacement[i] + dt * v[i]);
            if a.iter()
                .chain(v.iter())
                .chain(x.iter())
                .chain(d.iter())
                .any(|v| !v.is_finite())
            {
                return Err("nonfinite BOXBEAM native trajectory candidate".into());
            }
            acceleration.insert(id, a);
            position.insert(id, x);
            velocity.insert(id, v);
            displacement.insert(id, d);
        }
        if !(self.time + dt).is_finite() || self.time + dt <= self.time {
            return Err("BOXBEAM native time cannot advance".into());
        }
        Ok(Step {
            shells,
            contact,
            mass,
            solution,
            force,
            nodal_stiffness,
            acceleration,
            inertia,
            relative_inertia,
            added_inertia,
            position,
            velocity,
            displacement,
            dt,
        })
    }

    /// Commits an already validated complete candidate.
    pub(crate) fn commit(&mut self, step: Step) {
        self.shells.elements = step.shells.elements;
        self.contact.inactive = step.contact.inactive;
        self.position = step.position;
        self.velocity = step.velocity;
        self.displacement = step.displacement;
        self.inertia = step.inertia;
        self.relative_inertia = step.relative_inertia;
        self.previous_dt = step.dt;
        self.time += step.dt;
        self.cycle += 1;
    }
}
