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

// Opt-in evaluate sub-stage timers (SONIUM_BOXBEAM_PROFILE). Buckets:
// [shells, contact, mass build, mass solve] nanoseconds.
fn profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("SONIUM_BOXBEAM_PROFILE").is_some())
}
static PROFILE_NS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Returns accumulated evaluate sub-stage nanoseconds for diagnostics.
pub(crate) fn profile_snapshot() -> [u64; 4] {
    std::array::from_fn(|i| PROFILE_NS[i].load(std::sync::atomic::Ordering::Relaxed))
}

fn profile_add(bucket: usize, started: Option<std::time::Instant>) {
    if let Some(t) = started {
        PROFILE_NS[bucket].fetch_add(
            u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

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
    // Static mass-solve inputs cached once (model never changes).
    physical_mass: BTreeMap<i64, f64>,
    selected_all: BTreeMap<i64, bool>,
    quad_ids: Vec<i64>,
    quad_nodes: Vec<[i64; 4]>,
    // Sorted-ID slot caches aligned with model node/quad iteration order.
    node_ids: Vec<i64>,
    quad_node_slots: Vec<[usize; 4]>,
    fixed_mask: Vec<u8>,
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
        let physical_mass = shells
            .model
            .nodes
            .iter()
            .map(|(&id, n)| (id, n.mass))
            .collect();
        let selected_all = shells.model.nodes.keys().map(|&id| (id, true)).collect();
        let quad_ids: Vec<i64> = shells.model.quads.keys().copied().collect();
        let quad_nodes: Vec<[i64; 4]> = shells.model.quads.values().map(|q| q.nodes).collect();
        let node_ids: Vec<i64> = shells.model.nodes.keys().copied().collect();
        let mut quad_node_slots = Vec::with_capacity(quad_nodes.len());
        for nodes in &quad_nodes {
            let mut slots = [0usize; 4];
            for (slot, node) in slots.iter_mut().zip(nodes) {
                *slot = node_ids
                    .binary_search(node)
                    .map_err(|_| "unknown BOXBEAM stiffness node".to_string())?;
            }
            quad_node_slots.push(slots);
        }
        let mut fixed_mask = vec![0u8; node_ids.len()];
        for &(id, axis) in &shells.model.fixed {
            if axis < 8
                && let Ok(slot) = node_ids.binary_search(&id)
            {
                fixed_mask[slot] |= 1 << axis;
            }
        }
        Ok(Self {
            shells,
            contact,
            position,
            velocity,
            displacement,
            inertia,
            relative_inertia,
            physical_mass,
            selected_all,
            quad_ids,
            quad_nodes,
            node_ids,
            quad_node_slots,
            fixed_mask,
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
        let profile = profile_enabled();
        let t_shells = profile.then(std::time::Instant::now);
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
        profile_add(0, t_shells);
        let t_contact = profile.then(std::time::Instant::now);
        let contact = self.contact.evaluate(
            model,
            &self.position,
            &self.velocity,
            self.previous_dt,
            controls.target,
            controls.factor,
        )?;
        profile_add(1, t_contact);
        let mut dt = controls.maximum_dt.min(shells.timestep);
        if let Some(limit) = contact.timestep {
            dt = dt.min(limit);
        }
        // Flat slot arrays share the validated ascending node order; the
        // stiffness scatter and inertia sums below keep map visitation order.
        let mut inertia: Vec<f64> = Vec::with_capacity(self.node_ids.len());
        let mut relative_inertia: Vec<f64> = Vec::with_capacity(self.node_ids.len());
        let mut added_inertia = 0.;
        let mut nodal_stiffness = vec![[0.; 2]; self.node_ids.len()];
        // Ordinary CUPDT3 contributes each element STI/STIR to all four
        // corners. These are not the FAC-weighted QBAT CUPDTN3 coefficients.
        for (slots, element) in self.quad_node_slots.iter().zip(shells.stiffness.values()) {
            for &slot in slots {
                let sum = &mut nodal_stiffness[slot];
                for (value, element) in sum.iter_mut().zip(*element) {
                    *value += element;
                }
            }
        }
        for (sum, value) in nodal_stiffness.iter_mut().zip(contact.stiffness.values()) {
            sum[0] += value;
        }
        for ((&old_inertia, stiffness), &old_relative) in self
            .inertia
            .values()
            .zip(nodal_stiffness.iter())
            .zip(self.relative_inertia.values())
        {
            let step = rotation::update(
                rotation::Node {
                    inertia: old_inertia,
                    stiffness: stiffness[1],
                    relative_added: old_relative,
                },
                controls.target,
                controls.factor,
            )?;
            inertia.push(step.inertia);
            relative_inertia.push(step.relative_added);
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
        let mut force: Vec<[f64; 6]> = shells.force.values().copied().collect();
        for (entries, load) in force.iter_mut().zip(contact.force.values()) {
            for (slot, value) in entries[..3].iter_mut().zip(load) {
                *slot += value;
            }
        }
        // The original empty /AMS selection includes every physical node.
        let physical = &self.physical_mass;
        let selected = &self.selected_all;
        let quads: Vec<_> = self
            .quad_nodes
            .iter()
            .zip(shells.elements.values())
            .map(|(&nodes, element)| mass::Quad {
                nodes,
                increment: element.mass_increment,
                enabled: true,
            })
            .collect();
        let couplings: Vec<_> = contact
            .couplings
            .iter()
            .map(|&(nodes, increment)| mass::Coupling { nodes, increment })
            .collect();
        let t_mass = profile.then(std::time::Instant::now);
        let mass = mass::Mass::from_quads_and_couplings(physical, selected, &quads, &couplings)?;
        profile_add(2, t_mass);
        let translational = self
            .node_ids
            .iter()
            .copied()
            .zip(force.iter().map(|f| [f[0], f[1], f[2]]))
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
        let t_solve = profile.then(std::time::Instant::now);
        let solution = mass.solve(&translational, &prescribed, controls.tolerance)?;
        profile_add(3, t_solve);
        let mut acceleration: Vec<[f64; 6]> = Vec::with_capacity(self.node_ids.len());
        let mut position: Vec<[f64; 3]> = Vec::with_capacity(self.node_ids.len());
        let mut velocity: Vec<[f64; 6]> = Vec::with_capacity(self.node_ids.len());
        let mut displacement: Vec<[f64; 6]> = Vec::with_capacity(self.node_ids.len());
        for (
            (((((solved, force), &inertia_i), old_velocity), old_position), old_displacement),
            &mask,
        ) in solution
            .acceleration
            .values()
            .zip(force.iter())
            .zip(inertia.iter())
            .zip(self.velocity.values())
            .zip(self.position.values())
            .zip(self.displacement.values())
            .zip(self.fixed_mask.iter())
        {
            let mut a = [0.; 6];
            a[..3].copy_from_slice(solved);
            for axis in 3..6 {
                a[axis] = if mask & (1 << axis) != 0 {
                    0.
                } else {
                    force[axis] / inertia_i
                };
            }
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
            acceleration.push(a);
            position.push(x);
            velocity.push(v);
            displacement.push(d);
        }
        if !(self.time + dt).is_finite() || self.time + dt <= self.time {
            return Err("BOXBEAM native time cannot advance".into());
        }
        let ids = &self.node_ids;
        Ok(Step {
            shells,
            contact,
            mass,
            solution,
            force: ids.iter().copied().zip(force).collect(),
            nodal_stiffness: ids.iter().copied().zip(nodal_stiffness).collect(),
            acceleration: ids.iter().copied().zip(acceleration).collect(),
            inertia: ids.iter().copied().zip(inertia).collect(),
            relative_inertia: ids.iter().copied().zip(relative_inertia).collect(),
            added_inertia,
            position: ids.iter().copied().zip(position).collect(),
            velocity: ids.iter().copied().zip(velocity).collect(),
            displacement: ids.iter().copied().zip(displacement).collect(),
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
