//! Coupled original IDEL physical shell, rigid-plate and frictional interface dynamics.
//!
//! Evolves physical inputs independently. Every force epoch checks that the
//! original CST/DEL floors require no freezing, added mass or contact removal.
//! Active floor branches are rejected before commit. Full history and work
//! gates remain required for original-case qualification.

// Rust guideline compliant 2026-10-09
#[path = "idel_contact.rs"]
pub(crate) mod contact;
#[path = "idel_controls.rs"]
pub(crate) mod controls;
#[path = "idel_rigid.rs"]
pub(crate) mod rigid;
#[path = "idel_shells.rs"]
pub(crate) mod shells;
use std::collections::BTreeMap;
#[derive(Debug)]
pub(crate) struct State {
    controls: controls::Controls,
    pub(crate) shells: shells::State,
    pub(crate) contact: contact::State,
    pub(crate) plate: rigid::Plate,
    pub(crate) position: BTreeMap<usize, [f64; 3]>,
    pub(crate) velocity: BTreeMap<usize, [f64; 6]>,
    pub(crate) time: f64,
    pub(crate) previous_dt: f64,
    pub(crate) cycle: usize,
}
#[derive(Debug)]
pub(crate) struct Step {
    pub(crate) controller: controls::Admission,
    pub(crate) shells: shells::Assembly,
    pub(crate) contact: contact::Response,
    pub(crate) plate: rigid::PlateStep,
    pub(crate) position: BTreeMap<usize, [f64; 3]>,
    pub(crate) velocity: BTreeMap<usize, [f64; 6]>,
    pub(crate) acceleration: BTreeMap<usize, [f64; 6]>,
    pub(crate) dt: f64,
    /// Physical kinetic energy at the current force epoch before this drift.
    pub(crate) kinetic_energy: f64,
}
impl State {
    /// Initializes every original physical node, shell, interface and plate state.
    ///
    /// # Errors
    /// Rejects changed physical cards or invalid/inconsistent initialization.
    pub(crate) fn original() -> Result<Self, String> {
        Self::initialize(controls::Controls::original()?)
    }
    /// Initializes original physical state with the admitted CST refinement policy.
    ///
    /// # Errors
    /// Rejects changed cards, invalid physical initialization or numerical controls.
    pub(crate) fn refined() -> Result<Self, String> {
        Self::initialize(controls::Controls::refined()?)
    }
    fn initialize(controls: controls::Controls) -> Result<Self, String> {
        let shells = shells::State::original()?;
        let contact = contact::State::original()?;
        let m = &shells.model;
        let plate = rigid::Plate::new(
            m.plate.master,
            m.plate.secondary.clone(),
            m.plate.mass,
            m.plate.inertia,
        )?;
        let position = m.nodes.iter().map(|(&id, n)| (id, n.position)).collect();
        let velocity = m
            .nodes
            .iter()
            .map(|(&id, n)| {
                (
                    id,
                    [n.velocity[0], n.velocity[1], n.velocity[2], 0., 0., 0.],
                )
            })
            .collect();
        Ok(Self {
            controls,
            shells,
            contact,
            plate,
            position,
            velocity,
            time: 0.,
            previous_dt: 0.,
            cycle: 0,
        })
    }
    /// Computes a complete coupled physical step without changing committed history.
    ///
    /// Material and contact use completed-step state. Acceleration advances nodal
    /// velocity over DT12, then drifts over DT2. The controller admits only the
    /// original branch without floor activation, checking physical bounds
    /// independently of the requested refinement cap.
    ///
    /// # Errors
    /// Rejects nonpositive bounds, invalid physical forces, inertia or overflow.
    pub(crate) fn evaluate(&self, maximum_dt: f64) -> Result<Step, String> {
        if !maximum_dt.is_finite() || maximum_dt <= 0. {
            return Err("invalid IDEL maximum timestep".into());
        }
        // Original engine /DT factor is a double-precision parsed input.
        let factor = self.controls.factor;
        let shells =
            self.shells
                .evaluate(&self.position, &self.velocity, self.previous_dt, factor)?;
        let contact = self
            .contact
            .evaluate(&self.position, &self.velocity, self.previous_dt)?;
        let force: BTreeMap<_, _> = shells
            .force
            .iter()
            .map(|(&id, f)| (id, std::array::from_fn(|i| contact.force[&id][i] - f[i])))
            .collect();
        let stiffness: BTreeMap<_, _> = shells
            .stiffness
            .iter()
            .map(|(&id, k)| {
                (
                    id,
                    std::array::from_fn(|i| contact.stiffness[&id][i] + k[i]),
                )
            })
            .collect();
        let mut dt = maximum_dt
            .min(shells.minimum_dt)
            .min(factor * contact.kinematic_dt);
        if self.previous_dt > 0. {
            dt = dt.min((1.1_f32 as f64) * self.previous_dt);
        }
        // DTNODA's I7KGLO branch uses assembled shell+contact stiffness.
        // RGBODFP condenses rigid member stiffness onto its physical master
        // and clears the member entries before this scalar timestep reduction.
        let mut nodal_dt = f64::INFINITY;
        for (&id, n) in &self.shells.model.nodes {
            if self.plate.members.contains(&id) || id == self.plate.master {
                continue;
            }
            let k = stiffness[&id][0];
            if n.mass > 0. && k > 0. {
                let bound = factor * (2. * n.mass / k).sqrt();
                nodal_dt = nodal_dt.min(bound);
                dt = dt.min(bound);
            }
        }
        let center = self.position[&self.plate.master];
        let load = |id| rigid::Load {
            offset: std::array::from_fn(|i| self.position[&id][i] - center[i]),
            force: force[&id],
            stiffness: stiffness[&id],
        };
        let reduced = rigid::condense(
            load(self.plate.master),
            &self
                .plate
                .members
                .iter()
                .map(|&id| load(id))
                .collect::<Vec<_>>(),
        )?;
        if reduced.stiffness[0] > 0. {
            let bound = factor * (2. * self.plate.mass / reduced.stiffness[0]).sqrt();
            nodal_dt = nodal_dt.min(bound);
            dt = dt.min(bound);
        }
        let controller = self
            .controls
            .admit(shells.minimum_dt, nodal_dt, contact.kinematic_dt)?;
        if !dt.is_finite() || dt <= 0. || self.time + dt <= self.time {
            return Err("nonadvancing IDEL physical timestep".into());
        }
        let plate = self.plate.evaluate(
            &self.position,
            &self.velocity,
            &force,
            &stiffness,
            self.previous_dt,
            dt,
        )?;
        let mut acceleration = BTreeMap::new();
        for (&id, n) in &self.shells.model.nodes {
            let a = if let Some(a) = plate.acceleration.get(&id) {
                *a
            } else {
                if n.mass <= 0. || n.inertia <= 0. {
                    return Err("invalid original IDEL deformable inertia".into());
                }
                std::array::from_fn(|i| force[&id][i] / if i < 3 { n.mass } else { n.inertia })
            };
            acceleration.insert(id, a);
        }
        let dt12 = 0.5 * (self.previous_dt + dt);
        let velocity: BTreeMap<_, _> = self
            .velocity
            .iter()
            .map(|(&id, v)| {
                (
                    id,
                    std::array::from_fn(|i| v[i] + dt12 * acceleration[&id][i]),
                )
            })
            .collect();
        let position: BTreeMap<_, _> = self
            .position
            .iter()
            .map(|(&id, p)| (id, std::array::from_fn(|i| p[i] + dt * velocity[&id][i])))
            .collect();
        let mut kinetic_energy = 0.;
        for (&id, n) in &self.shells.model.nodes {
            if self.plate.members.contains(&id) || id == self.plate.master {
                continue;
            }
            let v: [f64; 6] = std::array::from_fn(|i| {
                self.velocity[&id][i] + 0.5 * self.previous_dt * acceleration[&id][i]
            });
            kinetic_energy += 0.5
                * (n.mass * v[..3].iter().map(|v| v * v).sum::<f64>()
                    + n.inertia * v[3..].iter().map(|v| v * v).sum::<f64>());
        }
        let id = self.plate.master;
        let v: [f64; 6] = std::array::from_fn(|i| {
            self.velocity[&id][i] + 0.5 * self.previous_dt * acceleration[&id][i]
        });
        kinetic_energy += 0.5 * self.plate.mass * v[..3].iter().map(|v| v * v).sum::<f64>();
        for (axis, moment) in plate.rotor.axes.iter().zip(plate.rotor.moments) {
            let w = axis[0] * v[3] + axis[1] * v[4] + axis[2] * v[5];
            kinetic_energy += 0.5 * moment * w * w;
        }
        if position
            .values()
            .flatten()
            .chain(velocity.values().flatten())
            .chain(acceleration.values().flatten())
            .chain([&kinetic_energy])
            .any(|v| !v.is_finite())
        {
            return Err("overflowing IDEL coupled motion".into());
        }
        Ok(Step {
            controller,
            shells,
            contact,
            plate,
            position,
            velocity,
            acceleration,
            dt,
            kinetic_energy,
        })
    }
    /// Commits a previously validated candidate coupled drift.
    pub(crate) fn commit(&mut self, step: Step) {
        self.shells.elements = step.shells.elements;
        self.contact.inactive = step.contact.inactive;
        self.plate.rotor = step.plate.rotor;
        self.position = step.position;
        self.velocity = step.velocity;
        self.time += step.dt;
        self.previous_dt = step.dt;
        self.cycle += 1;
    }
}
