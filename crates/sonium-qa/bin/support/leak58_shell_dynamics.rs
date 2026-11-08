//! Original LAW58 mesh shell mechanics with independently integrated nodal motion.
//!
//! External pressure is supplied at the current force epoch. Optional original
//! TYPE7/TYPE11 forces and fixed-plane projection are internal.
//! No full LEAK qualification is implied by a shell-only diagnostic.

// Rust guideline compliant 2026-10-09
#[path = "leak58_shell_assembly.rs"]
pub(crate) mod assembly;
#[path = "leak_nodal_motion.rs"]
pub(crate) mod nodal;
#[path = "leak_type11_assembly.rs"]
pub(crate) mod type11;
#[path = "leak_type7_assembly.rs"]
pub(crate) mod type7;
#[path = "leak_plane_wall.rs"]
pub(crate) mod wall;

#[path = "leak_contact_gather.rs"]
mod contact_gather;

use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub(crate) struct Node {
    pub(crate) parameters: nodal::Parameters,
    pub(crate) state: nodal::State,
}
#[derive(Debug, Clone)]
pub(crate) struct Dynamics {
    pub(crate) nodes: BTreeMap<i64, Node>,
    shells: assembly::ShellAssembly,
    pub(crate) shell_loads: assembly::Response,
    pub(crate) time: f64,
    pub(crate) previous_dt: f64,
    pub(crate) initial_shell_energy: f64,
    pub(crate) wall: Option<wall::PlaneWall>,
    pub(crate) wall_impulse: [f64; 3],
    pub(crate) wall_reported_work: f64,
    pub(crate) wall_kinetic_loss: f64,
    pub(crate) edge_contact: Option<type11::Contact>,
    pub(crate) edge_loads: Option<type11::Response>,
    pub(crate) face_contact: Option<type7::Contact>,
    pub(crate) face_loads: Option<type7::Response>,
}
#[derive(Debug)]
pub(crate) struct Response {
    /// Constrained acceleration/reaction at the force epoch preceding this drift.
    pub(crate) nodes: BTreeMap<i64, nodal::Response>,
    pub(crate) velocity_dt: f64,
}
fn motion(nodes: &BTreeMap<i64, Node>) -> BTreeMap<i64, assembly::Motion> {
    nodes
        .iter()
        .map(|(&id, n)| {
            (
                id,
                assembly::Motion {
                    position: n.state.position,
                    velocity: n.state.velocity,
                    angular: n.state.angular,
                },
            )
        })
        .collect()
}
impl Dynamics {
    /// Enables passive shell work diagnostics without changing physical histories.
    pub(crate) fn enable_shell_work_audit(&mut self) {
        self.shells.enable_work_audit();
    }
    /// Initializes all original nodes, shell histories, and the zero-time force epoch.
    ///
    /// # Errors
    /// Rejects invalid original initialization or an invalid shell startup reset.
    pub(crate) fn new(initial: &assembly::initial::InitialState) -> Result<Self, String> {
        let nodes: BTreeMap<_, _> = initial
            .nodes
            .iter()
            .map(|(&id, n)| {
                (
                    id,
                    Node {
                        parameters: nodal::Parameters {
                            mass: n.mass,
                            inertia: n.inertia,
                            translation_fixed: n.translation_fixed,
                        },
                        state: nodal::State {
                            position: n.folded,
                            displacement: [0.; 3],
                            velocity: [0.; 3],
                            angular: [0.; 3],
                        },
                    },
                )
            })
            .collect();
        let mut shells = assembly::ShellAssembly::new(initial)?;
        let initial_shell_energy = shells.initial_energy;
        let shell_loads = shells.advance(&motion(&nodes), 0., 0., 0.)?;
        Ok(Self {
            nodes,
            shells,
            shell_loads,
            time: 0.,
            previous_dt: 0.,
            initial_shell_energy,
            wall: None,
            wall_impulse: [0.; 3],
            wall_reported_work: 0.,
            wall_kinetic_loss: 0.,
            edge_contact: None,
            edge_loads: None,
            face_contact: None,
            face_loads: None,
        })
    }

    /// Admits the original wall candidates, excluding all fixed support nodes.
    ///
    /// # Errors
    /// Rejects unsupported wall cards, unknown candidates, or fixed-node conflicts.
    pub(crate) fn enable_original_wall(
        &mut self,
        deck: &sonium_qa::rad_parse::RadDeck,
    ) -> Result<(), String> {
        let wall = wall::PlaneWall::from_deck(deck)?;
        if wall.candidates.iter().any(|id| {
            self.nodes
                .get(id)
                .is_none_or(|n| n.parameters.translation_fixed)
        }) {
            return Err("invalid original wall candidates or fixed-node conflict".into());
        }
        self.wall = Some(wall);
        Ok(())
    }

    /// Initializes the original TYPE11 force epoch and independent edge history.
    ///
    /// # Errors
    /// Rejects invalid edge controls or unexpected original initial impacts.
    pub(crate) fn enable_original_edges(
        &mut self,
        deck: &sonium_qa::rad_parse::RadDeck,
        initial: &assembly::initial::InitialState,
    ) -> Result<(), String> {
        let mut contact = type11::Contact::from_deck(deck, initial)?;
        let loads = contact.evaluate(&self.nodes, self.previous_dt)?;
        self.edge_contact = Some(contact);
        self.edge_loads = Some(loads);
        Ok(())
    }

    /// Initializes the original TYPE7 quad/triangle contact force epoch.
    ///
    /// # Errors
    /// Rejects changed contact controls or unexpected native initial impacts.
    pub(crate) fn enable_original_faces(
        &mut self,
        deck: &sonium_qa::rad_parse::RadDeck,
        initial: &assembly::initial::InitialState,
    ) -> Result<(), String> {
        let mut contact = type7::Contact::from_deck(deck, initial)?;
        let loads = contact.evaluate(&self.nodes, self.previous_dt)?;
        self.face_contact = Some(contact);
        self.face_loads = Some(loads);
        Ok(())
    }

    /// Returns shell, contact-approach, and combined nodal stability limits.
    pub(crate) fn timestep_limit(&self) -> f64 {
        let mut limit = self.shell_loads.minimum_dt;
        if let Some(edges) = &self.edge_loads {
            limit = limit.min(edges.kinematic_dt);
        }
        if let Some(faces) = &self.face_loads {
            limit = limit.min(faces.kinematic_dt);
        }
        if self.edge_loads.is_some() || self.face_loads.is_some() {
            // DTNODA: DTFAC1(11)*sqrt(2*m/STIFN), with original .9 factor.
            for (&id, node) in &self.nodes {
                let shell = self.shell_loads.nodes[&id];
                let stiffness = self.contact_sum(id, shell.translation_stiffness, 3);
                // DTNODA considers every positive-mass node, including BCS nodes.
                // Kinematic constraints are applied separately during acceleration.
                if stiffness > 0. {
                    limit = limit
                        .min((0.9_f32 as f64) * (2. * node.parameters.mass / stiffness).sqrt());
                }
                if shell.rotation_stiffness > 0. {
                    limit = limit.min(
                        (0.9_f32 as f64)
                            * (2. * node.parameters.inertia / shell.rotation_stiffness).sqrt(),
                    );
                }
            }
        }
        limit
    }

    /// Returns assembled translation and rotation stiffnesses for one physical node.
    pub(crate) fn nodal_stiffness(&self, id: i64) -> Option<[f64; 2]> {
        let shell = self.shell_loads.nodes.get(&id)?;
        Some([
            self.contact_sum(id, shell.translation_stiffness, 3),
            shell.rotation_stiffness,
        ])
    }

    fn contact_sum(&self, id: i64, seed: f64, component: usize) -> f64 {
        let edges = self
            .edge_loads
            .as_ref()
            .into_iter()
            .flat_map(|loads| loads.contributions.get(&id).into_iter().flatten());
        let faces = self
            .face_loads
            .as_ref()
            .into_iter()
            .flat_map(|loads| loads.contributions.get(&id).into_iter().flatten());
        contact_gather::sum(seed, edges.chain(faces), component)
    }

    /// Adds individually sorted original contact slots to a gathered mechanical load.
    pub(crate) fn contact_force(&self, id: i64, base: [f64; 6]) -> [f64; 6] {
        // Fetch both contribution slots once; per-axis sorted sums are unchanged.
        let edges = self
            .edge_loads
            .as_ref()
            .and_then(|loads| loads.contributions.get(&id));
        let faces = self
            .face_loads
            .as_ref()
            .and_then(|loads| loads.contributions.get(&id));
        std::array::from_fn(|axis| {
            if axis < 3 {
                contact_gather::sum(
                    base[axis],
                    edges
                        .into_iter()
                        .flatten()
                        .chain(faces.into_iter().flatten()),
                    axis,
                )
            } else {
                base[axis]
            }
        })
    }

    /// Previews constrained nodal updates without changing any mechanical state.
    ///
    /// ECRIT observes globals after wall/BC projection and before the kick.
    /// The preview shares the actual nodal update used by the mechanical step.
    ///
    /// # Errors
    /// Rejects incomplete loads, invalid intervals, or failing nodal projections.
    pub(crate) fn nodal_epoch(
        &self,
        external: &BTreeMap<i64, [f64; 6]>,
        dt: f64,
    ) -> Result<BTreeMap<i64, nodal::Response>, String> {
        self.nodal_epoch_mode(external, dt, false)
    }

    /// Previews already gathered pressure-minus-shell loads and adds contact.
    ///
    /// # Errors
    /// Rejects incomplete loads, invalid intervals, or failing nodal projections.
    pub(crate) fn nodal_epoch_total(
        &self,
        loads: &BTreeMap<i64, [f64; 6]>,
        dt: f64,
    ) -> Result<BTreeMap<i64, nodal::Response>, String> {
        self.nodal_epoch_mode(loads, dt, true)
    }

    fn nodal_epoch_mode(
        &self,
        external: &BTreeMap<i64, [f64; 6]>,
        dt: f64,
        gathered: bool,
    ) -> Result<BTreeMap<i64, nodal::Response>, String> {
        if external.keys().ne(self.nodes.keys()) || !dt.is_finite() || dt <= 0. {
            return Err("invalid nodal observation loads/interval".into());
        }
        let mut responses = BTreeMap::new();
        // Key equality was checked above, so zipped iteration pairs each
        // node with its own external load in the same ascending order.
        for ((&id, n), (_, &load)) in self.nodes.iter().zip(external.iter()) {
            let base = std::array::from_fn(|axis| {
                if gathered {
                    load[axis]
                } else {
                    load[axis] - self.shell_loads.nodes[&id].force[axis]
                }
            });
            let force = self.contact_force(id, base);
            let wall = self.wall.as_ref().filter(|w| w.candidates.contains(&id));
            let r = n.state.advance_with_wall(
                n.parameters,
                nodal::Step {
                    force,
                    previous_dt: self.previous_dt,
                    dt,
                },
                wall,
            )?;
            responses.insert(id, r);
        }
        Ok(responses)
    }

    /// Kicks and drifts every node, then computes the following shell force epoch.
    ///
    /// Loads include every node, including fixed supports. The supplied interval
    /// must respect the current shell timestep limit; contact and other limits
    /// can further restrict it at the caller. A failing node or shell leaves all
    /// positions, velocities, material histories, work and time unchanged.
    ///
    /// # Errors
    /// Rejects invalid/incomplete loads, excessive timesteps or failing mechanical updates.
    pub(crate) fn advance(
        &mut self,
        external: &BTreeMap<i64, [f64; 6]>,
        dt: f64,
    ) -> Result<Response, String> {
        self.advance_mode(external, dt, false)
    }

    /// Advances gathered pressure-minus-shell loads with the original contact forces.
    ///
    /// # Errors
    /// Rejects invalid loads or timesteps and preserves state on update failure.
    pub(crate) fn advance_total(
        &mut self,
        loads: &BTreeMap<i64, [f64; 6]>,
        dt: f64,
    ) -> Result<Response, String> {
        self.advance_mode(loads, dt, true)
    }

    fn advance_mode(
        &mut self,
        external: &BTreeMap<i64, [f64; 6]>,
        dt: f64,
        gathered: bool,
    ) -> Result<Response, String> {
        if external.keys().ne(self.nodes.keys())
            || !dt.is_finite()
            || dt <= 0.
            || dt > self.timestep_limit()
        {
            return Err("invalid original shell dynamics loads/timestep".into());
        }
        let next_time = self.time + dt;
        if !next_time.is_finite() || next_time <= self.time {
            return Err("invalid shell dynamics time increment".into());
        }
        let responses = self.nodal_epoch_mode(external, dt, gathered)?;
        let mut pending = self.nodes.clone();
        for (&id, response) in &responses {
            pending.get_mut(&id).ok_or("missing pending node")?.state = response.state;
        }
        let mut shells = self.shells.clone();
        let shell_loads = shells.advance(&motion(&pending), dt, next_time, 0.)?;
        let mut edge_contact = self.edge_contact.clone();
        let edge_loads = match &mut edge_contact {
            Some(contact) => Some(contact.evaluate(&pending, dt)?),
            None => None,
        };
        let mut face_contact = self.face_contact.clone();
        let face_loads = match &mut face_contact {
            Some(contact) => Some(contact.evaluate(&pending, dt)?),
            None => None,
        };
        let velocity_dt = 0.5 * (self.previous_dt + dt);
        let mut wall_impulse = self.wall_impulse;
        let mut wall_reported_work = self.wall_reported_work;
        let mut wall_kinetic_loss = self.wall_kinetic_loss;
        for r in responses.values() {
            for (total, value) in wall_impulse.iter_mut().zip(r.wall.node_impulse) {
                *total += value;
            }
            wall_reported_work += r.wall.reported_work;
            wall_kinetic_loss += r.wall.kinetic_loss;
        }
        if wall_impulse.iter().any(|v| !v.is_finite())
            || !wall_reported_work.is_finite()
            || !wall_kinetic_loss.is_finite()
        {
            return Err("overflowing wall impulse/work history".into());
        }
        self.nodes = pending;
        self.shells = shells;
        self.shell_loads = shell_loads;
        self.time = next_time;
        self.previous_dt = dt;
        self.wall_impulse = wall_impulse;
        self.wall_reported_work = wall_reported_work;
        self.wall_kinetic_loss = wall_kinetic_loss;
        self.edge_contact = edge_contact;
        self.edge_loads = edge_loads;
        self.face_contact = face_contact;
        self.face_loads = face_loads;
        Ok(Response {
            nodes: responses,
            velocity_dt,
        })
    }
}
