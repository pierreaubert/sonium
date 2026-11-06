//! Original TYPE7 topology and native search, friction, and AMS contact terms.
//!
//! Original INACTI6 history stays zero when no pair initially penetrates.
//! Initialization verifies that condition independently on the physical mesh.
//! Per-node/per-face gaps are the processed physical half-thicknesses, fixed
//! after startup in this IGAP1 branch. No source response drives evaluation.

// Rust guideline compliant 2026-10-09
use super::model;
#[path = "ams_contact.rs"]
mod inertia;
#[expect(
    dead_code,
    reason = "Shared pair operator also serves frictionless drivers."
)]
#[path = "leak_type7_pair.rs"]
pub(crate) mod pair;
use std::collections::{BTreeMap, BTreeSet};
#[derive(Debug)]
pub(crate) struct Contact {
    pub(crate) node_ids: Vec<i64>,
    pub(crate) secondary: Vec<usize>,
    pub(crate) main: Vec<[usize; 4]>,
    pub(crate) half_gap: f64,
    pub(crate) stiffness: f64,
    mass: Vec<f64>,
}
#[derive(Debug)]
pub(crate) struct Assembly {
    pub(crate) force: Vec<[f64; 6]>,
    pub(crate) stiffness: Vec<f64>,
    pub(crate) couplings: Vec<([usize; 2], f64)>,
    pub(crate) active_pairs: usize,
    pub(crate) candidates: usize,
    pub(crate) elastic_energy: f64,
    pub(crate) normal_dissipation: f64,
    pub(crate) friction_work: f64,
    pub(crate) kinematic_dt: f64,
    pub(crate) timestep: Option<f64>,
}
impl Contact {
    /// Initializes original contact topology and verifies zero initial penetration.
    ///
    /// # Errors
    /// Rejects incomplete topology, nonpositive data, TYPE2 conflicts, short
    /// reference edges requiring neighbor removal, or initial penetration
    /// requiring an unimplemented nonzero INACTI6 startup history.
    pub(crate) fn original(model: &model::Model) -> Result<Self, String> {
        if model.nodes.len() != 786
            || model.contact_masters.len() != 322
            || model.contact_secondaries.len() != 384
        {
            return Err("incomplete original TYPE7 scope".into());
        }
        let node_ids = model.nodes.keys().copied().collect::<Vec<_>>();
        let slots = node_ids
            .iter()
            .enumerate()
            .map(|(i, id)| (*id, i))
            .collect::<BTreeMap<_, _>>();
        let mut main = Vec::with_capacity(322);
        let mut seen = BTreeSet::new();
        for id in &model.contact_masters {
            if !seen.insert(*id) {
                return Err("duplicate original TYPE7 face".into());
            }
            let q = model
                .shells
                .iter()
                .find(|q| q.id == *id)
                .ok_or("missing contact main face")?;
            let mut indices = [0; 4];
            for (i, id) in indices.iter_mut().zip(q.nodes) {
                *i = *slots.get(&id).ok_or("missing contact main node")?;
            }
            for i in 0..4 {
                let a = model.nodes[&q.nodes[i]].position;
                let b = model.nodes[&q.nodes[(i + 1) % 4]].position;
                let edge =
                    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
                if !edge.is_finite() || edge <= model.thickness {
                    return Err("TYPE7 reference edge requires additional neighbor removal".into());
                }
            }
            main.push(indices);
        }
        let mut secondary = Vec::with_capacity(384);
        for id in &model.contact_secondaries {
            if model.ties.iter().any(|t| t.secondaries.contains(id)) {
                return Err("unsupported TYPE2/contact secondary conflict".into());
            }
            secondary.push(*slots.get(id).ok_or("missing contact secondary")?);
        }
        let half_gap = 0.5 * model.thickness;
        let stiffness = model.young * model.thickness;
        let mass = node_ids
            .iter()
            .map(|id| model.nodes[id].mass)
            .collect::<Vec<_>>();
        if !half_gap.is_finite()
            || half_gap <= 0.
            || !stiffness.is_finite()
            || stiffness <= 0.
            || secondary.iter().any(|i| mass[*i] <= 0.)
        {
            return Err("invalid original TYPE7 physical properties".into());
        }
        let result = Self {
            node_ids,
            secondary,
            main,
            half_gap,
            stiffness,
            mass,
        };
        let positions = result
            .node_ids
            .iter()
            .map(|id| model.nodes[id].position)
            .collect::<Vec<_>>();
        let initial = result.evaluate(&positions, &vec![[0.; 6]; 786], 0., 3e-7, 0.7)?;
        if initial.active_pairs != 0 {
            return Err(format!(
                "original TYPE7 requires nonzero INACTI6 startup history for {} pairs",
                initial.active_pairs
            ));
        }
        Ok(result)
    }
    /// Evaluates the complete original self-contact surface from native motion.
    ///
    /// A sorted coordinate index bounds candidates before all four triangle-fan
    /// projections. INACTI6 with zero startup penetration stays identically zero.
    ///
    /// # Errors
    /// Rejects invalid nodal/control data, force failures, overflow, or a gap
    /// closure requiring unsupported secondary deletion.
    pub(crate) fn evaluate(
        &self,
        positions: &[[f64; 3]],
        velocity: &[[f64; 6]],
        dt: f64,
        target: f64,
        factor: f64,
    ) -> Result<Assembly, String> {
        if positions.len() != self.node_ids.len()
            || velocity.len() != self.node_ids.len()
            || positions
                .iter()
                .flatten()
                .chain(velocity.iter().flatten())
                .any(|v| !v.is_finite())
            || !dt.is_finite()
            || dt < 0.
            || !target.is_finite()
            || target <= 0.
            || !factor.is_finite()
            || factor <= 0.
        {
            return Err("invalid complete original TYPE7 state".into());
        }
        let mut result = Assembly {
            force: vec![[0.; 6]; self.node_ids.len()],
            stiffness: vec![0.; self.node_ids.len()],
            couplings: Vec::new(),
            active_pairs: 0,
            candidates: 0,
            elastic_energy: 0.,
            normal_dissipation: 0.,
            friction_work: 0.,
            kinematic_dt: 1e20,
            timestep: None,
        };
        let gap = 2. * self.half_gap;
        let mut index = self
            .secondary
            .iter()
            .map(|i| (*i, positions[*i]))
            .collect::<Vec<_>>();
        index.sort_unstable_by(|a, b| a.1[0].total_cmp(&b.1[0]).then(a.0.cmp(&b.0)));
        for nodes in &self.main {
            let master = nodes.map(|i| positions[i]);
            let low = std::array::from_fn::<_, 3, _>(|d| {
                master.iter().map(|p| p[d]).fold(f64::INFINITY, f64::min) - gap
            });
            let high = std::array::from_fn::<_, 3, _>(|d| {
                master
                    .iter()
                    .map(|p| p[d])
                    .fold(f64::NEG_INFINITY, f64::max)
                    + gap
            });
            let first = index.partition_point(|p| p.1[0] < low[0]);
            let last = index.partition_point(|p| p.1[0] <= high[0]);
            for &(secondary, position) in &index[first..last] {
                if nodes.contains(&secondary)
                    || (1..3).any(|d| position[d] < low[d] || position[d] > high[d])
                {
                    continue;
                }
                result.candidates += 1;
                let Some((response, coefficients, friction_work)) = pair::evaluate_friction_terms(
                    pair::Input {
                        master,
                        master_velocity: nodes.map(|i| std::array::from_fn(|d| velocity[i][d])),
                        secondary: position,
                        secondary_velocity: std::array::from_fn(|d| velocity[secondary][d]),
                        secondary_mass: self.mass[secondary],
                        pair_stiffness: self.stiffness,
                        gap,
                        dt,
                        triangle: false,
                    },
                    0.2,
                    1.,
                )?
                else {
                    continue;
                };
                if response.deactivate_secondary {
                    return Err("original TYPE7 reaches unsupported secondary deletion".into());
                }
                let terms = inertia::update(
                    inertia::Contact {
                        selected: 1,
                        tangent: response.tangent,
                        elastic: coefficients[0],
                        damping: coefficients[1],
                        friction: coefficients[2],
                        weights: response.weights,
                    },
                    inertia::Controls {
                        target,
                        factor,
                        interface_target: 0.,
                        interface_factor: 0.,
                        override_target: 0.,
                    },
                )?;
                for (i, value) in terms.increments.into_iter().enumerate() {
                    if let Some(value) = value {
                        result.couplings.push(([secondary, nodes[i]], value));
                    }
                }
                if let Some(limit) = terms.timestep {
                    result.timestep = Some(result.timestep.map_or(limit, |old| old.min(limit)));
                }
                for d in 0..3 {
                    result.force[secondary][d] += response.secondary_force[d];
                    for i in 0..4 {
                        result.force[nodes[i]][d] += response.master_forces[i][d];
                    }
                }
                result.stiffness[secondary] += response.tangent;
                for i in 0..4 {
                    result.stiffness[nodes[i]] += response.tangent * response.weights[i];
                }
                result.active_pairs += 1;
                result.elastic_energy += response.elastic_energy;
                result.normal_dissipation += response.normal_dissipation;
                result.friction_work += friction_work;
                result.kinematic_dt = result.kinematic_dt.min(response.kinematic_dt);
            }
        }
        if result
            .force
            .iter()
            .flatten()
            .chain(&result.stiffness)
            .chain(
                [
                    result.elastic_energy,
                    result.normal_dissipation,
                    result.friction_work,
                    result.kinematic_dt,
                ]
                .iter(),
            )
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite original TYPE7 assembly".into());
        }
        Ok(result)
    }
}
