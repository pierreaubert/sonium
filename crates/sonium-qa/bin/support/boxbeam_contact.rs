//! Original BOXBEAM TYPE7 search, restoring forces, and nonlocal contact inertia.
//!
//! Initialization derives topology, stiffness, and constant gaps from physical
//! cards and native geometry. Captured source contacts never drive evolution.

// Rust guideline compliant 2026-10-09
use super::model;
use rayon::prelude::*;
#[path = "ams_contact.rs"]
mod inertia;
#[expect(
    dead_code,
    reason = "Other drivers use the shared force-only entry point."
)]
#[path = "leak_type7_pair.rs"]
pub(crate) mod pair;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub(crate) struct Surface {
    pub(crate) masters: Vec<([i64; 4], f64)>,
    pub(crate) secondaries: BTreeSet<i64>,
    pub(crate) gap: f64,
    // Sorted-ID slot caches aligned with masters/secondaries order.
    master_slots: Vec<[usize; 4]>,
    secondary_slots: Vec<(i64, usize)>,
}
#[derive(Debug, Clone)]
pub(crate) struct Contact {
    pub(crate) surfaces: BTreeMap<i64, Surface>,
    pub(crate) inactive: BTreeMap<i64, BTreeSet<i64>>,
    node_ids: Vec<i64>,
    pool: Option<std::sync::Arc<rayon::ThreadPool>>,
}
#[derive(Debug)]
pub(crate) struct Pair {
    pub(crate) interface: i64,
    pub(crate) secondary: i64,
    pub(crate) masters: [i64; 4],
    pub(crate) response: pair::Response,
    pub(crate) coefficients: [f64; 3],
    /// Owning-surface pair stiffness, copied at evaluation.
    #[allow(
        dead_code,
        reason = "Only the contact-work audit drivers consume pair stiffness."
    )]
    pub(crate) stiffness: f64,
}
#[derive(Debug)]
pub(crate) struct Assembly {
    pub(crate) force: BTreeMap<i64, [f64; 3]>,
    pub(crate) stiffness: BTreeMap<i64, f64>,
    pub(crate) couplings: Vec<([i64; 2], f64)>,
    pub(crate) pairs: Vec<Pair>,
    pub(crate) inactive: BTreeMap<i64, BTreeSet<i64>>,
    pub(crate) elastic_energy: f64,
    pub(crate) normal_dissipation: f64,
    pub(crate) kinematic_dt: f64,
    pub(crate) timestep: Option<f64>,
}

impl Contact {
    /// Resolves both original groups and native I7STI3 constant-gap defaults.
    ///
    /// Original IGSTI zero uses E times physical shell thickness and unit
    /// secondary stiffness. The automatic self-contact gap is the sequential
    /// mean master thickness, limited by half the smallest master edge.
    /// Original INACTI zero retains the five startup impactor penetrations.
    ///
    /// # Errors
    /// Rejects changed group coverage, unsupported cards, or invalid geometry.
    pub(crate) fn from_model(model: &model::Model) -> Result<Self, String> {
        if model.interfaces.keys().copied().collect::<Vec<_>>() != [2, 3] {
            return Err("original BOXBEAM contact groups required".into());
        }
        let mut surfaces = BTreeMap::new();
        for (&id, group) in &model.interfaces {
            let values: Vec<Vec<f64>> = group
                .card
                .fields
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|s| {
                            s.parse()
                                .map_err(|_| "invalid BOXBEAM contact card".to_string())
                        })
                        .collect()
                })
                .collect::<Result<_, _>>()?;
            let head = if id == 2 {
                vec![5., 1., 0., 0., 0., 0., 0., 0.]
            } else {
                vec![15., 4., 0., 0., 0., 0., 0., 0.]
            };
            let line = if id == 2 {
                vec![1., 0., 0., 0., 0.]
            } else {
                vec![0., 0., 1., 0., 0.]
            };
            if values
                != [
                    head,
                    vec![0., 0.],
                    vec![0., 0.],
                    line,
                    vec![0., 0., 0., 0., 0.],
                    vec![0., 0., 0., 0.],
                ]
                || (group.masters.len(), group.secondary.len())
                    != if id == 2 { (868, 945) } else { (1, 975) }
            {
                return Err(format!(
                    "unsupported original BOXBEAM contact controls:{id}:{values:?}"
                ));
            }
            let mut masters = Vec::new();
            let mut thickness = 0.;
            let mut edge_squared = 1e30_f64; // I4GMX3 starts from source EP30.
            for eid in &group.masters {
                let quad = model
                    .quads
                    .get(eid)
                    .ok_or("missing BOXBEAM contact shell")?;
                let stiffness = quad.geometry.thickness * model.material.young;
                if !stiffness.is_finite() || stiffness <= 0. || quad.geometry.thickness <= 0. {
                    return Err("invalid BOXBEAM contact shell stiffness".into());
                }
                thickness += quad.geometry.thickness;
                for corner in 0..4 {
                    let a = model
                        .nodes
                        .get(&quad.nodes[corner])
                        .ok_or("missing contact master node")?
                        .position;
                    let b = model
                        .nodes
                        .get(&quad.nodes[(corner + 1) % 4])
                        .ok_or("missing contact master node")?
                        .position;
                    let squared =
                        (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2);
                    if !squared.is_finite() || squared <= 0. {
                        return Err("invalid BOXBEAM master edge".into());
                    }
                    edge_squared = edge_squared.min(squared);
                }
                masters.push((quad.nodes, stiffness));
            }
            let gap = if id == 2 {
                (thickness / masters.len() as f64).min(0.5 * edge_squared.sqrt())
            } else {
                1.
            };
            if !gap.is_finite()
                || gap <= 0.
                || group.secondary.iter().any(|n| !model.nodes.contains_key(n))
            {
                return Err("invalid BOXBEAM contact gap or secondary node".into());
            }
            let node_ids: Vec<i64> = model.nodes.keys().copied().collect();
            let slot = |node: i64| {
                node_ids
                    .binary_search(&node)
                    .map_err(|_| "missing contact master node".to_string())
            };
            let mut master_slots = Vec::with_capacity(masters.len());
            for (nodes, _) in &masters {
                let mut slots = [0usize; 4];
                for (entry, node) in slots.iter_mut().zip(nodes) {
                    *entry = slot(*node)?;
                }
                master_slots.push(slots);
            }
            let mut secondary_slots = Vec::with_capacity(group.secondary.len());
            for &node in &group.secondary {
                secondary_slots.push((node, slot(node)?));
            }
            surfaces.insert(
                id,
                Surface {
                    masters,
                    secondaries: group.secondary.clone(),
                    gap,
                    master_slots,
                    secondary_slots,
                },
            );
        }
        let threads = std::env::var("MINIQA_BOXBEAM_THREADS").map_or(Ok(4usize), |value| {
            value
                .parse::<usize>()
                .map_err(|_| "invalid BOXBEAM worker count")
        })?;
        if !(1..=8).contains(&threads) {
            return Err("BOXBEAM worker count must be between 1 and 8".into());
        }
        let pool = if threads > 1 {
            Some(std::sync::Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .map_err(|e| e.to_string())?,
            ))
        } else {
            None
        };
        Ok(Self {
            surfaces,
            inactive: BTreeMap::from([(2, BTreeSet::new()), (3, BTreeSet::new())]),
            node_ids: model.nodes.keys().copied().collect(),
            pool,
        })
    }

    /// Evaluates both original contact groups without committing any history.
    ///
    /// A sorted coordinate index bounds the search; all four triangle-fan
    /// distances determine final admission. Face-owned nodes are excluded.
    /// Force, stiffness, and nonlocal inertia are computed from native states.
    /// The caller commits secondary deactivation only with the full time step.
    ///
    /// # Errors
    /// Rejects incomplete/nonfinite states, invalid controls, or overflow.
    pub(crate) fn evaluate(
        &self,
        model: &model::Model,
        positions: &BTreeMap<i64, [f64; 3]>,
        velocity: &BTreeMap<i64, [f64; 6]>,
        dt: f64,
        target: f64,
        factor: f64,
    ) -> Result<Assembly, String> {
        if positions.keys().ne(model.nodes.keys())
            || velocity.keys().ne(model.nodes.keys())
            || positions
                .values()
                .flatten()
                .chain(velocity.values().flatten())
                .any(|v| !v.is_finite())
            || !dt.is_finite()
            || dt < 0.
            || !target.is_finite()
            || target <= 0.
            || !factor.is_finite()
            || factor <= 0.
            || model
                .nodes
                .values()
                .any(|n| !n.mass.is_finite() || n.mass <= 0.)
        {
            return Err("invalid BOXBEAM contact assembly state".into());
        }
        // Flat slot arrays share the validated ascending node order; pair
        // visitation and every force/stiffness accumulation keep map order.
        let position: Vec<[f64; 3]> = positions.values().copied().collect();
        let velocity3: Vec<[f64; 3]> = velocity
            .values()
            .map(|v| std::array::from_fn(|i| v[i]))
            .collect();
        let masses: Vec<f64> = model.nodes.values().map(|n| n.mass).collect();
        let mut force = vec![[0.; 3]; self.node_ids.len()];
        let mut stiffness_flat = vec![0.; self.node_ids.len()];
        let mut result = Assembly {
            force: BTreeMap::new(),
            stiffness: BTreeMap::new(),
            couplings: Vec::new(),
            pairs: Vec::new(),
            inactive: self.inactive.clone(),
            elastic_energy: 0.,
            normal_dissipation: 0.,
            kinematic_dt: 1e20,
            timestep: None,
        };
        for (&interface, surface) in &self.surfaces {
            let mut inactive_flags = vec![false; self.node_ids.len()];
            for &id in &self.inactive[&interface] {
                if let Ok(slot) = self.node_ids.binary_search(&id) {
                    inactive_flags[slot] = true;
                }
            }
            let mut index: Vec<_> = surface
                .secondary_slots
                .iter()
                .filter(|&&(_, slot)| !inactive_flags[slot])
                .map(|&(id, slot)| (id, slot, position[slot]))
                .collect();
            index.sort_unstable_by(|a, b| a.2[0].total_cmp(&b.2[0]).then(a.0.cmp(&b.0)));
            // Candidate enumeration stays serial in face/index order. Pair
            // and inertia evaluation are pair-local, so indexed parallel
            // evaluation plus the serial merge below keep every accumulation.
            let mut jobs: Vec<(usize, i64, usize, [f64; 3])> = Vec::new();
            for face in 0..surface.masters.len() {
                let master_slots = surface.master_slots[face];
                let master = master_slots.map(|s| position[s]);
                let lo: [f64; 3] = std::array::from_fn(|i| {
                    master.iter().map(|p| p[i]).fold(f64::INFINITY, f64::min) - surface.gap
                });
                let hi: [f64; 3] = std::array::from_fn(|i| {
                    master
                        .iter()
                        .map(|p| p[i])
                        .fold(f64::NEG_INFINITY, f64::max)
                        + surface.gap
                });
                let start = index.partition_point(|p| p.2[0] < lo[0]);
                let end = index.partition_point(|p| p.2[0] <= hi[0]);
                for &(secondary, secondary_slot, candidate_position) in &index[start..end] {
                    if master_slots.contains(&secondary_slot)
                        || (1..3)
                            .any(|i| candidate_position[i] < lo[i] || candidate_position[i] > hi[i])
                    {
                        continue;
                    }
                    jobs.push((face, secondary, secondary_slot, candidate_position));
                }
            }
            let evaluate_job = |job: &(usize, i64, usize, [f64; 3])| {
                let &(face, _, secondary_slot, candidate_position) = job;
                let master_slots = surface.master_slots[face];
                let master = master_slots.map(|s| position[s]);
                let stiffness = surface.masters[face].1;
                let Some((response, coefficients)) = pair::evaluate_terms(pair::Input {
                    master,
                    master_velocity: master_slots.map(|s| velocity3[s]),
                    secondary: candidate_position,
                    secondary_velocity: velocity3[secondary_slot],
                    secondary_mass: masses[secondary_slot],
                    pair_stiffness: stiffness,
                    gap: surface.gap,
                    dt,
                    triangle: false,
                })?
                else {
                    return Ok(None);
                };
                // Original /AMS without a group selects every physical node.
                // I7SMS2 uses only the sign of the summed native-node tags.
                let mass = inertia::update(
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
                Ok(Some((response, coefficients, mass)))
            };
            let evaluated: Vec<Result<_, String>> = if let Some(pool) = &self.pool {
                if jobs.len() >= 32 {
                    pool.install(|| jobs.par_iter().map(evaluate_job).collect())
                } else {
                    jobs.iter().map(evaluate_job).collect()
                }
            } else {
                jobs.iter().map(evaluate_job).collect()
            };
            for ((face, secondary, secondary_slot, _), evaluated) in jobs.into_iter().zip(evaluated)
            {
                let Some((response, coefficients, mass)) = evaluated? else {
                    continue;
                };
                let (masters, stiffness) = surface.masters[face];
                let master_slots = surface.master_slots[face];
                {
                    if let Some(limit) = mass.timestep {
                        result.timestep = Some(result.timestep.map_or(limit, |old| old.min(limit)));
                    }
                    for (corner, value) in mass.increments.into_iter().enumerate() {
                        if let Some(value) = value {
                            result.couplings.push(([secondary, masters[corner]], value));
                        }
                    }
                    for axis in 0..3 {
                        force[secondary_slot][axis] += response.secondary_force[axis];
                    }
                    stiffness_flat[secondary_slot] += response.tangent;
                    for (corner, slot) in master_slots.into_iter().enumerate() {
                        for axis in 0..3 {
                            force[slot][axis] += response.master_forces[corner][axis];
                        }
                        stiffness_flat[slot] += response.tangent * response.weights[corner].abs();
                    }
                    if response.deactivate_secondary {
                        result
                            .inactive
                            .get_mut(&interface)
                            .ok_or("missing contact history")?
                            .insert(secondary);
                    }
                    result.elastic_energy += response.elastic_energy;
                    result.normal_dissipation += response.normal_dissipation;
                    result.kinematic_dt = result.kinematic_dt.min(response.kinematic_dt);
                    result.pairs.push(Pair {
                        interface,
                        secondary,
                        masters,
                        response,
                        coefficients,
                        stiffness,
                    });
                }
            }
        }
        result.force = self.node_ids.iter().copied().zip(force).collect();
        result.stiffness = self.node_ids.iter().copied().zip(stiffness_flat).collect();
        if result
            .force
            .values()
            .flatten()
            .chain(result.stiffness.values())
            .chain(result.couplings.iter().map(|(_, v)| v))
            .chain(
                [
                    result.elastic_energy,
                    result.normal_dissipation,
                    result.kinematic_dt,
                ]
                .iter(),
            )
            .any(|v| !v.is_finite())
        {
            return Err("overflow in BOXBEAM contact assembly".into());
        }
        Ok(result)
    }
}
