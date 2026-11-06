//! Original BOXBEAM TYPE7 search, restoring forces, and nonlocal contact inertia.
//!
//! Initialization derives topology, stiffness, and constant gaps from physical
//! cards and native geometry. Captured source contacts never drive evolution.

// Rust guideline compliant 2026-10-09
use super::model;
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
}
#[derive(Debug, Clone)]
pub(crate) struct Contact {
    pub(crate) surfaces: BTreeMap<i64, Surface>,
    pub(crate) inactive: BTreeMap<i64, BTreeSet<i64>>,
}
#[derive(Debug)]
pub(crate) struct Pair {
    pub(crate) interface: i64,
    pub(crate) secondary: i64,
    pub(crate) masters: [i64; 4],
    pub(crate) response: pair::Response,
    pub(crate) coefficients: [f64; 3],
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
            surfaces.insert(
                id,
                Surface {
                    masters,
                    secondaries: group.secondary.clone(),
                    gap,
                },
            );
        }
        Ok(Self {
            surfaces,
            inactive: BTreeMap::from([(2, BTreeSet::new()), (3, BTreeSet::new())]),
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
        let mut result = Assembly {
            force: model.nodes.keys().map(|&id| (id, [0.; 3])).collect(),
            stiffness: model.nodes.keys().map(|&id| (id, 0.)).collect(),
            couplings: Vec::new(),
            pairs: Vec::new(),
            inactive: self.inactive.clone(),
            elastic_energy: 0.,
            normal_dissipation: 0.,
            kinematic_dt: 1e20,
            timestep: None,
        };
        for (&interface, surface) in &self.surfaces {
            let mut index: Vec<_> = surface
                .secondaries
                .iter()
                .filter(|id| !self.inactive[&interface].contains(id))
                .map(|&id| (id, positions[&id]))
                .collect();
            index.sort_unstable_by(|a, b| a.1[0].total_cmp(&b.1[0]).then(a.0.cmp(&b.0)));
            for &(masters, stiffness) in &surface.masters {
                let master = masters.map(|id| positions[&id]);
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
                let start = index.partition_point(|p| p.1[0] < lo[0]);
                let end = index.partition_point(|p| p.1[0] <= hi[0]);
                for &(secondary, position) in &index[start..end] {
                    if masters.contains(&secondary)
                        || (1..3).any(|i| position[i] < lo[i] || position[i] > hi[i])
                    {
                        continue;
                    }
                    let Some((response, coefficients)) = pair::evaluate_terms(pair::Input {
                        master,
                        master_velocity: masters
                            .map(|id| std::array::from_fn(|i| velocity[&id][i])),
                        secondary: position,
                        secondary_velocity: std::array::from_fn(|i| velocity[&secondary][i]),
                        secondary_mass: model.nodes[&secondary].mass,
                        pair_stiffness: stiffness,
                        gap: surface.gap,
                        dt,
                        triangle: false,
                    })?
                    else {
                        continue;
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
                    if let Some(limit) = mass.timestep {
                        result.timestep = Some(result.timestep.map_or(limit, |old| old.min(limit)));
                    }
                    for (corner, value) in mass.increments.into_iter().enumerate() {
                        if let Some(value) = value {
                            result.couplings.push(([secondary, masters[corner]], value));
                        }
                    }
                    for axis in 0..3 {
                        result
                            .force
                            .get_mut(&secondary)
                            .ok_or("missing secondary force")?[axis] +=
                            response.secondary_force[axis];
                    }
                    *result
                        .stiffness
                        .get_mut(&secondary)
                        .ok_or("missing secondary stiffness")? += response.tangent;
                    for (corner, node) in masters.into_iter().enumerate() {
                        for axis in 0..3 {
                            result.force.get_mut(&node).ok_or("missing master force")?[axis] +=
                                response.master_forces[corner][axis];
                        }
                        *result
                            .stiffness
                            .get_mut(&node)
                            .ok_or("missing master stiffness")? +=
                            response.tangent * response.weights[corner].abs();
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
                    });
                }
            }
        }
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
