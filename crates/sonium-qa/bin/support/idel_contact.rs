//! Original IDEL interface topology, physical penalty stiffness and frictional search.
//!
//! Builds both interfaces from pinned cards. INACTI1 removes initially
//! penetrating secondary nodes; later near-closure removals are candidate state.
//! Numerical CST/DEL controls and active shell deletion remain driver duties.

// Rust guideline compliant 2026-10-09
#[path = "idel_model.rs"]
pub(crate) mod model;
#[path = "leak_type7_pair.rs"]
pub(crate) mod pair;
use sonium_fem::physics::solid::nonlinear_solid::HexExplicitGeom;
use std::collections::{BTreeMap, BTreeSet};
type Vector = [f64; 3];
#[derive(Debug)]
pub(crate) struct Face {
    pub(crate) id: usize,
    pub(crate) nodes: [usize; 4],
    pub(crate) stiffness: f64,
    pub(crate) triangle: bool,
}
#[derive(Debug)]
pub(crate) struct Interface {
    pub(crate) id: usize,
    pub(crate) faces: Vec<Face>,
    pub(crate) secondaries: BTreeSet<usize>,
}
#[derive(Debug)]
pub(crate) struct State {
    pub(crate) model: model::Model,
    pub(crate) interfaces: Vec<Interface>,
    pub(crate) inactive: BTreeSet<(usize, usize)>,
}
#[derive(Debug)]
pub(crate) struct Response {
    pub(crate) force: BTreeMap<usize, [f64; 6]>,
    pub(crate) stiffness: BTreeMap<usize, [f64; 2]>,
    pub(crate) inactive: BTreeSet<(usize, usize)>,
    pub(crate) pairs: BTreeSet<(usize, usize, usize)>,
    pub(crate) elastic_energy: f64,
    pub(crate) normal_dissipation: f64,
    pub(crate) friction_work: f64,
    pub(crate) kinematic_dt: f64,
    pub(crate) interface_force: [[f64; 6]; 2],
}
fn sub(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] - b[i])
}
fn cross(a: Vector, b: Vector) -> Vector {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
impl State {
    /// Initializes both original interface surfaces, groups and penalty coefficients.
    ///
    /// Rigid-solid faces use STFAC*AREA²*BULK/VOLUME; shell faces use E*t.
    /// Solid face orientation follows INELTS's outward-normal correction.
    ///
    /// # Errors
    /// Rejects changed original decks, invalid face ownership/geometry or coverage.
    pub(crate) fn original() -> Result<Self, String> {
        let model = model::Model::original()?;
        let mut cards = BTreeMap::<&str, Vec<&str>>::new();
        let mut active = "";
        for l in model::STARTER.lines().map(str::trim) {
            if l.is_empty() || l.starts_with(['#', '$']) {
                continue;
            }
            if l.starts_with('/') {
                active = l;
                cards.entry(l).or_default();
            } else {
                cards.get_mut(active).ok_or("missing IDEL card")?.push(l);
            }
        }
        let mut interfaces = Vec::new();
        for interface in 1..=2 {
            let rows = cards
                .get(format!("/SURF/SEG/{interface}").as_str())
                .ok_or("missing IDEL main surface")?;
            let mut faces = Vec::new();
            for row in rows.iter().skip(1) {
                let f = row
                    .split_whitespace()
                    .map(|v| v.parse::<usize>().map_err(|e| e.to_string()))
                    .collect::<Result<Vec<_>, _>>()?;
                if f.len() != 5 {
                    return Err("invalid IDEL interface face".into());
                }
                let mut nodes = [f[1], f[2], f[3], f[4]];
                let stiffness = if interface == 1 {
                    let owners = model
                        .bricks
                        .iter()
                        .filter(|b| nodes.iter().all(|id| b.nodes.contains(id)))
                        .collect::<Vec<_>>();
                    if owners.len() != 1 {
                        return Err("IDEL contact solid face has ambiguous ownership".into());
                    }
                    let b = owners[0];
                    let corners = b.nodes.map(|id| model.nodes[&id].position);
                    let volume = HexExplicitGeom::new(corners)
                        .map_err(|e| e.to_string())?
                        .volume;
                    let p = nodes.map(|id| model.nodes[&id].position);
                    let normal = cross(sub(p[2], p[0]), sub(p[3], p[1]));
                    let area = 0.5 * dot(normal, normal).sqrt().max(1e-20);
                    let center =
                        std::array::from_fn(|i| corners.iter().map(|p| p[i]).sum::<f64>() * 0.125);
                    let face_center = std::array::from_fn(|i| p.iter().map(|p| 0.25 * p[i]).sum());
                    if dot(normal, sub(center, face_center)) >= 0. {
                        nodes.reverse();
                    }
                    // Original plate LAW1 E1000,nu0.34; fill fraction1,STFAC0.01.
                    0.01 * area * area * (1000. / (3. * (1. - 2. * 0.34))) / volume
                } else {
                    let owned = model
                        .quads
                        .iter()
                        .any(|q| q.nodes.iter().all(|id| nodes.contains(id)))
                        || model
                            .triangles
                            .iter()
                            .any(|t| t.nodes.iter().all(|id| nodes.contains(id)));
                    if !owned {
                        return Err("IDEL contact shell face has no physical owner".into());
                    }
                    10. * 3.
                };
                faces.push(Face {
                    id: f[0],
                    nodes,
                    stiffness,
                    triangle: nodes[2] == nodes[3],
                });
            }
            let group = interface + 1;
            let secondaries = cards
                .get(format!("/GRNOD/NODE/{group}").as_str())
                .ok_or("missing IDEL secondary group")?
                .iter()
                .skip(1)
                .flat_map(|s| s.split_whitespace())
                .map(|v| v.parse::<usize>().map_err(|e| e.to_string()))
                .collect::<Result<BTreeSet<_>, _>>()?;
            if faces.len() != if interface == 1 { 60 } else { 358 }
                || secondaries.len() != if interface == 1 { 379 } else { 67 }
            {
                return Err("incomplete original IDEL contact topology".into());
            }
            interfaces.push(Interface {
                id: interface,
                faces,
                secondaries,
            });
        }
        let mut state = Self {
            model,
            interfaces,
            inactive: BTreeSet::new(),
        };
        let p = state
            .model
            .nodes
            .iter()
            .map(|(&id, n)| (id, n.position))
            .collect();
        let v = state.model.nodes.keys().map(|&id| (id, [0.; 6])).collect();
        let initial = state.evaluate(&p, &v, 0.)?;
        // INACTI1 deactivates every initially penetrating secondary node.
        for (interface, _, id) in initial.pairs {
            state.inactive.insert((interface, id));
        }
        Ok(state)
    }
    /// Searches both original interfaces and assembles candidate force and work.
    ///
    /// Applies the source IFQ0 friction law to every admitted pair. Uses current
    /// physical motion, fixed processed gap1.5 and source startup penalty values.
    /// The caller commits returned inactive nodes only after the coupled step.
    ///
    /// # Errors
    /// Rejects incomplete/nonfinite motion, invalid steps or overflowing responses.
    pub(crate) fn evaluate(
        &self,
        position: &BTreeMap<usize, Vector>,
        velocity: &BTreeMap<usize, [f64; 6]>,
        dt: f64,
    ) -> Result<Response, String> {
        if position.keys().ne(self.model.nodes.keys())
            || velocity.keys().ne(self.model.nodes.keys())
            || position
                .values()
                .flatten()
                .chain(velocity.values().flatten())
                .any(|v| !v.is_finite())
            || !dt.is_finite()
            || dt < 0.
        {
            return Err("invalid original IDEL contact motion".into());
        }
        let mut out = Response {
            force: position.keys().map(|&id| (id, [0.; 6])).collect(),
            stiffness: position.keys().map(|&id| (id, [0.; 2])).collect(),
            inactive: self.inactive.clone(),
            pairs: BTreeSet::new(),
            elastic_energy: 0.,
            normal_dissipation: 0.,
            friction_work: 0.,
            kinematic_dt: 1e20,
            interface_force: [[0.; 6]; 2],
        };
        for interface in &self.interfaces {
            // Cache each physical secondary once. The x-sorted broadphase
            // avoids repeated tree lookups for every face/secondary pair.
            let mut secondaries: Vec<_> = interface
                .secondaries
                .iter()
                .filter(|&&id| !self.inactive.contains(&(interface.id, id)))
                .map(|&id| (id, position[&id]))
                .collect();
            secondaries.sort_unstable_by(|a, b| a.1[0].total_cmp(&b.1[0]).then(a.0.cmp(&b.0)));
            let mut candidates = Vec::new();
            for face in &interface.faces {
                let master = face.nodes.map(|id| position[&id]);
                let lo: Vector = std::array::from_fn(|i| {
                    master.iter().map(|p| p[i]).fold(f64::INFINITY, f64::min) - 1.5
                });
                let hi: Vector = std::array::from_fn(|i| {
                    master
                        .iter()
                        .map(|p| p[i])
                        .fold(f64::NEG_INFINITY, f64::max)
                        + 1.5
                });
                let start = secondaries.partition_point(|(_, p)| p[0] < lo[0]);
                let end = secondaries.partition_point(|(_, p)| p[0] <= hi[0]);
                candidates.clear();
                candidates.extend(secondaries[start..end].iter().copied().filter(|(id, p)| {
                    !face.nodes.contains(id) && (1..3).all(|i| p[i] >= lo[i] && p[i] <= hi[i])
                }));
                // Restore the original ascending physical-node order before
                // evaluating pairs, preserving every force sum bit for bit.
                candidates.sort_unstable_by_key(|&(id, _)| id);
                for &(id, p) in &candidates {
                    let Some((r, _, work)) = pair::evaluate_friction_terms(
                        pair::Input {
                            master,
                            master_velocity: face
                                .nodes
                                .map(|id| std::array::from_fn(|i| velocity[&id][i])),
                            secondary: p,
                            secondary_velocity: std::array::from_fn(|i| velocity[&id][i]),
                            secondary_mass: self.model.nodes[&id].mass,
                            pair_stiffness: face.stiffness,
                            gap: 1.5,
                            dt,
                            triangle: face.triangle,
                        },
                        0.1,
                        1.,
                    )?
                    else {
                        continue;
                    };
                    if dt == 0. && r.overlap == 0. {
                        continue;
                    }
                    out.pairs.insert((interface.id, face.id, id));
                    if r.deactivate_secondary {
                        out.inactive.insert((interface.id, id));
                    }
                    for i in 0..3 {
                        out.interface_force[interface.id - 1][i] += r.normal_force[i];
                        out.interface_force[interface.id - 1][i + 3] += r.friction_force[i];
                    }
                    out.elastic_energy += r.elastic_energy;
                    out.normal_dissipation += r.normal_dissipation;
                    out.friction_work += work;
                    out.kinematic_dt = out.kinematic_dt.min(r.kinematic_dt);
                    let force = out
                        .force
                        .get_mut(&id)
                        .ok_or("missing IDEL contact secondary")?;
                    for i in 0..3 {
                        force[i] += r.secondary_force[i];
                    }
                    out.stiffness
                        .get_mut(&id)
                        .ok_or("missing IDEL contact secondary stiffness")?[0] += r.tangent;
                    for (slot, id) in face.nodes.iter().enumerate() {
                        let force = out.force.get_mut(id).ok_or("missing IDEL contact main")?;
                        for i in 0..3 {
                            force[i] += r.master_forces[slot][i];
                        }
                        out.stiffness
                            .get_mut(id)
                            .ok_or("missing IDEL contact main stiffness")?[0] +=
                            r.tangent * r.weights[slot].abs();
                    }
                }
            }
        }
        if out
            .force
            .values()
            .flatten()
            .chain(out.stiffness.values().flatten())
            .chain(out.interface_force.iter().flatten())
            .chain([
                &out.elastic_energy,
                &out.normal_dissipation,
                &out.friction_work,
                &out.kinematic_dt,
            ])
            .any(|v| !v.is_finite())
        {
            return Err("overflowing IDEL interface assembly".into());
        }
        Ok(out)
    }
}
