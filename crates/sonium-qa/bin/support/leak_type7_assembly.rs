//! Original TYPE7 node-to-face search, quad/triangle forces, and secondary history.

// Rust guideline compliant 2026-02-21
use super::{Node, assembly};
#[path = "leak_type7_pair.rs"]
pub(crate) mod pair;
use sonium_qa::rad_parse::{CardKind, RadDeck, TypedCard};
use std::collections::{BTreeMap, BTreeSet};
#[derive(Debug, Clone, Copy)]
pub(crate) struct Face {
    pub(crate) nodes: [i64; 4],
    pub(crate) triangle: bool,
    pub(crate) stiffness: f64,
}
#[derive(Debug, Clone)]
pub(crate) struct Contact {
    pub(crate) faces: Vec<Face>,
    pub(crate) secondaries: BTreeSet<i64>,
    pub(crate) inactive: BTreeSet<i64>,
    pub(crate) gap: f64,
}
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Load {
    pub(crate) force: [f64; 6],
    pub(crate) stiffness: f64,
}
#[derive(Debug, Clone)]
pub(crate) struct Response {
    pub(crate) nodes: BTreeMap<i64, Load>,
    /// Individual applied `[fx,fy,fz,stiffness]` slots for PARITH/ON gathering.
    pub(crate) contributions: BTreeMap<i64, Vec<[f64; 4]>>,
    pub(crate) active_pairs: usize,
    pub(crate) deactivated_nodes: usize,
    pub(crate) elastic_energy: f64,
    pub(crate) normal_dissipation: f64,
    pub(crate) kinematic_dt: f64,
    pub(crate) pairs: BTreeSet<(i64, usize)>,
}
impl Contact {
    /// Resolves the original full shell surface and SURF-based secondary node group.
    ///
    /// # Errors
    /// Rejects changed contact controls, unsupported groups/surfaces, incomplete
    /// initialized shell coverage, or invalid per-face stiffnesses.
    pub(crate) fn from_deck(
        deck: &RadDeck,
        initial: &assembly::initial::InitialState,
    ) -> Result<Self, String> {
        let cards: Vec<_> = deck
            .cards
            .iter()
            .filter(|c| c.kind == CardKind::InterType7)
            .collect();
        if cards.len() != 1 || cards[0].id != Some(3) {
            return Err("expected original TYPE7 interface3".into());
        }
        let c = cards[0];
        let Some(TypedCard::Inter(header)) = &c.typed else {
            return Err("missing typed TYPE7 controls".into());
        };
        let data: Vec<Vec<f64>> = c
            .fields
            .iter()
            .map(|row| {
                row.iter()
                    .map(|v| {
                        v.parse::<f64>()
                            .map_err(|_| "invalid TYPE7 numeric field".to_owned())
                    })
                    .collect()
            })
            .collect::<Result<_, _>>()?;
        if header.head != [32, 4, 0, 0, 0, 16, 0, 0, 0, 0]
            || data.len() != 6
            || data[1] != [0., 0.]
            || data[2] != [0., 0.]
            || data[3] != [0., 0., 2., 0., 0.]
            || data[4] != [0., 5., 0., 0., 0.]
            || data[5] != [0., 0., 0., 0.]
            || deck
                .cards
                .iter()
                .any(|c| c.kind.as_str().starts_with("/DEFAULT/INTER"))
        {
            return Err(format!("unsupported original TYPE7 controls:{data:?}"));
        }
        let groups: Vec<_> = deck
            .cards
            .iter()
            .filter(|c| c.kind.as_str() == "/GRNOD/SURF" && c.id == Some(32))
            .collect();
        if groups.len() != 1 || groups[0].fields != [vec!["4".to_owned()]] {
            return Err("unsupported TYPE7 secondary group".into());
        }
        let surfaces: Vec<_> = deck
            .cards
            .iter()
            .filter(|c| c.kind == CardKind::SurfPart && c.id == Some(4))
            .collect();
        if surfaces.len() != 1 {
            return Err("missing original TYPE7 main surface".into());
        }
        let parts: BTreeSet<i64> = surfaces[0]
            .fields
            .iter()
            .flatten()
            .map(|v| {
                v.parse()
                    .map_err(|_| "invalid TYPE7 surface part".to_owned())
            })
            .collect::<Result<_, _>>()?;
        let selected: BTreeSet<_> = deck
            .cards
            .iter()
            .filter(|c| c.id.is_some_and(|id| parts.contains(&id)))
            .filter_map(|c| {
                if let Some(TypedCard::Elems(e)) = &c.typed {
                    Some(e)
                } else {
                    None
                }
            })
            .flat_map(|e| e.elems.iter().map(|e| e.id))
            .collect();
        if selected.iter().ne(initial.elements.keys()) {
            return Err("original TYPE7 surface differs from initialized shell set".into());
        }
        let mut faces = Vec::new();
        let mut secondaries = BTreeSet::new();
        // SURF/PART emits ordinary quads first, then triangles, retaining
        // element order within each family even when their IDs interleave.
        let mut ordered: Vec<_> = initial.elements.iter().collect();
        ordered.sort_unstable_by_key(|&(id, e)| (e.nodes.len() == 3, *id));
        for (_, element) in ordered {
            if !matches!(element.nodes.len(), 3 | 4) {
                return Err("unsupported TYPE7 face arity".into());
            }
            let triangle = element.nodes.len() == 3;
            let nodes = std::array::from_fn(|i| element.nodes[i.min(element.nodes.len() - 1)]);
            let stiffness = element.thickness * element.numerical.young;
            if !stiffness.is_finite() || stiffness <= 0. {
                return Err("invalid TYPE7 shell stiffness".into());
            }
            secondaries.extend(element.nodes.iter().copied());
            faces.push(Face {
                nodes,
                triangle,
                stiffness,
            });
        }
        if secondaries.iter().ne(initial.nodes.keys()) {
            return Err("incomplete original TYPE7 secondary coverage".into());
        }
        Ok(Self {
            faces,
            secondaries,
            inactive: BTreeSet::new(),
            gap: 2.,
        })
    }

    /// Computes all selected TYPE7 forces without prescribing any nodal motion.
    ///
    /// FLAGREMNODE1 removes face-owned nodes only. Zero native initial impacts
    /// establish the source INACTI=-5 branch, with no initial-offset history.
    /// Secondary deactivations commit after the entire current force epoch.
    ///
    /// # Errors
    /// Rejects incomplete/nonfinite kinematics, unexpected initial impacts, invalid
    /// pairs or overflow. A failure preserves all secondary-deactivation history.
    pub(crate) fn evaluate(
        &mut self,
        nodes: &BTreeMap<i64, Node>,
        completed_dt: f64,
    ) -> Result<Response, String> {
        if !completed_dt.is_finite()
            || completed_dt < 0.
            || !self.gap.is_finite()
            || self.gap <= 0.
            || self.secondaries.iter().any(|id| !nodes.contains_key(id))
            || nodes.values().any(|n| {
                n.state
                    .position
                    .iter()
                    .chain(n.state.velocity.iter())
                    .any(|v| !v.is_finite())
                    || !n.parameters.mass.is_finite()
                    || n.parameters.mass <= 0.
            })
        {
            return Err("invalid original TYPE7 assembly input".into());
        }
        let mut result = Response {
            nodes: nodes.keys().map(|&id| (id, Load::default())).collect(),
            contributions: BTreeMap::new(),
            active_pairs: 0,
            deactivated_nodes: 0,
            elastic_energy: 0.,
            normal_dissipation: 0.,
            kinematic_dt: 1e20,
            pairs: BTreeSet::new(),
        };
        let mut removed = self.inactive.clone();
        // Carry velocity/mass in the index so the pair loop needs no map lookups.
        let mut index: Vec<_> = self
            .secondaries
            .iter()
            .filter(|id| !self.inactive.contains(id))
            .map(|&id| {
                let node = &nodes[&id];
                (
                    id,
                    node.state.position,
                    node.state.velocity,
                    node.parameters.mass,
                )
            })
            .collect();
        index.sort_unstable_by(|a, b| a.1[0].total_cmp(&b.1[0]).then(a.0.cmp(&b.0)));
        for (face_id, face) in self.faces.iter().enumerate() {
            let mut master = [[0.; 3]; 4];
            let mut master_velocity = [[0.; 3]; 4];
            for (slot, &id) in face.nodes.iter().enumerate() {
                let node = nodes.get(&id).ok_or("missing TYPE7 face node")?;
                master[slot] = node.state.position;
                master_velocity[slot] = node.state.velocity;
            }
            let lo: [f64; 3] = std::array::from_fn(|i| {
                master.iter().map(|p| p[i]).fold(f64::INFINITY, f64::min) - self.gap
            });
            let hi: [f64; 3] = std::array::from_fn(|i| {
                master
                    .iter()
                    .map(|p| p[i])
                    .fold(f64::NEG_INFINITY, f64::max)
                    + self.gap
            });
            let start = index.partition_point(|p| p.1[0] < lo[0]);
            let end = index.partition_point(|p| p.1[0] <= hi[0]);
            for &(id, position, secondary_velocity, secondary_mass) in &index[start..end] {
                if face.nodes.contains(&id)
                    || (1..3).any(|i| position[i] < lo[i] || position[i] > hi[i])
                {
                    continue;
                }
                let Some(r) = pair::evaluate(pair::Input {
                    master,
                    master_velocity,
                    secondary: position,
                    secondary_velocity,
                    secondary_mass,
                    pair_stiffness: face.stiffness,
                    gap: self.gap,
                    dt: completed_dt,
                    triangle: face.triangle,
                })?
                else {
                    continue;
                };
                if completed_dt == 0. {
                    return Err("original TYPE7 unexpectedly has initial impacts".into());
                }
                result.active_pairs += 1;
                result.pairs.insert((id, face_id));
                if r.deactivate_secondary {
                    removed.insert(id);
                }
                result.elastic_energy += r.elastic_energy;
                result.normal_dissipation += r.normal_dissipation;
                result.kinematic_dt = result.kinematic_dt.min(r.kinematic_dt);
                let secondary = result
                    .nodes
                    .get_mut(&id)
                    .ok_or("missing TYPE7 secondary load")?;
                for axis in 0..3 {
                    secondary.force[axis] += r.secondary_force[axis];
                }
                secondary.stiffness += r.tangent;
                result.contributions.entry(id).or_default().push([
                    r.secondary_force[0],
                    r.secondary_force[1],
                    r.secondary_force[2],
                    r.tangent,
                ]);
                for (slot, node) in face.nodes.into_iter().enumerate() {
                    let load = result
                        .nodes
                        .get_mut(&node)
                        .ok_or("missing TYPE7 main load")?;
                    for axis in 0..3 {
                        load.force[axis] += r.master_forces[slot][axis];
                    }
                    load.stiffness += r.tangent * r.weights[slot].abs();
                    result.contributions.entry(node).or_default().push([
                        r.master_forces[slot][0],
                        r.master_forces[slot][1],
                        r.master_forces[slot][2],
                        r.tangent * r.weights[slot].abs(),
                    ]);
                }
            }
        }
        if result
            .nodes
            .values()
            .any(|n| n.force.iter().any(|v| !v.is_finite()) || !n.stiffness.is_finite())
            || !result.elastic_energy.is_finite()
            || !result.normal_dissipation.is_finite()
            || !result.kinematic_dt.is_finite()
        {
            return Err("overflowing TYPE7 force assembly".into());
        }
        result.deactivated_nodes = removed.len() - self.inactive.len();
        self.inactive = removed;
        Ok(result)
    }
}
