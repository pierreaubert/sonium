//! Original initial nearest-node/segment search and contact-force admission.

// Rust guideline compliant 2026-02-21
use super::{
    contact::{Interface, Surface},
    contact_force,
    model::Model,
};
use std::collections::{BTreeMap, BTreeSet};
#[derive(Debug, Clone, serde::Serialize)]
pub struct Selection {
    pub node: usize,
    pub nearest_node: usize,
    pub segment_index: usize,
    pub endpoints: [usize; 2],
}
#[derive(Debug, Clone, serde::Serialize)]
pub struct Pass {
    pub interface: usize,
    pub reverse: bool,
    pub selection: Vec<Selection>,
    pub force: BTreeMap<usize, [f64; 2]>,
    pub impulse: [f64; 2],
    pub radius_weighted_penalty_potential: f64,
}

#[derive(Debug, serde::Serialize)]
pub struct State {
    pub passes: Vec<Pass>,
    pub disabled_nodes: BTreeSet<usize>,
    pub cumulative_impulse: BTreeMap<usize, [f64; 2]>,
    pub time: f64,
}
impl State {
    /// Initializes the original search state without accumulating a fictitious impulse.
    ///
    /// # Errors
    /// Propagates invalid original topology or coordinates.
    pub fn new(model: &Model, interfaces: &[Interface]) -> Result<Self, String> {
        Ok(Self {
            passes: initial(model, interfaces, 1.)?,
            disabled_nodes: BTreeSet::new(),
            cumulative_impulse: interfaces.iter().map(|i| (i.id, [0.; 2])).collect(),
            time: 0.,
        })
    }
    /// Advances local INVOI2 searches, CHKSLV flags and contact forces transactionally.
    ///
    /// CHKSLV makes TYPE5 zero-mass secondary flags sticky after this force pass,
    /// matching RESOL's ordering. TYPE3 stiffness is unchanged. `dt` is DT12.
    ///
    /// # Errors
    /// Rejects reversed time, invalid mass/geometry or inconsistent interface state.
    pub fn advance(
        &mut self,
        interfaces: &[Interface],
        positions: &BTreeMap<usize, [f64; 2]>,
        mass: &BTreeMap<usize, f64>,
        time: f64,
        dt: f64,
    ) -> Result<(), String> {
        if !time.is_finite() || time < self.time || !dt.is_finite() || dt <= 0. {
            return Err("invalid ACTIV contact step time".into());
        }
        let mut disabled = self.disabled_nodes.clone();
        for i in interfaces.iter().filter(|i| i.kind == 5) {
            for n in &i.secondary_nodes {
                let m = *mass.get(n).ok_or("missing contact secondary mass")?;
                if !m.is_finite() || m < 0. {
                    return Err("invalid contact secondary mass".into());
                }
                if m == 0. {
                    disabled.insert(*n);
                }
            }
        }
        let mut passes = self.passes.clone();
        let mut impulse = self.cumulative_impulse.clone();
        for pass in &mut passes {
            let interface = interfaces
                .iter()
                .find(|i| i.id == pass.interface)
                .ok_or("missing contact interface state")?;
            pass.force.clear();
            pass.impulse = [0.; 2];
            pass.radius_weighted_penalty_potential = 0.;
            if time < interface.start {
                continue;
            }
            let (surface, secondary) = if pass.reverse {
                (
                    interface
                        .secondary_surface
                        .as_ref()
                        .ok_or("missing reciprocal surface")?,
                    Some(&interface.main_surface),
                )
            } else {
                (
                    &interface.main_surface,
                    interface.secondary_surface.as_ref(),
                )
            };
            for previous in &mut pass.selection {
                let selection = select(
                    positions,
                    surface,
                    previous.node,
                    Some(previous.nearest_node),
                )?;
                let segment = &surface.segments[selection.segment_index];
                let secondary_stiffness =
                    if interface.kind == 5 && self.disabled_nodes.contains(&selection.node) {
                        -1.
                    } else {
                        secondary.map_or(0., |s| s.nodal_stiffness[&selection.node])
                    };
                let result = contact_force::evaluate(&contact_force::Input {
                    kind: interface.kind,
                    impulse_sign: if pass.reverse { -1 } else { 1 },
                    main_stiffness: segment.stiffness,
                    secondary_stiffness,
                    gap: interface.gap,
                    dt,
                    endpoints: [
                        position(positions, segment.nodes[0])?,
                        position(positions, segment.nodes[1])?,
                    ],
                    point: position(positions, selection.node)?,
                })?;
                for (node, f) in [segment.nodes[0], segment.nodes[1], selection.node]
                    .into_iter()
                    .zip(result.force)
                {
                    let total = pass.force.entry(node).or_insert([0.; 2]);
                    for d in 0..2 {
                        total[d] += f[d];
                    }
                }
                for d in 0..2 {
                    pass.impulse[d] += result.impulse[d];
                }
                pass.radius_weighted_penalty_potential += result.radius_weighted_penalty_potential;
                *previous = selection;
            }
            let total = impulse
                .get_mut(&pass.interface)
                .ok_or("missing contact impulse state")?;
            for d in 0..2 {
                total[d] += pass.impulse[d];
            }
        }
        self.passes = passes;
        self.disabled_nodes = disabled;
        self.cumulative_impulse = impulse;
        self.time = time;
        Ok(())
    }
}
fn position(positions: &BTreeMap<usize, [f64; 2]>, n: usize) -> Result<[f64; 2], String> {
    let p = positions.get(&n).ok_or("missing contact search node")?;
    if p.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite contact position".into());
    }
    Ok(*p)
}
fn select(
    positions: &BTreeMap<usize, [f64; 2]>,
    surface: &Surface,
    node: usize,
    seed: Option<usize>,
) -> Result<Selection, String> {
    let p = position(positions, node)?;
    let distance = |n| -> Result<f64, String> {
        let q = position(positions, n)?;
        Ok((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2))
    };
    // ININT0 scans sorted node IDs with <=: the last equal-distance node wins.
    let mut nearest = seed;
    let mut best = seed.map(distance).transpose()?.unwrap_or(1e20);
    if seed.is_none() {
        for &n in surface.nodal_stiffness.keys() {
            let d = distance(n)?;
            if d <= best {
                best = d;
                nearest = Some(n);
            }
        }
    }
    let mut nearest = nearest.ok_or("empty or distant contact main surface")?;
    let incident = |n| {
        surface
            .segments
            .iter()
            .enumerate()
            .filter_map(move |(i, s)| s.nodes.contains(&n).then_some(i))
    };
    // INVOI2 visits the old adjacency list once; J may change inside that loop.
    let adjacent = incident(nearest).collect::<Vec<_>>();
    for index in adjacent {
        let s = &surface.segments[index];
        let candidate = if s.nodes[0] == nearest {
            s.nodes[1]
        } else {
            s.nodes[0]
        };
        let d = distance(candidate)?;
        if d < best {
            best = d;
            nearest = candidate;
        }
    }
    let center = position(positions, nearest)?;
    let offset = [p[0] - center[0], p[1] - center[1]];
    let mut chosen = None;
    let mut score = if seed.is_some() { 1e30 } else { 1e20 };
    for index in incident(nearest) {
        let s = &surface.segments[index];
        let other = if s.nodes[0] == nearest {
            s.nodes[1]
        } else {
            s.nodes[0]
        };
        let q = position(positions, other)?;
        let edge = [q[0] - center[0], q[1] - center[1]];
        let dot = edge[0] * offset[0] + edge[1] * offset[1];
        let mut d = offset[0] * offset[0] + offset[1] * offset[1];
        if dot > 0. {
            d -= dot * dot / (edge[0] * edge[0] + edge[1] * edge[1]);
        }
        // Original score is not clamped; ties select the last incident segment.
        if d <= score {
            score = d;
            chosen = Some(index);
        }
    }
    let segment_index = chosen.ok_or("contact node has no incident segment")?;
    Ok(Selection {
        node,
        nearest_node: nearest,
        segment_index,
        endpoints: surface.segments[segment_index].nodes,
    })
}

/// Evaluates the initial original contact searches and both TYPE3 force passes.
///
/// This uses initial coordinates and no disabled secondary nodes. Runtime search
/// must retain and advance nearest-node state instead of globally reinitializing.
///
/// # Errors
/// Rejects missing geometry or invalid stiffness/force inputs.
pub fn initial(model: &Model, interfaces: &[Interface], dt: f64) -> Result<Vec<Pass>, String> {
    let coordinates = model
        .nodes
        .iter()
        .map(|(&n, p)| (n, [p[1], p[2]]))
        .collect();
    let positions = &coordinates;
    let mut passes = Vec::new();
    for interface in interfaces {
        for reverse in [false, true] {
            let (surface, nodes, secondary) = if reverse {
                let Some(surface) = interface.secondary_surface.as_ref() else {
                    continue;
                };
                (
                    surface,
                    interface
                        .main_surface
                        .nodal_stiffness
                        .keys()
                        .copied()
                        .collect::<Vec<_>>(),
                    Some(&interface.main_surface),
                )
            } else {
                (
                    &interface.main_surface,
                    interface.secondary_nodes.clone(),
                    interface.secondary_surface.as_ref(),
                )
            };
            let mut pass = Pass {
                interface: interface.id,
                reverse,
                selection: Vec::new(),
                force: BTreeMap::new(),
                impulse: [0.; 2],
                radius_weighted_penalty_potential: 0.,
            };
            for node in nodes {
                let selection = select(positions, surface, node, None)?;
                let segment = &surface.segments[selection.segment_index];
                let response = contact_force::evaluate(&contact_force::Input {
                    kind: interface.kind,
                    impulse_sign: if reverse { -1 } else { 1 },
                    main_stiffness: segment.stiffness,
                    secondary_stiffness: secondary.map_or(0., |s| s.nodal_stiffness[&node]),
                    gap: interface.gap,
                    dt,
                    endpoints: [
                        position(positions, segment.nodes[0])?,
                        position(positions, segment.nodes[1])?,
                    ],
                    point: position(positions, node)?,
                })?;
                for (n, f) in [segment.nodes[0], segment.nodes[1], node]
                    .into_iter()
                    .zip(response.force)
                {
                    let total = pass.force.entry(n).or_insert([0.; 2]);
                    for d in 0..2 {
                        total[d] += f[d];
                    }
                }
                for d in 0..2 {
                    pass.impulse[d] += response.impulse[d];
                }
                pass.radius_weighted_penalty_potential +=
                    response.radius_weighted_penalty_potential;
                pass.selection.push(selection);
            }
            passes.push(pass);
        }
    }
    Ok(passes)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn persistent_search_matches_original_engine_on_moving_geometry() {
        let surface = Surface {
            id: 1,
            segments: (0..3)
                .map(|i| super::super::contact::Segment {
                    id: i + 1,
                    original_nodes: [i + 1, i + 2],
                    nodes: [i + 1, i + 2],
                    quad: i + 1,
                    area: 1.,
                    stiffness: 1.,
                })
                .collect(),
            nodal_stiffness: (1..=4).map(|n| (n, 1.)).collect(),
        };
        let reference:serde_json::Value=serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/contact_runtime_search_reference.json")).unwrap();
        for record in reference["records"].as_array().unwrap() {
            let positions: Vec<[f64; 2]> =
                serde_json::from_value(record["positions"].clone()).unwrap();
            let positions = positions
                .into_iter()
                .enumerate()
                .map(|(i, p)| (i + 1, p))
                .collect();
            let selection = select(
                &positions,
                &surface,
                5,
                Some(record["seed"].as_u64().unwrap() as usize),
            )
            .unwrap();
            assert_eq!(
                selection.nearest_node,
                record["expected"]["nearest_node"].as_u64().unwrap() as usize
            );
            assert_eq!(
                selection.segment_index,
                record["expected"]["segment_index"].as_u64().unwrap() as usize
            );
        }
    }
    #[test]
    fn type5_zero_mass_flag_persists_and_failed_steps_are_transactional() {
        let model = Model::original().unwrap();
        let interfaces = super::super::contact::original(&model).unwrap();
        let mut state = State::new(&model, &interfaces).unwrap();
        let mut positions = model
            .nodes
            .iter()
            .map(|(&n, p)| (n, [p[1], p[2]]))
            .collect::<BTreeMap<_, _>>();
        let mut mass = model.nodal_mass.clone();
        mass.insert(1, 0.);
        state
            .advance(&interfaces, &positions, &mass, 0.001, 0.001)
            .unwrap();
        assert!(state.disabled_nodes.contains(&1));
        mass.insert(1, model.nodal_mass[&1]);
        state
            .advance(&interfaces, &positions, &mass, 0.002, 0.001)
            .unwrap();
        assert!(state.disabled_nodes.contains(&1));
        let before = serde_json::to_value(&state).unwrap();
        positions.get_mut(&1).unwrap()[0] = f64::NAN;
        assert!(
            state
                .advance(&interfaces, &positions, &mass, 0.003, 0.001)
                .is_err()
        );
        assert_eq!(serde_json::to_value(&state).unwrap(), before);
    }
    #[test]
    fn every_initial_search_matches_original_starter_table() {
        let model = Model::original().unwrap();
        let interfaces = super::super::contact::original(&model).unwrap();
        let passes = initial(&model, &interfaces, 0.001).unwrap();
        let reference:serde_json::Value=serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/contact_search_reference.json")).unwrap();
        assert_eq!(passes.iter().map(|p| p.selection.len()).sum::<usize>(), 389);
        for record in reference["records"].as_array().unwrap() {
            let p = passes
                .iter()
                .find(|p| {
                    p.interface == record["interface"].as_u64().unwrap() as usize
                        && p.reverse == record["reverse"].as_bool().unwrap()
                })
                .unwrap();
            let s = p
                .selection
                .iter()
                .find(|s| s.node == record["node"].as_u64().unwrap() as usize)
                .unwrap();
            assert_eq!(
                s.nearest_node,
                record["nearest_node"].as_u64().unwrap() as usize,
                "{record}"
            );
            assert_eq!(
                s.segment_index,
                record["segment_index"].as_u64().unwrap() as usize,
                "{record}"
            );
            let endpoints: [usize; 2] =
                serde_json::from_value(record["endpoints"].clone()).unwrap();
            assert_eq!(s.endpoints, endpoints);
        }
        for p in passes {
            for d in 0..2 {
                assert!(p.force.values().map(|f| f[d]).sum::<f64>().abs() < 1e-12);
            }
        }
    }
}
