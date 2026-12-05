//! Original TYPE25 hexahedral geometry, lumped mass, and constraint partition.
//!
//! This initializes the full mesh for the pending ISOLID=14 transient leg.
//! It does not substitute the ISOLID=1 force operator for that formulation.

// Rust guideline compliant 2026-02-21
use super::{frame::Frame, ha8};
use serde::Deserialize;
use sonium_fem::physics::solid::nonlinear_solid::HexExplicitGeom;
use std::collections::{BTreeMap, BTreeSet};

fn initial_brick_mass(coordinates: &[[f64; 3]; 8]) -> Result<(f64, f64), String> {
    let frame = Frame::new(coordinates)?;
    let local = coordinates.map(|x| frame.local(x));
    let (_, volume) = ha8::centroid_geometry(&local)?;
    // Starter S8ZINIT3 calls SVALUE0 in r/s/t visit order before SMASS3,
    // including bricks subsequently constrained by the rigid body.
    let mut density = 0.;
    for point in ha8::VISIT_ORDER {
        let natural = sonium_fem::physics::solid::nonlinear_solid::HEX_NODES[point]
            .map(|x| x * ha8::GAUSS_POINT);
        let gauss = ha8::gauss_geometry(&local, natural)?;
        let weight = gauss.volume / volume;
        density += weight * 2.7e-6;
    }
    Ok((density * volume * 0.125, volume))
}

#[derive(Debug, Deserialize)]
struct Element {
    id: usize,
    part: usize,
    kind: String,
    nodes: Vec<usize>,
}

#[derive(Debug, Deserialize)]
struct Input {
    case: String,
    nodes: BTreeMap<usize, [f64; 3]>,
    elements: Vec<Element>,
    prescribed_master: usize,
    rigid_slave_nodes: BTreeSet<usize>,
    node_groups: BTreeMap<usize, BTreeSet<usize>>,
}

/// One original brick and its undeformed centroid geometry.
#[derive(Debug)]
pub struct Brick {
    pub id: usize,
    pub part: usize,
    pub nodes: [usize; 8],
    pub geometry: HexExplicitGeom,
    pub rigid: bool,
}

/// One original fixed steel obstacle, retained for TYPE25 surface construction.
#[derive(Debug)]
pub struct Shell {
    pub id: usize,
    pub nodes: [usize; 4],
    pub area: f64,
}

/// Full original nodal mass and independently moving solid partition.
#[derive(Debug)]
pub struct Model {
    pub positions: BTreeMap<usize, [f64; 3]>,
    pub mass: BTreeMap<usize, f64>,
    /// Sorted node IDs; slot `i` in flat arrays holds node `ids[i]`.
    pub ids: Vec<usize>,
    /// Node-ID to flat slot table (`usize::MAX` when absent).
    pub slot: Vec<usize>,
    /// Lumped masses aligned with `ids` (mirrors `mass`).
    pub mass_flat: Vec<f64>,
    pub bricks: Vec<Brick>,
    pub shells: Vec<Shell>,
    pub free: BTreeSet<usize>,
    pub fixed: BTreeSet<usize>,
    pub slaves: BTreeSet<usize>,
    pub master: usize,
    pub rigid_mass: f64,
    pub rigid_center: [f64; 3],
}

/// Initializes the original mesh without consuming reference response values.
///
/// # Errors
/// Returns an error for malformed connectivity, geometry, or constraints.
pub fn original() -> Result<Model, String> {
    load(include_str!(
        "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/model.json"
    ))
}

fn load(json: &str) -> Result<Model, String> {
    let input: Input = serde_json::from_str(json).map_err(|e| e.to_string())?;
    if input.case != "INTERF/INT_25/hexa8" || input.nodes.values().flatten().any(|v| !v.is_finite())
    {
        return Err("invalid original hexahedral model".into());
    }
    let mut mass: BTreeMap<_, _> = input.nodes.keys().map(|&id| (id, 0.)).collect();
    let mut bricks = Vec::new();
    let mut shells = Vec::new();
    let mut solid_nodes = BTreeSet::new();
    let mut shell_nodes = BTreeSet::new();
    let mut identities = BTreeSet::new();
    for element in input.elements {
        if !identities.insert((element.kind.clone(), element.id))
            || element.nodes.iter().collect::<BTreeSet<_>>().len() != element.nodes.len()
        {
            return Err("duplicate element or repeated element node".into());
        }
        let coordinates: Vec<_> = element
            .nodes
            .iter()
            .map(|id| input.nodes.get(id).copied().ok_or("missing element node"))
            .collect::<Result<_, _>>()?;
        let nodal_mass = match element.kind.as_str() {
            "BRICK" if (1..=3).contains(&element.part) => {
                let nodes: [usize; 8] = element
                    .nodes
                    .as_slice()
                    .try_into()
                    .map_err(|_| "brick needs eight nodes")?;
                let mut geometry = HexExplicitGeom::new(
                    coordinates
                        .try_into()
                        .map_err(|_| "brick needs eight coordinates")?,
                )
                .map_err(|e| e.to_string())?;
                solid_nodes.extend(nodes);
                let rigid = nodes.iter().all(|n| input.rigid_slave_nodes.contains(n));
                let (nodal_mass, source_volume) = initial_brick_mass(&geometry.coords)?;
                geometry.volume = source_volume;
                bricks.push(Brick {
                    id: element.id,
                    part: element.part,
                    nodes,
                    geometry,
                    rigid,
                });
                nodal_mass
            }
            "SHELL" if element.part == 5 && coordinates.len() == 4 => {
                // All original obstacle quads are planar. The diagonal cross
                // product integrates their area without choosing a triangle.
                let a: [f64; 3] = std::array::from_fn(|i| coordinates[2][i] - coordinates[0][i]);
                let b: [f64; 3] = std::array::from_fn(|i| coordinates[3][i] - coordinates[1][i]);
                let cross = [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ];
                let area = 0.5 * cross.iter().map(|v| v * v).sum::<f64>().sqrt();
                if !area.is_finite() || area <= 0. {
                    return Err("invalid shell area".into());
                }
                shell_nodes.extend(element.nodes.iter().copied());
                shells.push(Shell {
                    id: element.id,
                    nodes: element
                        .nodes
                        .as_slice()
                        .try_into()
                        .map_err(|_| "invalid obstacle nodes")?,
                    area,
                });
                // Original steel density and 1.5 mm shell thickness.
                7.9e-6 * 1.5 * area / 4.
            }
            _ => return Err("unexpected original element family or part".into()),
        };
        for id in element.nodes {
            *mass.get_mut(&id).ok_or("missing mass node")? += nodal_mass;
        }
    }
    let fixed = input
        .node_groups
        .get(&19)
        .ok_or("missing fixed group")?
        .clone();
    if fixed != shell_nodes
        || !fixed.is_disjoint(&solid_nodes)
        || !input.rigid_slave_nodes.is_subset(&solid_nodes)
        || mass.get(&input.prescribed_master) != Some(&0.)
    {
        return Err("invalid original constraint partition".into());
    }
    let free = solid_nodes
        .difference(&input.rigid_slave_nodes)
        .copied()
        .collect();
    // INIRBY replaces an exactly massless primary by EM20 before accumulating
    // secondary mass and moments. That seed can survive later rounding.
    let rigid_mass = input
        .rigid_slave_nodes
        .iter()
        .fold(1e-20, |sum, n| sum + mass[n]);
    if rigid_mass <= 0. {
        return Err("empty rigid mass".into());
    }
    let rigid_center = std::array::from_fn(|i| {
        input.rigid_slave_nodes.iter().fold(
            input.nodes[&input.prescribed_master][i] * 1e-20,
            |sum, n| sum + input.nodes[n][i] * mass[n],
        ) / rigid_mass
    });
    let ids: Vec<usize> = input.nodes.keys().copied().collect();
    let mut slot = vec![usize::MAX; ids.last().map_or(0, |&m| m + 1)];
    for (i, &id) in ids.iter().enumerate() {
        slot[id] = i;
    }
    let mass_flat: Vec<f64> = ids.iter().map(|id| mass[id]).collect();
    Ok(Model {
        positions: input.nodes,
        mass,
        ids,
        slot,
        mass_flat,
        bricks,
        shells,
        free,
        fixed,
        slaves: input.rigid_slave_nodes,
        master: input.prescribed_master,
        rigid_mass,
        rigid_center,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_free_fixed_and_rigid_masses_match_observed_starter_values_exactly() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_initial_mass_reference.json"
        ))
        .unwrap();
        assert_eq!(fixture["normal_termination"], true);
        assert_eq!(fixture["instrumented_history_prefix_bit_identical"], true);
        let model = original().unwrap();
        for (group, count) in [
            ("free_node_mass", 180),
            ("fixed_node_mass", 188),
            ("slave_node_mass", 40),
        ] {
            let masses = fixture[group].as_object().unwrap();
            assert_eq!(masses.len(), count);
            for (node, mass) in masses {
                assert_eq!(
                    model.mass[&node.parse::<usize>().unwrap()],
                    mass.as_f64().unwrap(),
                    "node{node}"
                );
            }
        }
        assert_eq!(model.rigid_mass, fixture["rigid_mass"].as_f64().unwrap());
        let center: [f64; 3] = serde_json::from_value(fixture["rigid_center"].clone()).unwrap();
        assert_eq!(model.rigid_center, center);
    }

    #[test]
    fn original_mass_and_constraint_partition() {
        let model = original().unwrap();
        assert_eq!(model.positions.len(), 409);
        assert_eq!(model.bricks.len(), 120);
        assert_eq!(model.free.len() * 3, 540);
        assert_eq!(model.fixed.len(), 188);
        assert_eq!(model.slaves.len(), 40);
        assert_eq!(model.master, 170);
        assert!((model.mass.values().sum::<f64>() - 0.1003899).abs() < 1e-12);
        assert!(
            (model.bricks.iter().map(|b| b.geometry.volume).sum::<f64>() - 15000.).abs() < 1e-9
        );
        assert!(model.rigid_mass > 0. && model.rigid_center.iter().all(|x| x.is_finite()));
        assert!(model.bricks.iter().any(|b| b.rigid));
        assert_eq!(
            model
                .bricks
                .iter()
                .map(|b| b.id)
                .collect::<BTreeSet<_>>()
                .len(),
            120
        );
        assert!(
            model
                .bricks
                .iter()
                .all(|b| b.nodes.iter().all(|n| model.mass[n] > 0.))
        );
    }

    #[test]
    fn original_bricks_reproduce_affine_velocity_gradients() {
        let model = original().unwrap();
        let gradient = [[0.2, -0.4, 0.7], [0.5, -0.1, 0.3], [-0.8, 0.6, 0.9]];
        for brick in model.bricks {
            for (i, row) in gradient.iter().enumerate() {
                for (j, expected) in row.iter().enumerate() {
                    let actual: f64 = brick
                        .geometry
                        .coords
                        .iter()
                        .zip(brick.geometry.grad_b)
                        .map(|(x, g)| {
                            (17. + (0..3).map(|k| gradient[i][k] * x[k]).sum::<f64>()) * g[j]
                        })
                        .sum();
                    assert!((actual - expected).abs() < 1e-13, "brick {}", brick.id);
                }
            }
        }
    }

    #[test]
    fn invalid_connectivity_and_constraints_are_rejected() {
        let original: serde_json::Value =
            serde_json::from_str(include_str!("../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/model.json"))
                .unwrap();
        let mut missing = original.clone();
        missing["elements"][0]["nodes"][0] = serde_json::json!(999999);
        assert!(load(&missing.to_string()).is_err());
        let mut repeated = original.clone();
        repeated["elements"][0]["nodes"][0] = repeated["elements"][0]["nodes"][1].clone();
        assert!(load(&repeated.to_string()).is_err());
        let mut inverted = original.clone();
        let nodes = inverted["elements"][0]["nodes"].as_array_mut().unwrap();
        // Reverse the natural xi coordinate, preserving distinct connectivity.
        for (a, b) in [(0, 1), (2, 3), (4, 5), (6, 7)] {
            nodes.swap(a, b);
        }
        assert!(load(&inverted.to_string()).is_err());
        let mut constraints = original;
        constraints["node_groups"]["19"]
            .as_array_mut()
            .unwrap()
            .pop();
        assert!(load(&constraints.to_string()).is_err());
    }
}
