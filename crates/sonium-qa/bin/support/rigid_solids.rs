//! Original LAW13 solid fixture, including automatically generated rigid bodies.
//!
//! Model admission retains every original brick and coordinate. Rigid material
//! parts generate additional main nodes; their nodal mass includes contributions
//! from neighboring deformable bricks. This module alone establishes no parity.

// Rust guideline compliant 2026-02-21
use sha2::{Digest, Sha256};
use sonium_fem::physics::solid::{joints::FiniteRigidBody, nonlinear_solid::HexExplicitGeom};
use std::collections::{BTreeMap, BTreeSet};

pub const STARTER: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI13/solide/original_starter.rad"
);
pub const ENGINE: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LOI13/solide/original_engine.rad"
);
pub const END: f64 = 8.01;
pub const DENSITY: f64 = 0.78;
const STARTER_SHA: &str = "b0c6e648276beec388b5e939b0db0173b76d59d447df083000b9c64c135837b3";
const ENGINE_SHA: &str = "329dbf11cc7c1b3db183321927ad9fb4baf27b68972563a5361192a3df05749e";

#[derive(Debug, serde::Serialize)]
pub struct Brick {
    pub id: usize,
    pub part: usize,
    /// Zero-based coordinate indices, with original connectivity ordering.
    pub nodes: [usize; 8],
    pub volume: f64,
}

#[derive(Debug, serde::Serialize)]
pub struct RigidPart {
    pub part: usize,
    pub main: usize,
    pub secondary: Vec<usize>,
    pub mass: f64,
    pub center: [f64; 3],
    pub inertia: [[f64; 3]; 3],
}

#[derive(Debug, serde::Serialize)]
pub struct Model {
    /// Original 732 coordinates followed by three generated main nodes.
    pub nodes: Vec<[f64; 3]>,
    pub bricks: Vec<Brick>,
    /// Uncondensed physical nodal masses; generated main-node masses are zero.
    pub mass: Vec<f64>,
    pub bodies: Vec<RigidPart>,
    /// Multipliers of the original velocity function; Some(0) means fixed.
    pub prescribed: Vec<[Option<f64>; 3]>,
    pub velocity_curve: Vec<[f64; 2]>,
}

fn number<T: std::str::FromStr>(s: &str) -> Result<T, String> {
    s.parse().map_err(|_| format!("invalid original field {s}"))
}

impl Model {
    /// Loads the complete, hash-pinned original physical model.
    ///
    /// # Errors
    /// Rejects altered input decks, malformed fields, or inconsistent topology.
    pub fn original() -> Result<Self, String> {
        Self::from_decks(STARTER, ENGINE)
    }

    pub fn from_decks(starter: &str, engine: &str) -> Result<Self, String> {
        if format!("{:x}", Sha256::digest(starter.as_bytes())) != STARTER_SHA
            || format!("{:x}", Sha256::digest(engine.as_bytes())) != ENGINE_SHA
        {
            return Err("original LAW13 physical input identity mismatch".into());
        }
        // Repeated /BCS/1 cards are distinct original constraints, not map keys.
        let mut cards: Vec<(&str, Vec<&str>)> = Vec::new();
        for line in starter.lines().map(str::trim) {
            if line.is_empty() || line.starts_with(['#', '$']) {
                continue;
            }
            if line.starts_with('/') {
                cards.push((line, Vec::new()));
            } else if let Some((_, rows)) = cards.last_mut() {
                rows.push(line);
            }
        }
        let rows = |key: &str| -> Result<&Vec<&str>, String> {
            let found: Vec<_> = cards.iter().filter(|(k, _)| *k == key).collect();
            if found.len() != 1 {
                return Err(format!("missing or repeated unique card {key}"));
            }
            Ok(&found[0].1)
        };
        let mut coordinates = BTreeMap::new();
        for row in rows("/NODE")? {
            let v: Vec<_> = row.split_whitespace().collect();
            if v.len() != 4 {
                return Err("invalid node row".into());
            }
            let id: usize = number(v[0])?;
            let point: [f64; 3] = [number(v[1])?, number(v[2])?, number(v[3])?];
            if !point.iter().all(|v| v.is_finite()) || coordinates.insert(id, point).is_some() {
                return Err("invalid or repeated node".into());
            }
        }
        if coordinates.len() != 732 || coordinates.keys().copied().ne(1..=732) {
            return Err("original node coverage mismatch".into());
        }
        let mut nodes: Vec<_> = coordinates.into_values().collect();
        nodes.extend([[0.; 3]; 3]);
        let mut mass = vec![0.; nodes.len()];
        let mut bricks = Vec::new();
        let mut element_ids = BTreeSet::new();
        let mut memberships = BTreeMap::<usize, BTreeSet<usize>>::new();
        for part in [1, 2, 4, 5] {
            let part_key = format!("/PART/{part}");
            let fields = rows(&part_key)?[1]
                .split_whitespace()
                .map(number::<usize>)
                .collect::<Result<Vec<_>, _>>()?;
            if fields != [1, if part == 1 { 1 } else { 2 }, 3] {
                return Err("part material/property assignment changed".into());
            }
            for row in rows(&format!("/BRICK/{part}"))? {
                let v = row
                    .split_whitespace()
                    .map(number::<usize>)
                    .collect::<Result<Vec<_>, _>>()?;
                if v.len() != 9
                    || !element_ids.insert(v[0])
                    || v[1..].iter().any(|&n| !(1..=732).contains(&n))
                {
                    return Err("invalid original brick connectivity".into());
                }
                let indices = std::array::from_fn(|i| v[i + 1] - 1);
                let geom =
                    HexExplicitGeom::new(indices.map(|n| nodes[n])).map_err(|e| e.to_string())?;
                for n in indices {
                    mass[n] += DENSITY * geom.volume / 8.;
                    if part != 1 {
                        memberships.entry(part).or_default().insert(n);
                    }
                }
                bricks.push(Brick {
                    id: v[0],
                    part,
                    nodes: indices,
                    volume: geom.volume,
                });
            }
        }
        if bricks.len() != 512 || bricks.iter().filter(|b| b.part == 1).count() != 464 {
            return Err("incomplete original solid mesh".into());
        }
        let mut group = BTreeMap::<usize, Vec<usize>>::new();
        for (key, r) in &cards {
            if let Some(id) = key.strip_prefix("/GRNOD/NODE/") {
                let members = r
                    .iter()
                    .skip(1)
                    .flat_map(|s| s.split_whitespace())
                    .map(|s| {
                        let id: usize = number(s)?;
                        if !(1..=732).contains(&id) {
                            return Err("invalid node group member".into());
                        }
                        Ok(id - 1)
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                group.insert(number(id)?, members);
            }
        }
        let mut prescribed = vec![[None; 3]; nodes.len()];
        for (_, r) in cards.iter().filter(|(key, _)| key.starts_with("/BCS/")) {
            let v: Vec<_> = r[1].split_whitespace().collect();
            if v.len() != 4 || v[0].len() != 3 || v[2] != "0" {
                return Err("unsupported original constraint card".into());
            }
            let id: usize = number(v[3])?;
            for &n in group.get(&id).ok_or("missing boundary group")? {
                for (d, flag) in v[0].bytes().enumerate() {
                    match flag {
                        b'1' => prescribed[n][d] = Some(0.),
                        b'0' => (),
                        _ => return Err("invalid boundary flag".into()),
                    }
                }
            }
        }
        let velocity = rows("/IMPVEL/1")?;
        if velocity[1].split_whitespace().collect::<Vec<_>>() != ["1", "Z", "0", "0", "3", "0"] {
            return Err("imposed motion changed".into());
        }
        for &n in group.get(&3).ok_or("missing imposed group")? {
            if prescribed[n][2].is_some() {
                return Err("conflicting imposed Z constraint".into());
            }
            prescribed[n][2] = Some(1.);
        }
        let velocity_curve = rows("/FUNCT/1")?
            .iter()
            .skip(1)
            .map(|r| {
                let v: Vec<_> = r.split_whitespace().collect();
                if v.len() != 2 {
                    return Err("invalid motion function".into());
                }
                Ok([number(v[0])?, number(v[1])?])
            })
            .collect::<Result<Vec<[f64; 2]>, String>>()?;
        if velocity_curve != [[0., 0.], [100., 5.]] {
            return Err("original motion function changed".into());
        }
        let mut bodies = Vec::new();
        let mut assigned = BTreeSet::new();
        for (i, (part, members)) in memberships.into_iter().enumerate() {
            let main = 732 + i;
            let secondary: Vec<_> = members.into_iter().collect();
            for &n in &secondary {
                if !assigned.insert(n) || prescribed[n].iter().any(Option::is_some) {
                    return Err("overlapping or externally constrained rigid membership".into());
                }
            }
            let body = FiniteRigidBody::new(main, secondary.clone(), nodes.clone());
            let aggregate = body.aggregate(&mass);
            nodes[main] = aggregate.center_of_mass;
            bodies.push(RigidPart {
                part,
                main,
                secondary,
                mass: aggregate.mass,
                center: aggregate.center_of_mass,
                inertia: aggregate.inertia,
            });
        }
        Ok(Self {
            nodes,
            bricks,
            mass,
            bodies,
            prescribed,
            velocity_curve,
        })
    }
}
