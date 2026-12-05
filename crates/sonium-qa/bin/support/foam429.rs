//! Complete original FOAM429 model admission for the native transient parity gate.
//!
//! This loader retains every solid, collapsed corner, rigid platen, constraint,
//! contact group, and loading curve. Model admission is separate from transient
//! validation. The native dynamics retain the deleted platen shells' contact
//! geometry and rigid inertia throughout the solve.

// Rust guideline compliant 2026-02-21
use sha2::{Digest, Sha256};
use sonium_fem::physics::solid::nonlinear_solid::HexExplicitGeom;
use std::collections::{BTreeMap, BTreeSet};

pub const STARTER: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/FOAM/FOAM429/input_100/isolid_101/original_starter.rad"
);
pub const ENGINE: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/FOAM/FOAM429/input_100/isolid_101/original_engine.rad"
);
pub const END: f64 = 0.61;
const DIAGNOSTICS: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/FOAM/FOAM429/input_100/isolid_101/qadiags.inc"
);
const RHO: f64 = 4.33e-7;
type Cards<'a> = BTreeMap<&'a str, Vec<&'a str>>;

#[derive(Debug, serde::Serialize)]
pub struct Brick {
    pub id: usize,
    pub nodes: [usize; 8],
    pub volume: f64,
}

#[derive(Debug, serde::Serialize)]
pub struct Platen {
    pub main_node: usize,
    pub shell: usize,
    pub corners: [usize; 4],
    pub secondary_nodes: Vec<usize>,
    pub initial_mass: f64,
    pub gap: f64,
}

#[derive(Debug, serde::Serialize)]
pub struct Model {
    pub nodes: BTreeMap<usize, [f64; 3]>,
    pub bricks: Vec<Brick>,
    pub platens: Vec<Platen>,
    pub fixed: BTreeMap<usize, [bool; 6]>,
    pub gravity_nodes: Vec<usize>,
    pub velocity_nodes: Vec<usize>,
    pub velocity_curve: Vec<[f64; 2]>,
    pub gravity_curve: Vec<[f64; 2]>,
    pub initial_nodal_mass: BTreeMap<usize, f64>,
    pub deleted_shells: Vec<usize>,
}

fn cards(text: &str) -> Result<Cards<'_>, String> {
    let mut result = BTreeMap::new();
    let mut key = "";
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with(['#', '$']) {
            continue;
        }
        if line.starts_with('/') {
            key = line;
            if result.insert(key, Vec::new()).is_some() {
                return Err(format!("duplicate card {key}"));
            }
        } else if let Some(rows) = result.get_mut(key) {
            rows.push(line);
        }
    }
    Ok(result)
}

fn row<'a>(cards: &Cards<'a>, key: &str, index: usize) -> Result<Vec<&'a str>, String> {
    cards
        .get(key)
        .and_then(|rows| rows.get(index))
        .map(|line| line.split_whitespace().collect())
        .ok_or_else(|| format!("missing {key} row {index}"))
}

fn number<T: std::str::FromStr>(value: &str) -> Result<T, String> {
    value.parse().map_err(|_| format!("invalid number {value}"))
}

fn group(
    cards: &Cards<'_>,
    id: usize,
    active: &mut BTreeSet<usize>,
) -> Result<BTreeSet<usize>, String> {
    if !active.insert(id) {
        return Err(format!("cyclic node group {id}"));
    }
    let direct = format!("/GRNOD/NODE/{id}");
    let nested = format!("/GRNOD/GRNOD/{id}");
    let (rows, recurse) = if let Some(rows) = cards.get(direct.as_str()) {
        (rows, false)
    } else {
        (
            cards
                .get(nested.as_str())
                .ok_or_else(|| format!("missing group {id}"))?,
            true,
        )
    };
    let mut result = BTreeSet::new();
    for value in rows.iter().skip(1).flat_map(|line| line.split_whitespace()) {
        let child = number(value)?;
        if recurse {
            result.extend(group(cards, child, active)?);
        } else {
            result.insert(child);
        }
    }
    active.remove(&id);
    Ok(result)
}

fn curve(cards: &Cards<'_>, id: usize) -> Result<Vec<[f64; 2]>, String> {
    let key = format!("/FUNCT/{id}");
    let rows = cards
        .get(key.as_str())
        .ok_or_else(|| format!("missing {key}"))?;
    let result = rows
        .iter()
        .skip(1)
        .map(|line| {
            let values: Vec<_> = line.split_whitespace().collect();
            if values.len() != 2 {
                return Err(format!("invalid {key} curve row"));
            }
            Ok([number(values[0])?, number(values[1])?])
        })
        .collect::<Result<Vec<[f64; 2]>, String>>()?;
    if result.len() < 2
        || !result.iter().flatten().all(|x| x.is_finite())
        || !result.windows(2).all(|p| p[0][0] < p[1][0])
    {
        return Err(format!("invalid {key} curve"));
    }
    Ok(result)
}

impl Model {
    pub fn original() -> Result<Self, String> {
        Self::from_decks(STARTER, ENGINE)
    }

    /// Admit only the full, unchanged original physical fixture.
    pub fn from_decks(starter: &str, engine: &str) -> Result<Self, String> {
        for (text, expected) in [
            (
                DIAGNOSTICS,
                "130b846f8a588888aa1839d18a7a147c1f8f9d5c2fcf93f92ff85dac96609a26",
            ),
            (
                starter,
                "56526699a96a42deb4a2ffe5b509a599ecfb4ccf85b250593c7d103ff53e469e",
            ),
            (
                engine,
                "c111520b1598095fc21457114657b6aa7ec18d5525f9cdb44ff367ed2e9efaea",
            ),
        ] {
            if format!("{:x}", Sha256::digest(text.as_bytes())) != expected {
                return Err("FOAM429 original deck identity mismatch".into());
            }
        }
        let c = cards(starter)?;
        let e = cards(engine)?;
        let mut nodes = BTreeMap::new();
        for line in c.get("/NODE").ok_or("missing nodes")? {
            let v: Vec<_> = line.split_whitespace().collect();
            if v.len() != 4 {
                return Err("invalid node row".into());
            }
            let x: [f64; 3] = [number(v[1])?, number(v[2])?, number(v[3])?];
            if !x.iter().all(|v| v.is_finite()) || nodes.insert(number(v[0])?, x).is_some() {
                return Err("invalid or duplicate node".into());
            }
        }
        let mut initial_nodal_mass = BTreeMap::new();
        let mut bricks = Vec::new();
        for line in c.get("/BRICK/3").ok_or("missing solids")? {
            let v: Vec<_> = line.split_whitespace().collect();
            if v.len() != 9 {
                return Err("invalid brick row".into());
            }
            let mut ids = [0; 8];
            let mut x = [[0.; 3]; 8];
            for i in 0..8 {
                ids[i] = number(v[i + 1])?;
                x[i] = *nodes.get(&ids[i]).ok_or("missing brick node")?;
            }
            let geometry = HexExplicitGeom::new(x).map_err(|e| e.to_string())?;
            // Repeated corner IDs are retained and their lumped contributions
            // assembled into the same global node, never made into extra DOFs.
            for id in ids {
                *initial_nodal_mass.entry(id).or_insert(0.) += RHO * geometry.volume / 8.;
            }
            bricks.push(Brick {
                id: number(v[0])?,
                nodes: ids,
                volume: geometry.volume,
            });
        }
        let mut fixed = BTreeMap::new();
        for id in 1..=4 {
            let values = row(&c, &format!("/BCS/{id}"), 1)?;
            let mask = format!("{}{}", values[0], values[1]);
            if mask.len() != 6 || !mask.bytes().all(|b| b == b'0' || b == b'1') || values[2] != "0"
            {
                return Err("unsupported constraint mask/frame".into());
            }
            for node in group(&c, number(values[3])?, &mut BTreeSet::new())? {
                let flags = fixed.entry(node).or_insert([false; 6]);
                for (flag, bit) in flags.iter_mut().zip(mask.bytes()) {
                    *flag |= bit == b'1';
                }
            }
        }
        let mut platens = Vec::new();
        for (shell, main_node, secondary_group, rigid_group) in
            [(1001, 1341, 14, 17), (1002, 1332, 11, 18)]
        {
            let line = c["/SHELL/1"]
                .iter()
                .find(|line| line.split_whitespace().next() == Some(shell.to_string().as_str()))
                .ok_or("missing platen shell")?;
            let v: Vec<_> = line.split_whitespace().collect();
            let corners = [number(v[1])?, number(v[2])?, number(v[3])?, number(v[4])?];
            if group(&c, rigid_group, &mut BTreeSet::new())? != BTreeSet::from(corners) {
                return Err("platen rigid group mismatch".into());
            }
            // Both original platens are planar 120 by 120 squares, thickness .1.
            let initial_mass = 120. * 120. * 0.1 * 7.8000002e-7;
            for node in corners {
                *initial_nodal_mass.entry(node).or_insert(0.) += initial_mass / 4.;
            }
            platens.push(Platen {
                main_node,
                shell,
                corners,
                secondary_nodes: group(&c, secondary_group, &mut BTreeSet::new())?
                    .into_iter()
                    .collect(),
                initial_mass,
                gap: 0.0999999,
            });
        }
        let range = row(&e, "/DEL/SHELL/1", 0)?;
        let first: usize = number(range[0])?;
        let last: usize = number(range[1])?;
        let model = Self {
            nodes,
            bricks,
            platens,
            fixed,
            gravity_nodes: group(&c, 10, &mut BTreeSet::new())?.into_iter().collect(),
            velocity_nodes: group(&c, 20, &mut BTreeSet::new())?.into_iter().collect(),
            velocity_curve: curve(&c, 2)?.into_iter().map(|[t, v]| [t, -v]).collect(),
            gravity_curve: curve(&c, 5)?,
            initial_nodal_mass,
            deleted_shells: (first..=last).collect(),
        };
        if model.nodes.len() != 1341
            || model.bricks.len() != 1000
            || model.collapsed_bricks() != 10
            || model.velocity_nodes != [1332]
            || model.deleted_shells != [1001, 1002]
            || number::<f64>(row(&e, "/RUN/FOAM_V10/1", 0)?[0])? != END
        {
            return Err("incomplete FOAM429 geometry, loading, or duration".into());
        }
        Ok(model)
    }

    pub fn collapsed_bricks(&self) -> usize {
        self.bricks
            .iter()
            .filter(|b| BTreeSet::from(b.nodes).len() != 8)
            .count()
    }

    pub fn initial_mass(&self) -> f64 {
        self.initial_nodal_mass.values().sum()
    }
}
