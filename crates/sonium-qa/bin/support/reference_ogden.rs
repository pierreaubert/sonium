//! Complete original LAW42 mesh and reference-state initialization data.
//!
//! Admission alone does not establish transient or history parity.

// Rust guideline compliant 2026-02-21
use sha2::{Digest, Sha256};
use sonium_fem::physics::solid::nonlinear_solid::HexExplicitGeom;
use std::collections::{BTreeMap, BTreeSet};

pub const STARTER: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/REFERENCE_STATE_FILES/REFSTA/SOLIDES/law42/original_starter.rad"
);
pub const ENGINE: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/REFERENCE_STATE_FILES/REFSTA/SOLIDES/law42/original_engine.rad"
);
pub const END: f64 = 1.01;
const STARTER_SHA: &str = "2c43a69c0d9bee640bdf13474cb58431593088bea966ab9f18eb45880d10b7da";
const ENGINE_SHA: &str = "8c7c472b4527f008f81e86d13cb462de30e3cb079d6e86247325d06df44fc3cd";

#[derive(Debug, serde::Serialize)]
pub struct Brick {
    pub id: usize,
    pub nodes: [usize; 8],
    pub reference_volume: f64,
    pub initial_volume: f64,
}

#[derive(Debug, serde::Serialize)]
pub struct Model {
    pub nodes: Vec<[f64; 3]>,
    pub reference_nodes: Vec<[f64; 3]>,
    pub bricks: Vec<Brick>,
    pub mass: Vec<f64>,
    pub fixed: Vec<[bool; 3]>,
    pub density: f64,
    pub poisson: f64,
    pub ogden_terms: Vec<[f64; 2]>,
    pub bulk: f64,
    pub reference_iterations: usize,
    pub incremental_strain_formulation: usize,
    pub hourglass_viscosity: f64,
    pub bulk_viscosity: [f64; 2],
    pub kinetic_relaxation: bool,
    /// The original function is declared but has no loading card referencing it.
    pub unused_function: Vec<[f64; 2]>,
}

fn number<T: std::str::FromStr>(s: &str) -> Result<T, String> {
    s.parse().map_err(|_| format!("invalid original field {s}"))
}

fn coordinates(rows: &[&str]) -> Result<Vec<[f64; 3]>, String> {
    let mut nodes = BTreeMap::new();
    for row in rows {
        let v: Vec<_> = row.split_whitespace().collect();
        if v.len() != 4 {
            return Err("invalid coordinate row".into());
        }
        let id: usize = number(v[0])?;
        let point: [f64; 3] = [number(v[1])?, number(v[2])?, number(v[3])?];
        if !point.iter().all(|x| x.is_finite()) || nodes.insert(id, point).is_some() {
            return Err("invalid or duplicate coordinate".into());
        }
    }
    if nodes.len() != 1331 || nodes.keys().copied().ne(1..=1331) {
        return Err("incomplete original coordinate coverage".into());
    }
    Ok(nodes.into_values().collect())
}

impl Model {
    /// Loads the complete hash-pinned original mesh and reference geometry.
    ///
    /// # Errors
    /// Rejects altered inputs, incomplete topology, and invalid element geometry.
    pub fn original() -> Result<Self, String> {
        Self::from_decks(STARTER, ENGINE)
    }

    pub fn from_decks(starter: &str, engine: &str) -> Result<Self, String> {
        if format!("{:x}", Sha256::digest(starter.as_bytes())) != STARTER_SHA
            || format!("{:x}", Sha256::digest(engine.as_bytes())) != ENGINE_SHA
        {
            return Err("original LAW42 physical input identity mismatch".into());
        }
        let mut cards: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        let mut key = "";
        for line in starter.lines().map(str::trim) {
            if line.is_empty() || line.starts_with(['#', '$']) {
                continue;
            }
            if line.starts_with('/') {
                key = line;
                if cards.insert(key, Vec::new()).is_some() {
                    return Err("duplicate original card".into());
                }
            } else if let Some(rows) = cards.get_mut(key) {
                rows.push(line);
            }
        }
        let rows = |key| cards.get(key).ok_or_else(|| format!("missing card {key}"));
        let nodes = coordinates(rows("/NODE")?)?;
        let reference = rows("/XREF/1")?;
        let reference_iterations = number(reference[1])?;
        let reference_nodes = coordinates(&reference[2..])?;
        let mat = rows("/MAT/OGDEN/1")?;
        let density: f64 = number(mat[1])?;
        let poisson: f64 = number(mat[2].split_whitespace().next().ok_or("missing poisson")?)?;
        let mus = mat[3]
            .split_whitespace()
            .map(number::<f64>)
            .collect::<Result<Vec<_>, _>>()?;
        let alphas = mat[4]
            .split_whitespace()
            .map(number::<f64>)
            .collect::<Result<Vec<_>, _>>()?;
        let ogden_terms: Vec<_> = mus
            .into_iter()
            .zip(alphas)
            .filter(|(m, _)| *m != 0.)
            .map(|(m, a)| [m, a])
            .collect();
        let twice_shear: f64 = ogden_terms.iter().map(|[m, a]| m * a).sum();
        let bulk = twice_shear * (1. + poisson) / (3. * (1. - 2. * poisson));
        let mut mass = vec![0.; nodes.len()];
        let mut bricks = Vec::new();
        let mut ids = BTreeSet::new();
        for row in rows("/BRICK/1")? {
            let v = row
                .split_whitespace()
                .map(number::<usize>)
                .collect::<Result<Vec<_>, _>>()?;
            if v.len() != 9
                || !ids.insert(v[0])
                || v[1..].iter().any(|&n| !(1..=nodes.len()).contains(&n))
            {
                return Err("invalid original brick connectivity".into());
            }
            let indices = std::array::from_fn(|i| v[i + 1] - 1);
            let reference_geom = HexExplicitGeom::new(indices.map(|n| reference_nodes[n]))
                .map_err(|e| e.to_string())?;
            let initial_geom =
                HexExplicitGeom::new(indices.map(|n| nodes[n])).map_err(|e| e.to_string())?;
            // XREF assigns reference-volume mass even though the starting mesh is compressed.
            for n in indices {
                mass[n] += density * reference_geom.volume / 8.;
            }
            bricks.push(Brick {
                id: v[0],
                nodes: indices,
                reference_volume: reference_geom.volume,
                initial_volume: initial_geom.volume,
            });
        }
        if bricks.len() != 1000
            || ids.iter().copied().ne(101..=1100)
            || mass.iter().any(|&m| m <= 0.)
        {
            return Err("incomplete original solid mesh".into());
        }
        let bcs: Vec<_> = rows("/BCS/1")?[1].split_whitespace().collect();
        if bcs != ["001", "000", "0", "2"] {
            return Err("unexpected boundary constraints".into());
        }
        let mut fixed = vec![[false; 3]; nodes.len()];
        let members = rows("/GRNOD/NODE/2")?[1..]
            .iter()
            .flat_map(|r| r.split_whitespace())
            .map(number::<usize>)
            .collect::<Result<Vec<_>, _>>()?;
        if members.iter().copied().ne(1..=121) {
            return Err("incomplete bottom-face constraints".into());
        }
        for n in members {
            fixed[n - 1][2] = true;
        }
        let unused_function = rows("/FUNCT/1000")?[1..]
            .iter()
            .map(|r| {
                let v = r
                    .split_whitespace()
                    .map(number::<f64>)
                    .collect::<Result<Vec<_>, _>>()?;
                if v.len() != 2 {
                    return Err("invalid function row".into());
                }
                Ok([v[0], v[1]])
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self {
            nodes,
            reference_nodes,
            bricks,
            mass,
            fixed,
            density,
            poisson,
            ogden_terms,
            bulk,
            reference_iterations,
            incremental_strain_formulation: 4,
            // hm_read_prop14 defaults, independently confirmed by the original starter report.
            hourglass_viscosity: 0.1,
            bulk_viscosity: [1e-30, 1e-30],
            kinetic_relaxation: true,
            unused_function,
        })
    }
}
